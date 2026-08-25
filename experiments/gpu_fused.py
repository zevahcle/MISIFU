"""MISI fused GPU pipeline (CUDA RawKernels) — the tuned successor of the
CuPy prototype. Two kernels replace the prototype's sorts entirely:
  k1: per-query sketch accumulate (block per query, coalesced posting stream)
  k2: survivor collection (dedupe via per-query open hash) + exact forward
      scoring (binary search of each signature entry in the query's sorted
      term list) -> (id, score) slabs
Top-C selection and verification remain CuPy (argpartition + gather + GEMM).

Usage: python gpu_fused.py --x deep10m.fbin --q query10k.fbin \
         --artifact artifact-deep10m [--gold ...] [--nq 1000]
"""
import argparse
import time

import numpy as np

K1 = r"""
extern "C" __global__ void sketch_accum(
    const int* __restrict__ terms,      // B x k_s
    const long long* __restrict__ off,  // m+1
    const unsigned* __restrict__ ids,   // postings
    const float* __restrict__ idfw,     // m
    float* __restrict__ sk1,            // B x H
    float* __restrict__ sk2,            // B x H
    int k_s, int logh)
{
    const int q = blockIdx.x;
    const unsigned H = 1u << logh;
    float* s1 = sk1 + (size_t)q * H;
    float* s2 = sk2 + (size_t)q * H;
    for (int t = 0; t < k_s; ++t) {
        int s = terms[q * k_s + t];
        long long b = off[s], e = off[s + 1];
        float w = idfw[s];
        for (long long i = b + threadIdx.x; i < e; i += blockDim.x) {
            unsigned id = ids[i];
            unsigned h1 = (id * 2654435761u) >> (32 - logh);
            unsigned h2 = (id * 0x9E3779B1u) >> (32 - logh);
            atomicAdd(&s1[h1], w);
            atomicAdd(&s2[h2], w);
        }
    }
}
"""

K2 = r"""
extern "C" __global__ void survivors_score(
    const int* __restrict__ terms_sorted, // B x k_s (sorted per row)
    const long long* __restrict__ off,
    const unsigned* __restrict__ ids,
    const float* __restrict__ idfw,
    const float* __restrict__ sk1,
    const float* __restrict__ sk2,
    const float* __restrict__ tau,        // B
    const int* __restrict__ terms,        // B x k_s (original order, for lists)
    const int* __restrict__ sigs,         // n x kb (sorted rows, int32)
    unsigned* __restrict__ htab,          // B x HS open hash (0xFFFFFFFF empty)
    unsigned* __restrict__ out_id,        // B x MAXS
    float* __restrict__ out_sc,           // B x MAXS
    int* __restrict__ out_cnt,            // B
    int k_s, int kb, int logh, int log_hs, int maxs)
{
    const int q = blockIdx.x;
    const unsigned H = 1u << logh;
    const unsigned HS = 1u << log_hs;
    const float* s1 = sk1 + (size_t)q * H;
    const float* s2 = sk2 + (size_t)q * H;
    unsigned* ht = htab + (size_t)q * HS;
    const float tq = tau[q];
    for (int t = 0; t < k_s; ++t) {
        int s = terms[q * k_s + t];
        long long b = off[s], e = off[s + 1];
        for (long long i = b + threadIdx.x; i < e; i += blockDim.x) {
            unsigned id = ids[i];
            unsigned h1 = (id * 2654435761u) >> (32 - logh);
            unsigned h2 = (id * 0x9E3779B1u) >> (32 - logh);
            float est = fminf(s1[h1], s2[h2]);
            if (est < tq) continue;
            // dedupe: open-addressing insert
            unsigned slot = (id * 2654435761u) & (HS - 1);
            bool inserted = false;
            for (int probe = 0; probe < 64; ++probe) {
                unsigned prev = atomicCAS(&ht[slot], 0xFFFFFFFFu, id);
                if (prev == 0xFFFFFFFFu) { inserted = true; break; }
                if (prev == id) break;
                slot = (slot + 1) & (HS - 1);
            }
            if (!inserted) continue;
            int slot_out = atomicAdd(&out_cnt[q], 1);
            if (slot_out < maxs)
                out_id[(size_t)q * maxs + slot_out] = id;
        }
    }
}
"""


K3 = r"""
extern "C" __global__ void score_survivors(
    const int* __restrict__ terms_sorted,  // B x k_s
    const int* __restrict__ sigs,          // n x kb
    const float* __restrict__ idfw,
    const unsigned* __restrict__ out_id,   // B x MAXS
    const int* __restrict__ out_cnt,       // B
    float* __restrict__ out_sc,            // B x MAXS
    int k_s, int kb, int maxs)
{
    const int q = blockIdx.x;
    extern __shared__ int sh[];
    for (int i = threadIdx.x; i < k_s; i += blockDim.x)
        sh[i] = terms_sorted[q * k_s + i];
    __syncthreads();
    int cnt = out_cnt[q]; if (cnt > maxs) cnt = maxs;
    const int warps = blockDim.x >> 5;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int s = wid; s < cnt; s += warps) {
        unsigned id = out_id[(size_t)q * maxs + s];
        const int* row = sigs + (size_t)id * kb;
        float sc = 0.f;
        for (int r = lane; r < kb; r += 32) {
            int v = row[r];
            int lo = 0, hi = k_s - 1;
            while (lo <= hi) {
                int mid = (lo + hi) >> 1;
                int tv = sh[mid];
                if (tv == v) { sc += idfw[v]; break; }
                if (tv < v) lo = mid + 1; else hi = mid - 1;
            }
        }
        for (int off = 16; off > 0; off >>= 1)
            sc += __shfl_down_sync(0xffffffffu, sc, off);
        if (lane == 0) out_sc[(size_t)q * maxs + s] = sc;
    }
}
"""


def load_vecs(path):
    if path.endswith(".npy"):
        return np.ascontiguousarray(np.load(path), np.float32)
    n, d = np.fromfile(path, dtype=np.int32, count=2)
    a = np.fromfile(path, dtype=np.float32, offset=8)
    return np.ascontiguousarray(a.reshape(n, d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", required=True)
    ap.add_argument("--q", required=True)
    ap.add_argument("--gold")
    ap.add_argument("--artifact", default="artifact-deep10m")
    ap.add_argument("--nq", type=int, default=1000)
    ap.add_argument("--k-s", type=int, default=64)
    ap.add_argument("--C", type=int, default=10000)
    ap.add_argument("--slack", type=int, default=4)
    ap.add_argument("--logh", type=int, default=18)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--parity", type=int, default=100,
                    help="compare this many queries against the CPU pipeline")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--max-rank", type=int, default=0,
                    help="device postings keep only build-rank < R (cost knob)")
    args = ap.parse_args()

    import cupy as cp
    from misifu import MISIFU, recall

    X = load_vecs(args.x)
    Q = load_vecs(args.q)[: args.nq]
    n, dim = X.shape
    idx = MISIFU.load(args.artifact, X, inner="graft")
    kb, m = idx.k_b, int(idx._inv.vocab_size)
    k_s, C, LOGH = args.k_s, args.C, args.logh
    H = 1 << LOGH
    LOG_HS, MAXS = 17, args.slack * C * 2          # hash 131072 slots; slab cap

    if args.gold:
        gt = np.asarray(np.load(args.gold))[: args.nq, :10]
    else:
        raise SystemExit("--gold required for recall")

    # device structures (postings built host-side: 6 GB cards can't afford
    # a device argsort of n*kb int64 indices)
    sig_h = idx.signatures.astype(np.int32)
    flat = sig_h.ravel().astype(np.int64)
    order = np.argsort(flat, kind="stable")
    if args.max_rank:                      # rank-filtered postings (cost knob)
        order = order[(order % kb) < args.max_rank]
    sorted_terms = flat[order]
    ids_g = cp.asarray((order // kb).astype(np.uint32))
    off_g = cp.asarray(np.searchsorted(sorted_terms, np.arange(m + 1)).astype(np.int64))
    del flat, order, sorted_terms
    sig_g = cp.asarray(np.sort(sig_h, axis=1))
    del sig_h
    Xg, Sg = cp.asarray(X), cp.asarray(X[idx.sample_idx])
    sn = (Sg ** 2).sum(1)
    two = cp.float32(2.0)
    ll = cp.diff(off_g).astype(cp.float64)
    idfw = cp.log1p(n / cp.maximum(ll, 1.0)).astype(cp.float32)

    k1 = cp.RawKernel(K1, "sketch_accum")
    k2 = cp.RawKernel(K2, "survivors_score")
    k3 = cp.RawKernel(K3, "score_survivors")

    import time as _time
    def _sync():
        cp.cuda.get_current_stream().synchronize()

    def fused_query(Qb, profile=False):
        marks = []
        def mark(label):
            if profile:
                _sync(); marks.append((label, _time.perf_counter()))
        mark("start")
        Qg = cp.asarray(Qb); B = len(Qb)
        d = (Qg ** 2).sum(1)[:, None] + sn[None, :] - two * (Qg @ Sg.T)
        part = cp.argpartition(d, k_s, axis=1)[:, :k_s]
        sub = cp.take_along_axis(d, part, 1)
        terms = cp.take_along_axis(part, cp.argsort(sub, 1), 1).astype(cp.int32)
        del d, part, sub
        tsort = cp.sort(terms, 1)
        mark("inner")
        sk1 = cp.zeros((B, H), cp.float32)
        sk2 = cp.zeros((B, H), cp.float32)
        k1((B,), (256,), (terms, off_g, ids_g, idfw, sk1, sk2,
                          np.int32(k_s), np.int32(LOGH)))
        mark("k1_sketch")
        tau = cp.quantile(sk1[:, ::16], 1.0 - args.slack * C / H, axis=1) \
            .astype(cp.float32) * cp.float32(0.8)
        mark("tau")
        htab = cp.full((B, 1 << LOG_HS), 0xFFFFFFFF, cp.uint32)
        out_id = cp.zeros((B, MAXS), cp.uint32)
        out_sc = cp.full((B, MAXS), -1.0, cp.float32)
        out_cnt = cp.zeros(B, cp.int32)
        k2((B,), (256,), (tsort, off_g, ids_g, idfw, sk1, sk2, tau, terms,
                          sig_g, htab, out_id, out_sc, out_cnt,
                          np.int32(k_s), np.int32(kb), np.int32(LOGH),
                          np.int32(LOG_HS), np.int32(MAXS)))
        mark("k2_survivors")
        del sk1, sk2, htab
        k3((B,), (256,), (tsort, sig_g, idfw, out_id, out_cnt, out_sc,
                          np.int32(k_s), np.int32(kb), np.int32(MAXS)),
           shared_mem=k_s * 4)
        mark("k3_score")
        # top-C by score per row, then verify
        sel = cp.argpartition(-out_sc, C, axis=1)[:, :C]
        cand = cp.take_along_axis(out_id, sel, 1).astype(cp.int64)   # B x C
        mark("topC")
        qv = Qg[:, None, :]
        dv = ((Xg[cand] - qv) ** 2).sum(2)                           # B x C
        top = cp.argsort(dv, 1)[:, :10]
        res = cp.asnumpy(cp.take_along_axis(cand, top, 1))
        mark("verify")
        if profile:
            for (l0, t0m), (l1, t1m) in zip(marks, marks[1:]):
                print(f"    {l1:12s} {(t1m - t0m) * 1e3:7.2f} ms")
        return res

    _ = fused_query(Q[:16])
    if args.profile:
        print(f"  stage times for one batch of {args.batch}:")
        _ = fused_query(Q[: args.batch], profile=True)
    if args.parity:
        cpu_ids, _ = idx.batch_query(Q[: args.parity], k=10, k_s=k_s, C=C,
                                     scoring="idf")
        gpu_ids = np.vstack([fused_query(Q[s:s + args.batch])
                             for s in range(0, args.parity, args.batch)])
        agree = np.mean([len(np.intersect1d(cpu_ids[i], gpu_ids[i])) / 10
                         for i in range(args.parity)])
        print(f"parity vs CPU pipeline: top-10 agreement {agree:.4f}")
    t0 = time.time()
    out = np.vstack([fused_query(Q[s:s + args.batch])
                     for s in range(0, len(Q), args.batch)])
    dt = time.time() - t0
    print(f"FUSED GPU: recall@10={recall(out, gt):.4f}  "
          f"{len(Q)/dt:,.0f} qps  ({dt/len(Q)*1e3:.2f} ms/q)")


if __name__ == "__main__":
    main()
