"""MISI GPU sketch pipeline — standalone, order-proof (replaces the Colab notebook).

Usage (12 GB card is plenty; ~10 GB resident at deep-10M):
  python experiments/gpu_sketch.py --x deep-10M.X.npy --q deep-10M.Q.npy \
      [--gold deep-10M.gold.npy] [--artifact artifact-deep10m] [--nq 1000]

Stages: exact GEMM inner search -> two-row count-min sketch (scatter-add) ->
survivor selection -> exact forward-signature scoring -> verification.
Float32 discipline throughout; signatures int32; sketch H=2^19; batch sized
to free VRAM. Ground truth computed once and cached next to --x if --gold absent.
"""
import argparse
import os
import pathlib
import time

import numpy as np


def load_vecs(path):
    if path.endswith(".npy"):
        return np.ascontiguousarray(np.load(path), np.float32)
    a = np.fromfile(path, dtype=np.float32, offset=8)   # fbin
    n, d = np.fromfile(path, dtype=np.int32, count=2)
    return np.ascontiguousarray(a.reshape(n, d))


def ground_truth(cp, X, Q, cache):
    if os.path.exists(cache):
        return np.load(cache)
    Qg = cp.asarray(Q); qn = (Qg ** 2).sum(1)[:, None]
    two = cp.float32(2.0)
    pd, pi = [], []
    T = 250_000
    for s in range(0, len(X), T):
        Xt = cp.asarray(X[s:s + T])
        d = qn + (Xt ** 2).sum(1)[None, :] - two * (Qg @ Xt.T)
        sel = cp.argpartition(d, 10, axis=1)[:, :10]
        pd.append(cp.asnumpy(cp.take_along_axis(d, sel, 1)))
        pi.append(cp.asnumpy(sel) + s)
        del Xt, d, sel
    del Qg, qn
    cp.get_default_memory_pool().free_all_blocks()
    all_d, all_i = np.concatenate(pd, 1), np.concatenate(pi, 1)
    gt = np.take_along_axis(all_i, np.argsort(all_d, 1)[:, :10], 1)
    np.save(cache, gt)
    return gt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", required=True)
    ap.add_argument("--q", required=True)
    ap.add_argument("--gold")
    ap.add_argument("--artifact", default="artifact-deep10m")
    ap.add_argument("--alpha", type=float, default=0.02)
    ap.add_argument("--k-b", type=int, default=64)
    ap.add_argument("--k-s", type=int, default=64)
    ap.add_argument("--C", type=int, default=10000)
    ap.add_argument("--slack", type=int, default=4)
    ap.add_argument("--logh", type=int, default=19)
    ap.add_argument("--nq", type=int, default=1000)
    ap.add_argument("--cpu-baseline", action="store_true")
    args = ap.parse_args()

    import cupy as cp
    from cupyx import scatter_add
    from misifu import MISIFU, recall

    X = load_vecs(args.x)
    Q = load_vecs(args.q)[: args.nq]
    n, dim = X.shape
    print(f"n={n:,} d={dim} nq={len(Q)} | GPU: {cp.cuda.runtime.getDeviceProperties(0)['name'].decode()} "
          f"{cp.cuda.Device().mem_info[1]/1e9:.1f} GB")

    gt = (np.asarray(np.load(args.gold))[: args.nq, :10] if args.gold
          else ground_truth(cp, X, Q, args.x + ".gt.npy")[: args.nq])

    art = pathlib.Path(args.artifact)
    if (art / "meta.json").exists():
        t0 = time.time()
        idx = MISIFU.load(art, X, inner="graft")
        print(f"artifact loaded in {time.time()-t0:.0f}s")
    else:
        t0 = time.time()
        idx = MISIFU(alpha=args.alpha, k_b=args.k_b, seed=1, inner="graft").fit(X)
        print(f"built in {time.time()-t0:.0f}s")
        idx.save(art)

    if args.cpu_baseline:
        t0 = time.time()
        ids, _ = idx.batch_query(Q, k=10, k_s=args.k_s, C=args.C, scoring="idf")
        dt = time.time() - t0
        print(f"CPU : recall@10={recall(ids, gt):.4f}  {len(Q)/dt:,.0f} qps")

    # ---- device-resident structures ----
    cp.get_default_memory_pool().free_all_blocks()
    k_s, C, SLACK, LOGH = args.k_s, args.C, args.slack, args.logh
    H = 1 << LOGH
    kb, m = idx.k_b, int(idx._inv.vocab_size)
    two = cp.float32(2.0)
    flat_terms = idx.signatures.ravel().astype(np.int64)
    order = np.argsort(flat_terms, kind="stable")
    offsets = np.searchsorted(flat_terms[order], np.arange(m + 1)).astype(np.int64)
    off_g = cp.asarray(offsets)
    ids_g = cp.asarray((order // kb).astype(np.uint32))
    del flat_terms, order
    sig_g = cp.asarray(np.sort(idx.signatures.astype(np.int32), axis=1))
    Xg, Sg = cp.asarray(X), cp.asarray(X[idx.sample_idx])
    sn = (Sg ** 2).sum(1)
    idfw = cp.log1p(n / cp.maximum(cp.asarray(np.diff(offsets).astype(np.float64)), 1.0)).astype(cp.float32)
    used = cp.get_default_memory_pool().used_bytes()
    free_vram = cp.cuda.Device().mem_info[0]
    B = max(16, min(128, int(free_vram / (2 * H * 4 + 64 * 3200 * 48) / 1.5)))
    print(f"VRAM resident {used/1e9:.1f} GB | batch B={B}")

    def gpu_query(Qb):
        Qg = cp.asarray(Qb); Bq = len(Qb)
        d = (Qg ** 2).sum(1)[:, None] + sn[None, :] - two * (Qg @ Sg.T)
        terms = cp.argsort(d, 1)[:, :k_s].astype(cp.int64)
        del d
        seg_b = off_g[terms].ravel()
        rep = (off_g[terms + 1] - off_g[terms]).ravel().astype(cp.int64)
        tot = int(rep.sum())
        qid = cp.repeat(cp.arange(Bq * k_s) // k_s, rep)
        base = cp.repeat(seg_b, rep)
        within = cp.arange(tot) - cp.repeat(cp.cumsum(rep) - rep, rep)
        pid = ids_g[base + within]
        del base, within
        w = cp.repeat(idfw[terms.ravel()], rep)
        h1 = ((pid * cp.uint32(2654435761)) >> cp.uint32(32 - LOGH)).astype(cp.int64)
        h2 = ((pid * cp.uint32(0x9E3779B1)) >> cp.uint32(32 - LOGH)).astype(cp.int64)
        sk = cp.zeros((2, Bq, H), cp.float32)
        scatter_add(sk[0], (qid, h1), w)
        scatter_add(sk[1], (qid, h2), w)
        del w
        tau = cp.quantile(sk[0][:, ::16], 1.0 - SLACK * C / H, axis=1) * cp.float32(0.8)
        est = cp.minimum(sk[0][qid, h1], sk[1][qid, h2])
        keep = est >= tau[qid]
        del sk, est, h1, h2
        key = cp.unique((qid[keep].astype(cp.uint64) << 32) | pid[keep].astype(cp.uint64))
        del qid, pid, keep
        sq = (key >> 32).astype(cp.int64); sid = (key & 0xFFFFFFFF).astype(cp.int64)
        srt = cp.sort(terms, 1)[sq]
        rows = sig_g[sid]
        offs = (cp.arange(len(sq)) * (m + 1)).astype(cp.int64)
        flat_sorted = (srt + offs[:, None]).ravel()
        flat_query = (rows.astype(cp.int64) + offs[:, None]).ravel()
        pos = cp.clip(cp.searchsorted(flat_sorted, flat_query), 0, len(flat_sorted) - 1)
        hit = flat_sorted[pos] == flat_query
        scores = (idfw[rows.ravel().astype(cp.int64)] * hit).reshape(len(sq), kb).sum(1)
        del srt, rows, flat_sorted, flat_query, pos, hit
        order2 = cp.lexsort(cp.stack([sid.astype(cp.float64),
                                      -scores.astype(cp.float64),
                                      sq.astype(cp.float64)]))
        sq_o, sid_o = sq[order2], sid[order2]
        starts = cp.searchsorted(sq_o, cp.arange(Bq)).get()
        ends = cp.searchsorted(sq_o, cp.arange(Bq), side="right").get()
        segs = [(int(s), min(int(e), int(s) + C)) for s, e in zip(starts, ends)]
        take = cp.concatenate([sid_o[s:e] for s, e in segs])
        cnts = np.array([e - s for s, e in segs])
        qrep = cp.repeat(cp.arange(Bq), cp.asarray(cnts))
        dv = ((Xg[take] - Qg[qrep]) ** 2).sum(1).get()
        takeh = take.get(); bnd = np.concatenate([[0], np.cumsum(cnts)])
        out = np.full((Bq, 10), -1, np.int64)
        for b in range(Bq):
            seg = slice(bnd[b], bnd[b + 1])
            out[b] = takeh[seg][np.argsort(dv[seg])[:10]]
        return out

    _ = gpu_query(Q[:min(16, len(Q))])
    t0 = time.time()
    out = np.vstack([gpu_query(Q[s:s + B]) for s in range(0, len(Q), B)])
    dt = time.time() - t0
    print(f"GPU : recall@10={recall(out, gt):.4f}  {len(Q)/dt:,.0f} qps  "
          f"({dt/len(Q)*1e3:.2f} ms/q)")


if __name__ == "__main__":
    main()
