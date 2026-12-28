"""Pilot: rescore candidates with neighbours of neighbours, reading no extra lists.

Signatures as in reverse_hsp.py. A query reads its k_s nearest sample points' lists
to collect candidates, then scores each by ALL its stored sample points under a
per-query weight (see filter.cpp): the plain vote, the query's k' > k_s nearest
sample points ("deep"), or shared points plus lam * neighbours of neighbours
("non", sample graph of degree g). Pools: every candidate, or the top C1 votes.
  python experiments/signature/nn_filter.py --data glove --out X.json
"""
import argparse, ctypes, json, os, pathlib, platform, subprocess, tempfile, time
import h5py, numpy as np
from concurrent.futures import ThreadPoolExecutor
here = pathlib.Path(__file__).parent
ap = argparse.ArgumentParser()
ap.add_argument("--data", choices=["glove", "sift"], required=True); ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=0); ap.add_argument("--nq", type=int, default=1000)
ap.add_argument("--alpha", type=float, default=.02); ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--Ks", type=int, nargs="+", default=[64, 256]); ap.add_argument("--threads", type=int, default=10)
ap.add_argument("--arms", nargs="+", default=["near16", "near32", "near64", "hsp_K64", "hsp_K256"]); ap.add_argument("--g", type=int, default=32); ap.add_argument("--C1", type=int, default=50000)
ap.add_argument("--cov", type=int, default=0, help="misi coverage re-sampling rounds (delta 0.15, on 64-nearest lists)")
a = ap.parse_args()
so = pathlib.Path(tempfile.mkdtemp()) / "sig.so"
subprocess.check_call(["c++", "-std=c++17", "-O3", "-march=native", "-shared", "-fPIC", str(here / "sig.cpp"), "-o", str(so)])
so2 = so.with_name("filter.so"); subprocess.check_call(["c++", "-std=c++17", "-O3", "-march=native", "-shared", "-fPIC", str(here / "filter.cpp"), "-o", str(so2)])
lib = ctypes.CDLL(str(so)); lf = ctypes.CDLL(str(so2)); P = lambda x: x.ctypes.data_as(ctypes.c_void_p); I = ctypes.c_int64
def log(*m): print(time.strftime("%H:%M:%S"), *m, flush=True)
h = h5py.File({"glove": "data/glove-200-angular.hdf5", "sift": "data/sift-128-euclidean.hdf5"}[a.data])
X = np.array(h["train"][: a.n or None], np.float32); Q = np.array(h["test"][:a.nq], np.float32)
if a.data == "glove":
    X /= np.linalg.norm(X, axis=1, keepdims=True); Q /= np.linalg.norm(Q, axis=1, keepdims=True)
n = len(X); m = int(a.alpha * n); assert m < 65536
rng = np.random.default_rng(a.seed); sidx = np.sort(rng.choice(n, m, replace=False)); S = X[sidx]
n2 = lambda A: np.einsum("ij,ij->i", A, A)
xx, ss, qq = n2(X), n2(S), n2(Q)
def dist(A, aa, B, bb): return np.maximum(aa[:, None] + bb[None] - 2 * (A @ B.T), 0).astype(np.float32, order="C")
B = 2000; CAP = 4096
def signatures(S, ss, SS, rad, Ks, want):
    """Yield (i, per-arm flat ids, lengths, reverse stats) block by block."""
    nK = len(Ks); A = 4 + 5 * nK; mask = np.arange(CAP)[None, :]
    for i in range(0, n, B):
        D = dist(X[i:i+B], xx[i:i+B], S, ss); nb = len(D)
        sig = np.empty((nb, A, CAP), np.uint16); ln = np.empty((nb, A), np.uint16); st = np.empty((nb, nK, 2), np.int32)
        lib.select_block(P(D), I(nb), I(m), P(SS), P(rad), P(Ks), nK, CAP, P(sig), P(ln), P(st), a.threads)
        yield i, [sig[:, j][mask < ln[:, j, None]] if j in want else None for j in range(A)], ln, st
for c in range(a.cov): # same procedure as run_v4_e1.py: retire the longest lists, promote a member of each shortest
    SS = dist(S, ss, S, ss); flat = np.concatenate([f[2] for _, f, _, _ in signatures(S, ss, SS, np.full((1, m), -1, np.float32), np.array([64], np.int32), {2})]).astype(np.int64)
    L = np.bincount(flat, minlength=m); o = np.argsort(L, kind="stable"); w = int(.15 * m); own = np.repeat(np.arange(n), 64)
    by = np.argsort(flat, kind="stable"); off = np.concatenate([[0], np.cumsum(L)]); keep = np.delete(sidx, o[-w:]); chosen = set(keep.tolist()); new = []
    for sp in o[:w]:
        mem = own[by[off[sp]:off[sp + 1]]]; x = int(rng.choice(mem)) if len(mem) else -1; t = 0
        while (x in chosen or x < 0) and t < 10: x = int(rng.choice(mem)) if len(mem) else int(rng.integers(n)); t += 1
        while x in chosen: x = int(rng.integers(n))
        chosen.add(x); new.append(x)
    log(f"coverage round {c + 1}: list cv before {L.std() / L.mean():.3f}"); sidx = np.sort(np.concatenate([keep, new])); S = X[sidx]; ss = n2(S); assert len(set(sidx.tolist())) == m
if a.n:
    gt = np.concatenate([np.argsort(dist(Q[i:i+100], qq[i:i+100], X, xx), axis=1, kind="stable")[:, :10] for i in range(0, a.nq, 100)])
else: gt = h["neighbors"][:a.nq, :10]
gt = np.ascontiguousarray(gt, np.int32)
KS = np.array([min(4096, m)], np.int32)
qs = np.ascontiguousarray(np.argsort(dist(Q, qq, S, ss), axis=1, kind="stable")[:, :KS[-1]], np.int32)
SS = dist(S, ss, S, ss); log(a.data, "n", n, "m", m)
Ks = np.array(a.Ks, np.int32); nK = len(Ks); rad = np.empty((nK, m), np.float32)
rad[:] = -1

arms = ["near16", "near32", "near64", "near128"] + [f"{x}_K{K}" for K in a.Ks for x in ("hsp", "hsp_rev", "hsp_fill32", "hsp_rev_fill32", "near16_rev16")]
assert set(a.arms) <= set(arms)
A = len(arms); chunks = [[] for _ in arms]; lens = np.empty((n, A), np.uint16); stat = np.empty((n, nK, 2), np.int32)
for i, f, ln, st in signatures(S, ss, SS, rad, Ks, [arms.index(x) for x in a.arms]):
    lens[i:i+B] = ln; stat[i:i+B] = st
    for j in range(A):
        if f[j] is not None: chunks[j].append(f[j])
log("signatures done")
assert lens.max() < CAP
np.fill_diagonal(SS, np.inf); G = np.ascontiguousarray(np.argpartition(SS, a.g, axis=1)[:, :a.g], np.int32); del SS
RK = np.array([16, 32, 64, 128], np.int32); DEEP = np.array([x for x in (256, 512, 1024, 2048, 4096, -512, -1024, -4096) if abs(x) <= KS[-1]], np.int32); LAM = np.array([.5, 1, 2], np.float32)
var = ["vote"] + [f"deep{x}" if x > 0 else f"grad{-x}" for x in DEEP] + [f"non{x:g}" for x in LAM]; CS = [1000, 2000, 5000, 10000, 20000]; rows = []; hits = {}
for name in a.arms:
    j = arms.index(name); fwd = np.concatenate(chunks[j]); chunks[j] = None; foff = np.concatenate([[0], np.cumsum(lens[:, j], dtype=np.int64)])
    ids = np.repeat(np.arange(n, dtype=np.int32), lens[:, j]); ids = np.ascontiguousarray(ids[np.argsort(fwd, kind="stable")])
    off = np.concatenate([[0], np.cumsum(np.bincount(fwd, minlength=m))]).astype(np.int64)
    post = np.empty((a.nq, len(RK)), np.int64); cand = np.empty_like(post); rank = np.empty((a.nq, len(RK), len(var), 2, 2, 10), np.int32)
    lf.rescore(P(off), P(ids), P(foff), P(fwd), I(n), I(m), P(qs), int(KS[-1]), P(gt), 10, I(a.nq), P(G), a.g, P(RK), len(RK), P(DEEP), len(DEEP),
               P(LAM), len(LAM), I(a.C1), P(post), P(cand), P(rank), a.threads)
    H = np.stack([(rank < C).mean(-1) for C in CS] + [(rank < n).mean(-1)], -1).astype(np.float32); hits[name] = H; hits[name + "/post"] = post; hits[name + "/cand"] = cand
    for x, k in enumerate(RK):
        for v, vn in enumerate(var):
            for z in range(2):
                for w in range(2):
                    rows.append(dict(arm=name, k_s=int(k), score=vn, norm=bool(z), pool=["all", "topC1"][w], postings=float(post[:, x].mean()), candidates=float(cand[:, x].mean()),
                                     reach=float(H[:, x, v, z, w, -1].mean()), recall={str(C): float(H[:, x, v, z, w, c].mean()) for c, C in enumerate(CS)}))
        log(f"{name} b={lens[:, j].mean():.1f} k_s={k} postings={post[:, x].mean():.0f} cand={cand[:, x].mean():.0f} r@10k all:", {vn: round(float(H[:, x, v, 0, 0, 3].mean()), 4) for v, vn in enumerate(var)}, "norm:", {vn: round(float(H[:, x, v, 1, 0, 3].mean()), 4) for v, vn in enumerate(var)})
out = pathlib.Path(a.out); np.savez_compressed(out.with_suffix(".npz"), **hits, scores=np.array(var), ks=RK, C=np.array(CS))
out.write_text(json.dumps(dict(script="experiments/signature/nn_filter.py", args=vars(a), n=n, m=m, machine=platform.platform(), load=os.getloadavg(), rows=rows), indent=1)); log("done")
