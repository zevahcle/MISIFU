"""Pilot: which sample points should an object be posted under?

Arms: b nearest; HSP of the K nearest; HSP of K nearest + reverse neighbours;
both filled to 32 with the nearest; 16 nearest + 16 most-reverse. Object x is a
reverse neighbour of s when x is among s's K*n/m nearest objects (edge parity
with the forward K lists). All neighbours exact, queries read their k_s nearest
sample points, idf vote. Recall@10 at C = share of the true top 10 whose vote
ranks among the first C (verification is exact, so that is the final recall).
  python experiments/signature/reverse_hsp.py --data glove --out X.json
"""
import argparse, ctypes, json, os, pathlib, platform, subprocess, tempfile, time
import h5py, numpy as np
from concurrent.futures import ThreadPoolExecutor
here = pathlib.Path(__file__).parent
ap = argparse.ArgumentParser()
ap.add_argument("--data", choices=["glove", "sift"], required=True); ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=0); ap.add_argument("--nq", type=int, default=1000)
ap.add_argument("--alpha", type=float, default=.02); ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--Ks", type=int, nargs="+", default=[64, 256, 1024]); ap.add_argument("--threads", type=int, default=10)
ap.add_argument("--cov", type=int, default=0, help="misi coverage re-sampling rounds (delta 0.15, on 64-nearest lists)")
a = ap.parse_args()
so = pathlib.Path(tempfile.mkdtemp()) / "sig.so"
subprocess.check_call(["c++", "-std=c++17", "-O3", "-march=native", "-shared", "-fPIC", str(here / "sig.cpp"), "-o", str(so)])
lib = ctypes.CDLL(str(so)); P = lambda x: x.ctypes.data_as(ctypes.c_void_p); I = ctypes.c_int64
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
KS = np.array([4, 8, 16, 32, 64, 96, 128, 192, 256, 384, 512], np.int32)
qs = np.ascontiguousarray(np.argsort(dist(Q, qq, S, ss), axis=1, kind="stable")[:, :KS[-1]], np.int32)
SS = dist(S, ss, S, ss); log(a.data, "n", n, "m", m)
Ks = np.array(a.Ks, np.int32); nK = len(Ks); rad = np.empty((nK, m), np.float32)
r = [min(n - 1, int(K * n / m)) for K in a.Ks]
def radii(i):
    D = dist(S[i:i+100], ss[i:i+100], X, xx); part = np.partition(D, [x - 1 for x in r], axis=1)
    for k in range(nK): rad[k, i:i+100] = part[:, r[k] - 1]
with ThreadPoolExecutor(5) as ex: list(ex.map(radii, range(0, m, 100)))
log("reverse radii done")
arms = ["near16", "near32", "near64", "near128"] + [f"{x}_K{K}" for K in a.Ks for x in ("hsp", "hsp_rev", "hsp_fill32", "hsp_rev_fill32", "near16_rev16")]
A = len(arms); chunks = [[] for _ in arms]; lens = np.empty((n, A), np.uint16); stat = np.empty((n, nK, 2), np.int32)
for i, f, ln, st in signatures(S, ss, SS, rad, Ks, range(A)):
    lens[i:i+B] = ln; stat[i:i+B] = st
    for j in range(A): chunks[j].append(f[j])
log("signatures done")
assert lens.max() < CAP, "signature cap reached"
CS = [1000, 2000, 5000, 10000, 20000, 50000]; rows = []; hits = {}
for j, name in enumerate(arms):
    flat = np.concatenate(chunks[j]).astype(np.int64); chunks[j] = None
    ids = np.repeat(np.arange(n, dtype=np.int32), lens[:, j]); o = np.argsort(flat, kind="stable"); ids = np.ascontiguousarray(ids[o])
    L = np.bincount(flat, minlength=m); off = np.concatenate([[0], np.cumsum(L)]).astype(np.int64)
    post = np.empty((a.nq, len(KS)), np.int64); rank = np.empty((a.nq, len(KS), 10), np.int32)
    lib.evaluate(P(off), P(ids), I(n), P(qs), int(KS[-1]), P(gt), 10, I(a.nq), P(KS), len(KS), P(post), P(rank), a.threads)
    hits[name] = np.stack([(rank < c).mean(2) for c in CS] + [(rank < n).mean(2)], 2).astype(np.float32); hits[name + "/post"] = post
    for c, k in enumerate(KS):
        rows.append(dict(arm=name, k_s=int(k), postings=float(post[:, c].mean()), reach=float((rank[:, c] < n).mean()),
                         all10_reached=float((rank[:, c] < n).all(1).mean()), recall={str(C): float((rank[:, c] < C).mean()) for C in CS}))
    log(f"{name:20s} b={lens[:, j].mean():6.2f} cv={L.std()/L.mean():.2f} max={L.max()}", [(int(k), round(x["postings"]), round(x["reach"], 4), round(x["recall"]["10000"], 4)) for k, x in zip(KS, rows[-len(KS):]) if k in (8, 32, 128)])
    rows[-1]["list_cv"] = float(L.std() / L.mean()); rows[-1]["mean_len"] = float(lens[:, j].mean()); rows[-1]["max_len"] = int(lens[:, j].max())
out = pathlib.Path(a.out); np.savez_compressed(out.with_suffix(".npz"), **hits)
out.write_text(json.dumps(dict(script="experiments/signature/reverse_hsp.py", args=vars(a), n=n, m=m, machine=platform.platform(), load=os.getloadavg(), r=r,
    reverse={str(K): dict(mean=float(stat[:, k, 0].mean()), median=float(np.median(stat[:, k, 0])), zero=float((stat[:, k, 0] == 0).mean()),
                          beyond_K_mean=float(stat[:, k, 1].mean()), beyond_K_any=float((stat[:, k, 1] > 0).mean())) for k, K in enumerate(a.Ks)}, rows=rows), indent=1)); log("done")
