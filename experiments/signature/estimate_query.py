"""Estimate the query's distances to sample points as well (follow-up of estimate.py).

q knows only its kq nearest sample points. It is written on their affine span like the objects are, so
d(q,s)^2 ~ |Pq - s|^2 + |q - Pq|^2 for any other s: a function of d(s,s') and the kq known distances (coordinates are used here
only as a shortcut for that). Known distances stay exact; estimates are floored at the kq-th distance (s is not among the kq nearest).
Total cost per query = distances of a GRAFT search of the sample at ef (counted) + C verified. The sample points used are the exact nearest.
"""
import argparse, ctypes, json, os, pathlib, platform, subprocess, tempfile, time
import h5py, numpy as np, graft
here = pathlib.Path(__file__).parent
ap = argparse.ArgumentParser(); ap.add_argument("--data", choices=["glove", "sift"], required=True); ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=0); ap.add_argument("--nq", type=int, default=500); ap.add_argument("--alpha", type=float, default=.02); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--threads", type=int, default=10); a = ap.parse_args()
so = pathlib.Path(tempfile.mkdtemp()) / "est.so"; subprocess.check_call(["c++", "-std=c++17", "-O3", "-march=native", "-shared", "-fPIC", str(here / "estimate.cpp"), "-o", str(so)])
lib = ctypes.CDLL(str(so)); P = lambda x: x.ctypes.data_as(ctypes.c_void_p); I = ctypes.c_int64; F = ctypes.c_float
def log(*m): print(time.strftime("%H:%M:%S"), *m, flush=True)
h = h5py.File({"glove": "data/glove-200-angular.hdf5", "sift": "data/sift-128-euclidean.hdf5"}[a.data])
X = np.array(h["train"][: a.n or None], np.float32); Qt = np.array(h["test"][:a.nq], np.float32)
if a.data == "glove": X /= np.linalg.norm(X, axis=1, keepdims=True); Qt /= np.linalg.norm(Qt, axis=1, keepdims=True)
n = len(X); m = int(a.alpha * n); b = 64; S = X[np.sort(np.random.default_rng(a.seed).choice(n, m, replace=False))]; n2 = lambda A: np.einsum("ij,ij->i", A, A); xx, ss = n2(X), n2(S); KP = min(4096, m)
def d2(A, B, bb): return np.maximum(n2(A)[:, None] + bb[None] - 2 * (A @ B.T), 0)
fwd = np.empty((n, b), np.int32); fd = np.empty((n, b), np.float32)
for i in range(0, n, 4000):
    D = d2(X[i:i+4000], S, ss); p = np.argpartition(D, b, axis=1)[:, :b]; v = np.take_along_axis(D, p, 1); o = np.argsort(v, axis=1, kind="stable")
    fwd[i:i+4000] = np.take_along_axis(p, o, 1); fd[i:i+4000] = np.sqrt(np.take_along_axis(v, o, 1))
L = np.bincount(fwd.ravel(), minlength=m); off = np.concatenate([[0], np.cumsum(L)]); ids = np.argsort(fwd.ravel(), kind="stable") // b; idf = np.log(1 + n / np.maximum(L, 1)).astype(np.float32)
AF = {}
for name, lam in (("w", 1e-3), ("wr", 1e-1)): # object weights, as in estimate.py
    W = np.empty((n, b), np.float32); c0 = np.empty(n, np.float32)
    for i in range(0, n, 4000):
        A = S[fwd[i:i+4000]]; cen = A.mean(1); A = A - cen[:, None]; G = A @ A.transpose(0, 2, 1); G += np.eye(b, dtype=np.float32) * (lam * np.trace(G, axis1=1, axis2=2) / b + 1e-9)[:, None, None]; w = X[i:i+4000] - cen
        z = np.linalg.solve(G, np.einsum("ijk,ik->ij", A, w)[:, :, None])[:, :, 0]; w1 = z - z.mean(1, keepdims=True) + 1 / b; o_ = np.einsum("ijk,ij->ik", A, z)
        W[i:i+4000] = w1; c0[i:i+4000] = n2(w - o_) - (w1 * n2((A - o_[:, None]).reshape(-1, X.shape[1])).reshape(-1, b)).sum(1)
    AF[name] = (W, c0)
log(a.data, "n", n, "m", m, "weights done")
def affine(c, v, k):
    W, c0 = AF[k]; o = np.empty(len(c), np.float32); v = np.ascontiguousarray(v, np.float32); lib.affine(P(c), I(len(c)), P(fwd), b, P(W), b, P(c0), P(v), P(o), a.threads); return o
def guess(q, D, o, kq, lam):
    A = S[o[:kq]].astype(np.float64); cen = A.mean(0); A -= cen; G = A @ A.T; G[np.diag_indices(kq)] += lam * np.trace(G) / kq + 1e-9; w = q - cen; pr = A.T @ np.linalg.solve(G, A @ w)
    e = n2(S - (cen + pr).astype(np.float32)) + ((w - pr) ** 2).sum(); e = np.maximum(e, D[o[kq - 1]]); e[o[:kq]] = D[o[:kq]]; return e, float(((w - pr) ** 2).sum() / D[o[0]])
def rank(c, sc, gt):
    r = np.full(10, n, np.int64); pos = np.searchsorted(c, gt)
    for y, i in enumerate(pos):
        if i < len(c) and c[i] == gt[y]: r[y] = (sc > sc[i]).sum() + ((sc == sc[i]) & (c < gt[y])).sum()
    return r
def truth(Q, skip):
    G = []
    for i in range(0, len(Q), 100):
        D = d2(Q[i:i+100], X, xx)
        if skip is not None: D[np.arange(len(D)), skip[i:i+100]] = np.inf
        p = np.argpartition(D, 10, axis=1)[:, :10]; G.append(p)
    return np.concatenate(G)
import heapq
g = graft.build(S, threads=a.threads, seed=1); gp, gi, groots = [np.asarray(x) for x in g.graph()] if callable(g.graph) else [np.asarray(x) for x in g.graph]
def beam(D, ef): # plain best-first search on GRAFT's graph, counting distinct sample points measured; D only looked up, never scanned
    seen = set(int(x) for x in groots.ravel()); H = [(D[x], x) for x in seen]; heapq.heapify(H); B = [(-d, x) for d, x in H]; heapq.heapify(B)
    while len(B) > ef: heapq.heappop(B)
    while H:
        d, x = heapq.heappop(H)
        if len(B) >= ef and d > -B[0][0]: break
        for y in gi[gp[x]:gp[x + 1]].tolist():
            if y in seen: continue
            seen.add(y); e = D[y]
            if len(B) < ef or e < -B[0][0]:
                heapq.heappush(H, (e, y)); heapq.heappush(B, (-e, y))
                if len(B) > ef: heapq.heappop(B)
    return len(seen), {x for _, x in B}
cost = {}
for ef in (32, 64, 128, 256, 512, 1024, 2048, 4096):
    if ef > m: continue
    z = []
    for q in Qt[:100]:
        D = d2(q[None], S, ss)[0]; c_, B_ = beam(D.tolist(), ef); z.append((c_, len(B_ & set(np.argsort(D, kind="stable")[:ef].tolist())) / ef))
    cost[ef] = [float(x) for x in np.mean(z, 0)]
log("sample search: ef -> [distances, recall@ef]", {k: (round(v[0]), round(v[1], 4)) for k, v in cost.items()}, "roots", groots.size)
oid = np.random.default_rng(a.seed + 100).choice(n, a.nq, replace=False); saved = {}; meta = {}
for mode, Q, skip in (("query", Qt, None), ("edge", X[oid], oid)):
    gt = truth(Q, skip); R = {}; hs = {}
    for i, q in enumerate(Q):
        D = d2(q[None], S, ss)[0]; o = np.argsort(D, kind="stable"); rk = np.empty(m, np.int32); rk[o] = np.arange(m, dtype=np.int32); dq = np.sqrt(D).astype(np.float32)
        c = np.unique(np.concatenate([ids[off[s]:off[s + 1]] for s in o[:64]])).astype(np.int32); c = c if skip is None else c[c != skip[i]]
        f = np.empty((len(c), 12), np.float32); lib.features(P(c), I(len(c)), P(fwd), P(fd), b, P(rk), P(dq), P(idf), 64, KP, F(dq[o[63]]), F(dq[o[KP - 1]]), P(f), a.threads)
        s = {"vote": f[:, 0], "grad4096": f[:, 1], "w-all": affine(c, D, "w")}
        for kq in ((32, 64, 128, 256, 512) if mode == "query" else (64,)):
            for lam in (1e-3, 1e-1):
                e, hq = guess(q, D, o, kq, lam); hs.setdefault(f"{kq}/{lam}", []).append(hq)
                for k in AF: s[f"q{kq}-{lam:g}-{k}"] = affine(c, e, k)
        for k, v in s.items(): R.setdefault(k, []).append(rank(c, v, gt[i]))
    meta[mode] = {k: float(np.median(v)) for k, v in hs.items()}; log(mode, "median |q-Pq|^2 / d(q,s1)^2", meta[mode])
    for k, v in R.items():
        v = saved[f"{mode}/{k}"] = np.array(v); r = np.sort(v.ravel()); log(mode, f"{k:16s} top32 {(r < 32).mean():.3f} C@", {t: int(r[int(np.ceil(t * len(r) - 1e-9)) - 1]) + 1 for t in (.8, .9, .95, .99, .995)})
out = pathlib.Path(a.out); np.savez_compressed(out.with_suffix(".npz"), **saved); out.write_text(json.dumps(dict(script="experiments/signature/estimate_query.py", args=vars(a), n=n, m=m, search_cost=cost, residual=meta, machine=platform.platform()), indent=1)); log("done")
