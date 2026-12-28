"""Rank candidates by a distance ESTIMATED from stored distances to sample points (metric-only).

Exact 64-nearest signatures with d(o,s); candidates = objects in the lists of the 64 nearest sample
points. Two modes: "query" (test queries, d(q,s) known for the kp nearest sample points) and "edge"
(database objects as queries, only their own 64 stored distances known: what a direct index offers).
Scores without fitting: vote (idf), grad (rank-graded, the best so far), and with c = centroid of o's
sample points: comp-own ~ |q-c|^2-|o-c|^2, comp-var ~ |q-c|^2, comp+own-2var ~ |q-c|^2+|o-c|^2 (var = one
stored scalar per object, obtainable from sample-sample distances), rms = mean (d(q,s)-d(o,s))^2 on shared.
Fitted: linear regression and LightGBM on all features (half the queries). Ceiling: simplex = distances
after projecting on the span of o's 64 points (needs their mutual distances), reranking the top 20k.
"""
import argparse, ctypes, json, os, pathlib, platform, subprocess, tempfile, time, sys
import h5py, numpy as np, lightgbm as lgb
here = pathlib.Path(__file__).parent
ap = argparse.ArgumentParser(); ap.add_argument("--data", choices=["glove", "sift"], required=True); ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=0); ap.add_argument("--nq", type=int, default=1000); ap.add_argument("--ns", type=int, default=200); ap.add_argument("--kp", type=int, default=4096)
ap.add_argument("--alpha", type=float, default=.02); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--threads", type=int, default=10); a = ap.parse_args()
so = pathlib.Path(tempfile.mkdtemp()) / "est.so"; subprocess.check_call(["c++", "-std=c++17", "-O3", "-march=native", "-shared", "-fPIC", str(here / "estimate.cpp"), "-o", str(so)])
lib = ctypes.CDLL(str(so)); P = lambda x: x.ctypes.data_as(ctypes.c_void_p); I = ctypes.c_int64; F = ctypes.c_float
def log(*m): print(time.strftime("%H:%M:%S"), *m, flush=True)
h = h5py.File({"glove": "data/glove-200-angular.hdf5", "sift": "data/sift-128-euclidean.hdf5"}[a.data])
X = np.array(h["train"][: a.n or None], np.float32); Qt = np.array(h["test"][:a.nq], np.float32)
if a.data == "glove": X /= np.linalg.norm(X, axis=1, keepdims=True); Qt /= np.linalg.norm(Qt, axis=1, keepdims=True)
n = len(X); m = int(a.alpha * n); b = 64; KV = 64; KP = min(a.kp, m)
S = X[np.sort(np.random.default_rng(a.seed).choice(n, m, replace=False))]; n2 = lambda A: np.einsum("ij,ij->i", A, A); xx, ss = n2(X), n2(S)
def d2(A, B, bb): return np.maximum(n2(A)[:, None] + bb[None] - 2 * (A @ B.T), 0)
fwd = np.empty((n, b), np.int32); fd = np.empty((n, b), np.float32); var = np.empty(n, np.float32)
for i in range(0, n, 4000):
    D = d2(X[i:i+4000], S, ss); p = np.argpartition(D, b, axis=1)[:, :b]; v = np.take_along_axis(D, p, 1); o = np.argsort(v, axis=1, kind="stable")
    fwd[i:i+4000] = np.take_along_axis(p, o, 1); fd[i:i+4000] = np.sqrt(np.take_along_axis(v, o, 1))
    Y = S[fwd[i:i+4000]]; var[i:i+4000] = ss[fwd[i:i+4000]].mean(1) - n2(Y.mean(1))
L = np.bincount(fwd.ravel(), minlength=m); off = np.concatenate([[0], np.cumsum(L)]); ids = np.argsort(fwd.ravel(), kind="stable") // b; idf = np.log(1 + n / np.maximum(L, 1)).astype(np.float32)
log(a.data, "n", n, "m", m, "signatures done")
# weights of the projection of o on the affine span of its first bw sample points; everything below is a function of distances
AF = {}
for name, bw, lam in (("aff64", 64, 1e-3), ("aff64r", 64, 1e-1), ("aff32", 32, 1e-2), ("aff16", 16, 1e-2)):
    W = np.empty((n, bw), np.float32); c0 = np.empty(n, np.float32)
    for i in range(0, n, 4000):
        A = S[fwd[i:i+4000, :bw]]; cen = A.mean(1); A = A - cen[:, None]; G = A @ A.transpose(0, 2, 1); tr = np.trace(G, axis1=1, axis2=2)
        G += np.eye(bw, dtype=np.float32) * (lam * tr / bw + 1e-9)[:, None, None]; w = X[i:i+4000] - cen
        z = np.linalg.solve(G, np.einsum("ijk,ik->ij", A, w)[:, :, None])[:, :, 0]; w1 = z - z.mean(1, keepdims=True) + 1 / bw; off_ = np.einsum("ijk,ij->ik", A, z)
        W[i:i+4000] = w1; c0[i:i+4000] = n2(w - off_) - (w1 * n2((A - off_[:, None]).reshape(-1, X.shape[1])).reshape(-1, bw)).sum(1)
    AF[name] = (W, c0); log("weights", name, "max |w| p50/p99", np.percentile(np.abs(W).max(1), [50, 99]).round(3))
sc_ = np.abs(AF["aff64r"][0]).max(1, keepdims=True) / 127; AF["aff64r-int8"] = ((np.round(AF["aff64r"][0] / sc_) * sc_).astype(np.float32), AF["aff64r"][1])
def aff(c, dq2, cap, caps):
    r = {}
    for k, (W, c0) in AF.items():
        for tag, v in [("", np.minimum(dq2, cap)), ("-all", dq2)] + [(f"-kp{x}", np.minimum(dq2, y)) for x, y in caps.items()]:
            if tag and k not in ("aff64", "aff64r"): continue
            o = np.empty(len(c), np.float32); v = np.ascontiguousarray(v, np.float32); lib.affine(P(c), I(len(c)), P(fwd), b, P(W), W.shape[1], P(c0), P(v), P(o), a.threads); r[k + tag] = o
    return r
def truth(Q, skip=None):
    G = []
    for i in range(0, len(Q), 100):
        D = d2(Q[i:i+100], X, xx)
        if skip is not None: D[np.arange(len(D)), skip[i:i+100]] = np.inf
        p = np.argpartition(D, 10, axis=1)[:, :10]; G.append(np.take_along_axis(p, np.argsort(np.take_along_axis(D, p, 1), axis=1, kind="stable"), 1))
    return np.concatenate(G)
CS = [16, 32, 64, 128, 256, 500, 1000, 2000, 3000, 5000, 7000, 10000, 15000, 20000, 50000]
def feats(q, kp, skip):
    D = d2(q[None], S, ss)[0]; o = np.argsort(D, kind="stable"); rk = np.empty(m, np.int32); rk[o] = np.arange(m, dtype=np.int32); dq = np.sqrt(D).astype(np.float32)
    c = np.unique(np.concatenate([ids[off[s]:off[s + 1]] for s in o[:KV]])).astype(np.int32)
    if skip is not None: c = c[c != skip]
    f = np.empty((len(c), 12), np.float32); lib.features(P(c), I(len(c)), P(fwd), P(fd), b, P(rk), P(dq), P(idf), KV, kp, F(dq[o[KV - 1]]), F(dq[o[kp - 1]]), P(f), a.threads)
    return c, np.column_stack([f, var[c]]), D, D[o[kp - 1]]
def plain(f, kp):
    cp, own, v = f[:, 2], f[:, 4], f[:, 12]
    return {"vote": f[:, 0], "grad": f[:, 1], "rms": -f[:, 5], "maxdiff": -f[:, 9], "comp-own": own - cp, "comp-var": v - cp, "comp+own-2var": 2 * v - cp - own, "comp16-own16": f[:, 11] - f[:, 10]}
def simplex(q, c):
    out = []
    for i in range(0, len(c), 2000):
        A = S[fwd[c[i:i+2000]]]; cen = A.mean(1, keepdims=True); A = A - cen; G = A @ A.transpose(0, 2, 1); G += np.eye(b, dtype=np.float32) * (1e-3 * np.trace(G, axis1=1, axis2=2) / b)[:, None, None]
        u = q[None] - cen[:, 0]; w = X[c[i:i+2000]] - cen[:, 0]; r = np.stack([np.einsum("ijk,ik->ij", A, u), np.einsum("ijk,ik->ij", A, w)], 2); z = np.linalg.solve(G, r)
        du = u - w; e = r[:, :, 0] - r[:, :, 1]; ez = z[:, :, 0] - z[:, :, 1]; inplane = (e * ez).sum(1)
        hu = np.maximum(n2(u) - (r[:, :, 0] * z[:, :, 0]).sum(1), 0); hw = np.maximum(n2(w) - (r[:, :, 1] * z[:, :, 1]).sum(1), 0); out.append(inplane + hu + hw)
    return -np.concatenate(out)
def rank(c, sc, gt):
    r = np.full(10, n, np.int64); pos = np.searchsorted(c, gt)
    for y, i in enumerate(pos):
        if i < len(c) and c[i] == gt[y]: r[y] = (sc > sc[i]).sum() + ((sc == sc[i]) & (c < gt[y])).sum()
    return r
res = {}; saved = {}
oid = np.random.default_rng(a.seed + 100).choice(n, a.nq, replace=False)
for mode, Q, skip, kp in (("query", Qt, None, KP), ("edge", X[oid], oid, KV)):
    gt = truth(Q, skip) if a.n or skip is not None else h["neighbors"][:a.nq, :10].astype(np.int64)
    half = np.random.default_rng(7).permutation(a.nq); fit, tst = half[: a.nq // 2], np.sort(half[a.nq // 2:]); rng = np.random.default_rng(3); XX, yy, gg = [], [], []
    for q in fit:
        c, f, _, _ = feats(Q[q], kp, None if skip is None else skip[q]); top = np.argsort(-f[:, 1])[:3000]; pk = np.unique(np.concatenate([top, rng.choice(len(c), min(1000, len(c)), replace=False), np.flatnonzero(np.isin(c, gt[q]))]))
        XX.append(f[pk]); d = d2(Q[q][None], X[c[pk]], xx[c[pk]])[0]; ref = f[:, 2].min(); gg.append(np.full(len(pk), ref, np.float32)); yy.append(np.column_stack([d, np.isin(c[pk], gt[q])]))
    XX, yy, gg = np.concatenate(XX), np.concatenate(yy), np.concatenate(gg); norm = lambda f, g: np.column_stack([f, f[:, [2, 3, 4, 5, 7, 10, 11, 12]] / g[:, None]])
    dcol = [2, 3, 4, 5, 7, 10, 11, 12]; lin = np.linalg.lstsq(np.column_stack([XX[:, dcol], XX[:, [0, 1, 6, 8]] * gg[:, None], gg]).astype(np.float64), yy[:, 0].astype(np.float64), rcond=None)[0]
    bst = lgb.train(dict(objective="binary", num_leaves=63, learning_rate=.05, min_data_in_leaf=200, num_threads=a.threads, verbosity=-1, seed=1), lgb.Dataset(norm(XX, gg), yy[:, 1]), 200); log(mode, "models fitted on", len(XX), "rows")
    R = {}; nc = []; kn = []; sx = set(tst[: a.ns].tolist()); Rs = {"simplex": [], "grad on simplex queries": []}
    for q in tst:
        c, f, D, cap = feats(Q[q], kp, None if skip is None else skip[q]); nc.append(len(c)); s = plain(f, kp); so_ = np.sort(D); s.update(aff(c, D, cap, {x: so_[x - 1] for x in (256, 512, 1024, 2048) if mode == "query" and x < m})); kn.append(f[np.argsort(-f[:, 1])[:1000], 6].mean() / b); g = np.full(len(c), f[:, 2].min(), np.float32)
        s["linear"] = -(np.column_stack([f[:, dcol], f[:, [0, 1, 6, 8]] * g[:, None], g]) @ lin); top = np.argsort(-f[:, 1], kind="stable")[:50000]; z = np.full(len(c), -np.inf); z[top] = bst.predict(norm(f[top], g[top]), raw_score=True); s["lightgbm"] = z
        for k, v in s.items(): R.setdefault(k, []).append(rank(c, v, gt[q]))
        if q in sx:
            t = np.sort(top[:20000]); Rs["simplex"].append(rank(c[t], simplex(Q[q], c[t]), gt[q])); Rs["grad on simplex queries"].append(R["grad"][-1])
    R.update(Rs); res[mode] = dict(kp=kp, candidates=float(np.mean(nc)), known_share_top1000=float(np.mean(kn)), reach=float((np.array(R["vote"]) < n).mean()), recall={k: [float((np.array(v) < C).mean()) for C in CS] for k, v in R.items()})
    for k, v in R.items(): saved[f"{mode}/{k}"] = np.array(v); log(mode, f"{k:24s}", [round(x, 3) for x in res[mode]["recall"][k]])
out = pathlib.Path(a.out); np.savez_compressed(out.with_suffix(".npz"), **saved)
out.write_text(json.dumps(dict(script="experiments/signature/estimate.py", args=vars(a), n=n, m=m, C=CS, machine=platform.platform(), modes=res), indent=1)); log("done")
