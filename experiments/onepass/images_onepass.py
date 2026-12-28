"""One-pass job on EMNIST images under the 2-Wasserstein distance: the 10 nearest others of EVERY image, distances counted and time measured.

Systems: est (misi's lists + local distance estimate, visited+), hnsw, nnd (NN-Descent), piv (P global pivots measured for every object, vector
approximation from them (landmark MDS + residual, the Zenith estimate), exhaustive scan of the approximation, exact re-ranking). All black-box.
D2 = W2^2 is what every system gets; ranking by it equals ranking by W2. Recall@10 on --ne random images against an exact scan, ties closed.
"""
import argparse, ctypes as ct, json, os, pathlib, platform, subprocess, tempfile, time
import numpy as np
from concurrent.futures import ThreadPoolExecutor
ap = argparse.ArgumentParser(); ap.add_argument("--system", required=True); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=100_000); ap.add_argument("--ne", type=int, default=1000)
ap.add_argument("--threads", type=int, default=10); ap.add_argument("--data-seed", type=int, default=1); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--configs", required=True); a = ap.parse_args()
R = pathlib.Path(__file__).resolve().parents[2]; so = pathlib.Path(tempfile.mkdtemp()) / "e.so"
subprocess.run(["c++", "-DEMD", "-O3", "-march=native", "-ffast-math", "-fno-finite-math-only", "-std=c++17", "-shared", "-fPIC", f"-I{R}/GRAFT/hnswlib", f"-I{R}/include", str(R / "experiments/onepass/estimate_onepass.cpp"), "-o", str(so)], check=True)
L = ct.CDLL(str(so)); p = lambda x: x.ctypes.data_as(ct.c_void_p); U = ct.c_uint64; F_ = ct.c_float; L.count.restype = L.score.restype = U; L.sample_hnsw.restype = L.hnsw_build.restype = ct.c_void_p; clock = time.perf_counter
def log(*x): print(time.strftime("%H:%M:%S"), *x, flush=True)
n, NE, T = a.n, a.ne, a.threads; POOL = ThreadPoolExecutor(T); z = np.load(R / "data/emnist/w14.npz"); o0 = z["off"]; pk = np.random.default_rng(a.data_seed).permutation(len(o0) - 1)[:n]
ln = np.diff(o0)[pk]; off_ = np.concatenate([[0], np.cumsum(ln)]).astype(np.int64); ix = np.repeat(o0[pk] - off_[:-1], ln) + np.arange(off_[-1]); XY, WT = z["xy"][ix], z["w"][ix]; L.set_store(p(XY), p(WT), p(off_))
pick = np.sort(np.random.default_rng(a.data_seed + 1).choice(n, NE, replace=False)).astype(np.uint32); gf = R / f"data/emnist/gold-n{n}-ne{NE}-s{a.data_seed}.npy"
if not gf.exists():
    t = clock(); D = np.empty((NE, n), np.float32); al = np.arange(n, dtype=np.uint32)
    for i in range(0, NE, 50): q = pick[i:i+50]; L.listed(p(q), U(len(q)), p(np.tile(al, len(q))), n, T, p(D[i:i+50]))
    D[np.arange(NE), pick] = np.inf; np.save(gf, np.partition(D, 9, axis=1)[:, 9:10]); log("exact scan s", round(clock() - t), "us per distance per thread", round((clock() - t) * T / D.size * 1e6, 1)); del D
gold = np.load(gf); rec = lambda d: float((d <= gold * (1 + 1e-5) + 1e-6).sum(1).clip(max=10).mean() / 10); rows = []; CS = (10, 20, 35, 50, 75, 100, 150, 200, 300, 400, 500, 700, 1000)
def put(cfg, dist, secs, D):
    rows.append(dict(system=a.system, **cfg, total_dist=sum(dist.values()), dist=dist, seconds=secs, total_s=sum(secs.values()), recall=rec(D[pick]))); r = rows[-1]; log(cfg, "distances", round(r["total_dist"]), "recall", round(r["recall"], 4), "seconds", round(r["total_s"], 1), {k: round(v, 1) for k, v in secs.items()})
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True); pathlib.Path(a.out).write_text(json.dumps(dict(script="experiments/onepass/images_onepass.py", args=vars(a), machine=platform.platform(), load=os.getloadavg(), rows=rows), indent=1))
def verify(o, Cm, cfg, dist, tm, top=1.0):
    for C in CS:
        if C > Cm: break
        D = np.empty((n, 10), np.float32); L.count(); t = clock(); L.verify_all(p(o), U(n), Cm, C, 1, 10, T, p(D)); vt = clock() - t; put(dict(**cfg, C=C), dict(**dist, verify=L.count() / n), dict(**tm, verify=vt), D)
        if rows[-1]["recall"] >= top: break
def nnd(K, rho):
    D = np.empty((n, 10), np.float32); L.count(); t = clock(); L.nnd(U(n), K, F_(rho), F_(.001), 30, 10, T, p(D)); put(dict(K=K, rho=rho), dict(all=L.count() / n), dict(all=clock() - t), D)
def hnsw(M, efc, efs):
    L.count(); t = clock(); h = ct.c_void_p(L.hnsw_build(U(n), M, efc, T)); bt = clock() - t; bd = L.count() / n; me = np.arange(n, dtype=np.uint32)
    for ef in efs:
        D = np.empty((n, 10), np.float32); t = clock(); L.hnsw_search(h, p(me), U(n), 10, ef, 1, T, p(D)); put(dict(M=M, efc=efc, ef=ef), dict(build=bd, search=L.count() / n), dict(build=bt, search=clock() - t), D)
    L.hnsw_free(h)
def piv(P, lam, Cm, top):
    sid = np.sort(np.random.default_rng(a.seed).choice(n, P, replace=False)).astype(np.uint32); al = np.arange(n, dtype=np.uint32); D = np.empty((n, P), np.float32); L.count(); t = clock()
    L.listed(p(al), U(n), p(np.tile(sid, n)), P, T, p(D)); tm = dict(pivots=clock() - t); dist = dict(pivots=L.count() / n); t = clock(); G2 = D[sid].astype(np.float64); rm = G2.mean(1); G = -.5 * (G2 - rm[:, None] - rm[None] + rm.mean())
    ev, V = np.linalg.eigh(G); k = ev > lam * np.trace(G) / P; B = -.5 * (D - D.mean(1, keepdims=True) - rm + rm.mean()); Y = (B @ V[:, k] / np.sqrt(ev[k])).astype(np.float32); h = np.maximum(D.mean(1) - rm.mean() / 2 - (Y ** 2).sum(1), 0).astype(np.float32)
    # h = |o - centroid|^2 - |projection|^2, the residual; estimate = |y_o - y_p|^2 + h_o + h_p
    s = (Y ** 2).sum(1) + h; o = np.empty((n, Cm), np.uint32)
    for i in range(0, n, 2000):
        E = s[None] - 2 * (Y[i:i+2000] @ Y.T); E[np.arange(len(E)), np.arange(i, i + len(E))] = np.inf
        def top_(j): c = np.argpartition(E[j], Cm)[:Cm]; o[i + j] = c[np.argsort(E[j][c])]
        list(POOL.map(top_, range(len(E))))
    tm["scan"] = clock() - t; verify(o, Cm, dict(P=P, lam=lam, dims=int(k.sum())), dist, tm, top)
def weights(G2, r2, lam):
    k = r2.shape[1]; rm = G2.mean(2); gm = rm.mean(1); G = -.5 * (G2 - rm[:, :, None] - rm[:, None] + gm[:, None, None]); r = -.5 * (r2 - r2.mean(1, keepdims=True) - rm + gm[:, None]); t = lam * np.abs(np.trace(G, axis1=1, axis2=2) / k)[:, None] + 1e-9
    ev, V = np.linalg.eigh(G); c = np.einsum("ijk,ij->ik", V, r, optimize=True); zz = np.einsum("ijk,ik->ij", V, np.where(ev > t, c / (np.maximum(ev, t) + t), 0), optimize=True); w = zz - zz.mean(1, keepdims=True) + 1 / k; q = np.einsum("ij,ij->i", np.matmul(G2, w[:, :, None])[:, :, 0], w); return w, (w * r2).sum(1) - q
def est(alpha, b, ef, lam, ks, betas, Cm, top):
    m = int(alpha * n); sid = np.sort(np.random.default_rng(a.seed).choice(n, m, replace=False)).astype(np.uint32); tm = {}; al = np.arange(n, dtype=np.uint32); L.count(); t = clock(); g = ct.c_void_p(L.sample_hnsw(p(sid), U(m), 16, 200, T)); tm["graph"] = clock() - t; dg = L.count() / n
    t = clock(); S = np.empty((m, m), np.float32); L.sample_matrix(p(sid), U(m), p(S), T); tm["pairs"] = clock() - t; dp = L.count() / n; f = np.empty((n, b), np.int32); d = np.empty((n, b), np.float32); CV = 4096; V = np.empty((n, CV), np.uint16); VD = np.empty((n, CV), np.float32); nv = np.empty(n, np.int32)
    t = clock(); L.sample_visited(g, p(al), U(n), b, ef, T, p(f), p(d), p(V), p(VD), p(nv), CV); tm["search"] = clock() - t; ds = L.count() / n; L.hnsw_free(g); t = clock(); W = np.empty((n, b), np.float32); c0 = np.empty(n, np.float32)
    def job(i): F = f[i:i+500]; W[i:i+500], c0[i:i+500] = weights(S[F[:, :, None], F[:, None]], d[i:i+500], lam)
    list(POOL.map(job, range(0, n, 500))); lc = np.bincount(f.ravel(), minlength=m); off = np.concatenate([[0], np.cumsum(lc)]).astype(np.int64); ids = (np.argsort(f.ravel(), kind="stable") // b).astype(np.int32); idf = np.log(1 + n / np.maximum(lc, 1)).astype(np.float32); tm["weights"] = clock() - t
    for beta in betas:
        o = np.empty((n, Cm), np.uint32); t = clock(); nc = L.score(p(al), U(n), U(n), U(m), b, p(f), p(d), p(W), p(c0), p(S), p(off), p(ids), p(idf), ks, F_(beta), Cm, T, p(o), p(V), p(VD), p(nv), CV); st = clock() - t
        verify(o, Cm, dict(alpha=alpha, b=b, ef=ef, lam=lam, ks=ks, beta=beta, candidates=nc / n), dict(graph=dg, pairs=dp, search=ds), dict(**tm, score=st), top)
for c in json.loads(a.configs): globals()[a.system](*c)
log("done")
