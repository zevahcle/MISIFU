"""One-pass job (10 nearest others of EVERY name) with candidates ranked by the distance estimate, end to end with GRAFT as the inner index.

Same names, evaluation objects, tie-closed recall and distance counter as onepass.py. Distances counted, per object:
 graph over the sample (GRAFT) + all sample pairs once + one GRAFT search per object + pairs verified. Nothing exact is used except to measure recall.
Settings (ks) are screened on the 2,000 evaluation objects, then the whole job is run on all n for the chosen ones, as was done for the rivals.
  .venv/bin/python experiments/onepass/estimate_onepass.py --n 100000 --out F
"""
import argparse, ctypes as ct, json, os, pathlib, platform, subprocess, tempfile, time
import numpy as np, graft
from concurrent.futures import ThreadPoolExecutor
from misifu import Strings, _misifu
ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=100_000); ap.add_argument("--out", required=True); ap.add_argument("--threads", type=int, default=10); ap.add_argument("--data-seed", type=int, default=1, help="which names, and (+1) which evaluation objects"); ap.add_argument("--file", default="data/geonames/ascii.txt")
ap.add_argument("--configs", default="[[0.02,64,64,8,100,32],[0.02,32,32,8,100,32],[0.02,32,64,8,100,32],[0.01,64,64,8,100,32]]", help="alpha, b, ef, then GRAFT T, harvest, cap or hnsw | visited | visited+ | exact | exact-random, M, efC")
ap.add_argument("--full", default="[16,32,64]", help="ks run on all n"); ap.add_argument("--screen", default="[8,16,32,64]"); ap.add_argument("--Cmax", type=int, default=1000); ap.add_argument("--lam", type=float, default=.1); ap.add_argument("--beta", type=float, default=.5); ap.add_argument("--seed", type=int, default=1); a = ap.parse_args()
R = pathlib.Path(__file__).resolve().parents[2]; so = pathlib.Path(tempfile.mkdtemp()) / "e.so"
subprocess.run(["c++", "-O3", "-march=native", "-ffast-math", "-fno-finite-math-only", "-std=c++17", "-shared", "-fPIC", f"-I{R}/GRAFT/hnswlib", f"-I{R}/include", str(R / "experiments/onepass/estimate_onepass.cpp"), "-o", str(so)], check=True)
L = ct.CDLL(str(so)); p = lambda x: x.ctypes.data_as(ct.c_void_p); L.count.restype = L.score.restype = ct.c_uint64; L.sample_hnsw.restype = ct.c_void_p; U = ct.c_uint64; clock = time.perf_counter
def log(*x): print(time.strftime("%H:%M:%S"), *x, flush=True)
n, NQ, T = a.n, 2000, a.threads; POOL = ThreadPoolExecutor(T)
words = sorted(set(pathlib.Path(a.file).read_bytes().split(b"\n")) - {b""}); perm = np.random.default_rng(a.data_seed).permutation(len(words)); ws = [words[i] for i in perm[: n + NQ]]; del words
A = Strings(ws); X = Strings(ws[:n]); L.set_store(p(A.blob), p(A.offsets)); assert max(map(len, ws)) < 256
pick = np.sort(np.random.default_rng(a.data_seed + 1).choice(n, NQ, replace=False)).astype(np.uint32); Pk = X[pick]; kself = _misifu.knn_strings(X.blob, X.offsets, Pk.blob, Pk.offsets, 11, T)[1][:, 10:11]
rec = lambda d: float((d <= kself + 1e-6).sum(1).clip(max=10).mean() / 10); rows = []; screen = []
def weights(G2, r2, lam): # D2 = the edit distance itself; eigenvalues at most lam x mean dropped, ridge of the same size (estimate_metric.py, p = 1)
    k = r2.shape[1]; rm = G2.mean(2); gm = rm.mean(1); G = -.5 * (G2 - rm[:, :, None] - rm[:, None] + gm[:, None, None]); r = -.5 * (r2 - r2.mean(1, keepdims=True) - rm + gm[:, None])
    t = lam * np.abs(np.trace(G, axis1=1, axis2=2) / k)[:, None] + 1e-9; ev, V = np.linalg.eigh(G); c = np.einsum("ijk,ij->ik", V, r, optimize=True); z = np.einsum("ijk,ik->ij", V, np.where(ev > t, c / (np.maximum(ev, t) + t), 0), optimize=True)
    w = z - z.mean(1, keepdims=True) + 1 / k; q = np.einsum("ij,ij->i", np.matmul(G2, w[:, :, None])[:, :, 0], w); return w, (w * r2).sum(1) - q
def save(): pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True); pathlib.Path(a.out).write_text(json.dumps(dict(script="experiments/onepass/estimate_onepass.py", args=vars(a), machine=platform.platform(), load=os.getloadavg(), rows=rows, screen=screen), indent=1))
for alpha, b, ef, Ti, hv, cap in json.loads(a.configs):
    m = int(alpha * n); sid = np.sort(np.random.default_rng(a.seed).choice(n, m, replace=False)).astype(np.uint32); s = X[sid]; tm = {}; cfg = dict(alpha=alpha, b=b, ef=ef, T=Ti)
    ex_ = Ti in ("exact", "exact-random"); vis = Ti in ("visited", "visited+"); hn = Ti == "hnsw" or vis or ex_; allq = np.arange(n, dtype=np.uint32); L.count(); t = clock()
    if hn: g = ct.c_void_p(L.sample_hnsw(p(sid), U(m), hv, cap, T)); tm["graph"] = clock() - t; dg = L.count() / n
    else: g = graft.build((s.blob, s.offsets), metric="levenshtein", threads=T, T=Ti, harvest=hv, harvest_cap=cap, seed=1); tm["graph"] = clock() - t; dg = g.n_dist_build / n
    L.count(); t = clock(); S = np.empty((m, m), np.uint8); L.sample_matrix(p(sid), U(m), p(S), T); tm["pairs"] = clock() - t; dp = L.count() / n
    t = clock()
    if hn: f = np.empty((n, b), np.int32); d = np.empty((n, b), np.float32)
    if ex_: L.exact_sig(p(sid), U(m), p(allq), U(n), b, int(Ti != "exact"), T, p(f), p(d))
    elif vis: L.sample_visited(g, p(allq), U(n), b, ef, T, p(f), p(d), None, None, None, 0)
    elif hn: L.sample_search(g, p(allq), U(n), b, ef, T, p(f), p(d))
    if hn: nd = L.count(); L.hnsw_free(g) if Ti != "visited+" else None
    if not hn: f, d, nd = g._search(X.blob, X.offsets, b, ef, T)
    tm["search"] = clock() - t; ds = nd / n; f = np.ascontiguousarray(f, np.int32); d = np.ascontiguousarray(d, np.float32); assert f.shape == (n, b) and f.min() >= 0
    ex = np.empty((NQ * m,), np.float32); L.listed(p(pick), U(NQ), p(np.tile(sid, NQ)), m, T, p(ex)); L.count(); ex = np.partition(ex.reshape(NQ, m), b - 1, axis=1)[:, b - 1:b]; inner = float((d[pick] <= ex + 1e-6).mean()); cfg["inner_recall"] = round(inner, 4)
    t = clock(); W = np.empty((n, b), np.float32); c0 = np.empty(n, np.float32)
    def job(i): F = f[i:i+500]; W[i:i+500], c0[i:i+500] = weights(S[F[:, :, None], F[:, None]].astype(np.float32), d[i:i+500], a.lam)
    list(POOL.map(job, range(0, n, 500))); tm["weights"] = clock() - t
    t = clock(); ln = np.bincount(f.ravel(), minlength=m); off = np.concatenate([[0], np.cumsum(ln)]).astype(np.int64); ids = (np.argsort(f.ravel(), kind="stable") // b).astype(np.int32); idf = np.log(1 + n / np.maximum(ln, 1)).astype(np.float32); tm["lists"] = clock() - t
    fixed = dg + dp + ds
    log(cfg, "distances per object: graph %.0f, sample pairs %.0f, search %.0f, total before verifying %.0f" % (dg, dp, ds, fixed), {k: round(v, 1) for k, v in tm.items()})
    CV = 6000
    def score_(q, ks, C, o): # visited+: the chunk's searches are repeated to recover every measured distance (same distances, not counted twice)
        if Ti != "visited+": return L.score(p(q), U(len(q)), U(n), U(m), b, p(f), p(d), p(W), p(c0), p(S), p(off), p(ids), p(idf), ks, ct.c_float(a.beta), C, T, p(o), None, None, None, 0)
        c = 0
        for i in range(0, len(q), 20000):
            u = np.ascontiguousarray(q[i:i+20000]); k = len(u); V = np.empty((k, CV), np.uint16); VD = np.empty((k, CV), np.uint8); nv = np.empty(k, np.int32); t1 = np.empty((k, b), np.int32); t2 = np.empty((k, b), np.float32)
            L.sample_visited(g, p(u), U(k), b, ef, T, p(t1), p(t2), p(V), p(VD), p(nv), CV); c += L.score(p(u), U(k), U(n), U(m), b, p(f), p(d), p(W), p(c0), p(S), p(off), p(ids), p(idf), ks, ct.c_float(a.beta), C, T, ct.c_void_p(o.ctypes.data + i * C * 4), p(V), p(VD), p(nv), CV)
        return c
    def score(q, ks, C): o = np.empty((len(q), C), np.uint32); c = score_(q, ks, C, o); return o, c / len(q)
    for ks in json.loads(a.screen):
        if ks > b: continue
        t = clock(); o, nc = score(pick, ks, a.Cmax); st = clock() - t; D = np.empty(o.shape, np.float32); L.listed(p(pick), U(NQ), p(o), a.Cmax, T, p(D)); L.count()
        r = {C: round(rec(np.partition(D[:, :C], 9, axis=1)[:, :10]), 4) for C in (20, 50, 100, 200, 300, 500, 700, 1000, 1500, 2000, 3000) if C <= a.Cmax}; screen.append(dict(**cfg, ks=ks, candidates=nc, fixed=fixed, recall=r, est_score_s=st * n / NQ)); log("  one-sided screen, ks", ks, "candidates", round(nc), "scoring all would take s", round(st * n / NQ), r)
    save()
    for ks in json.loads(a.full):
        if ks > b: continue
        t = clock(); o, nc = score(allq, ks, a.Cmax); st = clock() - t; L.count()
        for both in (0, 1):
            for C in (10, 20, 35, 50, 75, 100, 150, 200, 300, 400, 500, 700, 1000, 1500, 2000):
                if C > a.Cmax: continue
                D = np.empty((n, 10), np.float32); t = clock(); L.verify_all(p(o), U(n), a.Cmax, C, both, 10, T, p(D)); vt = clock() - t; v = L.count() / n
                rows.append(dict(system="misi+estimate", **cfg, harvest=hv, cap=cap, m=m, ks=ks, C=C, both=both, graph_dist=dg, pairs_dist=dp, search_dist=ds, verify_dist=v, total_dist=fixed + v, seconds=dict(**tm, score=st, verify=vt), total_s=sum(tm.values()) + st + vt, recall=rec(D[pick])))
                x = rows[-1]; log("  all", dict(ks=ks, C=C, both=both), "distances", round(x["total_dist"]), "recall", round(x["recall"], 4), "seconds", round(x["total_s"], 1))
        save(); del o
    if Ti == "visited+": L.hnsw_free(g)
    del S, W, f, d, ids, g
log("done")
