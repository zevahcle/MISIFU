"""One-pass job on strings: index n objects and find the 10 nearest others of EVERY object. Total cost = build + n queries.

Counted: every distance evaluation, and wall-clock time. Recall@10 is tie-closed, on 2,000 random objects (exact scan).
Also, for database/outside-query jobs: distances and time per query and recall on 2,000 held-out names.
misi: the build's own sample neighbours are reused as the query, so an object costs one inner search + C.
graft: searched as shipped. hnsw: search starts at the object's own node (cheaper for it). nnd: NN-Descent, no outside queries.
  .venv/bin/python experiments/onepass/onepass.py --n 100000 --system misi --out F
"""
import argparse, ctypes as ct, json, os, pathlib, platform, subprocess, time
import numpy as np, graft
from misifu import CoverageIndex, Strings, _misifu
ap = argparse.ArgumentParser(); ap.add_argument("--system", required=True); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=100_000)
ap.add_argument("--data-seed", type=int, default=1, help="which names, and (+1) which evaluation objects"); ap.add_argument("--file", default="data/geonames/ascii.txt"); ap.add_argument("--threads", type=int, default=10); ap.add_argument("--configs", default=""); ap.add_argument("--pause", type=float, default=0); a = ap.parse_args()
R = pathlib.Path(__file__).resolve().parents[2]; so = pathlib.Path(os.environ.get("TMPDIR", "/tmp")) / f"rivals-{os.getpid()}.dylib"
subprocess.run(["c++", "-O3", "-march=native", "-std=c++17", "-shared", "-fPIC", f"-I{R}/GRAFT/hnswlib", f"-I{R}/include", str(R / "experiments/onepass/rivals.cpp"), "-o", str(so)], check=True)
L = ct.CDLL(str(so)); os.unlink(so); p = lambda x: x.ctypes.data_as(ct.c_void_p); L.count.restype = ct.c_uint64; L.hnsw_build.restype = ct.c_void_p
n, NQ, T = a.n, 2000, a.threads
words = sorted(set(pathlib.Path(a.file).read_bytes().split(b"\n")) - {b""}); perm = np.random.default_rng(a.data_seed).permutation(len(words)); ws = [words[i] for i in perm[: n + NQ]]; del words
X, Q, A = Strings(ws[:n]), Strings(ws[n:]), Strings(ws); L.set_store(p(A.blob), p(A.offsets))
pick = np.sort(np.random.default_rng(a.data_seed + 1).choice(n, NQ, replace=False)); P = X[pick]
kself = _misifu.knn_strings(X.blob, X.offsets, P.blob, P.offsets, 11, T)[1][:, 10:11]; kout = _misifu.knn_strings(X.blob, X.offsets, Q.blob, Q.offsets, 10, T)[1][:, 9:10]
rec = lambda d, k: float((d <= k + 1e-6).sum(1).clip(max=10).mean() / 10)
rows = []; clock = time.perf_counter
def put(cfg, bd, bt, **r):
    rows.append(dict(system=a.system, **cfg, build_dist=bd / n, build_s=bt, **r)); r = rows[-1]; r["total_dist"] = r["build_dist"] + r["self_dist"]; r["total_s"] = bt + r["self_s"]
    print(time.strftime("%H:%M:%S"), json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}), flush=True)
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True); pathlib.Path(a.out).write_text(json.dumps(dict(script="experiments/onepass/onepass.py", args=vars(a), machine=platform.platform(), load=os.getloadavg(), rows=rows), indent=1))
def drop_self(ids, d, me): # 11 found, own id removed
    d = np.where(ids == me[:, None], np.inf, d); return np.sort(d, 1)[:, :10]
def misi(alpha, K, ef, T_in, harvest, cap, dials):
    t = clock(); ix = CoverageIndex(alpha=alpha, K=K, signature="nearest", seed=1, n_threads=T, inner_params=dict(ef=ef, T=T_in, harvest=harvest, harvest_cap=cap)).fit(X); bt = clock() - t
    g = ix.inner._idx; per = g._search(P.blob, P.offsets, K, ef, T)[2] / NQ; bd = g.n_dist_build + per * n
    F = ix.fwd.reshape(n, K)
    for k_s, C in dials:
        t = clock(); nd = 0; out = np.empty((n, 10), np.float32)
        for s in range(0, n, 20000):
            e = min(n, s + 20000); q = X[s:e]; f, o, _ = _misifu.batch_rescore(ix._inv, ix.foff, ix.fwd, np.ascontiguousarray(F[s:e]), k_s, C, 0, False, False, T); nd += len(f)
            i, d = _misifu.verify_topk_strings(X.blob, X.offsets, q.blob, q.offsets, f, o, 11, T); out[s:e] = drop_self(i, d, np.arange(s, e))
        st = clock() - t; t = clock(); oq = ix.inner.search(Q, k_s)[0]; f, o, _ = _misifu.batch_rescore(ix._inv, ix.foff, ix.fwd, np.ascontiguousarray(oq, np.uint32), k_s, C, 0, False, False, T); d = _misifu.verify_topk_strings(X.blob, X.offsets, Q.blob, Q.offsets, f, o, 10, T)[1]; ot = clock() - t
        put(dict(alpha=alpha, K=K, ef=ef, T=T_in, harvest=harvest, cap=cap, k_s=k_s, C=C), bd, bt, self_dist=nd / n, self_s=st, recall=rec(out[pick], kself), out_dist=g._search(Q.blob, Q.offsets, k_s, ef, T)[2] / NQ + len(f) / NQ, out_qps=NQ / ot, out_recall=rec(d, kout), sample_dist=g.n_dist_build / n)
def graft_(T_in, harvest, cap, dials):
    t = clock(); g = graft.build((X.blob, X.offsets), metric="levenshtein", threads=T, T=T_in, harvest=harvest, harvest_cap=cap, seed=1); bt = clock() - t
    for ef in dials:
        t = clock(); i, d, nd = g._search(X.blob, X.offsets, 11, ef, T); st = clock() - t; o = drop_self(i, d, np.arange(n)); t = clock(); _, d, nq = g._search(Q.blob, Q.offsets, 10, ef, T); ot = clock() - t
        put(dict(T=T_in, harvest=harvest, cap=cap, ef=ef), g.n_dist_build, bt, self_dist=nd / n, self_s=st, recall=rec(o[pick], kself), out_dist=nq / NQ, out_qps=NQ / ot, out_recall=rec(d, kout))
def hnsw(M, efc, dials):
    L.count(); t = clock(); h = ct.c_void_p(L.hnsw_build(ct.c_uint64(n), M, efc, T)); bt = clock() - t; bd = L.count(); me = np.arange(n, dtype=np.uint32); oq = np.arange(n, n + NQ, dtype=np.uint32)
    for ef in dials:
        o = np.empty((n, 10), np.float32); t = clock(); L.hnsw_search(h, p(me), ct.c_uint64(n), 10, ef, 1, T, p(o)); st = clock() - t; nd = L.count()
        d = np.empty((NQ, 10), np.float32); t = clock(); L.hnsw_search(h, p(oq), ct.c_uint64(NQ), 10, ef, 0, T, p(d)); ot = clock() - t; nq = L.count()
        put(dict(M=M, efc=efc, ef=ef), bd, bt, self_dist=nd / n, self_s=st, recall=rec(o[pick], kself), out_dist=nq / NQ, out_qps=NQ / ot, out_recall=rec(d, kout))
    L.hnsw_free(h)
def nnd(K, rho, delta, dials):
    o = np.empty((n, 10), np.float32); L.count(); t = clock(); it = L.nnd(ct.c_uint64(n), K, ct.c_float(rho), ct.c_float(delta), 30, 10, T, p(o)); bt = clock() - t
    put(dict(K=K, rho=rho, delta=delta, iters=it), L.count(), bt, self_dist=0.0, self_s=0.0, recall=rec(o[pick], kself))
MD = [(k, C) for k in (8, 16, 32) for C in (200, 500, 1000, 2000, 5000)]
GRID = dict(misi=[(al, K, ef, Ti, h, c, [x for x in MD if x[0] <= K]) for al in (.02, .05, .1) for K, ef, Ti, h, c in ((16, 32, 8, 100, 32), (16, 64, 16, 400, 64), (32, 64, 8, 100, 32), (32, 128, 16, 400, 64))],
  graft=[(Ti, h, c, [12, 16, 24, 32, 48, 64, 96, 128]) for Ti, h, c in ((2, 25, 16), (2, 50, 16), (4, 50, 32), (4, 100, 32), (8, 100, 32), (8, 200, 32), (16, 200, 64), (16, 400, 64))],
  hnsw=[(M, e, [12, 16, 24, 32, 48, 64, 96, 128, 200]) for M, e in ((6, 20), (8, 20), (8, 40), (12, 40), (12, 80), (16, 40), (16, 80), (16, 200), (24, 100))],
  nnd=[(K, r, .001, None) for K in (10, 15, 20, 30, 40) for r in (.3, .5, 1.0)])
for c in (json.loads(a.configs) if a.configs else GRID[a.system]): time.sleep(a.pause); dict(misi=misi, graft=graft_, hnsw=hnsw, nnd=nnd)[a.system](*c)
