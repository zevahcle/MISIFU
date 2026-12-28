"""Is a (distal) SAT a better inner index than GRAFT for a small sample?
One thread. Queries are database objects, as in misi's build. All SAT answers
are checked against the scan. Usage: dsat_inner.py OUT.json [sizes...]"""
import ctypes as ct, json, os, pathlib, platform, subprocess, sys, tempfile, time
import h5py, numpy as np, graft
from misifu import Strings
here = pathlib.Path(__file__).parent; so = tempfile.mktemp(suffix=".so")
subprocess.check_call(["c++", "-std=c++17", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", here / "dsat.cpp", "-o", so])
L = ct.CDLL(so); V = ct.c_void_p
for f, r, a in (("build_l2", V, [V] + [ct.c_int] * 4), ("build_lev", V, [V, V] + [ct.c_int] * 3), ("build_dists", ct.c_int64, [V]),
                ("knn", None, [V, V, V, ct.c_int, ct.c_int, V, V, V, ct.c_int]), ("drop", None, [V])):
    getattr(L, f).restype, getattr(L, f).argtypes = r, a
p = lambda a: a.ctypes.data
SZ = [int(x) for x in sys.argv[2:]] or [2000, 8000, 20000]; NQ = 500; rows = []
def data(ds):
    if ds == "geonames":
        w = sorted(set(pathlib.Path("data/geonames/ascii.txt").read_bytes().split(b"\n")) - {b""}); return w
    if ds.startswith("uniform"): return np.random.default_rng(7).random((60000, int(ds[7:])), dtype=np.float32)
    X = h5py.File(f"data/{ds}.hdf5")["train"][:].astype(np.float32)
    return X / np.linalg.norm(X, axis=1, keepdims=True) if "glove" in ds else X
for ds in ("uniform4", "uniform8", "geonames", "sift-128-euclidean", "glove-200-angular"):
    A = data(ds); pm = np.random.default_rng(1).permutation(len(A)); st = ds == "geonames"
    for m in SZ:
        S, Q = ([Strings([A[i] for i in ix]) for ix in (pm[:m], pm[-NQ:])] if st else [np.ascontiguousarray(A[ix]) for ix in (pm[:m], pm[-NQ:])])
        t = time.perf_counter(); g = graft.build((S.blob, S.offsets) if st else S, metric="levenshtein" if st else "l2", threads=1); tg = time.perf_counter() - t
        T = {}
        for o, nm in enumerate(("proximal", "random", "distal")):
            t = time.perf_counter(); h = L.build_lev(p(S.blob), p(S.offsets), m, o, 1) if st else L.build_l2(p(S), m, S.shape[1], o, 1)
            T[nm] = (h, time.perf_counter() - t)
        for k in (1, 16, 64):
            def run(h, brute):
                i, d, c = np.empty((NQ, k), np.int32), np.empty((NQ, k), np.float32), np.empty(NQ, np.int64); ts = []
                for _ in range(3):
                    t = time.perf_counter(); L.knn(h, p(Q.blob if st else Q), p(Q.offsets) if st else None, NQ, k, p(i), p(d), p(c), brute); ts.append(time.perf_counter() - t)
                return d, c.mean(), np.median(ts) * 1e6 / NQ
            D, _, us = run(T["distal"][0], 1); r = dict(data=ds, m=m, k=k, scan_us=round(us, 1))
            for nm, (h, tb) in T.items():
                d, c, us = run(h, 0); assert np.allclose(d, D, atol=1e-3 * max(1, D.max()) / 10), nm
                r[nm] = dict(build_s=round(tb, 3), build_dists_per_obj=round(L.build_dists(h) / m, 1), scanned=round(c / m, 4), us=round(us, 1))
            ts = []
            for _ in range(3):
                t = time.perf_counter(); i, _x = g.search((Q.blob, Q.offsets) if st else Q, k, ef=max(64, 4 * k), threads=1); ts.append(time.perf_counter() - t)
            i = np.asarray(i).astype(np.int64)
            if st:
                from misifu import _misifu
                full = _misifu.knn_strings(S.blob, S.offsets, Q.blob, Q.offsets, m, 1); inv = np.empty((NQ, m)); np.put_along_axis(inv, np.asarray(full[0]).astype(np.int64), np.asarray(full[1]).astype(float), 1); gd = np.take_along_axis(inv, i, 1)
            else: gd = np.sqrt(((S[i] - Q[:, None]) ** 2).sum(-1))
            r["graft"] = dict(build_s=round(tg, 3), us=round(np.median(ts) * 1e6 / NQ, 1), recall=round(float((gd <= D[:, -1:] * (1 + 1e-5) + 1e-6).mean()), 4))
            rows.append(r); print(json.dumps(r), flush=True)
        for h, _ in T.values(): L.drop(h)
pathlib.Path(sys.argv[1]).write_text(json.dumps(dict(script="experiments/dsat/dsat_inner.py", machine=platform.platform(), threads=1, queries=NQ, load=os.getloadavg(), rows=rows), indent=1))
