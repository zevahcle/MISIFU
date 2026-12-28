"""The rival missing from estimate_metric.py: P random objects as GLOBAL pivots, landmark MDS + residual (Zenith estimate), exact re-ranking.

Same objects, queries, distances and tie-closed recall as estimate_metric.py. Per query: P + C distances (the scan of the estimate computes none).
P, eigenvalue cut and C chosen on half the queries for the target recall, reported on the other half. glove: unit vectors, Euclidean.
"""
import argparse, ctypes, json, os, pathlib, platform, subprocess, tempfile, time
import h5py, numpy as np
here = pathlib.Path(__file__).resolve().parent; R = here.parents[1]
ap = argparse.ArgumentParser(); ap.add_argument("--data", choices=["names", "sift-js", "sift-l2", "glove-l2", "glove200-l2", "gist-l2", "msmarco-l2"], required=True); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=1_000_000); ap.add_argument("--nq", type=int, default=1000)
ap.add_argument("--use", type=int, default=400, help="queries used, the first of nq"); ap.add_argument("--P", default="[16,32,64,128,256]"); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--threads", type=int, default=10); a = ap.parse_args(); T = a.threads
tmp = pathlib.Path(tempfile.mkdtemp()); subprocess.check_call(["c++", "-std=c++17", "-O3", "-march=native", "-shared", "-fPIC", "-ffast-math", "-fno-finite-math-only", f"-I{R}/GRAFT/hnswlib", f"-I{R}/include", str(here / "metric.cpp"), "-o", str(tmp / "m.so")])
M = ctypes.CDLL(str(tmp / "m.so")); p_ = lambda x: x.ctypes.data_as(ctypes.c_void_p); I = ctypes.c_int64
if a.data == "names":
    from misifu import Strings
    w = sorted(set((R / "data/geonames/ascii.txt").read_bytes().split(b"\n")) - {b""}); pm = np.random.default_rng(1).permutation(len(w)); A = Strings([w[i] for i in pm[: a.n + a.nq]]); del w; n = a.n; M.set_strings(p_(A.blob), p_(A.offsets)); LAM = (.03, .1, .3)
else:
    if a.data == "msmarco-l2":
        f = R / "data/msmarco"; X = np.concatenate([np.fromfile(f / "base-1M.bin", np.float32, 768 * a.n, offset=8), np.fromfile(f / "query.bin", np.float32, 768 * a.nq, offset=8)]).reshape(-1, 768)
    else:
        h = h5py.File({"glove-l2": R / "data/glove-100-angular.hdf5", "glove200-l2": R / "data/glove-200-angular.hdf5", "gist-l2": R.parent / "proximity-bench/data/gist-960-euclidean.hdf5"}.get(a.data, R / "data/sift-128-euclidean.hdf5")); X = np.concatenate([h["train"][: a.n], h["test"][: a.nq]]).astype(np.float32)
    n = len(X) - a.nq
    if a.data == "sift-js": X /= X.sum(1, keepdims=True)
    if a.data in ("glove-l2", "glove200-l2", "msmarco-l2"): X /= np.linalg.norm(X, axis=1, keepdims=True)
    M.set_vectors(1 if a.data == "sift-js" else 2, p_(X), I(len(X)), X.shape[1], T); LAM = (1e-4, 1e-2, .1)
u = lambda x: np.ascontiguousarray(x, np.uint32)
def block(x, y): x, y = u(x), u(y); o = np.empty((len(x), len(y)), np.float32); M.block(p_(x), I(len(x)), p_(y), I(len(y)), p_(o), T); return o
q = np.arange(n, n + a.use); Ps = json.loads(a.P); piv = np.random.default_rng(a.seed + 100).choice(n, max(Ps), replace=False); allq = np.arange(n)
# Dimensions. Local: LID by maximum likelihood on the 100 nearest true distances (sqrt of D2; names: d itself, unreliable with ties). Global: Gram matrix of 2,000 random objects.
good, k10, lid = [], [], []
for i in range(a.use):
    d = block(q[i:i+1], allq)[0]; e = np.sort(np.partition(d, 100)[:100]); k10.append(e[9]); good.append(np.flatnonzero(d <= e[9] * (1 + 1e-6) + 1e-7)); r = e if a.data == "names" else np.sqrt(e); r = r[r > 0]; v = np.log(r[-1] / r).mean() if len(r) > 1 else 0
    if v > 0: lid.append(1 / v)
sm = np.random.default_rng(9).choice(n, 2000, replace=False); G2 = block(sm, sm).astype(np.float64); ev = np.sort(np.linalg.eigvalsh(-.5 * (G2 - G2.mean(0) - G2.mean(1)[:, None] + G2.mean())))[::-1]; ps = np.maximum(ev, 0); far = float(np.median(G2))
dims = dict(lid_median=float(np.median(lid)), lid_p90=float(np.percentile(lid, 90)), participation=float(ps.sum() ** 2 / (ps ** 2).sum()), dims90=int(np.searchsorted(np.cumsum(ps) / ps.sum(), .9)) + 1, dims99=int(np.searchsorted(np.cumsum(ps) / ps.sum(), .99)) + 1, negative_share=float(-ev[ev < 0].sum() / np.abs(ev).sum()), nn10_over_random=float(np.median(k10) / far)); print(a.data, {k: round(v, 3) for k, v in dims.items()}, flush=True)
rk = {}; res = {}; D = np.concatenate([block(np.arange(i, min(n + a.use, i + 20000)), piv) for i in range(0, n + a.use, 20000)]); N = len(D)
for P in Ps:
    G2 = D[piv[:P], :P].astype(np.float64); rm = G2.mean(1); ev, V = np.linalg.eigh(-.5 * (G2 - rm[:, None] - rm[None] + rm.mean()))
    for l in LAM:
        k = ev > l * np.abs(ev).sum() / P; A_ = (V[:, k] / np.sqrt(ev[k])).astype(np.float32); y = np.empty((N, int(k.sum())), np.float32); s = np.empty(N, np.float32); c0 = (rm.mean() - rm).astype(np.float32)
        for i in range(0, N, 50000): x = D[i:i+50000, :P]; mu = x.mean(1, keepdims=True); y[i:i+50000] = (-.5 * (x - mu + c0)) @ A_; nn = (y[i:i+50000] ** 2).sum(1); s[i:i+50000] = nn + np.maximum(mu[:, 0] - rm.mean() / 2 - nn, 0)
        c = (P, l); rk[c] = np.empty((a.use, 10), np.int64); res[c] = float(np.median((s[n:] - (y[n:] ** 2).sum(1)) / np.maximum(k10, 1e-9)))
        for i in range(0, a.use, 50):
            Z = s[:n, None] - 2 * (y[:n] @ y[n + i:n + min(i + 50, a.use)].T)
            for t in range(Z.shape[1]): e = Z[:, t]; g = np.sort(e); rk[c][i + t] = np.sort(np.searchsorted(g, e[good[i + t]], side="right"))[:10]
        res[c, "dims"] = int(k.sum()); del y
half = np.arange(a.use) % 2 == 0; out = []
for t in (.9, .95, .99):
    def need(c, s): return int(np.sort(rk[c][s].ravel())[int(np.ceil(t * 10 * s.sum())) - 1])
    c = min(rk, key=lambda c: c[0] + need(c, half)); C = need(c, half); r = float((rk[c][~half] <= C).mean()); out.append(dict(target=t, P=c[0], lam=c[1], dims=res[c, "dims"], residual_over_nn10=res[c], C=C, distances=c[0] + C, recall=r)); print(a.data, out[-1], flush=True)
print("C needed at .99 per P (best cut)", {P: min(need((P, l), np.ones(a.use, bool)) for l in LAM) for P in Ps}, flush=True)
pathlib.Path(a.out).write_text(json.dumps(dict(script="experiments/signature/global_pivots.py", args=vars(a), machine=platform.platform(), dimensions=dims, rows=out, residual_over_nn10={f"{c[0]}/{c[1]:g}": res[c] for c in rk}, need99={P: {l: need((P, l), np.ones(a.use, bool)) for l in LAM} for P in Ps}), indent=1))
