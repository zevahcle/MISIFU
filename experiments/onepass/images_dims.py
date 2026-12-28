"""Local and global dimension of EMNIST under squared 2-Wasserstein, same definitions as experiments/signature/global_pivots.py.
Same 100,000 images as images_onepass.py (data seed 1). LID: maximum likelihood, 100 nearest, --nl random images. Global: Gram matrix of 2,000 random images."""
import argparse, ctypes as ct, json, pathlib, platform, subprocess, tempfile
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=100_000); ap.add_argument("--nl", type=int, default=200); ap.add_argument("--threads", type=int, default=4); a = ap.parse_args()
R = pathlib.Path(__file__).resolve().parents[2]; so = pathlib.Path(tempfile.mkdtemp()) / "e.so"
subprocess.run(["c++", "-DEMD", "-O3", "-march=native", "-ffast-math", "-fno-finite-math-only", "-std=c++17", "-shared", "-fPIC", f"-I{R}/GRAFT/hnswlib", f"-I{R}/include", str(R / "experiments/onepass/estimate_onepass.cpp"), "-o", str(so)], check=True)
L = ct.CDLL(str(so)); p = lambda x: x.ctypes.data_as(ct.c_void_p); U = ct.c_uint64
z = np.load(R / "data/emnist/w14.npz"); o0 = z["off"]; pk = np.random.default_rng(1).permutation(len(o0) - 1)[: a.n]
ln = np.diff(o0)[pk]; off_ = np.concatenate([[0], np.cumsum(ln)]).astype(np.int64); ix = np.repeat(o0[pk] - off_[:-1], ln) + np.arange(off_[-1]); XY, WT = z["xy"][ix], z["w"][ix]; L.set_store(p(XY), p(WT), p(off_))
def block(x, y):
    D = np.empty((len(x), len(y)), np.float32)
    for i in range(0, len(x), 50): q = x[i:i+50]; L.listed(p(q), U(len(q)), p(np.tile(y, len(q))), len(y), a.threads, p(D[i:i+50]))
    return D
rg = np.random.default_rng(9); sm = rg.choice(a.n, 2000, replace=False).astype(np.uint32); G2 = block(sm, sm).astype(np.float64); far = float(np.median(G2))
ev = np.sort(np.linalg.eigvalsh(-.5 * (G2 - G2.mean(0) - G2.mean(1)[:, None] + G2.mean())))[::-1]; ps = np.maximum(ev, 0); cs = np.cumsum(ps) / ps.sum()
q = rg.choice(a.n, a.nl, replace=False).astype(np.uint32); D = block(q, np.arange(a.n, dtype=np.uint32)); D[np.arange(a.nl), q] = np.inf; e = np.sort(np.partition(D, 100, axis=1)[:, :100], axis=1); r = np.sqrt(e); lid = 1 / np.log(r[:, -1:] / r).mean(1)
d = dict(lid_median=float(np.median(lid)), lid_p90=float(np.percentile(lid, 90)), participation=float(ps.sum() ** 2 / (ps ** 2).sum()), dims90=int(np.searchsorted(cs, .9)) + 1, dims99=int(np.searchsorted(cs, .99)) + 1, negative_share=float(-ev[ev < 0].sum() / np.abs(ev).sum()), nn10_over_random=float(np.median(e[:, 9]) / far))
print({k: round(v, 3) for k, v in d.items()}); pathlib.Path(a.out).write_text(json.dumps(dict(script="experiments/onepass/images_dims.py", args=vars(a), machine=platform.platform(), dimensions=d), indent=1))
