"""Would finer quantization help triangle-inequality pruning? (Reviewer 4.) SIFT1M, seed 1, k_s 64, C 5,000, 1,000 queries.
Lower bound of d(q,o) = max over shared sample points |d(q,s) - d(o,s)|, discarded if above the TRUE 10th-neighbour distance (the best threshold any order could have).
Exact float distances against one byte (the bound is loosened by one quantization step, so it stays safe)."""
import json, pathlib, platform, h5py, numpy as np
from misifu import MISIFU
f = h5py.File("data/sift-128-euclidean.hdf5"); X, Q = f["train"][:].astype(np.float32), f["test"][:1000].astype(np.float32); gt = np.sort(f["distances"][:1000, :10], 1)[:, 9]; ks, C = 64, 5000
ix = MISIFU(alpha=.02, k_b=64, seed=1, n_threads=6, inner="graft").fit(X); S = np.asarray(ix.signatures); Xs = X[ix.sample_idx]; T = np.asarray(ix.inner.search(Q, ks)[0]); flat, off = ix._inv.batch_merge(np.ascontiguousarray(T, np.uint32), C, "idf", 6); cut = dict(exact=0, u8=0); tot = 0; slack = []
for i, q in enumerate(Q):
    c = np.asarray(flat[off[i]:off[i+1]]); sg = S[c]; do = np.sqrt(((X[c][:, None] - Xs[sg]) ** 2).sum(2)); pos = np.full(len(Xs), -1); pos[T[i]] = np.arange(ks); sh = pos[sg] >= 0; dq = np.sqrt(((Xs[T[i]] - q) ** 2).sum(1))[pos[sg]]
    step = 0.; hi = 900.
    for k in cut: st = hi / 255 if k == "u8" else 0; d = np.round(do / st) * st if st else do; lb = np.where(sh, np.abs(dq - d) - st / 2, -1).max(1); cut[k] += int((lb > gt[i] * (1 + 1e-6)).sum()); slack.append(float(np.mean(1 - np.maximum(lb, 0) / np.sqrt(((X[c] - q) ** 2).sum(1))))) if k == "exact" else None
    tot += len(c); assert do.max() < hi
r = {k: 100 * v / tot for k, v in cut.items()}; r["mean_relative_slack_exact"] = float(np.mean(slack)); print(r, tot)
pathlib.Path("experiments/results/v4/bounds-exact-sift.json").write_text(json.dumps(dict(script="experiments/bounds_exact.py", machine=platform.platform(), candidates=tot, percent_discarded=r, macros=dict(ks=str(ks), C="5{,}000", exact=f"{r['exact']:.1f}", u8=f"{r['u8']:.1f}")), indent=1))
