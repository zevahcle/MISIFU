"""Vectors, 10^6: where a misi query's time goes, with GRAFT and with the exact
inner index (answers Reviewer 2's inner-accuracy ablation too).
Usage: inner_stages.py OUT.json THREADS HDF5 [--normalize]"""
import json, os, pathlib, platform, sys, time
import h5py, numpy as np
from misifu import MISIFU
out, TH, f = sys.argv[1], int(sys.argv[2]), h5py.File(sys.argv[3])
X, Q, gt = f["train"][:].astype(np.float32), f["test"][:].astype(np.float32), f["neighbors"][:, :10]
sift = "sift" in sys.argv[3]
if not sift:
    X /= np.linalg.norm(X, axis=1, keepdims=True); Q /= np.linalg.norm(Q, axis=1, keepdims=True)
NQ = len(Q); rows = []
def med(fn):
    r = []
    for _ in range(3):
        t = time.perf_counter(); v = fn(); r.append(time.perf_counter() - t)
    return v, float(np.median(r)) * 1e6 * TH / NQ        # thread-microseconds per query
for inner in ("graft", "brute"):
    t = time.perf_counter()
    ix = MISIFU(alpha=.02, k_b=64, seed=1, inner=inner, n_threads=TH).fit(X)
    build = time.perf_counter() - t
    if inner == "graft": sig = np.sort(np.asarray(ix.signatures), 1)
    else:
        ex = np.sort(np.asarray(ix.signatures), 1)
        print("signature recall of GRAFT: %.5f" % np.mean([len(np.intersect1d(a, b)) / 64 for a, b in zip(sig[:20000], ex[:20000])]))
    for ks, C in ((16, 5000), (32, 5000), (64, 20000)) if sift else ((64, 20000), (64, 50000)):
        (terms, _), ti = med(lambda: ix.inner.search(Q, ks))
        terms = np.ascontiguousarray(terms, np.uint32)
        (flat, off), tm = med(lambda: ix._inv.batch_merge(terms, C, "idf", TH, 0, None))
        (ids, _), tv = med(lambda: ix._verify(Q, flat, off, 10))
        rec = np.mean([len(np.intersect1d(a, b)) / 10 for a, b in zip(ids, gt)])
        r = dict(inner=inner, build_s=round(build, 1), k_s=ks, C=C, inner_us=round(ti), merge_us=round(tm),
                 verify_us=round(tv), inner_share=round(ti / (ti + tm + tv), 4), recall=round(float(rec), 4))
        rows.append(r); print(r, flush=True)
pathlib.Path(out).write_text(json.dumps(dict(script="experiments/inner_stages.py", machine=platform.platform(),
    threads=TH, seed=1, unit="thread-microseconds per query", load=os.getloadavg(), rows=rows), indent=1))
