"""Timed: HSP lists + rescoring against the plain vote, GRAFT inside, batch queries.

Systems: "misi" = today's MISIFU as shipped (k_b nearest, idf vote, optional coverage
re-sampling); "nearest" = the same method through CoverageIndex's kernels (same merge loop,
selection and verification code as the new method, so only the method differs); "hsp".
Median of --reps repetitions, interleaved across configurations; stage times are wall-clock.
Settings are chosen on queries 1-5000 and reported on 5001-10000 (compare_timed.py).
"""
import argparse, json, os, pathlib, platform, time
import h5py, numpy as np
from misifu import MISIFU, CoverageIndex
ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=1); ap.add_argument("--threads", type=int, default=10); ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--n", type=int, default=0); ap.add_argument("--cooldown", type=float, default=5); ap.add_argument("--quick", action="store_true"); a = ap.parse_args()
h = h5py.File({"glove": "data/glove-200-angular.hdf5", "sift": "data/sift-128-euclidean.hdf5"}[a.data])
X = np.array(h["train"][: a.n or None], np.float32); Q = np.array(h["test"], np.float32); gt = h["neighbors"][:, :10]
if a.data == "glove": X /= np.linalg.norm(X, axis=1, keepdims=True); Q /= np.linalg.norm(Q, axis=1, keepdims=True)
if a.n: from misifu import _misifu; gt = _misifu.knn(X, Q, 10, a.threads)[0]
n = len(X); m = int(.02 * n); T = a.threads; rng = np.random.default_rng(a.seed); s0 = np.sort(rng.choice(n, m, replace=False))
def log(*x): print(time.strftime("%H:%M:%S"), *x, flush=True)
def hit(ids): return (ids[:, :, None] == gt[:, None, :]).any(1).sum(1) / 10
def resample(ix_lists, prefix, sidx): # as run_v4_e1.py: retire the longest lists, promote members of the shortest
    ll = np.asarray(ix_lists, float); w = int(.15 * m); o = np.argsort(ll, kind="stable"); keep = np.delete(sidx, o[-w:]); chosen = set(keep.tolist()); new = []
    for sp in o[:w]:
        mem = prefix(int(sp), 100000); c = int(mem[rng.integers(len(mem))]) if len(mem) else int(rng.integers(n))
        while c in chosen: c = int(mem[rng.integers(len(mem))]) if len(mem) and rng.random() < .9 else int(rng.integers(n))
        chosen.add(c); new.append(c)
    return np.sort(np.concatenate([keep, new]))
builds = {}; S = {}
def cov(K, sig, sidx): ix = CoverageIndex(K=K, signature=sig, n_threads=T).fit(X, sample_idx=sidx); return ix
time.sleep(a.cooldown); t = time.perf_counter(); S["hsp"] = cov(256, "hsp", s0); builds["hsp"] = dict(total=time.perf_counter() - t, stages=S["hsp"].build_seconds, degree=float(S["hsp"].degree.mean())); log("hsp", builds["hsp"])
for kb in ((64,) if a.quick else (32, 64)):
    s, tot = s0, 0.0
    for c in range(3):
        time.sleep(a.cooldown); t = time.perf_counter(); ix = cov(kb, "nearest", s); tot += time.perf_counter() - t
        if c in (0, 2): S[f"near{kb}-cov{c}"] = ix; builds[f"near{kb}-cov{c}"] = dict(total=tot, stages=ix.build_seconds)
        if c < 2: s = resample(ix.list_lengths(), ix._inv.list_prefix, s)
    log(f"near{kb}", builds[f"near{kb}-cov0"]["total"], builds[f"near{kb}-cov2"]["total"])
time.sleep(a.cooldown); t = time.perf_counter(); old = MISIFU(alpha=.02, k_b=64, inner="graft", n_threads=T).fit(X, sample_idx=s0); builds["misi-cov0"] = dict(total=time.perf_counter() - t); log("misi", builds["misi-cov0"])
G = []
KS = (32, 64) if a.quick else (16, 32, 64, 128, 256); CS = (2000, 10000) if a.quick else (500, 1000, 2000, 5000, 10000, 20000, 50000)
for name in S:
    if name != "hsp": G += [(name, dict(k_s=k, C=c, rescore=False)) for k in KS for c in CS if c >= 1000]
for name in (["hsp"] + ([] if a.quick else ["near64-cov0"])):
    for k in KS[:4]:
        for c in [c for c in CS if c <= 20000]:
            for kr in ((1024,) if a.quick else (512, 1024, 2048, 4096) if name == "hsp" else (1024, 4096)):
                for C1 in ((0, 50000) if k >= 64 and name == "hsp" else (0,)): G.append((name, dict(k_s=k, C=c, kr=kr, C1=C1, ef=kr)))
G += [("misi-cov0", dict(k_s=k, C=c)) for k in KS[1:] for c in CS if c >= 5000]
half = slice(0, 5000); R = {i: [] for i in range(len(G))}; H = {}
def run(i):
    name, p = G[i]; t = time.perf_counter()
    if name == "misi-cov0": ids, _ = old.batch_query(Q, k=10, scoring="idf", **p); st = {}
    else: ids, _ = S[name].batch_query(Q, k=10, **p); st = dict(S[name].last_seconds)
    return time.perf_counter() - t, st, ids
log(len(G), "configurations")
for i in range(len(G)): # screening pass: one repetition, recall
    w, st, ids = run(i); H[i] = hit(ids); R[i].append((w, st))
    if i % 100 == 0: log(i, G[i], round(H[i].mean(), 4), f"{len(Q)/w:.0f} qps")
def front(idx): # keep settings within 25% of the fastest that reaches their recall (tuning half)
    keep = []; best = 1e9
    for i in sorted(idx, key=lambda i: -H[i][half].mean()):
        w = R[i][0][0]
        if w < best * 1.25: keep.append(i)
        best = min(best, w)
    return keep
fam = lambda i: (G[i][0], G[i][1].get("rescore", True)); K = sorted({j for f in {fam(i) for i in R} for j in front([i for i in R if fam(i) == f])}); log("front", len(K))
time.sleep(4 * a.cooldown)
for r in range(a.reps):
    for i in np.random.default_rng(r).permutation(K): w, st, _ = run(int(i)); R[int(i)].append((w, st))
    log("rep", r); time.sleep(a.cooldown)
rows = []
for i, (name, p) in enumerate(G):
    x = R[i][1:] or R[i]; w = [y[0] for y in x]; j = int(np.argsort(w)[len(w) // 2])
    rows.append(dict(system=name, **p, recall_tune=float(H[i][half].mean()), recall=float(H[i][5000:].mean()), qps=len(Q) / float(np.median(w)), qps_all=[len(Q) / y for y in w], timed=i in K, stages={k: v for k, v in x[j][1].items() if k != "thread_ns"}, thread_ns=x[j][1].get("thread_ns")))
pathlib.Path(a.out).write_text(json.dumps(dict(script="experiments/signature/timed.py", args=vars(a), n=n, m=m, machine=platform.platform(), load=os.getloadavg(), builds=builds, rows=rows), indent=1)); log("done")
