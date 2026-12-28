"""HSP lists against nearest lists on place names (edit distance), GRAFT inside, one system per process.

Same split rule as strings_baselines.py (seed 1), 2,000 tuning and 2,000 test queries, tie-closed recall@10.
Every setting is swept once on the tuning queries; those within 25% of the fastest at their recall, and those
with the fewest distances, are then run --reps times on the test queries. Distances per query = GRAFT's
evaluations on the sample + C (C is an upper bound on what is verified).
Systems: hsp (HSP of the 256 nearest), near{32,64}-cov{0,2} (CoverageIndex kernels, plain vote and rescoring),
misi-cov0 (MISIFU as shipped, k_b 32).
"""
import argparse, json, os, pathlib, platform, time
import numpy as np
from misifu import MISIFU, CoverageIndex, Strings, _misifu
ap = argparse.ArgumentParser(); ap.add_argument("--system", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--file", default="data/geonames/ascii.txt"); ap.add_argument("--n", type=int, default=1_000_000); ap.add_argument("--alpha", type=float, default=.05)
ap.add_argument("--seed", type=int, default=1); ap.add_argument("--threads", type=int, default=10); ap.add_argument("--reps", type=int, default=5); a = ap.parse_args()
n, NQ, T = a.n, 2000, a.threads; m = int(a.alpha * n); load = os.getloadavg()
def log(*x): print(time.strftime("%H:%M:%S"), a.system, *x, flush=True)
words = sorted(set(pathlib.Path(a.file).read_bytes().split(b"\n")) - {b""}); perm = np.random.default_rng(1).permutation(len(words))
X = Strings([words[i] for i in perm[:n]]); Q = {s: Strings([words[i] for i in perm[n + j * NQ:n + (j + 1) * NQ]]) for j, s in enumerate(("tune", "test"))}; del words
kth = {s: _misifu.knn_strings(X.blob, X.offsets, q.blob, q.offsets, 10, T)[1][:, 9:10] for s, q in Q.items()}
rng = np.random.default_rng(a.seed); s0 = np.sort(rng.choice(n, m, replace=False))
def resample(ll, prefix, sidx): # as signature/timed.py
    w = int(.15 * m); o = np.argsort(np.asarray(ll, float), kind="stable"); keep = np.delete(sidx, o[-w:]); chosen = set(keep.tolist()); new = []
    for sp in o[:w]:
        mem = prefix(int(sp), 100000); c = int(mem[rng.integers(len(mem))]) if len(mem) else int(rng.integers(n))
        while c in chosen: c = int(mem[rng.integers(len(mem))]) if len(mem) and rng.random() < .9 else int(rng.integers(n))
        chosen.add(c); new.append(c)
    return np.sort(np.concatenate([keep, new]))
t = time.perf_counter(); extra = {}
if a.system == "misi-cov0": ix = MISIFU(alpha=a.alpha, k_b=32, inner="graft", n_threads=T).fit(X, sample_idx=s0)
elif a.system == "hsp": ix = CoverageIndex(K=256, signature="hsp", n_threads=T).fit(X, sample_idx=s0)
else:
    kb, cov = int(a.system[4:6]), int(a.system[-1]); s = s0
    for c in range(cov + 1):
        ix = CoverageIndex(K=kb, signature="nearest", n_threads=T).fit(X, sample_idx=s)
        if c < cov: s = resample(ix.list_lengths(), ix._inv.list_prefix, s)
build = time.perf_counter() - t; shipped = a.system == "misi-cov0"
if not shipped: extra = dict(degree=float(ix.degree.mean()), stages=ix.build_seconds)
log("build", round(build), extra)
CS = (100, 200, 500, 1000, 2000, 5000, 10000, 20000); KS = (8, 16, 32, 64, 128)
if shipped: G = [dict(k_s=k, C=c) for k in KS for c in CS]
else: G = [dict(k_s=k, C=c, rescore=False) for k in KS for c in CS] + [dict(k_s=k, C=c, kr=r, ef=r) for k in KS for c in CS for r in (128, 256, 512, 1024, 2048) if r > k]
nd = {}
def inner_dist(p):
    kr = p.get("kr", p["k_s"]); ef = max(p.get("ef", 0), kr, ix.inner.ef or 0) if "ef" not in p else max(p["ef"], kr); key = (kr, ef)
    if key not in nd: q = Q["test"]; nd[key] = ix.inner._idx._search(q.blob, q.offsets, kr, ef, T)[2] / NQ
    return nd[key]
def run(split, p):
    t = time.perf_counter(); d = ix.batch_query(Q[split], k=10, **(dict(p, scoring="idf") if shipped else p))[1]; w = time.perf_counter() - t
    return w, float((d <= kth[split] + 1e-6).sum(1).clip(max=10).mean() / 10), {} if shipped else {k: v for k, v in ix.last_seconds.items() if k != "thread_ns"}
run("tune", G[0]); tune = [run("tune", p) for p in G]; D = [inner_dist(p) + p["C"] for p in G]
def front(cost, slack):
    keep, best = set(), 1e99
    for i in sorted(range(len(G)), key=lambda i: -tune[i][1]):
        if cost[i] < best * slack: keep.add(i)
        best = min(best, cost[i])
    return keep
K = sorted(front([x[0] for x in tune], 1.25) | front(D, 1.0)); log(len(G), "settings, timed", len(K))
R = {i: [] for i in K}
for r in range(a.reps):
    for i in np.random.default_rng(r).permutation(K): R[int(i)].append(run("test", G[int(i)]))
rows = [dict(**G[i], recall_tune=tune[i][1], qps_tune=NQ / tune[i][0], dist=float(D[i]), **(dict(recall=R[i][0][1], qps=NQ / float(np.median([x[0] for x in R[i]])), qps_all=[NQ / x[0] for x in R[i]], stages=sorted(R[i], key=lambda x: x[0])[len(R[i]) // 2][2]) if i in R else {})) for i in range(len(G))]
pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
pathlib.Path(a.out).write_text(json.dumps(dict(script="experiments/signature/strings_hsp.py", args=vars(a), n=n, m=m, machine=platform.platform(), load=load, build=build, **extra, rows=rows), indent=1))
log("done, best recall", max(r["recall"] for r in rows if "recall" in r))
