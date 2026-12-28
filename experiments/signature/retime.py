"""Confirm timed.py's best settings with ONE index in memory (one process per system).
Settings: per recall target, the fastest timed setting of the family in timed-<data>-m5-s1.json, plus C 30000 / 3000
at the same dials (fills the C grid gap). Re-samples with a fresh generator, so cov2 samples differ from timed.py's."""
import argparse, json, os, pathlib, time
import h5py, numpy as np
from misifu import MISIFU, CoverageIndex
ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--system", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=1); ap.add_argument("--threads", type=int, default=10); ap.add_argument("--reps", type=int, default=5); ap.add_argument("--cooldown", type=float, default=60); a = ap.parse_args()
J = json.load(open(f"experiments/results/signature/timed-{a.data}-m5-s1.json")); T = a.threads
KEYS = ("k_s", "C", "rescore", "kr", "C1", "ef"); G = []
for resc in (True, False):
    rows = [r for r in J["rows"] if r["timed"] and r["system"] == a.system and bool(r.get("rescore", True)) == resc]
    for t in ((.90, .93, .95, .97, .98) if a.data == "glove" else (.95, .98, .99, .995)):
        c = [r for r in rows if r["recall_tune"] >= t]
        if not c: continue
        r = max(c, key=lambda r: r["qps"]); p = {k: r[k] for k in KEYS if k in r}
        for q in (p, dict(p, C=30000 if a.data == "glove" else 3000)):
            if q not in G: G.append(q)
h = h5py.File({"glove": "data/glove-200-angular.hdf5", "sift": "data/sift-128-euclidean.hdf5"}[a.data])
X = np.array(h["train"], np.float32); Q = np.array(h["test"], np.float32); gt = h["neighbors"][:, :10]
if a.data == "glove": X /= np.linalg.norm(X, axis=1, keepdims=True); Q /= np.linalg.norm(Q, axis=1, keepdims=True)
n = len(X); m = int(.02 * n); rng = np.random.default_rng(a.seed); s = np.sort(rng.choice(n, m, replace=False))
def resample(ll, prefix, sidx): # as timed.py
    ll = np.asarray(ll, float); w = int(.15 * m); o = np.argsort(ll, kind="stable"); keep = np.delete(sidx, o[-w:]); chosen = set(keep.tolist()); new = []
    for sp in o[:w]:
        mem = prefix(int(sp), 100000); c = int(mem[rng.integers(len(mem))]) if len(mem) else int(rng.integers(n))
        while c in chosen: c = int(mem[rng.integers(len(mem))]) if len(mem) and rng.random() < .9 else int(rng.integers(n))
        chosen.add(c); new.append(c)
    return np.sort(np.concatenate([keep, new]))
build = 0.0
if a.system == "misi-cov0": t = time.perf_counter(); ix = MISIFU(alpha=.02, k_b=64, inner="graft", n_threads=T).fit(X, sample_idx=s); build = time.perf_counter() - t
else:
    K, sig, cov = (256, "hsp", 0) if a.system == "hsp" else (int(a.system[4:6]), "nearest", int(a.system[-1]))
    for c in range(cov + 1):
        ix = None; t = time.perf_counter(); ix = CoverageIndex(K=K, signature=sig, n_threads=T).fit(X, sample_idx=s); build += time.perf_counter() - t
        if c < cov: s = resample(ix.list_lengths(), ix._inv.list_prefix, s)
time.sleep(a.cooldown); W = {i: [] for i in range(len(G))}; H = {}
for r in range(a.reps + 1): # rep 0 is a warm-up, not timed
    for i in np.random.default_rng(r).permutation(len(G)):
        t = time.perf_counter(); ids, _ = ix.batch_query(Q, k=10, **(dict(scoring="idf") if a.system == "misi-cov0" else {}), **G[i]); w = time.perf_counter() - t
        if r: W[i].append(w)
        else: H[i] = (ids[:, :, None] == gt[:, None, :]).any(1).sum(1) / 10
        time.sleep(1)
out = [dict(system=a.system, **G[i], recall_tune=float(H[i][:5000].mean()), recall=float(H[i][5000:].mean()), qps=len(Q) / float(np.median(W[i])), qps_all=[len(Q) / w for w in W[i]]) for i in range(len(G))]
pathlib.Path(a.out).write_text(json.dumps(dict(script="experiments/signature/retime.py", args=vars(a), build=build, load=os.getloadavg(), swap=os.popen("sysctl -n vm.swapusage").read().strip(), rows=out), indent=1))
print(time.strftime("%T"), a.data, a.system, f"build {build:.0f}", *[f"{r['recall']:.4f}@{r['qps']:.0f}" for r in sorted(out, key=lambda r: r["recall"])], flush=True)
