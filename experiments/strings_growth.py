"""Does the linear vocabulary's advantage grow with n? Strings, edit distance.

Nested databases: one seeded permutation of the names; the database of size n is
its first n entries, and the LAST 2000 names, held out at every size, are the
queries (1000 to choose settings, 1000 to report). Same code for all vote arms:
  fixed   4,000 pivots, exact inner search
  misi5, misi10   m = 5%, 10% of n, GRAFT inside
  graft   GRAFT on the whole database (reference)
  Variants: fixed16000 (any pivot count), misi5-kb48 (any k_b, default 32).
Vote dials: k_s x C, idf; k_s from KS (default 32,64). For each target the fastest setting reaching
it on the choosing queries is timed on the reporting ones (median of 3).
The seed draws the sample (and GRAFT's trees); the data and queries are fixed.
One process per run: peak RSS of the build is the process's own, minus nothing;
rss_data is what it held before building.

  strings_growth.py prep  WORK               pack names, exact neighbours
  strings_growth.py run   WORK N SYSTEM SEED OUTDIR
"""
import json, os, pathlib, platform, resource, sys, time
import numpy as np
from misifu import MISIFU, Strings, _misifu

K, NQ, FULL = 10, 1000, 0
TH = int(os.environ.get("OMP_NUM_THREADS", 16))
TARGETS = (0.95, 0.98, 0.99, 0.995)
KSS = [int(x) for x in os.environ.get("KS", "32,64").split(",")]
SIZES = [int(s) for s in os.environ.get("SIZES", "100000,1000000,0").split(",")]
mode, work = sys.argv[1], pathlib.Path(sys.argv[2])


def rss_gb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (2**30 if sys.platform == "darwin" else 2**20)


if mode == "prep":
    work.mkdir(parents=True, exist_ok=True)
    w = sorted(set(pathlib.Path("data/geonames/ascii.txt").read_bytes().split(b"\n")) - {b""})
    S = Strings([w[i] for i in np.random.default_rng(1).permutation(len(w))])
    np.save(work / "blob.npy", S.blob)
    np.save(work / "offsets.npy", S.offsets)
    N = len(S) - 2 * NQ
    Q = S[N:]
    for n in SIZES:
        n = n or N
        X = S[:n]
        t = time.perf_counter()
        d = _misifu.knn_strings(X.blob, X.offsets, Q.blob, Q.offsets, K, TH)[1]
        np.save(work / f"kth-{n}.npy", d[:, K - 1:K])
        print(n, f"exact neighbours {time.perf_counter() - t:.0f}s, mean k-th {d[:, K - 1].mean():.2f}", flush=True)
    raise SystemExit

n, system, seed, outdir = int(sys.argv[3]), sys.argv[4], int(sys.argv[5]), pathlib.Path(sys.argv[6])
base, _, kb = system.partition("-kb")
k_b, fixed = int(kb or 32), base.startswith("fixed")
S = Strings(blob=np.load(work / "blob.npy"), offsets=np.load(work / "offsets.npy"))
N = len(S) - 2 * NQ
n = n or N
QS = {"choose": S[N:N + NQ], "report": S[N + NQ:]}
X = S[:n]
del S
k = np.load(work / f"kth-{n}.npy")
kth = {"choose": k[:NQ], "report": k[NQ:]}
out = dict(script="experiments/strings_growth.py", date=time.strftime("%Y-%m-%d %H:%M"),
           machine=platform.platform(), threads=TH, n=n, system=system, seed=seed, k_b=k_b,
           load=os.getloadavg(), rss_data_gb=rss_gb())
t = time.perf_counter()
if system == "graft":
    import graft
    g = graft.build((X.blob, X.offsets), metric="levenshtein", threads=TH, T=16,
                    harvest=400, harvest_cap=64, alpha=1.0, seed=seed)
else:
    m = int(base[5:] or 4000) if fixed else n * int(base[4:]) // 100
    ix = MISIFU(k_b=k_b, seed=seed, n_threads=TH, inner="brute" if fixed else "graft")
    sample = np.random.default_rng(seed).choice(n, size=m, replace=False)
    ix.fit(X, sample_idx=sample)
    out["m"] = m
out.update(build_seconds=time.perf_counter() - t, peak_rss_gb=rss_gb())
if system == "graft":
    out["n_dist_build_per_object"] = g.n_dist_build / n
    dials = [dict(ef=e) for e in (10, 16, 32, 64, 128, 256, 512, 1024)]
else:
    L = np.asarray(ix.list_lengths()).astype(np.int64)
    out["postings"] = {}
    for ks in KSS:
        p = L[np.asarray(ix.inner.search(QS["report"], ks)[0]).astype(np.int64)].sum(1)
        out["postings"][ks] = dict(mean=float(p.mean()), p50=float(np.median(p)),
                                   p99=float(np.percentile(p, 99)), max=int(p.max()),
                                   hub_factor=float(p.mean() / (ks * k_b * n / out["m"])))
    dials = [dict(k_s=ks, C=C) for ks in KSS
             for C in (500, 1000, 2000, 5000, 10000, 20000, 50000, 100000) if C <= n // 5]


def run(split, dial):
    q = QS[split]
    t = time.perf_counter()
    if system == "graft":
        _, d, nd = g._search(q.blob, q.offsets, K, dial["ef"], TH)
    else:
        d, nd = ix.batch_query(q, k=K, scoring="idf", **dial)[1], None
    s = time.perf_counter() - t
    return dict(dial=dial, seconds=s, recall=float((d <= kth[split]).mean()),
                dist_per_query=None if nd is None else nd / NQ)


out["choose"] = [run("choose", d) for d in dials]
out["report"] = []
for T in TARGETS:
    ok = [r for r in out["choose"] if r["recall"] >= T]
    if ok:
        rs = [run("report", min(ok, key=lambda r: r["seconds"])["dial"]) for _ in range(3)]
        out["report"].append(dict(rs[0], target=T, seconds=[r["seconds"] for r in rs],
                                  qps=NQ / float(np.median([r["seconds"] for r in rs]))))
outdir.mkdir(parents=True, exist_ok=True)
(outdir / f"growth-{n}-{system}-s{seed}.json").write_text(json.dumps(out, indent=1))
print(time.strftime("%H:%M"), n, system, f"s{seed} build {out['build_seconds']:.0f}s peak {out['peak_rss_gb']:.1f}GB",
      {k: (round(v["mean"]), round(v["hub_factor"], 2)) for k, v in out.get("postings", {}).items()},
      [(r["target"], round(r["recall"], 4), round(r["qps"]), tuple(r["dial"].values())) for r in out["report"]], flush=True)
