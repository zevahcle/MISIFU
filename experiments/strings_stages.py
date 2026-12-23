"""Where a string query's time goes, and postings scanned per query, for misi
and for fixed pivot sets in the same code (follow-up to strings_baselines.py,
same data split, TEST queries). Two merges with the same candidates' scores: the
dense scoreboard batch_query uses below 5e7 objects, and the cache-partitioned
(radix) one it uses above. Postings are independent of machine and code.

  .venv/bin/python experiments/strings_stages.py OUT.json [--n N] [--threads T]
"""
import argparse, json, os, pathlib, platform, time
import numpy as np
from misifu import MISIFU, Strings, _misifu

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--n", type=int, default=1_000_000)
ap.add_argument("--threads", type=int, default=16)
a = ap.parse_args()
N, NQ, K, TH = a.n, 1000, 10, a.threads
w = sorted(set(pathlib.Path("data/geonames/ascii.txt").read_bytes().split(b"\n")) - {b""})
p = np.random.default_rng(1).permutation(len(w))
X, Q = Strings([w[i] for i in p[:N]]), Strings([w[i] for i in p[N + NQ:N + 2 * NQ]])
kth = _misifu.knn_strings(X.blob, X.offsets, Q.blob, Q.offsets, K, TH)[1][:, K - 1:K]
out = dict(script="experiments/strings_stages.py", date=time.strftime("%Y-%m-%d"),
           machine=platform.platform(), threads=TH, n=N, load=os.getloadavg(), rows=[])


def med(f):
    r = [(time.perf_counter(), f(), time.perf_counter()) for _ in range(3)]
    return r[0][1], float(np.median([c - b for b, _, c in r])) * 1e6 / NQ


for m, inner in ((1000, "brute"), (4000, "brute"), (16000, "brute"), (16000, "graft"),
                 (50000, "graft"), (100000, "graft")):
    t = time.perf_counter()
    ix = MISIFU(alpha=m / N, k_b=32, seed=1, inner=inner, n_threads=TH).fit(X)
    build = time.perf_counter() - t
    L = np.asarray(ix.list_lengths()).astype(np.int64)
    (terms, _), t_in = med(lambda: ix.inner.search(Q, 32))
    terms = np.ascontiguousarray(terms, np.uint32)
    post = L[terms].sum(1)
    for C in (500, 1000, 2000, 5000, 10000, 20000):
        r = dict(m=m, inner=inner, build_seconds=build, k_s=32, C=C,
                 postings_mean=float(post.mean()), postings_p50=float(np.median(post)),
                 postings_p99=float(np.percentile(post, 99)),
                 hub_factor=float(post.mean() / (32 * 32 * N / m)), us_inner=t_in)
        for name, f in (("dense", lambda: ix._inv.batch_merge(terms, C, "idf", TH, 0, None)),
                        ("radix", lambda: ix._inv.batch_merge_radix(terms, C, "idf", TH, 0))):
            (flat, off), tm = med(f)
            (_, d), tv = med(lambda: ix._verify(Q, flat, off, K))
            r[name] = dict(us_merge=tm, us_verify=tv, qps=1e6 / (t_in + tm + tv),
                           recall=float((d <= kth).mean()))
        out["rows"].append(r)
        print(m, inner, f"build {build:.0f}s C {C} post {post.mean():.0f} (h {r['hub_factor']:.1f}) inner {t_in:.0f}us",
              {k: {a: round(b, 4) if a == "recall" else round(b) for a, b in r[k].items()} for k in ("dense", "radix")}, flush=True)
    pathlib.Path(a.out).write_text(json.dumps(out, indent=1))
