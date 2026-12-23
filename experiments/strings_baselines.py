"""Strings under the edit distance: misi against NAPP and metric graphs.

Data: one string per line; seeded split into n objects, NQ tuning queries and
NQ test queries (disjoint). For every system each build x dial is run on the
TUNING queries; for each recall target the fastest setting that reaches it there
is chosen, and only those settings are run on the TEST queries, in ROUNDS
interleaved rounds (median time). Recall@10 is tie-closed.

Two groups, because NMSLIB's edit distance is several times slower than ours:
  same code and kernel: misi (m = alpha n, GRAFT inside); napp-fixed-m = the
      same code with a fixed, small pivot set searched exhaustively, shared-
      neighbour counts or idf; graft = GRAFT on the whole database
  NMSLIB 2.1.2: its NAPP and HNSW, wall-clock only
Distances per query: exact for graft; for misi, inner search + C; for
napp-fixed-m, m + C. NMSLIB does not report them.

  .venv/bin/python experiments/strings_baselines.py OUT.json [--n N] [--threads T]
      [--group ours|nmslib|all] [--force]
Refuses to start on a busy machine (timings) unless --force.
"""
import argparse, hashlib, json, os, pathlib, platform, time
import numpy as np
import graft
from misifu import MISIFU, Strings, _misifu

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--file", default="data/geonames/ascii.txt")
ap.add_argument("--n", type=int, default=1_000_000)
ap.add_argument("--force", action="store_true")
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--group", choices=("all", "ours", "nmslib"), default="all")
args = ap.parse_args()
if args.group != "ours":
    import nmslib
N, NQ, K, TH, ROUNDS = args.n, 1000, 10, args.threads, 3
TARGETS = (0.95, 0.98, 0.99, 0.995, 0.998)
load0 = os.getloadavg()
if load0[0] > 3 and not args.force:
    raise SystemExit(f"machine busy, load {load0}; timings would be meaningless")

raw = pathlib.Path(args.file).read_bytes()
words = sorted(set(raw.split(b"\n")) - {b""})
perm = np.random.default_rng(1).permutation(len(words))
xs = [words[i] for i in perm[:N]]
X = Strings(xs)
qs = {s: [words[i] for i in perm[N + a * NQ:N + (a + 1) * NQ]]
      for a, s in enumerate(("tune", "test"))}
Q = {s: Strings(v) for s, v in qs.items()}
kth = {s: _misifu.knn_strings(X.blob, X.offsets, q.blob, q.offsets, K, TH)[1][:, K - 1:K]
       for s, q in Q.items()}


def kernel_ns():
    """ns per distance, one thread, exhaustive scan of 10^5 objects."""
    a, b = Strings(xs[:100_000]), Strings(qs["tune"][:100])
    t = time.perf_counter()
    _misifu.knn_strings(a.blob, a.offsets, b.blob, b.offsets, K, 1)
    ours = time.perf_counter() - t
    if args.group == "ours":
        return dict(misi=ours * 100)
    ix = nms("seq_search", {}, xs[:100_000])
    t = time.perf_counter()
    ix.knnQueryBatch([s.decode() for s in qs["tune"][:100]], k=K, num_threads=1)
    return dict(misi=ours * 100, nmslib=(time.perf_counter() - t) * 100)


def nms(method, params, data):
    ix = nmslib.init(method=method, space="leven", dtype=nmslib.DistType.INT,
                     data_type=nmslib.DataType.OBJECT_AS_STRING)
    ix.addDataPointBatch([s.decode() for s in data])
    ix.createIndex(params)
    return ix


class Misi:
    def __init__(s, inner, **p):
        s.ix, s.inner = MISIFU(inner=inner, seed=1, n_threads=TH, **p).fit(X), inner

    def run(s, split, k_s, C, scoring):
        return s.ix.batch_query(Q[split], k=K, k_s=k_s, C=C, scoring=scoring)[1]

    def ndist(s, split, k_s, C, scoring):
        q = Q[split]
        if s.inner == "brute":
            return len(s.ix.sample_idx) + C
        g = s.ix.inner._idx
        return g._search(q.blob, q.offsets, k_s, max(64, 4 * k_s), TH)[2] / NQ + C


class Graft:
    def __init__(s, **p):
        s.ix = graft.build((X.blob, X.offsets), metric="levenshtein", threads=TH, **p)

    def run(s, split, ef):
        r = s.ix._search(Q[split].blob, Q[split].offsets, K, ef, TH)
        s.nd = r[2] / NQ
        return r[1]

    def ndist(s, split, ef):
        s.run(split, ef)
        return s.nd


class Nms:
    def __init__(s, method, dial, **p):
        s.dial, s.ix = dial, nms(method, dict(p, indexThreadQty=TH), xs)
        s.q = {a: [v.decode() for v in b] for a, b in qs.items()}

    def run(s, split, value):
        s.ix.setQueryTimeParams({s.dial: value})
        d = np.full((NQ, K), np.inf)
        for i, (_, r) in enumerate(s.ix.knnQueryBatch(s.q[split], k=K, num_threads=TH)):
            d[i, :len(r)] = r
        return d

    def ndist(s, split, value):
        return None


def vote(scorings, Cs):
    return [dict(k_s=k, C=C, scoring=w) for w in scorings for k in (32, 64, 128) for C in Cs]


CS = (500, 1000, 2000, 5000, 10000, 20000, 50000)
SYSTEMS = [
    ("misi", Misi, dict(inner="graft", alpha=.02, k_b=32), vote(("idf",), CS)),
    ("misi", Misi, dict(inner="graft", alpha=.05, k_b=32), vote(("idf",), CS)),
    *[("napp-fixed-m", Misi, dict(inner="brute", alpha=m / N, k_b=32), vote(("count", "idf"), CS))
      for m in (1000, 4000)],
    ("graft", Graft, dict(T=16, harvest=400, harvest_cap=64, alpha=1.0, seed=1),
     [dict(ef=e) for e in (10, 16, 32, 64, 128, 256, 512)]),
    *[("nmslib-napp", Nms, dict(method="napp", dial="numPivotSearch", numPivot=m, numPivotIndex=32),
       [dict(value=v) for v in (12, 10, 8, 6, 5, 4, 3, 2)]) for m in (1000, 4000)],
    *[("nmslib-hnsw", Nms, dict(method="hnsw", dial="efSearch", M=M, efConstruction=200, post=0),
       [dict(value=e) for e in (10, 16, 32, 64, 128, 256, 512)]) for M in (16, 32)],
]
SYSTEMS = [s for s in SYSTEMS if args.group in ("all", "nmslib" if s[1] is Nms else "ours")]
out = dict(script="experiments/strings_baselines.py", date=time.strftime("%Y-%m-%d"),
           machine=platform.platform(), threads=TH, group=args.group, load_at_start=load0, forced=args.force,
           data=dict(source=args.file, sha256=hashlib.sha256(raw).hexdigest(), n=N,
                     tune=NQ, test=NQ, split_seed=1),
           kernel_ns=kernel_ns(), systems=[], test=[])
print("kernel ns", out["kernel_ns"], flush=True)


def save():
    p = pathlib.Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))


def timed(o, split, dial):
    t = time.perf_counter()
    d = o.run(split, **dial)
    return time.perf_counter() - t, float((d <= kth[split]).mean())


objs = []
for name, cls, bp, dials in SYSTEMS:
    t = time.perf_counter()
    o = cls(**bp)
    row = dict(system=name, build=bp, build_seconds=time.perf_counter() - t,
               load=os.getloadavg()[0], tune=[])
    for dial in dials:
        s, r = timed(o, "tune", dial)
        row["tune"].append(dict(dial=dial, seconds=s, recall=r))
    objs.append(o)
    out["systems"].append(row)
    print(name, bp, f"build {row['build_seconds']:.1f}s", "best tuning recall",
          max(r["recall"] for r in row["tune"]), flush=True)
    save()

picks = []
for name in dict.fromkeys(s[0] for s in SYSTEMS):
    for T in TARGETS:
        c = [(r["seconds"], i, j) for i, s in enumerate(out["systems"]) if s["system"] == name
             for j, r in enumerate(s["tune"]) if r["recall"] >= T]
        if c:
            picks.append((name, T, *min(c)[1:]))
times = {p: [] for p in picks}
rec = {}
for _ in range(ROUNDS):
    for p in picks:
        s, rec[p] = timed(objs[p[2]], "test", out["systems"][p[2]]["tune"][p[3]]["dial"])
        times[p].append(s)
for p in picks:
    b, dial = out["systems"][p[2]], out["systems"][p[2]]["tune"][p[3]]["dial"]
    nd = objs[p[2]].ndist("test", **dial)
    out["test"].append(dict(system=p[0], target=p[1], build=b["build"], build_seconds=b["build_seconds"],
                            dial=dial, recall=rec[p], qps=NQ / float(np.median(times[p])),
                            seconds=times[p], dist_per_query=None if nd is None else float(nd)))
    r = out["test"][-1]
    print(f"{p[0]:13s} >={p[1]:<5} test {r['recall']:.4f} {r['qps']:8.0f} qps  "
          f"dist/q {r['dist_per_query']}  build {r['build_seconds']:.0f}s  {dial}", flush=True)
out["load_at_end"] = os.getloadavg()
save()
