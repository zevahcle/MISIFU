"""Tie test for the string path: does GRAFT's occlusion rule survive a distance
that ties heavily? (graft-ann docs/DESIGN-black-box-distance.md, 3.4 / test 4)

Data: /usr/share/dict/words (macOS, Webster's 2nd), unique lines, seeded split
into 100k objects and 1000 held-out queries. Edit distance over bytes.
Reports the degree distribution against the cap, thread determinism, recall
(tie-closed: a returned object counts when its distance is <= the true k-th),
and misi end to end with GRAFT and with the exact inner index.

  PYTHONPATH=<graft with StringIndex> .venv/bin/python experiments/strings_ties.py
"""
import hashlib, json, pathlib, platform, sys, time
import numpy as np
import graft
from misifu import MISIFU, Strings, _misifu

N, NQ, K, THREADS = 100_000, 1000, 10, 8
raw = pathlib.Path("/usr/share/dict/words").read_bytes()
words = sorted(set(raw.split()))
perm = np.random.default_rng(1).permutation(len(words))
X = Strings([words[i] for i in perm[:N]])
Q = Strings([words[i] for i in perm[N:N + NQ]])
t = time.time()
gi, gd = _misifu.knn_strings(X.blob, X.offsets, Q.blob, Q.offsets, 1000, THREADS)
t_gt = time.time() - t
kth = gd[:, K - 1:K]
shell = (gd == kth).sum(1)          # objects tied at the k-th distance (floor: 1000 kept)


def score(ids, d):
    return dict(tie_closed=float((d <= kth).mean()),
                by_id=float(np.mean([len(np.intersect1d(a, b)) / K
                                     for a, b in zip(ids, gi[:, :K])])))


out = dict(script="experiments/strings_ties.py", date=time.strftime("%Y-%m-%d"),
           data=dict(source="/usr/share/dict/words", sha256=hashlib.sha256(raw).hexdigest(),
                     n=N, nq=NQ, split_seed=1, mean_len=float(np.diff(X.offsets).mean()),
                     max_len=int(np.diff(X.offsets).max())),
           machine=platform.platform(), threads=THREADS, brute_seconds=t_gt,
           ties=dict(kth_distance_hist={int(v): int(c) for v, c in
                                        zip(*np.unique(kth, return_counts=True))},
                     tied_at_kth_median=float(np.median(shell)),
                     tied_at_kth_p90=float(np.percentile(shell, 90))),
           graft=[], misi=[])
print(json.dumps(out["ties"]), f"brute {t_gt:.1f}s", flush=True)
for alpha, cap in ((1.0, 64), (1.0, 128), (1.2, 64)):
    p = dict(T=16, harvest=400, harvest_cap=cap, alpha=alpha, seed=1)
    t = time.time()
    g = graft.build((X.blob, X.offsets), metric="levenshtein", threads=THREADS, **p)
    sec = time.time() - t
    deg = np.asarray(g.degrees)
    row = dict(p, seconds=sec, n_dist_per_object=g.n_dist_build / N, hash=g.graph_hash,
               degree=dict(mean=float(deg.mean()), p50=float(np.median(deg)),
                           p99=float(np.percentile(deg, 99)), max=int(deg.max()),
                           at_or_above_cap=float((deg >= cap).mean())), search=[])
    if (alpha, cap) == (1.0, 64):
        row["same_hash_1_thread"] = graft.build((X.blob, X.offsets), metric="levenshtein",
                                                threads=1, **p).graph_hash == g.graph_hash
    for ef in (10, 32, 64, 128, 256, 512):
        ids, d, nd = g._search(Q.blob, Q.offsets, K, ef, THREADS)
        row["search"].append(dict(ef=ef, dist_per_query=nd / NQ, **score(ids, d)))
    out["graft"].append(row)
    print(json.dumps(row), flush=True)
for inner in ("brute", "graft"):
    t = time.time()
    ix = MISIFU(alpha=0.02, k_b=32, seed=1, inner=inner, n_threads=THREADS).fit(X)
    sec = time.time() - t
    for ks, C in ((32, 1000), (64, 1000), (64, 5000), (128, 10000)):
        ids, d = ix.batch_query(Q, k=K, k_s=ks, C=C, scoring="idf")
        out["misi"].append(dict(inner=inner, alpha=0.02, k_b=32, k_s=ks, C=C,
                                build_seconds=sec, **score(ids, d)))
        print(json.dumps(out["misi"][-1]), flush=True)
dst = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else
                   "experiments/results/strings/ties-words100k.json")
dst.parent.mkdir(parents=True, exist_ok=True)
dst.write_text(json.dumps(out, indent=1))
