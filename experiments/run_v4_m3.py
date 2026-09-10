"""Evidence placement and posting-list redundancy (Apple M5 laptop).

Evidence placement: from one full k_b=64 build, derive four arms that
read comparable posting volumes but place evidence differently:
  native-k  : signatures[:, :k]        -- the k NEAREST slots (radius ~k/64 rho)
  thinned-k : random k of the 64 slots -- SPARSE evidence at the FULL radius
for k in {16, 32}. All arms share the query terms (same sample, same inner
search at k_s=64) and the C sweep. Output per arm: recall@10, exact mean
postings read per query, qps. The two-dial story predicts native >= thinned
at equal postings; thinned above native refutes evidence-placement
optimality.

Redundancy diagnostic: r = 1 - |union of the k_s lists| / sum |lists|
over real queries -- the ceiling on any aggregation/dedup speedup.

Usage: python experiments/run_v4_m3.py --data data/sift-128-euclidean.hdf5
       [--normalize] [--seeds 1 2] [--nq 10000]
"""
import argparse
import pathlib
import sys
import time

import h5py
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from manifest import write_manifest  # noqa: E402


def sweep(inv, X, Q, gt, terms, C_list, tag):
    from misifu import _misifu, recall
    ll = np.asarray(inv.list_lengths(), dtype=np.int64)
    postings = float(ll[terms].sum(axis=1).mean())
    rows = []
    for C in C_list:
        t0 = time.perf_counter()
        flat, off = inv.batch_merge(terms, C, "idf", 0)
        ids, _ = _misifu.verify_topk(X, Q, flat, off, 10, 0)
        dt = time.perf_counter() - t0
        rows.append(dict(C=C, recall=round(recall(ids, gt), 4),
                         qps=round(len(Q) / dt, 1)))
    print(f"  {tag}: postings/q={postings:,.0f}  " +
          "  ".join(f"C{r['C']}:{r['recall']:.4f}" for r in rows), flush=True)
    return dict(arm=tag, postings_per_query=round(postings, 1), rows=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--normalize", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--nq", type=int, default=10000)
    ap.add_argument("--diag-nq", type=int, default=1000, dest="diag_nq")
    args = ap.parse_args()

    from misifu import MISIFU, _misifu

    with h5py.File(args.data, "r") as f:
        X = np.ascontiguousarray(f["train"], dtype=np.float32)
        Q = np.ascontiguousarray(f["test"][: args.nq], dtype=np.float32)
        gt = np.asarray(f["neighbors"][: args.nq, :10])
    if args.normalize:
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    ds = pathlib.Path(args.data).stem.split("-")[0]
    n, m_frac, KB = X.shape[0], 0.02, 64
    C_list = [1000, 2000, 5000, 10000, 20000]
    print(f"{ds}: n={n:,} nq={len(Q)}", flush=True)

    for seed in args.seeds:
        print(f"seed {seed}: full build kb=64...", flush=True)
        idx = MISIFU(alpha=m_frac, k_b=KB, seed=seed, inner="graft").fit(X)
        sig = np.ascontiguousarray(idx.signatures, dtype=np.uint32)
        m = len(idx.sample_idx)
        terms, _ = idx.inner.search(Q, KB)          # k_s = 64 for every arm
        terms = np.ascontiguousarray(terms, np.uint32)
        arms = []

        # full-64 reference
        arms.append(sweep(idx._inv, X, Q, gt, terms, C_list, "full-64"))

        rng = np.random.default_rng(1000 + seed)
        for k in (32, 16):
            # native-k: the k nearest slots
            inv = _misifu.InvertedIndex()
            inv.build(np.ascontiguousarray(sig[:, :k]), m)
            arms.append(sweep(inv, X, Q, gt, terms, C_list, f"native-{k}"))
            # thinned-k: random k of the 64 slots, original order kept
            pick = np.sort(rng.random((n, KB)).argsort(axis=1)[:, :k], axis=1)
            thin = np.ascontiguousarray(
                np.take_along_axis(sig, pick, axis=1))
            inv = _misifu.InvertedIndex()
            inv.build(thin, m)
            arms.append(sweep(inv, X, Q, gt, terms, C_list, f"thinned-{k}"))

        # M5 diagnostic on the full index (seed's own lists)
        r_vals = {}
        for ks in (32, 64):
            tot = uni = 0
            for qi in range(min(args.diag_nq, len(Q))):
                lists = [idx._inv.list_prefix(int(s), 2**31 - 1)
                         for s in terms[qi, :ks]]
                cat = np.concatenate(lists)
                tot += cat.size
                uni += np.unique(cat).size
            r_vals[ks] = round(1.0 - uni / tot, 4)
        print(f"  redundancy r: {r_vals}", flush=True)

        write_manifest(
            f"v4-m3-{ds}-s{seed}",
            system={"name": "misi"},
            dataset={"name": ds, "n": int(n), "d": int(X.shape[1]),
                     "metric": "cosine" if args.normalize else "l2"},
            queries={"count": len(Q), "source": "hdf5-test", "gt": "hdf5"},
            config={"alpha": m_frac, "k_b_full": KB, "k_s": KB,
                    "scoring": "idf", "arms": "full/native/thinned x {32,16}",
                    "note": "M3 evidence placement + M5 redundancy diagnostic"},
            results={"arms": arms, "redundancy_r": r_vals}, seed=seed)
    print("done", flush=True)


if __name__ == "__main__":
    main()
