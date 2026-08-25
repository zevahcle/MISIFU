"""Deep (fixed-C) vs wide (adaptive) comparison in distance evaluations.

Usage: python experiments/run_wide.py --data data/<dataset>.hdf5 [--normalize] ...
"""
import argparse
import json
import pathlib

import h5py
import numpy as np

from misifu import MISIFU, wide_query


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--normalize", action="store_true")
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--k-b", type=int, default=32)
    ap.add_argument("--k-s", type=int, default=64)
    ap.add_argument("--nq", type=int, default=500)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--scoring", default="idf")
    ap.add_argument("--C", type=int, nargs="+",
                    default=[200, 500, 1000, 2000, 5000, 10000])
    ap.add_argument("--patience", type=int, nargs="+", default=[2, 3, 5])
    ap.add_argument("--batch", type=int, default=100)
    args = ap.parse_args()

    with h5py.File(args.data, "r") as f:
        X = np.ascontiguousarray(f["train"], dtype=np.float32)
        Q = np.ascontiguousarray(f["test"][: args.nq], dtype=np.float32)
        gt = np.asarray(f["neighbors"][: args.nq, : args.k])
    if args.normalize:
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    tag = pathlib.Path(args.data).stem.split("-")[0]

    idx = MISIFU(alpha=args.alpha, k_b=args.k_b, seed=args.seed,
                 inner="graft").fit(X)
    rows = []

    # --- deep baseline: verify top-C of the score ranking, evals = C ---
    C_max = max(args.C)
    hits = {C: 0 for C in args.C}
    for qi in range(args.nq):
        q = Q[qi]
        terms, _ = idx.inner.search(q.reshape(1, -1), args.k_s)
        cand, _ = idx._inv.merge(np.ascontiguousarray(terms[0], np.uint32),
                                 C_max, args.scoring)
        d = ((X[cand] - q.reshape(1, -1)) ** 2).sum(axis=1)
        for C in args.C:
            sel = np.argsort(d[:C], kind="stable")[: args.k]
            hits[C] += len(np.intersect1d(cand[sel], gt[qi]))
    for C in args.C:
        r = hits[C] / float(args.nq * args.k)
        rows.append(dict(mode="deep", C=C, recall=round(r, 4),
                         evals_mean=C, evals_p50=C, evals_p95=C))
        print(f"deep  C={C:6d}                recall@{args.k}={r:.3f}  evals={C}")

    # --- wide: adaptive, per-query budget ---
    for pat in args.patience:
        hits_w, evals = 0, []
        for qi in range(args.nq):
            ids, _, ne, _ = wide_query(idx, Q[qi], k=args.k, k_s=args.k_s,
                                       batch=args.batch, patience=pat,
                                       scoring=args.scoring)
            hits_w += len(np.intersect1d(ids, gt[qi]))
            evals.append(ne)
        e = np.asarray(evals, dtype=float)
        r = hits_w / float(args.nq * args.k)
        rows.append(dict(mode="wide", patience=pat, batch=args.batch,
                         recall=round(r, 4), evals_mean=round(e.mean(), 1),
                         evals_p50=float(np.percentile(e, 50)),
                         evals_p95=float(np.percentile(e, 95)),
                         evals_max=float(e.max())))
        print(f"wide  patience={pat} batch={args.batch:4d}  "
              f"recall@{args.k}={r:.3f}  evals mean={e.mean():.0f} "
              f"p50={np.percentile(e, 50):.0f} p95={np.percentile(e, 95):.0f} "
              f"max={e.max():.0f}")

    out = pathlib.Path("experiments/results")
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"wide-{tag}-a{args.alpha}-kb{args.k_b}-ks{args.k_s}.json"
    path.write_text(json.dumps(dict(vars(args), data=str(args.data), rows=rows),
                               indent=2))
    print("saved", path)


if __name__ == "__main__":
    main()
