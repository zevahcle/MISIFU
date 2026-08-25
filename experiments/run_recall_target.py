"""Cost of a recall *target* below the ceiling: which dial buys the speedup?

The two query-time dials act on different halves of the cost. C is the
verification budget and touches only stage (c); k_s selects how many posting
lists are merged and drives stage (b), which the anatomy table shows is
75-93% of query time. This sweep separates them so an application that needs,
say, 0.90 recall can be priced properly.

Usage: python experiments/run_recall_target.py --data data/<d>.hdf5 \
         [--normalize] --alpha A --k-b K --k-s 16 32 64 --C 500 1000 5000 \
         [--max-rank 0 32] --tag <name>
"""
import argparse
import json
import pathlib
import time

import h5py
import numpy as np

from misifu import MISIFU, recall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--normalize", action="store_true")
    ap.add_argument("--alpha", type=float, default=0.02)
    ap.add_argument("--k-b", type=int, default=64)
    ap.add_argument("--k-s", type=int, nargs="+", default=[16, 32, 64])
    ap.add_argument("--C", type=int, nargs="+", default=[500, 1000, 2000, 5000])
    ap.add_argument("--max-rank", type=int, nargs="+", default=[0])
    ap.add_argument("--scoring", default="count")
    ap.add_argument("--nq", type=int, default=10000)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    with h5py.File(args.data, "r") as f:
        X = np.ascontiguousarray(f["train"], dtype=np.float32)
        Q = np.ascontiguousarray(f["test"][: args.nq], dtype=np.float32)
        gt = np.asarray(f["neighbors"][: args.nq, : args.k])
    if args.normalize:
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    tag = args.tag or pathlib.Path(args.data).stem.split("-")[0]

    idx = MISIFU(alpha=args.alpha, k_b=args.k_b, seed=args.seed, inner="graft")
    t0 = time.perf_counter()
    idx.fit(X)
    build_s = time.perf_counter() - t0
    print(f"build {build_s:.1f}s  n={X.shape[0]}  m={len(idx.sample_idx)}  "
          f"rho={idx.rho:.0f}")

    rows = []
    for mr in args.max_rank:
        for k_s in args.k_s:
            for C in args.C:
                idx.batch_query(Q[:100], k=args.k, k_s=k_s, C=C,
                                scoring=args.scoring, max_rank=mr)  # warm
                t0 = time.perf_counter()
                ids, _ = idx.batch_query(Q, k=args.k, k_s=k_s, C=C,
                                         scoring=args.scoring, max_rank=mr)
                dt = time.perf_counter() - t0
                r = recall(ids, gt)
                rows.append(dict(k_s=k_s, C=C, max_rank=mr,
                                 scoring=args.scoring, recall=round(r, 4),
                                 qps=round(args.nq / dt, 1),
                                 ms_per_query=round(dt / args.nq * 1e3, 3)))
                print(f"k_s={k_s:3d} C={C:6d} max_rank={mr:3d}  "
                      f"recall@{args.k}={r:.4f}  {args.nq/dt:8,.0f} qps  "
                      f"({dt/args.nq*1e3:.3f} ms/q)")

    out = pathlib.Path("experiments/results")
    path = out / f"recall-target-{tag}-a{args.alpha}-kb{args.k_b}.json"
    path.write_text(json.dumps(dict(vars(args), n=int(X.shape[0]),
                                    build_s=round(build_s, 1), rows=rows),
                               indent=2))
    print("saved", path)


if __name__ == "__main__":
    main()
