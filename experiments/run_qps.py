"""End-to-end batched QPS at chosen operating points (all threads), vs GRAFT-full.

Usage: python experiments/run_qps.py --data data/<d>.hdf5 [--normalize] \
         --alpha A --k-b K --points "k_s:C:scoring" ...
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
    ap.add_argument("--nq", type=int, default=10000)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--points", nargs="+", required=True,
                    help="operating points as k_s:C:scoring")
    args = ap.parse_args()

    with h5py.File(args.data, "r") as f:
        X = np.ascontiguousarray(f["train"], dtype=np.float32)
        Q = np.ascontiguousarray(f["test"][: args.nq], dtype=np.float32)
        gt = np.asarray(f["neighbors"][: args.nq, : args.k])
    if args.normalize:
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    tag = pathlib.Path(args.data).stem.split("-")[0]

    idx = MISIFU(alpha=args.alpha, k_b=args.k_b, seed=args.seed, inner="graft")
    t0 = time.perf_counter()
    idx.fit(X)
    build_s = time.perf_counter() - t0
    print(f"build {build_s:.1f}s  n={X.shape[0]} m={len(idx.sample_idx)}")

    rows = []
    for pt in args.points:
        k_s, C, scoring = pt.split(":")
        k_s, C = int(k_s), int(C)
        idx.batch_query(Q[:100], k=args.k, k_s=k_s, C=C, scoring=scoring)  # warm
        t0 = time.perf_counter()
        ids, _ = idx.batch_query(Q, k=args.k, k_s=k_s, C=C, scoring=scoring)
        dt = time.perf_counter() - t0
        r = recall(ids, gt)
        qps = args.nq / dt
        rows.append(dict(k_s=k_s, C=C, scoring=scoring, recall=round(r, 4),
                         qps=round(qps, 1), ms_per_query=round(dt/args.nq*1e3, 3)))
        print(f"k_s={k_s:3d} C={C:6d} {scoring:5s}  recall@{args.k}={r:.3f}  "
              f"{qps:,.0f} qps ({dt/args.nq*1e3:.2f} ms/q, all threads)")

    out = pathlib.Path("experiments/results")
    path = out / f"qps-{tag}-a{args.alpha}-kb{args.k_b}.json"
    path.write_text(json.dumps(dict(vars(args), n=int(X.shape[0]),
                                    build_s=round(build_s, 1), rows=rows), indent=2))
    print("saved", path)


if __name__ == "__main__":
    main()
