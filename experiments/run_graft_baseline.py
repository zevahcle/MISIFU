"""Baseline: GRAFT built directly on the full dataset — build time + QPS/recall.

Usage: python experiments/run_graft_baseline.py --data data/<dataset>.hdf5 [--normalize]
"""
import argparse
import json
import pathlib
import time

import graft
import h5py
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--normalize", action="store_true")
    ap.add_argument("--nq", type=int, default=10000)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--ef", type=int, nargs="+", default=[20, 50, 100, 200, 400, 800])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    with h5py.File(args.data, "r") as f:
        X = np.ascontiguousarray(f["train"], dtype=np.float32)
        Q = np.ascontiguousarray(f["test"][: args.nq], dtype=np.float32)
        gt = np.asarray(f["neighbors"][: args.nq, : args.k])
    if args.normalize:
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    tag = pathlib.Path(args.data).stem.split("-")[0]

    t0 = time.perf_counter()
    g = graft.build(X, metric="l2", seed=args.seed)
    build_s = time.perf_counter() - t0
    print(f"graft-full build: {build_s:.1f}s  n={X.shape[0]}")

    rows = []
    for ef in args.ef:
        t0 = time.perf_counter()
        ids, _ = g.search(Q, args.k, ef=ef)
        dt = time.perf_counter() - t0
        hits = sum(len(np.intersect1d(ids[i], gt[i])) for i in range(args.nq))
        r = hits / float(args.nq * args.k)
        qps = args.nq / dt
        rows.append(dict(ef=ef, recall=round(r, 4), qps=round(qps, 1),
                         ms_per_query=round(dt / args.nq * 1e3, 3)))
        print(f"ef={ef:4d}  recall@{args.k}={r:.3f}  {qps:,.0f} qps "
              f"({dt/args.nq*1e3:.2f} ms/q, batch, all threads)")

    out = pathlib.Path("experiments/results")
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"graftfull-{tag}.json"
    path.write_text(json.dumps(dict(vars(args), data=str(args.data),
                                    n=int(X.shape[0]), build_s=round(build_s, 1),
                                    rows=rows), indent=2))
    print("saved", path)


if __name__ == "__main__":
    main()
