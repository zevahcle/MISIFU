"""Baseline: GRAFT built on the full deep-* dataset (.npy) — build time + QPS.

Companion to run_graft_baseline.py (HDF5) for the scale runs. Two arms matter
at scale, per GRAFT's own guidance: a fixed harvest budget (the configuration
its headline tables use at 1e7 and below) and "ef_h high, patience on" (its
recommended large-scale default, which is what a practitioner would deploy).

Usage: python experiments/run_graft_deep.py --x deep-10M.X.npy \
         --q deep-10M.Q.npy --gold deep-10M.gold.npy \
         --T 16 --harvest 400 --patience 0 --ef 20 50 100 200 400 800 \
         --tag deep-10M-fixed
"""
import argparse
import json
import pathlib
import time

import graft
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", required=True)
    ap.add_argument("--q", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--T", type=int, default=16)
    ap.add_argument("--harvest", type=int, default=400)
    ap.add_argument("--harvest-cap", type=int, default=64)
    ap.add_argument("--patience", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--ef", type=int, nargs="+",
                    default=[20, 50, 100, 200, 400, 800])
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    X = np.ascontiguousarray(np.load(args.x, mmap_mode="r"), dtype=np.float32)
    Q = np.ascontiguousarray(np.load(args.q), dtype=np.float32)
    gt = np.asarray(np.load(args.gold))[:, : args.k]
    nq = Q.shape[0]
    print(f"{args.tag}: n={X.shape[0]:,} d={X.shape[1]} nq={nq}  "
          f"T={args.T} harvest={args.harvest} patience={args.patience}",
          flush=True)

    t0 = time.perf_counter()
    g = graft.build(X, metric="l2", T=args.T, harvest=args.harvest,
                    harvest_cap=args.harvest_cap, patience=args.patience,
                    seed=args.seed, threads=args.threads)
    build_s = time.perf_counter() - t0
    print(f"BUILD {build_s:.1f}s  ({build_s/60:.1f} min)", flush=True)

    rows = []
    for ef in args.ef:
        g.search(Q[:100], args.k, ef=ef)                      # warm
        t0 = time.perf_counter()
        ids, _ = g.search(Q, args.k, ef=ef)
        dt = time.perf_counter() - t0
        hits = sum(len(np.intersect1d(ids[i], gt[i])) for i in range(nq))
        r = hits / float(nq * args.k)
        rows.append(dict(ef=ef, recall=round(r, 4), qps=round(nq / dt, 1),
                         ms_per_query=round(dt / nq * 1e3, 3)))
        print(f"ef={ef:4d}  recall@{args.k}={r:.4f}  {nq/dt:,.0f} qps "
              f"({dt/nq*1e3:.3f} ms/q)", flush=True)

    out = pathlib.Path("experiments/results")
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"graftfull-{args.tag}.json"
    path.write_text(json.dumps(dict(vars(args), n=int(X.shape[0]),
                                    build_s=round(build_s, 1), rows=rows),
                               indent=2))
    print("saved", path, flush=True)


if __name__ == "__main__":
    main()
