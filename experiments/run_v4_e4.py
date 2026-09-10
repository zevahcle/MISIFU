"""Nested scaling with seeds (two-socket server).

Phase A: deep-1M (prefix of deep-10M), 5 seeds, kb=64 alpha=2%,
         ks in {64,128} x C in {1k,2k,5k,10k,20k}. Exact GT computed once
         (blocked GEMM) and cached.
Phase B: deep-10M, same grid, 5 seeds.
Phase C: dial tests at 10M, seed 1: alpha in {0.01,0.04,0.08} at kb=64;
         kb in {16,32,128} at alpha=0.02 (the (0.02,64) cell comes from B);
         ks=64, C in {2k,5k,10k,20k}.

One manifest per (scale, config, seed) with the sweep in results.rows.
The 100M seed-1 point comes from the V-E5 artifact; further 100M seeds are
scheduled separately.

Usage: python experiments/run_v4_e4.py \
    --x10 /mnt/claude/data/deep-10M.X.npy --q /mnt/claude/data/deep-10M.Q.npy \
    --gold10 /mnt/claude/data/deep-10M.gold.npy \
    --cache /mnt/claude/graft-work/v4-artifacts [--smoke]
"""
import argparse
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from manifest import write_manifest  # noqa: E402


def exact_gt_1m(X1, Q, cache, k=100):
    p = pathlib.Path(cache) / "deep-1M.gold.npy"
    if p.exists():
        return np.load(p)
    print("computing exact GT for the 1M prefix...", flush=True)
    t0 = time.perf_counter()
    qn = (Q ** 2).sum(1)[:, None]
    ids = np.empty((len(Q), k), np.int32)
    B = 250_000
    best_d = np.full((len(Q), k), np.inf, np.float32)
    best_i = np.zeros((len(Q), k), np.int32)
    for s in range(0, len(X1), B):
        Xb = np.ascontiguousarray(X1[s:s + B])
        d = qn + (Xb ** 2).sum(1)[None, :] - 2.0 * (Q @ Xb.T)
        sel = np.argpartition(d, k, axis=1)[:, :k]
        dd = np.take_along_axis(d, sel, 1)
        cd = np.concatenate([best_d, dd], axis=1)
        ci = np.concatenate([best_i, sel + s], axis=1)
        keep = np.argpartition(cd, k, axis=1)[:, :k]
        best_d = np.take_along_axis(cd, keep, 1)
        best_i = np.take_along_axis(ci, keep, 1)
    order = np.argsort(best_d, axis=1)
    ids = np.take_along_axis(best_i, order, 1)
    np.save(p, ids)
    print(f"GT done in {time.perf_counter() - t0:.0f}s -> {p}", flush=True)
    return ids


def run_arm(X, Q, gt, tag, n, alpha, kb, seeds, ks_list, C_list, host):
    from misifu import MISIFU, recall
    for seed in seeds:
        t0 = time.perf_counter()
        idx = MISIFU(alpha=alpha, k_b=kb, seed=seed, inner="graft").fit(X)
        build_s = time.perf_counter() - t0
        rows = []
        for ks in ks_list:
            for C in C_list:
                t = time.perf_counter()
                ids, _ = idx.batch_query(Q, k=10, k_s=ks, C=C, scoring="idf")
                dt = time.perf_counter() - t
                rows.append(dict(k_s=ks, C=C,
                                 recall=round(recall(ids, gt), 4),
                                 qps=round(len(Q) / dt, 1)))
        write_manifest(
            f"v4-e4-{tag}-a{alpha}-kb{kb}-s{seed}",
            system={"name": "misi"},
            dataset={"name": "deep", "n": int(n), "d": 96, "metric": "l2",
                     "subset_rule": "prefix"},
            queries={"count": len(Q), "source": "deep1b-queries",
                     "gt": "exact"},
            config={"alpha": alpha, "k_b": kb, "inner": "graft",
                    "scoring": "idf", "coverage_iters": 0, "threads": "all"},
            results={"build_s": round(build_s, 1), "rows": rows},
            hardware={"host": host}, seed=seed)
        print(f"{tag} a{alpha} kb{kb} s{seed}: build {build_s:.0f}s, "
              f"{len(rows)} points", flush=True)
        del idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--x10", required=True)
    ap.add_argument("--q", required=True)
    ap.add_argument("--gold10", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--host", default="d0")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    X10 = np.load(args.x10, mmap_mode="r")
    Q = np.ascontiguousarray(np.load(args.q), dtype=np.float32)
    gt10 = np.load(args.gold10)[:, :10]
    X1 = X10[:1_000_000]
    gt1 = exact_gt_1m(np.ascontiguousarray(X1, np.float32), Q,
                      args.cache)[:, :10]

    ks_list, C_list = [64, 128], [1000, 2000, 5000, 10000, 20000]
    seeds = args.seeds[:1] if args.smoke else args.seeds
    if args.smoke:
        ks_list, C_list = [64], [2000]

    # Phase A: 1M nested prefix
    run_arm(np.ascontiguousarray(X1, np.float32), Q, gt1, "deep1M",
            1_000_000, 0.02, 64, seeds, ks_list, C_list, args.host)
    if args.smoke:
        return
    # Phase B: 10M
    X10c = np.ascontiguousarray(X10, np.float32)
    run_arm(X10c, Q, gt10, "deep10M", 10_000_000, 0.02, 64, seeds,
            ks_list, C_list, args.host)
    if args.smoke:
        return
    # Phase C: dial tests at 10M, seed 1
    for alpha in (0.01, 0.04, 0.08):
        run_arm(X10c, Q, gt10, "deep10M", 10_000_000, alpha, 64, [1],
                [64], [2000, 5000, 10000, 20000], args.host)
    for kb in (16, 32, 128):
        run_arm(X10c, Q, gt10, "deep10M", 10_000_000, 0.02, kb, [1],
                [64], [2000, 5000, 10000, 20000], args.host)


if __name__ == "__main__":
    main()
