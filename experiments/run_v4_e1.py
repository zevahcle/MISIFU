"""NAPP, hnswlib and MISIFU grids at 10^6 objects, with seeds.

One protocol for all systems: full 10k standard test queries, recall@10 vs
provided GT, batch queries with all threads, 3 interleaved timing
repetitions per operating point (median qps reported; range recorded), one
manifest per (system, dataset, build-config, seed) with the full sweep in
`results.rows`.

Usage:
  python experiments/run_v4_e1.py --data data/sift-128-euclidean.hdf5 \
      --systems misi hnswlib napp [--seeds 1 2 3 4 5] [--smoke]
  python experiments/run_v4_e1.py --data data/glove-200-angular.hdf5 \
      --normalize --systems misi hnswlib napp
"""
import argparse
import os
import pathlib
import sys
import time

import h5py
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from manifest import write_manifest  # noqa: E402


# ------------------------------------------------------------------ protocol

def load(path, normalize, nq):
    with h5py.File(path, "r") as f:
        X = np.ascontiguousarray(f["train"], dtype=np.float32)
        Q = np.ascontiguousarray(f["test"][:nq], dtype=np.float32)
        gt = np.asarray(f["neighbors"][:nq, :10])
    if normalize:
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    return X, Q, gt


def recall10(ids, gt):
    return sum(len(np.intersect1d(p, g)) for p, g in zip(ids, gt)) \
        / float(gt.shape[0] * gt.shape[1])


def timed_sweep(points, run_point, reps=3):
    """points: list of config dicts. run_point(cfg) -> (ids, seconds).
    Interleaved reps; recall once, median qps over reps."""
    nq_qps = {}
    rec = {}
    for rep in range(reps):
        for i, cfg in enumerate(points):
            ids, dt = run_point(cfg)
            nq_qps.setdefault(i, []).append(len(ids) / dt)
            if rep == 0:
                rec[i] = ids
    rows = []
    for i, cfg in enumerate(points):
        qs = sorted(nq_qps[i])
        rows.append(dict(cfg, qps=round(qs[len(qs) // 2], 1),
                         qps_min=round(qs[0], 1), qps_max=round(qs[-1], 1)))
    return rows, rec


def cool(args):
    """Same rest before every build and every sweep (fanless laptop); returns
    the 1-minute load average just before the timed block, to spot other jobs."""
    if args.cooldown:
        time.sleep(args.cooldown)
    return round(os.getloadavg()[0], 2)


def reps_of(run, args):
    """run() -> (ids, seconds). A point slower than 60 s is timed once."""
    out, ids = [], None
    for _ in range(args.reps):
        ids, dt = run()
        out.append(len(ids) / dt)
        if dt > 60:
            break
    return ids, out


# ------------------------------------------------------------------- systems

def run_misi(X, Q, gt, ds, args):
    from misifu import MISIFU
    if "sift" in ds:
        ks_list, C_list = [8, 16, 32, 64], [500, 1000, 2000, 5000, 10000, 20000]
    else:
        ks_list, C_list = [16, 32, 64, 128], [1000, 2000, 5000, 10000, 20000, 50000]
    if args.smoke:
        ks_list, C_list = ks_list[:2], C_list[:2]
    ks_list, C_list = args.ks or ks_list, args.C or C_list
    points = [dict(k_s=k, C=C) for k in ks_list for C in C_list]

    for seed in args.seeds:
        idx = MISIFU(alpha=args.alpha, k_b=args.k_b, seed=seed, inner="graft",
                     n_threads=args.threads)
        rng = np.random.default_rng(seed)
        sample = None
        for cov in range(args.cov_iters + 1):
            load_b = cool(args)
            t0 = time.perf_counter()
            idx.fit(X, sample_idx=sample)
            build_s = time.perf_counter() - t0
            load_q = cool(args)

            def rp(cfg):
                t = time.perf_counter()
                ids, _ = idx.batch_query(Q, k=10, k_s=cfg["k_s"], C=cfg["C"],
                                         scoring="idf")
                return ids, time.perf_counter() - t
            rows, rec = timed_sweep(points, rp, args.reps)
            for i, r in enumerate(rows):
                r["recall"] = round(recall10(rec[i], gt), 4)
            ll = np.asarray(idx.list_lengths(), dtype=float)
            write_manifest(
                f"{args.prefix}-misi-{ds}-cov{cov}-s{seed}",
                system={"name": "misi"},
                dataset={"name": ds, "n": int(X.shape[0]), "d": int(X.shape[1]),
                         "metric": "cosine" if args.normalize else "l2"},
                queries={"count": len(Q), "source": "hdf5-test", "gt": "hdf5"},
                config={"alpha": args.alpha, "k_b": args.k_b, "inner": "graft",
                        "scoring": "idf", "coverage_iters": cov,
                        "delta": args.delta, "direction": "spread",
                        "reps": args.reps, "threads": args.threads or "all",
                        "cooldown_s": args.cooldown,
                        "load_before": [load_b, load_q]},
                results={"build_s": round(build_s, 1),
                         "cum_build_s": None,  # filled by reader: sum over cov
                         "skew_cv": round(float(ll.std() / ll.mean()), 3),
                         "rows": rows},
                seed=seed)
            print(f"misi {ds} cov{cov} s{seed}: build {build_s:.0f}s, "
                  f"{len(rows)} points", flush=True)
            if cov == args.cov_iters:
                break
            # spread re-sampling: retire hubs, promote members of idle lists
            m = len(idx.sample_idx)
            r = int(args.delta * m)
            # stable: numpy's default breaks ties differently per processor
            order = np.argsort(ll, kind="stable")
            idle, hubs = order[-r:], order[:r]
            keep = np.delete(np.asarray(idx.sample_idx), idle)
            chosen, new = set(keep.tolist()), []
            for s_pos in hubs:
                members = idx._inv.list_prefix(int(s_pos), 100000)
                cand = members[rng.integers(len(members))]
                tries = 0
                while int(cand) in chosen and tries < 10:
                    cand = members[rng.integers(len(members))]
                    tries += 1
                chosen.add(int(cand))
                new.append(int(cand))
            sample = np.concatenate([keep, np.asarray(new, dtype=np.uint64)])


def run_hnswlib(X, Q, gt, ds, args):
    import hnswlib
    space = "cosine" if args.normalize else "l2"
    efs = [10]
    while efs[-1] < 3000:
        efs.append(int(efs[-1] * 1.5) + 1)
    if args.smoke:
        efs = efs[:3]
    for M in ([16] if args.smoke else args.M):
        idx = hnswlib.Index(space=space, dim=X.shape[1])
        idx.init_index(max_elements=X.shape[0], ef_construction=200, M=M,
                       random_seed=100)
        nt = args.threads or -1
        load_b = cool(args)
        t0 = time.perf_counter()
        idx.add_items(X, num_threads=nt)
        build_s = time.perf_counter() - t0
        load_q = cool(args)
        rows, prev = [], -1.0
        for ef in efs:
            idx.set_ef(max(ef, 10))
            def one():
                t = time.perf_counter()
                ids, _ = idx.knn_query(Q, k=10, num_threads=nt)
                return ids, time.perf_counter() - t
            ids, qps_samples = reps_of(one, args)
            rec = recall10(ids, gt)
            qs = sorted(qps_samples)
            rows.append(dict(ef=ef, recall=round(rec, 4),
                             qps=round(qs[len(qs) // 2], 1),
                             qps_min=round(qs[0], 1), qps_max=round(qs[-1], 1)))
            print(f"hnswlib {ds} M{M} ef{ef}: r={rec:.4f} "
                  f"qps={qs[len(qs)//2]:.0f}", flush=True)
            if rec - prev < 0.0005 and rec > 0.5:      # E6 saturation rule
                break
            prev = rec
        write_manifest(
            f"{args.prefix}-hnswlib-{ds}-M{M}",
            system={"name": "hnswlib", "version": "0.8.0"},
            dataset={"name": ds, "n": int(X.shape[0]), "d": int(X.shape[1]),
                     "metric": space},
            queries={"count": len(Q), "source": "hdf5-test", "gt": "hdf5"},
            config={"M": M, "ef_construction": 200, "reps": args.reps,
                    "threads": args.threads or "all",
                    "cooldown_s": args.cooldown, "load_before": [load_b, load_q],
                    "saturation_rule": "dR<5e-4"},
            results={"build_s": round(build_s, 1), "rows": rows},
            seed=100)


def run_napp(X, Q, gt, ds, args):
    import nmslib
    space = "cosinesimil" if args.normalize else "l2"
    pivots = [2000] if args.smoke else args.pivots
    piv_index = [16] if args.smoke else [16, 32, 64]
    for nP in pivots:
        for nPI in piv_index:
            idx = nmslib.init(method="napp", space=space,
                              data_type=nmslib.DataType.DENSE_VECTOR)
            idx.addDataPointBatch(X)
            load_b = cool(args)
            t0 = time.perf_counter()
            idx.createIndex({"numPivot": nP, "numPivotIndex": nPI,
                             "indexThreadQty": args.threads or 8},
                            print_progress=False)
            build_s = time.perf_counter() - t0
            load_q = cool(args)
            sweep = [s for s in (2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)
                     if s <= nPI]
            rows = []
            for nps in sorted(sweep, reverse=True):   # fast->slow
                idx.setQueryTimeParams({"numPivotSearch": nps})
                def one():
                    t = time.perf_counter()
                    res = idx.knnQueryBatch(Q, k=10,
                                            num_threads=args.threads or 8)
                    dt = time.perf_counter() - t
                    return [r[0] for r in res], dt
                ids, qps_samples = reps_of(one, args)
                rec = recall10(ids, gt)
                qs = sorted(qps_samples)
                rows.append(dict(numPivotSearch=nps, recall=round(rec, 4),
                                 qps=round(qs[len(qs) // 2], 1),
                                 qps_min=round(qs[0], 1),
                                 qps_max=round(qs[-1], 1)))
                print(f"napp {ds} P{nP}/I{nPI} s{nps}: r={rec:.4f} "
                      f"qps={qs[len(qs)//2]:.0f}", flush=True)
            write_manifest(
                f"{args.prefix}-napp-{ds}-P{nP}-I{nPI}",
                system={"name": "napp", "version": "nmslib-2.1.2"},
                dataset={"name": ds, "n": int(X.shape[0]), "d": int(X.shape[1]),
                         "metric": space},
                queries={"count": len(Q), "source": "hdf5-test", "gt": "hdf5"},
                config={"numPivot": nP, "numPivotIndex": nPI,
                        "reps": args.reps, "threads": args.threads or 8,
                        "cooldown_s": args.cooldown,
                        "load_before": [load_b, load_q]},
                results={"build_s": round(build_s, 1), "rows": rows},
                seed=0)


def run_graft(X, Q, gt, ds, args):
    """GRAFT over the whole database, library defaults (as run_graft_baseline)."""
    import graft
    load_b = cool(args)
    t0 = time.perf_counter()
    g = graft.build(X, metric="l2", seed=42, threads=args.threads)
    build_s = time.perf_counter() - t0
    load_q = cool(args)
    rows = []
    for ef in (20, 50, 100, 200, 400, 800):
        def one():
            t = time.perf_counter()
            ids, _ = g.search(Q, 10, ef=ef, threads=args.threads)
            return ids, time.perf_counter() - t
        ids, qps_samples = reps_of(one, args)
        qs = sorted(qps_samples)
        rows.append(dict(ef=ef, recall=round(recall10(ids, gt), 4),
                         qps=round(qs[len(qs) // 2], 1),
                         qps_min=round(qs[0], 1), qps_max=round(qs[-1], 1)))
    write_manifest(
        f"{args.prefix}-graft-{ds}",
        system={"name": "graft"},
        dataset={"name": ds, "n": int(X.shape[0]), "d": int(X.shape[1]),
                 "metric": "cosine" if args.normalize else "l2"},
        queries={"count": len(Q), "source": "hdf5-test", "gt": "hdf5"},
        config={"defaults": True, "reps": args.reps,
                "threads": args.threads or "all",
                "cooldown_s": args.cooldown, "load_before": [load_b, load_q]},
        results={"build_s": round(build_s, 1), "rows": rows}, seed=42)
    print(f"graft {ds}: build {build_s:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--normalize", action="store_true")
    ap.add_argument("--systems", nargs="+", default=["misi", "hnswlib", "napp"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--alpha", type=float, default=0.02)
    ap.add_argument("--k-b", type=int, default=64, dest="k_b")
    ap.add_argument("--cov-iters", type=int, default=2, dest="cov_iters")
    ap.add_argument("--delta", type=float, default=0.15)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--nq", type=int, default=10000)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--M", type=int, nargs="+", default=[16, 32])
    ap.add_argument("--pivots", type=int, nargs="+", default=[2000, 8000, 32000])
    ap.add_argument("--ks", type=int, nargs="+", help="misi k_s grid")
    ap.add_argument("--C", type=int, nargs="+", help="misi C grid")
    ap.add_argument("--cooldown", type=float, default=0)
    ap.add_argument("--prefix", default="v4-e1")
    args = ap.parse_args()

    ds = pathlib.Path(args.data).stem.split("-")[0]
    X, Q, gt = load(args.data, args.normalize, args.nq)
    print(f"{ds}: n={X.shape[0]:,} d={X.shape[1]} nq={len(Q)}", flush=True)
    if args.smoke:
        args.seeds = args.seeds[:1]
        args.cov_iters = min(args.cov_iters, 1)
    for s in args.systems:
        {"misi": run_misi, "hnswlib": run_hnswlib, "napp": run_napp,
         "graft": run_graft}[s](
            X, Q, gt, ds, args)


if __name__ == "__main__":
    main()
