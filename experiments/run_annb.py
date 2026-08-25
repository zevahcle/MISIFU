"""ann-benchmarks HDF5 runner: recall/cost curves, scoring comparison, skew.

Usage: python experiments/run_annb.py --data data/<dataset>.hdf5 [--alpha 0.01] ...
Angular datasets: pass --normalize (unit-norm rows make L2 ordering == cosine
ordering, so signatures and verification stay correct with the L2 machinery).
Results: JSON manifest+numbers under experiments/results/ (committed).
"""
import argparse
import json
import pathlib
import subprocess
import time

import h5py
import numpy as np

from misifu import MISIFU, recall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/sift-128-euclidean.hdf5")
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--k-b", type=int, default=32)
    ap.add_argument("--nq", type=int, default=1000)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--cap", type=int, default=0)
    ap.add_argument("--inner", default="graft")
    ap.add_argument("--k-s", type=int, nargs="+", default=[32, 64, 128])
    ap.add_argument("--C", type=int, nargs="+", default=[1000, 5000, 10000])
    ap.add_argument("--scoring", nargs="+", default=["count", "idf"])
    ap.add_argument("--normalize", action="store_true",
                    help="unit-normalize rows (angular datasets)")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    with h5py.File(args.data, "r") as f:
        X = np.ascontiguousarray(f["train"], dtype=np.float32)
        Q = np.ascontiguousarray(f["test"][: args.nq], dtype=np.float32)
        gt = np.asarray(f["neighbors"][: args.nq, : args.k])
    if args.normalize:
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    if args.tag is None:
        args.tag = pathlib.Path(args.data).stem.split("-")[0] + \
            ("" if X.shape[0] < 2_000_000 else f"-{X.shape[0]}")

    idx = MISIFU(alpha=args.alpha, k_b=args.k_b, seed=args.seed, inner=args.inner,
                 cap=args.cap)
    t0 = time.perf_counter()
    idx.fit(X)
    build_s = time.perf_counter() - t0
    ll = np.asarray(idx.list_lengths(), dtype=float)
    stats = dict(
        dataset=args.tag, normalize=args.normalize,
        n=int(X.shape[0]), dim=int(X.shape[1]), m=int(len(idx.sample_idx)),
        alpha=args.alpha, k_b=args.k_b, rho=idx.rho, seed=args.seed,
        inner=args.inner, cap=args.cap, build_s=round(build_s, 2),
        postings=int(idx._inv.postings_size),
        list_mean=round(ll.mean(), 1), list_p50=float(np.percentile(ll, 50)),
        list_p99=float(np.percentile(ll, 99)), list_max=float(ll.max()),
        skew_max_over_mean=round(ll.max() / ll.mean(), 1),
        git=subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True).stdout.strip(),
    )
    print(json.dumps(stats, indent=2))

    C_max = max(args.C)
    rows = []
    for scoring in args.scoring:
        for k_s in args.k_s:
            t0 = time.perf_counter()
            hits = {C: 0 for C in args.C}
            for qi in range(args.nq):
                q = Q[qi]
                terms, _ = idx.inner.search(q.reshape(1, -1), k_s)
                cand, _ = idx._inv.merge(
                    np.ascontiguousarray(terms[0], np.uint32), C_max, scoring)
                d = ((X[cand] - q) ** 2).sum(axis=1)
                for C in args.C:  # verify prefix C of the score-ranked candidates
                    sel = np.argsort(d[:C], kind="stable")[: args.k]
                    hits[C] += len(np.intersect1d(cand[sel], gt[qi]))
            dt = (time.perf_counter() - t0) / args.nq * 1e3
            for C in args.C:
                r = hits[C] / float(args.nq * args.k)
                rows.append(dict(scoring=scoring, k_s=k_s, C=C,
                                 recall=round(r, 4), ms_per_query=round(dt, 2)))
                print(f"{scoring:5s} k_s={k_s:3d} C={C:6d} "
                      f"recall@{args.k}={r:.3f}  ({dt:.1f} ms/q at C_max)")

    out = pathlib.Path("experiments/results")
    out.mkdir(parents=True, exist_ok=True)
    cap_tag = f"-cap{args.cap}" if args.cap else ""
    path = out / f"{args.tag}-a{args.alpha}-kb{args.k_b}-{args.inner}{cap_tag}.json"
    path.write_text(json.dumps(dict(stats=stats, rows=rows), indent=2))
    print("saved", path)


if __name__ == "__main__":
    main()
