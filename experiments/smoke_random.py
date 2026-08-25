"""Smoke experiment: recall/cost curves + posting-skew stats on synthetic data.

Usage: python experiments/smoke_random.py [n] [dim]
The posting-list skew numbers this prints are the ones that matter.
"""
import sys
import time

import numpy as np

from misifu import MISIFU, recall, _misifu


def main(n=50000, dim=32, nq=200, k=10):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((n, dim)).astype(np.float32)
    Q = rng.standard_normal((nq, dim)).astype(np.float32)
    gt, _ = _misifu.knn(X, Q, k)

    idx = MISIFU(alpha=0.01, k_b=32, seed=1)
    t0 = time.perf_counter()
    idx.fit(X)
    print(f"build: {time.perf_counter()-t0:.2f}s  n={n} m={len(idx.sample_idx)} "
          f"rho={idx.rho:.0f} postings={idx._inv.postings_size}")

    ll = np.asarray(idx.list_lengths(), dtype=float)
    print(f"posting lists: mean={ll.mean():.0f} p50={np.percentile(ll,50):.0f} "
          f"p99={np.percentile(ll,99):.0f} max={ll.max():.0f} "
          f"skew(max/mean)={ll.max()/ll.mean():.1f}")

    for C in (100, 500, 1000, 5000):
        t0 = time.perf_counter()
        pred, _ = idx.batch_query(Q, k=k, C=C)
        dt = (time.perf_counter() - t0) / nq * 1e3
        print(f"C={C:5d}  recall@{k}={recall(pred, gt):.3f}  {dt:.2f} ms/query")


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:]))
