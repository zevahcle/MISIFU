"""Inner-index adapters (composability).

Contract: build(X_sample) then search(Q, k) -> (ids, dists), ids indexing into
the sample matrix (positions, not database ids). Any ANN library satisfying it
plugs in: GRAFT, PiPNN, hnswlib, faiss, or the exact brute-force below.
"""
import numpy as np

from . import _misifu


class BruteInner:
    """Exact inner index (squared L2). Ground truth and small samples."""

    def __init__(self, n_threads=0):
        self.n_threads = n_threads
        self._Xs = None

    def build(self, X_sample):
        self._Xs = np.ascontiguousarray(X_sample, dtype=np.float32)

    def search(self, Q, k):
        Q = np.ascontiguousarray(Q, dtype=np.float32)
        return _misifu.knn(self._Xs, Q, k, self.n_threads)


class GraftInner:
    """GRAFT adapter (https://github.com/zevahcle/graft-ann).

    High-recall navigable-graph inner index with deterministic, embarrassingly
    parallel construction — the reference backend for the composability story.
    """

    def __init__(self, metric="l2", ef=None, n_threads=0, **build_params):
        self.metric, self.ef, self.build_params = metric, ef, build_params
        self._idx = None

    def build(self, X_sample):
        import graft  # pip install git+https://github.com/zevahcle/graft-ann
        self._idx = graft.build(np.ascontiguousarray(X_sample, np.float32),
                                metric=self.metric, **self.build_params)

    def search(self, Q, k):
        Q = np.ascontiguousarray(Q, dtype=np.float32)
        ef = self.ef or max(64, 4 * k)  # generous: inner recall enters squared
        return self._idx.search(Q, k, ef=ef)


def resolve_inner(inner, n_threads=0, **params):
    if inner == "brute":
        return BruteInner(n_threads=n_threads)
    if inner == "graft":
        return GraftInner(n_threads=n_threads, **params)
    if hasattr(inner, "build") and hasattr(inner, "search"):
        return inner
    raise ValueError(f"unknown inner index: {inner!r}")
