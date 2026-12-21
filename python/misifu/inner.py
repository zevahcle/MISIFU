"""Inner-index adapters (composability).

Contract: build(X_sample) then search(Q, k) -> (ids, dists), ids indexing into
the sample matrix (positions, not database ids). Any ANN library satisfying it
plugs in: GRAFT, PiPNN, hnswlib, faiss, or the exact brute-force below.

Optional: search_chunk(Q, k, first), where Q[0] is query number ``first`` of a
larger batch, for a backend whose answers depend on batch position. The
streamed builds use it so that they equal the in-memory build bit for bit.
"""
import warnings

import numpy as np

from . import _misifu
from .strings import Strings, as_store


class BruteInner:
    """Exact inner index (squared L2, or the edit distance over a Strings
    store). Ground truth and small samples."""

    def __init__(self, n_threads=0):
        self.n_threads = n_threads
        self._Xs = None

    def build(self, X_sample):
        self._Xs = as_store(X_sample)

    def search(self, Q, k):
        Q = as_store(Q)
        if isinstance(self._Xs, Strings):
            return _misifu.knn_strings(self._Xs.blob, self._Xs.offsets, Q.blob,
                                       Q.offsets, k, self.n_threads)
        return _misifu.knn(self._Xs, Q, k, self.n_threads)


class GraftInner:
    """GRAFT adapter (https://github.com/zevahcle/graft-ann).

    High-recall navigable-graph inner index with deterministic, embarrassingly
    parallel construction — the reference backend for the composability story.

    A Strings sample is indexed under the edit distance (needs a GRAFT with
    metric="levenshtein"). n_threads (0 = GRAFT's default) applies to build and
    search; a ``threads`` build parameter overrides it for the build.
    """

    def __init__(self, metric="l2", ef=None, n_threads=0, **build_params):
        self.metric, self.ef, self.build_params = metric, ef, build_params
        self.n_threads = n_threads
        self._idx = None

    def build(self, X_sample):
        import graft  # pip install git+https://github.com/zevahcle/graft-ann
        params = {"threads": self.n_threads, **self.build_params}
        X_sample = as_store(X_sample)
        if isinstance(X_sample, Strings):
            self._idx = graft.build((X_sample.blob, X_sample.offsets),
                                    metric="levenshtein", **params)
        else:
            self._idx = graft.build(X_sample, metric=self.metric, **params)

    def search(self, Q, k, first=0):
        Q = as_store(Q)
        if isinstance(Q, Strings):
            Q = (Q.blob, Q.offsets)
        ef = self.ef or max(64, 4 * k)  # generous: inner recall enters squared
        return self._idx.search(Q, k, ef=ef, threads=self.n_threads,
                                **({"first": first} if first else {}))

    def search_chunk(self, Q, k, first):
        """GRAFT draws one entry root per batch position; ``first`` restores the
        position. A GRAFT without that argument cannot, and says so."""
        try:
            return self.search(Q, k, first)
        except TypeError:
            warnings.warn("this GRAFT has no search(first=...): the streamed "
                          "build will not be bit-identical to the in-memory one",
                          stacklevel=2)
            return self.search(Q, k)


def resolve_inner(inner, n_threads=0, **params):
    if inner == "brute":
        return BruteInner(n_threads=n_threads)
    if inner == "graft":
        return GraftInner(n_threads=n_threads, **params)
    if hasattr(inner, "build") and hasattr(inner, "search"):
        return inner
    raise ValueError(f"unknown inner index: {inner!r}")
