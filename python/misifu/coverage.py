"""Coverage lists with rescoring: MISIFU posted under HSP neighbours.

Build: K nearest sample points of every object (inner index), reduced to their
half-space proximal subset, inverted. Query: rank ``kr`` sample points, read the
lists of the nearest ``k_s``, score each candidate by all its stored sample points,
verify the best ``C``. Consumes the inner index's answers and distance evaluations
among sample points only, so it applies to any metric the inner index supports.
"""
import time

import numpy as np

from . import _misifu
from .inner import resolve_inner
from .strings import Strings, as_store


class CoverageIndex:
    """signature: 'hsp' (subset of the K nearest) or 'nearest' (all K)."""

    def __init__(self, alpha=0.02, K=256, signature="hsp", inner="graft", seed=0,
                 n_threads=0, inner_params=None, chunk=100_000):
        if signature not in ("hsp", "nearest"):
            raise ValueError(f"unknown signature: {signature!r}")
        if not 0 < K <= 256:
            raise ValueError("K must be in [1, 256]")
        self.alpha, self.K, self.signature, self.seed = alpha, K, signature, seed
        self.n_threads, self.chunk = n_threads, chunk
        self.inner = resolve_inner(inner, n_threads=n_threads, **(inner_params or {}))
        self._inv = _misifu.InvertedIndex()

    def fit(self, X, sample_idx=None):
        X = as_store(X); n = X.shape[0]; t = [time.perf_counter()]
        if sample_idx is None:
            sample_idx = np.random.default_rng(self.seed).choice(n, size=int(self.alpha * n), replace=False)
        self.sample_idx = np.sort(np.asarray(sample_idx)).astype(np.uint64)
        S = X[self.sample_idx]; m = len(self.sample_idx)
        if m < self.K:
            raise ValueError(f"sample too small: m={m} < K={self.K}")
        self.inner.build(S); t.append(time.perf_counter())
        search = getattr(self.inner, "search_chunk", lambda Q, k, first: self.inner.search(Q, k))
        flat, deg = [], np.empty(n, np.uint16); ts = th = 0.0
        for a in range(0, n, self.chunk):
            c0 = time.perf_counter()
            ids = np.ascontiguousarray(search(X[a:a + self.chunk], self.K, a)[0], np.uint32); c1 = time.perf_counter(); ts += c1 - c0
            if self.signature == "nearest":
                g = np.full(len(ids), self.K, np.uint16)
            elif isinstance(X, Strings):
                ids, g = _misifu.hsp_select_strings(X.blob, X.offsets, S.blob, S.offsets, a, ids, self.n_threads)
            else:
                ids, g = _misifu.hsp_select(X, S, a, ids, self.n_threads)
            flat.append(ids[np.arange(self.K)[None] < g[:, None]]); deg[a:a + len(ids)] = g
            th += time.perf_counter() - c1
        c0 = time.perf_counter()
        self.fwd = np.concatenate(flat); del flat
        self.foff = np.concatenate([[0], np.cumsum(deg, dtype=np.uint64)]).astype(np.uint64)
        w = int(deg.max()); sig = np.zeros((n, w), np.uint32); sig[np.arange(w)[None] < deg[:, None]] = self.fwd
        if w > 255:                                  # InvertedIndex.build's depth is 8-bit
            if (deg != w).any():
                raise ValueError("signature sizes above 255 are not supported")
            self._inv.build(sig, m, 0, self.n_threads, None)
        else:
            self._inv.build(sig, m, 0, self.n_threads, deg.astype(np.uint8))
        del sig
        self.build_seconds = dict(inner=t[1] - t[0], search=ts, select=th, invert=time.perf_counter() - c0)
        self._X, self.degree = X, deg
        return self

    def batch_query(self, Q, k=10, k_s=64, C=5000, kr=1024, C1=0, rescore=True, normalize=None, ef=None):
        """rescore=False: the plain idf vote over the k_s lists (kr ignored)."""
        Q = as_store(Q); c0 = time.perf_counter(); kr = max(k_s, kr) if rescore else k_s
        kr = min(kr, len(self.sample_idx))
        old = getattr(self.inner, "ef", None)
        if ef is not None:
            self.inner.ef = max(ef, kr)
        try:
            terms = np.ascontiguousarray(self.inner.search(Q, kr)[0], np.uint32)
        finally:
            if ef is not None:
                self.inner.ef = old
        c1 = time.perf_counter()
        flat, off, ns = _misifu.batch_rescore(self._inv, self.foff, self.fwd, terms, k_s, C, C1, rescore,
                                              self.signature == "hsp" if normalize is None else normalize, self.n_threads)
        c2 = time.perf_counter(); X = self._X
        if isinstance(X, Strings):
            r = _misifu.verify_topk_strings(X.blob, X.offsets, Q.blob, Q.offsets, flat, off, k, self.n_threads)
        else:
            r = _misifu.verify_topk_lanes(X, Q, flat, off, k, self.n_threads)
        self.last_seconds = dict(rank=c1 - c0, merge=c2 - c1, verify=time.perf_counter() - c2, thread_ns=ns)
        return r

    def list_lengths(self):
        return self._inv.list_lengths()
