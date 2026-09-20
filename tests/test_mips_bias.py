"""MIPS by sphere augmentation: the screen's bias and the exact-only tail dims.

A maximum-inner-product query is served by augmenting every object with
a_x = sqrt(M^2 - |x|^2) and the query with 0, so that
|q' - x'|^2 = |q|^2 + M^2 - 2 q.x orders by inner product.  The augmented
coordinate must NOT be quantized as a dimension: its range dwarfs the data
dimensions', and the screen's integer SSD weights every dimension by
1/step^2, so a per-dimension grid silently reweights the metric and a shared
grid wastes its resolution on one coordinate.  Instead a_x^2 is a
query-independent constant carried as a per-record `bias` in code units, and
the f32 refinement reads the augmented rows (code_dim < X's dimension).
"""
import numpy as np
import pytest

from misifu import _misifu


def _layout(sig, kb, m, n):
    """rank-ordered postings: obj[rs[s, r]:rs[s, r+1]] = objects with s at rank r."""
    cnt = np.zeros((m, kb), np.int64)
    for r in range(kb):
        cnt[:, r] = np.bincount(sig[:, r], minlength=m)
    rs = np.zeros((m, kb + 1), np.uint64)
    np.cumsum(cnt, axis=1, out=rs[:, 1:])
    rs += np.concatenate([[0], np.cumsum(cnt.sum(1))[:-1]]).astype(np.uint64)[:, None]
    obj = np.empty(n * kb, np.uint32)
    for r in range(kb):
        col = sig[:, r]
        order = np.argsort(col, kind="stable")
        s_sorted = col[order]
        first = np.concatenate([[0], np.cumsum(cnt[:, r])[:-1]])
        dest = rs[s_sorted, r] + (np.arange(n, dtype=np.uint64)
                                  - first[s_sorted].astype(np.uint64))
        obj[dest] = order.astype(np.uint32)
    return obj, rs


def _fixture(n=2000, d=16, m=40, nq=25, kb=4, seed=0):
    rng = np.random.default_rng(seed)
    # deliberately heterogeneous per-dimension ranges (text-embedding-like)
    X = (rng.random((n, d), dtype=np.float32) * rng.random((1, d), dtype=np.float32))
    nx2 = (X * X).sum(1)
    M = float(np.sqrt(nx2.max()))
    a = np.sqrt(np.maximum(M * M - nx2, 0)).astype(np.float32)
    Xa = np.ascontiguousarray(np.hstack([X, a[:, None]]), np.float32)
    Q = np.ascontiguousarray(np.hstack([rng.random((nq, d), dtype=np.float32),
                                        np.zeros((nq, 1), np.float32)]), np.float32)
    sig = rng.integers(0, m, (n, kb)).astype(np.int32)
    obj, rs = _layout(sig, kb, m, n)
    lo = X.min(0).astype(np.float32)
    scale = (np.maximum(X.max(0) - lo, 1e-9) / 15).astype(np.float32)
    scale[:] = scale.max()          # one step for every dimension
    codes = np.clip(np.round((X - lo) / scale), 0, 15).astype(np.uint8)
    CL4 = _misifu.pack_sq4(codes[obj])
    bias = np.ascontiguousarray(np.round(a[obj] ** 2 / float(scale[0] ** 2)).astype(np.uint32))
    terms = np.tile(np.arange(m, dtype=np.int64), (nq, 1))     # touch every list
    segs = np.empty((nq, m, 2), np.uint64)
    segs[:, :, 0] = rs[terms, 0]
    segs[:, :, 1] = rs[terms, kb]
    return X, Xa, Q, obj, segs, lo, scale, CL4, bias, d


def test_exhaustive_scan_returns_the_exact_ip_topk():
    X, Xa, Q, obj, segs, lo, scale, CL4, bias, d = _fixture()
    ids, dist, _ = _misifu.verify_topk_lists_sq4_lm_segs(
        CL4, lo, scale, Xa, Q, obj, segs, 10, len(obj), 0, bias, d)
    exact = np.argsort(-(X @ Q[:, :d].T), axis=0)[:10].T
    for i in range(len(Q)):
        assert set(ids[i].tolist()) == set(exact[i].tolist())
    # the reported distance is the augmented L2, i.e. |q|^2 + M^2 - 2 q.x
    assert np.allclose(dist[0], ((Q[0][None] - Xa[ids[0]]) ** 2).sum(1), rtol=1e-4)


def test_bias_is_what_makes_a_tight_screen_work():
    X, Xa, Q, obj, segs, lo, scale, CL4, bias, d = _fixture()
    exact = np.argsort(-(X @ Q[:, :d].T), axis=0)[:10].T

    def recall(b):
        ids, _, _ = _misifu.verify_topk_lists_sq4_lm_segs(
            CL4, lo, scale, Xa, Q, obj, segs, 10, 40, 0, b, d)
        return np.mean([len(set(ids[i].tolist()) & set(exact[i].tolist())) / 10
                        for i in range(len(Q))])

    with_bias, without = recall(bias), recall(None)
    assert with_bias > 0.99, with_bias
    assert with_bias > without + 0.2, (with_bias, without)


def test_bias_and_code_dim_are_optional_and_validated():
    X, Xa, Q, obj, segs, lo, scale, CL4, bias, d = _fixture()
    # omitting both keeps the pre-existing behaviour: codes and rows share a dim
    ids, _, _ = _misifu.verify_topk_lists_sq4_lm_segs(
        CL4, lo, scale, np.ascontiguousarray(X), np.ascontiguousarray(Q[:, :d]),
        obj, segs, 10, 40, 0)
    assert ids.shape == (len(Q), 10)
    with pytest.raises(ValueError):
        _misifu.verify_topk_lists_sq4_lm_segs(CL4, lo, scale, Xa, Q, obj, segs,
                                              10, 40, 0, bias[:-1], d)
    with pytest.raises(ValueError):
        _misifu.verify_topk_lists_sq4_lm_segs(CL4, lo, scale, Xa, Q, obj, segs,
                                              10, 40, 0, bias, Xa.shape[1] + 1)


def test_pack_stream_matches_the_query_side_rounding():
    """The build-side packer must quantize exactly as the serving kernels
    quantize the query (half-up), or screen and codes disagree on ties."""
    rng = np.random.default_rng(3)
    n, d, nrec = 5000, 48, 50000
    X = np.ascontiguousarray(np.hstack([rng.random((n, d), dtype=np.float32),
                                        rng.random((n, 1), dtype=np.float32) * 3]), np.float32)
    post = rng.integers(0, n, nrec).astype(np.uint32)
    lo = X[:, :d].min(0).astype(np.float32)
    scale = np.full(d, float((X[:, :d].max(0) - lo).max() / 15), np.float32)
    codes, bias = _misifu.pack_stream(X, d, post, lo, scale, float(scale[0] ** 2), True, 0)
    t = (X[post, :d] - lo) / scale
    half_up = np.clip(np.floor(t + 0.5), 0, 15).astype(np.uint8)
    assert np.array_equal(codes, _misifu.pack_sq4(half_up))
    ref = np.floor(X[post, d].astype(np.float64) ** 2 / float(scale[0] ** 2) + 0.5)
    assert np.array_equal(bias, ref.astype(np.uint32))


def test_pack_stream_feeds_the_serving_kernel():
    """a stream built by pack_stream serves the exact ip top-k, as the
    numpy-built one does"""
    X, Xa, Q, obj, segs, lo, scale, CL4, bias, d = _fixture()
    codes2, bias2 = _misifu.pack_stream(Xa, d, obj, lo, scale, float(scale[0] ** 2), True, 0)
    ids, _, _ = _misifu.verify_topk_lists_sq4_lm_segs(
        codes2, lo, scale, Xa, Q, obj, segs, 10, len(obj), 0, bias2, d)
    exact = np.argsort(-(X @ Q[:, :d].T), axis=0)[:10].T
    for i in range(len(Q)):
        assert set(ids[i].tolist()) == set(exact[i].tolist())
