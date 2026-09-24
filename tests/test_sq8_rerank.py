"""The optional SQ8 middle stage of verify_topk_lists_sq4_lm_segs.

The stage exists to cut exact f32 gathers from R to R2 when the 8-bit codes
live on faster storage than the vectors (LOG 2026-09-24: at 10^9 the refine
is 94% of a query). Correctness has three parts: it changes nothing when it
is off, it agrees with the two-stage kernel once R2 is large enough to keep
every true neighbour, and it is a *re-rank* -- never able to return an object
the SQ4 screen did not pass.
"""
import numpy as np
import pytest

from misifu import _misifu


@pytest.fixture
def idx():
    rng = np.random.default_rng(7)
    n, d, m, b = 4000, 32, 40, 4
    X = rng.normal(size=(n, d)).astype(np.float32)
    Q = rng.normal(size=(40, d)).astype(np.float32)
    S = rng.normal(size=(m, d)).astype(np.float32)

    # each object posted to its b nearest sample points, lists rank-ordered
    sig = np.argsort(((X[:, None, :] - S[None, :, :]) ** 2).sum(-1), 1)[:, :b]
    cnt = np.zeros((m, b), np.int64)
    for r in range(b):
        cnt[:, r] = np.bincount(sig[:, r], minlength=m)
    rs = np.zeros((m, b + 1), np.uint64)
    np.cumsum(cnt, axis=1, out=rs[:, 1:])
    rs += np.concatenate([[0], np.cumsum(cnt.sum(1))[:-1]]).astype(np.uint64)[:, None]
    obj = np.empty(n * b, np.uint32)
    for r in range(b):
        col = sig[:, r]
        order = np.argsort(col, kind="stable")
        first = np.concatenate([[0], np.cumsum(cnt[:, r])[:-1]])
        dest = rs[col[order], r] + (np.arange(n, dtype=np.uint64)
                                    - first[col[order]].astype(np.uint64))
        obj[dest] = order.astype(np.uint32)

    lo4 = X.min(0)
    scale4 = np.maximum(X.max(0) - lo4, 1e-9) / 15.0
    C4 = np.clip(np.round((X - lo4) / scale4), 0, 15).astype(np.uint8)
    CL4 = _misifu.pack_sq4(C4[obj])

    lo8, scale8 = float(X.min()), float(X.max() - X.min()) / 255.0
    C8 = np.clip(np.round((X - lo8) / scale8), 0, 255).astype(np.uint8)

    ks = 12
    tg = np.argsort(((Q[:, None, :] - S[None, :, :]) ** 2).sum(-1), 1)[:, :ks]
    segs = np.empty((len(Q), ks, 2), np.uint64)
    segs[:, :, 0] = rs[tg, 0]
    segs[:, :, 1] = rs[tg, b]
    return dict(X=X, Q=Q, CL4=CL4, obj=obj, segs=segs, lo4=lo4.astype(np.float32),
                scale4=scale4.astype(np.float32), C8=C8, lo8=lo8, scale8=scale8)


def run(f, R, C8=None, R2=0):
    return _misifu.verify_topk_lists_sq4_lm_segs(
        f["CL4"], f["lo4"], f["scale4"], f["X"], f["Q"], f["obj"], f["segs"],
        10, R, 0, None, 0, C8, f["lo8"], f["scale8"], R2)[0]


def test_off_by_default_is_unchanged(idx):
    """No C8 argument, and no C8 keyword, must be the same kernel as before."""
    base = _misifu.verify_topk_lists_sq4_lm_segs(
        idx["CL4"], idx["lo4"], idx["scale4"], idx["X"], idx["Q"], idx["obj"],
        idx["segs"], 10, 200, 0)[0]
    assert np.array_equal(base, run(idx, 200))
    assert np.array_equal(base, run(idx, 200, C8=None, R2=64))


def test_rerank_with_full_r2_matches_two_stage(idx):
    """R2 = R keeps every survivor, so the middle stage can only reorder a
    set that the exact refine then re-sorts: the answers must be identical."""
    assert np.array_equal(run(idx, 200), run(idx, 200, idx["C8"], 200))


def test_rerank_never_invents_candidates(idx):
    """A re-rank is a filter. Everything it returns must be something the
    two-stage kernel with the same R could also have returned."""
    passed = run(idx, 300, idx["C8"], 300)
    got = run(idx, 300, idx["C8"], 32)
    for i in range(len(got)):
        assert set(got[i]) <= set(passed[i])


def test_small_r2_is_nearly_lossless_and_cuts_gathers(idx):
    """The point of the stage: R2 far below R costs almost no recall."""
    full = run(idx, 300)
    for r2, floor in ((128, 0.99), (64, 0.97), (32, 0.93)):
        got = run(idx, 300, idx["C8"], r2)
        agree = np.mean([len(set(a) & set(b)) / 10
                         for a, b in zip(full, got)])
        assert agree >= floor, (r2, agree)


def test_r2_below_k_is_clamped(idx):
    """R2 < k would return fewer than k ids; the kernel raises it to k."""
    got = run(idx, 200, idx["C8"], 1)
    assert got.shape[1] == 10
    assert (got != np.iinfo(np.uint32).max).all()
