"""max_cand: dedupe scratch sized to the candidate count, not to n.

The bitmap is n bits per thread -- 116 MiB at 10^9, 7.45 GiB across 64
threads, against a depth-2 router of 189 MiB (LOG 2026-09-24 d). Passing
max_cand switches to an open-addressed set of >= 2*max_cand slots with a
per-query generation stamp. It is a pure space change, so the test is that
the answers do not move, including when max_cand is a lie.
"""
import numpy as np
import pytest

from misifu import _misifu


def npy_off(path):
    with open(path, "rb") as f:
        assert f.read(6) == b"\x93NUMPY"
        major = f.read(1)[0]
        f.read(1)
        hlen = int.from_bytes(f.read(2 if major == 1 else 4), "little")
        return (10 if major == 1 else 12) + hlen


@pytest.fixture
def art(tmp_path):
    rng = np.random.default_rng(3)
    n, d, m, b, ks = 6000, 32, 60, 4, 16
    X = rng.normal(size=(n, d)).astype(np.float32)
    Q = rng.normal(size=(30, d)).astype(np.float32)
    S = rng.normal(size=(m, d)).astype(np.float32)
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
    lo = X.min(0).astype(np.float32)
    scale = (np.maximum(X.max(0) - lo, 1e-9) / 15.0).astype(np.float32)
    CL4 = _misifu.pack_sq4(
        np.clip(np.round((X - lo) / scale), 0, 15).astype(np.uint8)[obj])
    pc, po, px = (tmp_path / f"{s}.npy" for s in ("cl", "obj", "x"))
    for path, arr_ in ((pc, CL4), (po, obj), (px, X)):
        np.save(path, arr_)
    tg = np.argsort(((Q[:, None, :] - S[None, :, :]) ** 2).sum(-1), 1)[:, :ks]
    segs = np.empty((len(Q), ks, 2), np.uint64)
    segs[:, :, 0] = rs[tg, 0]
    segs[:, :, 1] = rs[tg, b]
    return dict(X=X, Q=Q, CL4=CL4, obj=obj, segs=segs, lo=lo, scale=scale,
                d=d, n=n, pc=pc, po=po, px=px,
                max_seg=int((rs[:, b] - rs[:, 0]).max()),
                max_cand=int((segs[:, :, 1] - segs[:, :, 0]).sum(1).max()))


def mapped(a, max_cand):
    return _misifu.verify_topk_lists_sq4_lm_segs(
        a["CL4"], a["lo"], a["scale"], a["X"], a["Q"], a["obj"], a["segs"],
        10, 200, 0, None, 0, None, 0.0, 1.0, 0, max_cand)


def pread(a, max_cand):
    return _misifu.serve_stream_sq4_segs(
        str(a["pc"]), npy_off(a["pc"]), str(a["po"]), npy_off(a["po"]),
        str(a["px"]), npy_off(a["px"]), a["lo"], a["scale"], a["d"], a["Q"],
        a["segs"], 10, 200, a["max_seg"], a["n"], 0, max_cand)


@pytest.mark.parametrize("kernel", ["mapped", "pread"])
def test_sized_set_matches_the_bitmap(art, kernel):
    run = mapped if kernel == "mapped" else pread
    bi, bd = run(art, 0)[:2]                       # bitmap
    hi, hd = run(art, art["max_cand"])[:2]         # sized set
    assert np.array_equal(bi, hi)
    assert np.allclose(bd, hd, rtol=0, atol=0)


def test_the_two_kernels_still_agree_with_each_other(art):
    mi = mapped(art, art["max_cand"])[0]
    pi = pread(art, art["max_cand"])[0]
    assert np.array_equal(mi, pi)


def test_generous_max_cand_is_also_correct(art):
    """Over-sizing only wastes slots."""
    base = mapped(art, 0)[0]
    assert np.array_equal(base, mapped(art, art["max_cand"] * 8)[0])


def test_many_queries_exercise_the_generation_stamp(art):
    """Every query bumps the stamp; a stale stamp would leak candidates
    between queries and change the answers."""
    Q = np.tile(art["Q"], (20, 1))
    segs = np.tile(art["segs"], (20, 1, 1))
    a = dict(art, Q=Q, segs=segs)
    ids = mapped(a, art["max_cand"])[0]
    base = mapped(art, 0)[0]
    for r in range(20):
        assert np.array_equal(ids[r * len(art["Q"]):(r + 1) * len(art["Q"])], base)
