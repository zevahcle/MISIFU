"""serve_stream_sq4_segs: the same artifact and the same answers as
verify_topk_lists_sq4_lm_segs, read by pread instead of through a mapping.

The kernel exists only to change how the bytes arrive (LOG 2026-09-24 c: at
10^9 under a cap the mapped path scans at 211 MB/s and the pread path at
1,020 MB/s on the same array). So the test that matters is that nothing else
changed: same ids, same distances, bit for bit, on an artifact written to
real files.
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
    rng = np.random.default_rng(11)
    n, d, m, b, ks = 5000, 32, 50, 4, 14
    X = rng.normal(size=(n, d)).astype(np.float32)
    Q = rng.normal(size=(25, d)).astype(np.float32)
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
    np.save(pc, CL4)
    np.save(po, obj)
    np.save(px, X)

    tg = np.argsort(((Q[:, None, :] - S[None, :, :]) ** 2).sum(-1), 1)[:, :ks]
    segs = np.empty((len(Q), ks, 2), np.uint64)
    segs[:, :, 0] = rs[tg, 0]
    segs[:, :, 1] = rs[tg, b]
    return dict(X=X, Q=Q, CL4=CL4, obj=obj, segs=segs, lo=lo, scale=scale,
                d=d, n=n, pc=pc, po=po, px=px,
                max_seg=int((rs[:, b] - rs[:, 0]).max()))


def mapped(a, R):
    return _misifu.verify_topk_lists_sq4_lm_segs(
        a["CL4"], a["lo"], a["scale"], a["X"], a["Q"], a["obj"], a["segs"],
        10, R, 0)


def pread(a, R, max_seg=None):
    return _misifu.serve_stream_sq4_segs(
        str(a["pc"]), npy_off(a["pc"]), str(a["po"]), npy_off(a["po"]),
        str(a["px"]), npy_off(a["px"]), a["lo"], a["scale"], a["d"], a["Q"],
        a["segs"], 10, R, a["max_seg"] if max_seg is None else max_seg,
        a["n"], 0)


@pytest.mark.parametrize("R", [50, 200, 1000])
def test_identical_to_the_mapped_kernel(art, R):
    mi, md, _ = mapped(art, R)
    pi, pd, _ = pread(art, R)
    assert np.array_equal(mi, pi)
    assert np.allclose(md, pd, rtol=0, atol=0)


def test_io_is_counted_and_matches_the_layout(art):
    """io_bytes must be what the segments and the refine actually asked for:
    codes + ids per segment, plus one f32 row per survivor."""
    R = 200
    _, _, io = pread(art, R)
    seg = art["segs"]
    nrec = (seg[:, :, 1] - seg[:, :, 0]).sum(1)
    bpr = _misifu.sq4_bytes(art["d"])
    for q in range(len(art["Q"])):
        scan = int(nrec[q]) * (bpr + 4)
        assert io[q] >= scan                       # scan floor
        assert io[q] <= scan + R * art["d"] * 4    # plus at most R f32 rows


def test_truncating_max_seg_loses_records_not_correctness(art):
    """A caller that under-reports the longest segment must still get a
    well-formed answer -- fewer records seen, never a buffer overrun."""
    ids, _, _ = pread(art, 200, max_seg=8)
    assert ids.shape == (len(art["Q"]), 10)
    assert (ids != np.iinfo(np.uint32).max).all()
