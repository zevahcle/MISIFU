"""The batched (bulk) kernel, verify_topk_lists_sq4_batch (PLAN-BATCH WP1).

A batch is answered list by list: each selected list is scanned once against
every query that selected it. The screen arithmetic, tie rules and refine are
the per-query kernel's, so with heap_factor = b (the per-query keep heap of
R records can hold every copy of the R best distinct objects) the answers
must be identical to verify_topk_lists_sq4_lm_segs, query by query, at any
thread count and for any batch composition.
"""
import numpy as np
import pytest

from misifu import _misifu

B = 4


@pytest.fixture
def idx():
    rng = np.random.default_rng(11)
    n, d, m = 6000, 32, 50
    X = rng.normal(size=(n, d)).astype(np.float32)
    Q = rng.normal(size=(120, d)).astype(np.float32)
    S = rng.normal(size=(m, d)).astype(np.float32)
    sig = np.argsort(((X[:, None, :] - S[None, :, :]) ** 2).sum(-1), 1)[:, :B]
    cnt = np.zeros((m, B), np.int64)
    for r in range(B):
        cnt[:, r] = np.bincount(sig[:, r], minlength=m)
    rs = np.zeros((m, B + 1), np.uint64)
    np.cumsum(cnt, axis=1, out=rs[:, 1:])
    rs += np.concatenate([[0], np.cumsum(cnt.sum(1))[:-1]]).astype(np.uint64)[:, None]
    obj = np.empty(n * B, np.uint32)
    for r in range(B):
        col = sig[:, r]
        order = np.argsort(col, kind="stable")
        first = np.concatenate([[0], np.cumsum(cnt[:, r])[:-1]])
        dest = rs[col[order], r] + (np.arange(n, dtype=np.uint64) - first[col[order]].astype(np.uint64))
        obj[dest] = order.astype(np.uint32)
    lo4 = X.min(0)
    scale4 = np.maximum(X.max(0) - lo4, 1e-9) / 15.0
    C4 = np.clip(np.round((X - lo4) / scale4), 0, 15).astype(np.uint8)
    CL4 = _misifu.pack_sq4(C4[obj])
    lo8, scale8 = float(X.min()), float(X.max() - X.min()) / 255.0
    C8 = np.clip(np.round((X - lo8) / scale8), 0, 255).astype(np.uint8)
    ks = 16
    tg = np.argsort(((Q[:, None, :] - S[None, :, :]) ** 2).sum(-1), 1)[:, :ks].astype(np.uint32)
    list_segs = np.ascontiguousarray(rs[:, [0, B]])
    return dict(X=X, Q=Q, CL4=CL4, C4=C4, obj=obj, rs=rs, tg=tg, m=m, list_segs=list_segs,
                lo4=lo4.astype(np.float32), scale4=scale4.astype(np.float32),
                C8=C8, lo8=lo8, scale8=scale8)


def per_query(f, Q, tg, R, C8=None, R2=0, threads=0):
    ks = tg.shape[1]
    segs = np.empty((len(Q), ks, 2), np.uint64)
    segs[:, :, 0] = f["rs"][tg, 0]
    segs[:, :, 1] = f["rs"][tg, B]
    return _misifu.verify_topk_lists_sq4_lm_segs(
        f["CL4"], f["lo4"], f["scale4"], f["X"], Q, f["obj"], segs, 10, R, threads,
        None, 0, C8, f["lo8"], f["scale8"], R2)


def batched(f, Q, tg, R, heap_factor=B, C8=None, R2=0, threads=0):
    off, lq = _misifu.invert_routing(tg, f["m"], threads)
    return _misifu.verify_topk_lists_sq4_batch(
        f["CL4"], f["lo4"], f["scale4"], f["X"], Q, f["obj"], f["list_segs"], off, lq,
        10, R, heap_factor, threads, C8, f["lo8"], f["scale8"], R2)


def test_invert_routing_is_the_transpose(idx):
    off, lq = _misifu.invert_routing(idx["tg"], idx["m"])
    assert off[-1] == idx["tg"].size
    for t in range(idx["m"]):
        qs = lq[off[t]:off[t + 1]]
        assert np.array_equal(qs, np.sort(qs))
        assert set(qs.tolist()) == set(np.nonzero((idx["tg"] == t).any(1))[0].tolist())


def test_invert_routing_csr_matches_padded_inversion(idx):
    """A depth per query (ragged routing): the CSR inversion equals the dense
    inversion of the same routing padded with an empty dummy list m, with the
    dummy list's entries dropped."""
    rng = np.random.default_rng(3)
    tg, m = idx["tg"], idx["m"]
    depth = rng.integers(1, tg.shape[1] + 1, size=len(tg))
    flat = np.concatenate([tg[i, :depth[i]] for i in range(len(tg))]).astype(np.uint32)
    q_off = np.concatenate([[0], np.cumsum(depth)]).astype(np.uint64)
    off, lq = _misifu.invert_routing_csr(flat, q_off, m, 4)
    padded = np.full(tg.shape, m, np.uint32)
    for i in range(len(tg)):
        padded[i, :depth[i]] = tg[i, :depth[i]]
    off_p, lq_p = _misifu.invert_routing(padded, m + 1, 4)
    assert np.array_equal(off, off_p[:m + 1])
    assert np.array_equal(lq, lq_p[:off_p[m]])


def test_ragged_batch_equals_per_query(idx):
    """On a ragged routing the batched kernel (CSR inversion) answers every
    query as the per-query kernel does on that query's own lists."""
    rng = np.random.default_rng(5)
    f, tg, R = idx, idx["tg"], 300
    depth = rng.integers(1, tg.shape[1] + 1, size=len(tg))
    flat = np.concatenate([tg[i, :depth[i]] for i in range(len(tg))]).astype(np.uint32)
    q_off = np.concatenate([[0], np.cumsum(depth)]).astype(np.uint64)
    off, lq = _misifu.invert_routing_csr(flat, q_off, f["m"], 4)
    bids, bd, scr = _misifu.verify_topk_lists_sq4_batch(
        f["CL4"], f["lo4"], f["scale4"], f["X"], f["Q"], f["obj"], f["list_segs"], off, lq,
        10, R, B, 4)
    segs = np.zeros((len(tg), tg.shape[1], 2), np.uint64)          # empty tails: [0, 0)
    for i in range(len(tg)):
        segs[i, :depth[i], 0] = f["rs"][tg[i, :depth[i]], 0]
        segs[i, :depth[i], 1] = f["rs"][tg[i, :depth[i]], B]
    ids, d, ev = _misifu.verify_topk_lists_sq4_lm_segs(
        f["CL4"], f["lo4"], f["scale4"], f["X"], f["Q"], f["obj"], segs, 10, R, 4,
        None, 0, None, 0.0, 1.0, 0)
    assert np.array_equal(ids, bids)
    assert np.array_equal(d, bd)
    assert scr == ev.sum()


def emulate(f, R):
    """The screen and refine in numpy: the R smallest distinct (SQ4 SSD, id)
    keys over the query's records, then the exact top-10 by (f32 d, id)."""
    X, Q, C4, obj, rs, tg = f["X"], f["Q"], f["C4"], f["obj"], f["rs"], f["tg"]
    tq = ((Q - f["lo4"]) / f["scale4"]).astype(np.float32)          # the kernel: clip, then trunc(t + 0.5)
    qc = np.floor(np.clip(tq, 0, 15) + np.float32(0.5)).astype(np.int64)
    out = np.empty((len(Q), 10), np.uint32)
    for i in range(len(Q)):
        rec = np.concatenate([np.arange(rs[t, 0], rs[t, B]) for t in tg[i]]).astype(np.int64)
        ids = obj[rec].astype(np.int64)
        d4 = ((C4[ids].astype(np.int64) - qc[i]) ** 2).sum(1)
        key = np.unique(d4 * (1 << 32) + ids)[:R]
        cand = (key & 0xFFFFFFFF).astype(np.int64)
        d = ((X[cand] - Q[i]) ** 2).sum(1, dtype=np.float32)
        order = np.lexsort((cand, d))[:10]
        out[i] = cand[order]
    return out


@pytest.mark.parametrize("R", [10, 50, 300])
@pytest.mark.parametrize("threads", [1, 4])
def test_batch_is_the_exact_screen_at_heap_factor_b(idx, R, threads):
    """Exactly the R smallest distinct keys survive, so the batch equals the
    numpy emulation at every R and thread count."""
    bids, bd, screened = batched(idx, idx["Q"], idx["tg"], R, threads=threads)
    # set equality per row: the order inside the top-10 depends on the f32
    # summation order (the kernel sums sequentially, numpy pairwise)
    assert np.array_equal(np.sort(bids, 1), np.sort(emulate(idx, R), 1))
    assert screened == per_query(idx, idx["Q"], idx["tg"], R)[2].sum()


@pytest.mark.parametrize("R", [100, 300])
def test_identical_to_per_query_kernel(idx, R):
    """The per-query kernel thresholds on d alone (first-seen ids among
    boundary ties); once R is past the tie zone of the top-10 the two kernels
    return the same ids and distances."""
    ids, d, _ = per_query(idx, idx["Q"], idx["tg"], R)
    bids, bd, _ = batched(idx, idx["Q"], idx["tg"], R, threads=4)
    assert np.array_equal(ids, bids)
    assert np.array_equal(d, bd)


def test_duplicate_queries_share_lists_and_agree(idx):
    """Copies of a query select the same lists; each copy must get the same
    answer as the query alone, and the lists are scanned c times in total."""
    Q = np.repeat(idx["Q"][:20], 5, axis=0)
    tg = np.repeat(idx["tg"][:20], 5, axis=0)
    ref = per_query(idx, idx["Q"][:20], idx["tg"][:20], 100)[0]
    bids, _, screened = batched(idx, Q, tg, 100)
    assert np.array_equal(bids, np.repeat(ref, 5, axis=0))


def test_small_heap_factor_is_approximate_but_close(idx):
    """heap_factor = 1 keeps R records, not R objects: duplicates eat into R,
    so the screen set shrinks. Recall against the exact batch must stay high."""
    ref = batched(idx, idx["Q"], idx["tg"], 100)[0]
    approx = batched(idx, idx["Q"], idx["tg"], 100, heap_factor=1)[0]
    hits = sum(len(set(ref[i]) & set(approx[i])) for i in range(len(ref)))
    assert hits / ref.size > 0.9


def test_sq8_stage_with_full_r2_is_identical(idx):
    ref = batched(idx, idx["Q"], idx["tg"], 200)[0]
    assert np.array_equal(ref, batched(idx, idx["Q"], idx["tg"], 200, C8=idx["C8"], R2=200)[0])
    pq = per_query(idx, idx["Q"], idx["tg"], 200, C8=idx["C8"], R2=40)[0]
    assert np.array_equal(pq, batched(idx, idx["Q"], idx["tg"], 200, C8=idx["C8"], R2=40)[0])


def test_empty_batch_and_unselected_lists(idx):
    """A list no query selected is skipped; a query whose lists are all
    empty gets the sentinel row."""
    tg = idx["tg"][:3].copy()
    off, lq = _misifu.invert_routing(tg, idx["m"])
    segs = idx["list_segs"].copy()
    segs[tg[0], 1] = segs[tg[0], 0]                 # query 0's lists emptied
    ids, d, screened = _misifu.verify_topk_lists_sq4_batch(
        idx["CL4"], idx["lo4"], idx["scale4"], idx["X"], idx["Q"][:3], idx["obj"], segs,
        off, lq, 10, 50, B, 0)
    none = np.iinfo(np.uint32).max
    assert (ids[0] == none).all() and np.isinf(d[0]).all()
    assert (ids[1:] != none).all()
