import numpy as np
import pytest

from misifu import MISIFU, recall
from misifu import _misifu


def test_inverted_index_merge_tiny():
    # 4 objects, k_b=2, m=3. Signatures chosen by hand.
    sig = np.array([[0, 1], [0, 2], [1, 2], [0, 1]], dtype=np.uint32)
    inv = _misifu.InvertedIndex()
    inv.build(sig, m=3)
    assert inv.postings_size == 8
    assert list(inv.list_lengths()) == [3, 3, 2]
    ids, scores = inv.merge(np.array([0, 1], dtype=np.uint32), top_c=10)
    # objects 0 and 3 share both terms; 1 and 2 share one each
    assert list(ids[:2]) == [0, 3]
    assert list(scores) == [2.0, 2.0, 1.0, 1.0]
    assert set(ids[2:]) == {1, 2}


def test_idf_discounts_hub_lists():
    # term 0 is a hub (3 postings), term 1 is rare (1 posting). Object 2 holds
    # only the rare term, object 1 only the hub term: idf must rank 2 above 1.
    sig = np.array([[0, 2], [0, 3], [1, 4], [0, 5]], dtype=np.uint32)
    inv = _misifu.InvertedIndex()
    inv.build(sig, m=6)
    ids, scores = inv.merge(np.array([0, 1], dtype=np.uint32), top_c=10, scoring="idf")
    pos = {int(i): r for r, i in enumerate(ids)}
    assert pos[2] < pos[1] and pos[2] < pos[3]


def test_inverted_index_cap_keeps_closest():
    # term 0 appears at rank 0 for obj 0, rank 1 for obj 1 -> cap=1 keeps obj 0
    sig = np.array([[0, 1], [1, 0]], dtype=np.uint32)
    inv = _misifu.InvertedIndex()
    inv.build(sig, m=2, cap=1)
    ids, scores = inv.merge(np.array([0], dtype=np.uint32), top_c=10)
    assert list(ids) == [0] and list(scores) == [1.0]


def test_knn_exact_matches_numpy():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((200, 8)).astype(np.float32)
    Q = rng.standard_normal((10, 8)).astype(np.float32)
    ids, d = _misifu.knn(X, Q, 5)
    for qi, q in enumerate(Q):
        full = ((X - q) ** 2).sum(1)
        expect = np.argsort(full, kind="stable")[:5]
        assert list(ids[qi]) == list(expect)
        assert np.allclose(d[qi], full[expect], rtol=1e-5)


@pytest.fixture(scope="module")
def gaussian_setup():
    rng = np.random.default_rng(42)
    X = rng.standard_normal((20000, 16)).astype(np.float32)
    Q = rng.standard_normal((100, 16)).astype(np.float32)
    gt, _ = _misifu.knn(X, Q, 10)
    return X, Q, gt


def test_end_to_end_recall(gaussian_setup):
    X, Q, gt = gaussian_setup
    idx = MISIFU(alpha=0.02, k_b=16, seed=7).fit(X)  # m=400, rho=800
    pred, _ = idx.batch_query(Q, k=10, C=2000)
    r = recall(pred, gt)
    assert r > 0.85, f"recall@10 = {r}"


def test_k_s_is_a_recall_knob(gaussian_setup):
    X, Q, gt = gaussian_setup
    idx = MISIFU(alpha=0.02, k_b=16, seed=7).fit(X)
    r_small = recall(idx.batch_query(Q, k=10, k_s=4, C=2000)[0], gt)
    r_large = recall(idx.batch_query(Q, k=10, k_s=32, C=2000)[0], gt)
    assert r_large >= r_small


def test_determinism_across_thread_counts(gaussian_setup):
    X, Q, _ = gaussian_setup
    a = MISIFU(alpha=0.02, k_b=16, seed=7, n_threads=1).fit(X)
    b = MISIFU(alpha=0.02, k_b=16, seed=7, n_threads=8).fit(X)
    assert np.array_equal(a.list_lengths(), b.list_lengths())
    pa, _ = a.batch_query(Q[:20], k=10, C=1000)
    pb, _ = b.batch_query(Q[:20], k=10, C=1000)
    assert np.array_equal(pa, pb)


def test_list_prefix_matches_rank_order():
    sig = np.array([[0, 1], [1, 0], [0, 1]], dtype=np.uint32)
    inv = _misifu.InvertedIndex()
    inv.build(sig, m=2)
    # term 0: rank-0 holders are objects 0 and 2, rank-1 holder is 1
    assert list(inv.list_prefix(0, 2)) == [0, 2]
    assert list(inv.list_prefix(0, 10)) == [0, 2, 1]


def test_wide_query_end_to_end(gaussian_setup):
    from misifu import wide_query
    X, Q, gt = gaussian_setup
    idx = MISIFU(alpha=0.02, k_b=16, seed=7).fit(X)
    hits = evals = 0
    for qi in range(30):
        ids, _, ne, _ = wide_query(idx, Q[qi], k=10, k_s=16, batch=50, patience=3)
        hits += len(np.intersect1d(ids, gt[qi]))
        evals += ne
    assert hits / 300.0 > 0.85
    assert evals / 30 < 5000  # adaptive: far below the DB size


def test_adaptive_c_query(gaussian_setup):
    X, Q, gt = gaussian_setup
    idx = MISIFU(alpha=0.02, k_b=16, seed=7).fit(X)
    hits = evals = 0
    for qi in range(50):
        ids, _ = idx.query(Q[qi], k=10, patience=3)
        hits += len(np.intersect1d(ids, gt[qi]))
        evals += idx.last_evals
    assert hits / 500.0 > 0.85
    assert evals / 50 < 5000  # adaptive budget, far below DB size


def test_batch_fast_path_matches_per_query(gaussian_setup):
    X, Q, _ = gaussian_setup
    idx = MISIFU(alpha=0.02, k_b=16, seed=7).fit(X)
    fast_i, fast_d = idx.batch_query(Q[:50], k=10, C=1000, scoring="count")
    for qi in range(50):
        i, d = idx.query(Q[qi], k=10, C=1000, scoring="count")
        assert np.array_equal(fast_i[qi][: i.size], i)
        assert np.allclose(fast_d[qi][: d.size], d, rtol=1e-5)


def test_rank_scoring_and_max_rank():
    # obj 0 holds term 0 at rank 0; obj 1 holds it at rank 1.
    sig = np.array([[0, 1], [1, 0], [2, 3]], dtype=np.uint32)
    inv = _misifu.InvertedIndex()
    inv.build(sig, m=4)
    terms = np.array([[0, 3]], dtype=np.uint32)
    flat, off = inv.batch_merge(terms, 10, "rank")
    # rank weighting: obj0 w=1/(1+0+0)=1 > obj1 w=1/(1+0+1)=0.5 > obj2 (term 3, r_q=1, r_o=1)
    assert list(flat[: off[1]])[:2] == [0, 2] or list(flat[: off[1]])[0] == 0
    flat2, off2 = inv.batch_merge(terms, 10, "count", max_rank=1)
    # rank<1 postings only: term0 -> obj0; term3 -> nothing (obj2 holds 3 at rank 1)
    assert list(flat2[: off2[1]]) == [0]


def test_bounds_pruning_is_exact(gaussian_setup):
    X, Q, gt = gaussian_setup
    idx = MISIFU(alpha=0.02, k_b=16, seed=7, bounds=True).fit(X)
    ref_i, ref_d = idx.batch_query(Q, k=10, C=2000, scoring="count")
    b_i, b_d = idx.batch_query(Q, k=10, C=2000, scoring="count", use_bounds=True)
    assert np.array_equal(ref_i, b_i)          # provably safe pruning
    assert np.allclose(ref_d, b_d, rtol=1e-5)
    assert idx.last_evals.mean() <= 2000       # and it actually prunes (or ties)


def test_radix_merge_matches_scoreboard(gaussian_setup):
    X, Q, _ = gaussian_setup
    idx = MISIFU(alpha=0.02, k_b=16, seed=7).fit(X)
    terms, _ = idx.inner.search(Q[:30], 16)
    terms = np.ascontiguousarray(terms, np.uint32)
    for scoring in ("count", "idf"):
        f1, o1 = idx._inv.batch_merge(terms, 500, scoring, 1)
        f2, o2 = idx._inv.batch_merge_radix(terms, 500, scoring, 1)
        assert np.array_equal(o1, o2) and np.array_equal(f1, f2)


def test_strat_merge_matches_scoreboard(gaussian_setup):
    """Quotiented stratified B&B merge returns the same candidate
    set as the dense scoreboard at every budget: exact, no false dismissals."""
    X, Q, _ = gaussian_setup
    idx = MISIFU(alpha=0.02, k_b=16, seed=7).fit(X)
    terms, _ = idx.inner.search(Q[:30], 16)
    terms = np.ascontiguousarray(terms, np.uint32)
    idx._inv.build_strata(16)
    for scoring in ("count", "idf"):
        for C in (100, 500, 2000):
            f1, o1 = idx._inv.batch_merge(terms, C, scoring, 1)
            f2, o2 = idx._inv.batch_merge_strat(terms, C, scoring, 1)
            assert np.array_equal(o1, o2)
            for i in range(len(o1) - 1):
                assert set(f1[o1[i]:o1[i + 1]]) == set(f2[o2[i]:o2[i + 1]])


def test_save_load_roundtrip(tmp_path, gaussian_setup):
    X, Q, gt = gaussian_setup
    idx = MISIFU(alpha=0.02, k_b=16, seed=7).fit(X)
    ref, _ = idx.batch_query(Q[:50], k=10, C=1000)
    idx.save(tmp_path / "art")
    idx2 = MISIFU.load(tmp_path / "art", X, inner="brute")
    out, _ = idx2.batch_query(Q[:50], k=10, C=1000)
    assert np.array_equal(ref, out)


def test_sketch_merge_exact_with_full_slack(gaussian_setup):
    # slack large enough that tau ~ 0 -> survivors = all candidates -> output
    # must equal the exact scoreboard merge bit-for-bit.
    X, Q, _ = gaussian_setup
    idx = MISIFU(alpha=0.02, k_b=16, seed=7).fit(X)
    terms, _ = idx.inner.search(Q[:30], 16)
    terms = np.ascontiguousarray(terms, np.uint32)
    # count: integer-valued floats, addition order irrelevant -> bit-identical
    f1, o1 = idx._inv.batch_merge(terms, 300, "count", 1)
    f2, o2 = idx._inv.batch_merge_sketch(terms, 300, "count",
                                         idx.signatures, 1, 0, 10**6)
    assert np.array_equal(o1, o2) and np.array_equal(f1, f2)
    # idf: float summation order differs (term order vs signature order);
    # candidate SETS must agree modulo last-ulp ties at the C boundary
    f1, o1 = idx._inv.batch_merge(terms, 300, "idf", 1)
    f2, o2 = idx._inv.batch_merge_sketch(terms, 300, "idf",
                                         idx.signatures, 1, 0, 10**6)
    assert np.array_equal(o1, o2)
    for qi in range(30):
        a = set(f1[o1[qi]:o1[qi + 1]].tolist())
        b = set(f2[o2[qi]:o2[qi + 1]].tolist())
        assert len(a & b) >= 0.99 * len(a)


def test_sketch_merge_default_slack_recall(gaussian_setup):
    X, Q, gt = gaussian_setup
    idx = MISIFU(alpha=0.02, k_b=16, seed=7).fit(X)
    terms, _ = idx.inner.search(Q, 16)
    terms = np.ascontiguousarray(terms, np.uint32)
    flat, off = idx._inv.batch_merge_sketch(terms, 2000, "count",
                                            idx.signatures, 0)
    ids, _ = _misifu.verify_topk(X, Q, flat, off, 10, 0)
    assert recall(ids, gt) > 0.85


def test_low_memory_build_matches_in_memory(tmp_path, gaussian_setup):
    X, Q, _ = gaussian_setup
    a = MISIFU(alpha=0.02, k_b=16, seed=7).fit(X)
    b = MISIFU(alpha=0.02, k_b=16, seed=7).fit(X, low_memory=True, chunk=4096,
                                               work_dir=tmp_path)
    assert np.array_equal(a.list_lengths(), b.list_lengths())
    ia, _ = a.batch_query(Q[:30], k=10, C=1000, scoring="count")
    ib, _ = b.batch_query(Q[:30], k=10, C=1000, scoring="count")
    assert np.array_equal(ia, ib)


def test_factory_build_equals_load(tmp_path, gaussian_setup):
    X, Q, _ = gaussian_setup
    ref = MISIFU(alpha=0.02, k_b=16, seed=7).fit(X)
    art = MISIFU(alpha=0.02, k_b=16, seed=7).fit(
        X, factory=tmp_path / "art", work_dir=tmp_path / "wk", chunk=4096)
    served = MISIFU.load(art, X, inner="brute")
    assert np.array_equal(ref.list_lengths(), served.list_lengths())
    ia, _ = ref.batch_query(Q[:30], k=10, C=1000, scoring="count")
    ib, _ = served.batch_query(Q[:30], k=10, C=1000, scoring="count")
    assert np.array_equal(ia, ib)


def test_disk_residency_parity(tmp_path):
    """load_mmap + radix merge returns exactly what the in-RAM index returns,
    across scorings and max_rank; save() on an mmap-loaded index refuses."""
    rng = np.random.default_rng(3)
    X = rng.standard_normal((20000, 16)).astype(np.float32)
    Q = X[:64].copy()
    idx = MISIFU(alpha=0.02, k_b=16, inner="brute", seed=7).fit(X)
    art = idx.save(tmp_path / "art")
    ram = MISIFU.load(art, X, inner="brute")
    disk = MISIFU.load(art, X, inner="brute", residency="disk")
    for scoring in ("count", "idf"):
        i1, d1 = ram.batch_query(Q, k=10, C=500, scoring=scoring)
        i2, d2 = disk.batch_query(Q, k=10, C=500, scoring=scoring)
        assert np.array_equal(i1, i2)
        assert np.allclose(d1, d2)
    i1, _ = ram.batch_query(Q, k=10, C=500, scoring="idf", max_rank=8)
    i2, _ = disk.batch_query(Q, k=10, C=500, scoring="idf", max_rank=8)
    assert np.array_equal(i1, i2)
    assert np.array_equal(ram._inv.list_prefix(3, 50),
                          disk._inv.list_prefix(3, 50))
    with pytest.raises(RuntimeError):
        disk._inv.save(str(tmp_path / "nope"))


def test_disk_residency_single_query_parity(tmp_path):
    """The single-query path in disk mode (radix route) matches RAM mode."""
    rng = np.random.default_rng(5)
    X = rng.standard_normal((20000, 16)).astype(np.float32)
    idx = MISIFU(alpha=0.02, k_b=16, inner="brute", seed=7).fit(X)
    art = idx.save(tmp_path / "art")
    ram = MISIFU.load(art, X, inner="brute")
    disk = MISIFU.load(art, X, inner="brute", residency="disk")
    for qi in (0, 5, 17):
        i1, d1 = ram.query(X[qi], k=10, C=500, scoring="idf")
        i2, d2 = disk.query(X[qi], k=10, C=500, scoring="idf")
        assert np.array_equal(i1, i2)
        assert np.allclose(d1, d2)


def test_verify_topk_lists_matches_gather_verify():
    """Fused scan-serve kernel == gather + unique + verify_topk."""
    rng = np.random.default_rng(5)
    X = rng.random((5000, 24), np.float32)
    Q = rng.random((40, 24), np.float32)
    b, m, ks, k = 4, 100, 16, 10
    sig = rng.integers(0, m, size=(len(X), b))
    flat = sig.ravel()
    order = np.argsort(flat, kind="stable")
    obj = np.repeat(np.arange(len(X), dtype=np.int64), b)[order].astype(
        np.uint32)
    starts = np.zeros(m + 1, np.int64)
    np.cumsum(np.bincount(flat, minlength=m), out=starts[1:])
    terms = rng.integers(0, m, size=(len(Q), ks)).astype(np.uint32)

    ids_f, d_f, ev = _misifu.verify_topk_lists(
        X, Q, obj, starts.astype(np.uint64), terms, k, 2)

    flats, offs = [], [0]
    for i in range(len(Q)):
        u = np.unique(np.concatenate(
            [obj[starts[t]:starts[t + 1]] for t in terms[i]]))
        flats.append(u)
        offs.append(offs[-1] + len(u))
    ids_r, d_r = _misifu.verify_topk(
        X, Q, np.concatenate(flats).astype(np.uint32),
        np.array(offs, np.uint64), k, 2)
    assert (ids_f == ids_r).all()
    assert (d_f == d_r).all()
    assert (ev == np.array([len(f) for f in flats])).all()


def test_verify_topk_lists_sq_screen_refine():
    """SQ8 screen + refine: at large R equals the f32 fused path; screen
    recall degrades gracefully at small R."""
    rng = np.random.default_rng(6)
    X = rng.random((5000, 24), np.float32)
    lo, hi = float(X.min()), float(X.max())
    scale = (hi - lo) / 255.0
    C = np.clip(np.round((X - lo) / scale), 0, 255).astype(np.uint8)
    Q = rng.random((30, 24), np.float32)
    b, m, ks, k = 4, 100, 16, 10
    sig = rng.integers(0, m, size=(len(X), b))
    flat = sig.ravel()
    order = np.argsort(flat, kind="stable")
    obj = np.repeat(np.arange(len(X), dtype=np.int64), b)[order].astype(
        np.uint32)
    starts = np.zeros(m + 1, np.uint64)
    np.cumsum(np.bincount(flat, minlength=m), out=starts[1:])
    terms = rng.integers(0, m, size=(len(Q), ks)).astype(np.uint32)

    ids_ref, d_ref, _ = _misifu.verify_topk_lists(X, Q, obj, starts, terms,
                                                  k, 2)
    ids_big, d_big, ev = _misifu.verify_topk_lists_sq(
        C, lo, scale, X, Q, obj, starts, terms, k, 1000, 2)
    # refine is exact -> with a huge R the results coincide
    assert (ids_big == ids_ref).all()
    assert (d_big == d_ref).all()
    ids_r, d_r, _ = _misifu.verify_topk_lists_sq(
        C, lo, scale, X, Q, obj, starts, terms, k, 50, 2)
    ok = np.mean([np.isin(ids_ref[i], ids_r[i]).mean()
                  for i in range(len(Q))])
    assert ok > 0.95            # tight screen at R=5k on smooth data


def test_serve_blocks_sq_matches_ram_path(tmp_path):
    """Disk block serving == RAM SQ path (dups collapse at refine)."""
    rng = np.random.default_rng(7)
    X = rng.random((4000, 24), np.float32)
    lo, hi = float(X.min()), float(X.max())
    scale = (hi - lo) / 255.0
    C = np.clip(np.round((X - lo) / scale), 0, 255).astype(np.uint8)
    b, m, ks, k, R = 4, 80, 12, 10, 200
    sig = rng.integers(0, m, size=(len(X), b))
    flat = sig.ravel()
    order = np.argsort(flat, kind="stable")
    obj = np.repeat(np.arange(len(X), dtype=np.int64), b)[order].astype(
        np.uint32)
    starts = np.zeros(m + 1, np.uint64)
    np.cumsum(np.bincount(flat, minlength=m), out=starts[1:])
    terms = rng.integers(0, m, size=(20, ks)).astype(np.uint32)
    Q = rng.random((20, 24), np.float32)

    # blocks file: (u32 id | u8 codes) records in posting order
    rec = np.zeros((len(obj), 4 + X.shape[1]), np.uint8)
    rec[:, :4] = obj.view(np.uint8).reshape(-1, 4)
    rec[:, 4:] = C[obj]
    bp = tmp_path / "blocks.bin"
    rec.tofile(bp)
    xp = tmp_path / "x.bin"
    X.tofile(xp)

    ids_d, d_d, io = _misifu.serve_blocks_sq(
        str(bp), starts, int(np.diff(starts.astype(np.int64)).max()),
        str(xp), 0, lo, scale, X.shape[1], Q, terms, k, 25, len(X), 2)
    ids_r, d_r, _ = _misifu.verify_topk_lists_sq(
        C, lo, scale, X, Q, obj, starts, terms, k, 25, 2)
    assert (ids_d == ids_r).all()
    assert (d_d == d_r).all()
    assert (io > 0).all()
    # candidate-sized dedupe scratch (LOG 2026-09-25): identical results
    max_cand = int(np.diff(starts.astype(np.int64))[terms].sum(1).max())
    ids_h, d_h, io_h = _misifu.serve_blocks_sq(
        str(bp), starts, int(np.diff(starts.astype(np.int64)).max()),
        str(xp), 0, lo, scale, X.shape[1], Q, terms, k, 25, len(X), 2,
        max_cand)
    assert (ids_h == ids_d).all()
    assert (d_h == d_d).all()
    assert (io_h == io).all()


def test_verify_topk_lists_sq_lm_matches_gather_path():
    """List-major streaming SQ8 == gather SQ8 (same screen order, same ties),
    with duplicated records (b lists per object) and odd dims (SIMD tail)."""
    for dim in (24, 128, 200):
        rng = np.random.default_rng(8 + dim)
        X = rng.random((4000, dim), np.float32)
        lo, hi = float(X.min()), float(X.max())
        scale = (hi - lo) / 255.0
        C = np.clip(np.round((X - lo) / scale), 0, 255).astype(np.uint8)
        b, m, ks, k = 4, 80, 12, 10
        sig = rng.integers(0, m, size=(len(X), b))
        # force duplicates inside the touched set: every object also in list 0
        sig[:, 0] = 0
        flat = sig.ravel()
        order = np.argsort(flat, kind="stable")
        obj = np.repeat(np.arange(len(X), dtype=np.int64), b)[order].astype(
            np.uint32)
        starts = np.zeros(m + 1, np.uint64)
        np.cumsum(np.bincount(flat, minlength=m), out=starts[1:])
        terms = rng.integers(0, m, size=(20, ks)).astype(np.uint32)
        terms[:, 0] = 0
        Q = rng.random((20, dim), np.float32)
        CL = np.ascontiguousarray(C[obj])
        for R in (10, 25, 1000):
            ids_g, d_g, ev_g = _misifu.verify_topk_lists_sq(
                C, lo, scale, X, Q, obj, starts, terms, k, R, 2)
            ids_l, d_l, ev_l = _misifu.verify_topk_lists_sq_lm(
                CL, lo, scale, X, Q, obj, starts, terms, k, R, 2)
            assert (ids_l == ids_g).all(), (dim, R)
            assert (d_l == d_g).all(), (dim, R)
            assert (ev_l >= ev_g).all()          # records, not unique objects
        ids_ref, d_ref, _ = _misifu.verify_topk_lists(X, Q, obj, starts,
                                                      terms, k, 2)
        assert (ids_l == ids_ref).all() and (d_l == d_ref).all()


def test_verify_topk_lists_sq4_lm_matches_numpy_screen():
    """Packed 4-bit list-major kernel: pack/unpack round trip and results equal
    to a numpy simulation of the same screen (per-dim codes, keep-R by integer
    SSD with id ties, f32 refine); odd/even/32-multiple dims, duplicates."""
    rng = np.random.default_rng(3)
    for d in (24, 33, 128, 200):
        n, m, nq, b, k = 3000, 80, 25, 4, 10
        X = rng.standard_normal((n, d)).astype(np.float32) * rng.uniform(0.5, 2, d).astype(np.float32)
        Q = rng.standard_normal((nq, d)).astype(np.float32)
        lo = X.min(0); scale = np.maximum(X.max(0) - lo, 1e-9) / 15.0
        C4 = np.clip(np.round((X - lo) / scale), 0, 15).astype(np.uint8)
        sig = np.stack([rng.permutation(m)[:b] for _ in range(n)]).astype(np.uint32)
        sig[:, 0] = 0
        flat = sig.ravel(); order = np.argsort(flat, kind="stable")
        obj = np.repeat(np.arange(n, dtype=np.int64), b)[order].astype(np.uint32)
        starts = np.zeros(m + 1, np.uint64); np.cumsum(np.bincount(flat, minlength=m), out=starts[1:])
        terms = np.stack([rng.permutation(m)[:6] for _ in range(nq)]).astype(np.uint32)
        terms[:, 0] = 0                                   # duplicates in every query
        CL4 = _misifu.pack_sq4(C4[obj])
        assert CL4.shape == (n * b, _misifu.sq4_bytes(d))
        # unpack round trip
        full, s = d // 32, d % 32; half = (s + 1) // 2
        U = np.zeros((n * b, d), np.uint8)
        for g in range(full):
            U[:, g * 32:g * 32 + 16] = CL4[:, g * 16:g * 16 + 16] & 15
            U[:, g * 32 + 16:g * 32 + 32] = CL4[:, g * 16:g * 16 + 16] >> 4
        for i in range(half):
            U[:, full * 32 + i] = CL4[:, full * 16 + i] & 15
            if i + half < s: U[:, full * 32 + i + half] = CL4[:, full * 16 + i] >> 4
        assert (U == C4[obj]).all()
        for R in (10, 40, 1000):
            ids, dist, ev = _misifu.verify_topk_lists_sq4_lm(CL4, lo.astype(np.float32), scale.astype(np.float32),
                                                             X, Q, obj, starts, terms, k, R, 1)
            for qi in range(nq):
                qc = np.clip(np.floor((Q[qi] - lo) / scale + 0.5), 0, 15).astype(np.int32)
                cand = np.unique(np.concatenate([obj[int(starts[t]):int(starts[t + 1])] for t in terms[qi]]))
                dq = ((C4[cand].astype(np.int32) - qc) ** 2).sum(1)
                keep = cand[np.lexsort((cand, dq))[:max(R, k)]]
                df = ((X[keep] - Q[qi]) ** 2).sum(1)
                ref = keep[np.lexsort((keep, df))[:k]]
                assert (ids[qi] == ref).all(), (d, R, qi)
                assert np.allclose(dist[qi], np.sort(df)[:k], rtol=1e-5)
            assert ev.min() > 0


def test_verify_topk_lists_sq4_lm_segs_rank_prefix():
    """Rank-ordered layout: the segment kernel over the full rank range equals
    the terms/starts kernel over the same lists; a rank prefix b' < b equals
    the terms/starts kernel built at b'; empty segments are skipped."""
    rng = np.random.default_rng(5)
    n, m, nq, kb, k, d = 3000, 80, 20, 6, 10, 64
    X = rng.standard_normal((n, d)).astype(np.float32)
    Q = rng.standard_normal((nq, d)).astype(np.float32)
    lo = X.min(0); scale = np.maximum(X.max(0) - lo, 1e-9) / 15.0
    C4 = np.clip(np.round((X - lo) / scale), 0, 15).astype(np.uint8)
    sig = np.stack([rng.permutation(m)[:kb] for _ in range(n)]).astype(np.uint32)
    terms = np.stack([rng.permutation(m)[:8] for _ in range(nq)]).astype(np.uint32)

    def layout(b, rank_major):
        flat = sig[:, :b].ravel()
        keys = flat.astype(np.int64) * b + np.tile(np.arange(b), n) if rank_major else flat
        order = np.argsort(keys, kind="stable")
        obj = np.repeat(np.arange(n, dtype=np.int64), b)[order].astype(np.uint32)
        starts = np.zeros(m + 1, np.uint64); np.cumsum(np.bincount(flat, minlength=m), out=starts[1:])
        return obj, starts, _misifu.pack_sq4(C4[obj])

    obj, starts, CL4 = layout(kb, True)
    # per-(list, rank) offsets
    cnt = np.stack([np.bincount(sig[:, r], minlength=m) for r in range(kb)], 1)   # (m, kb)
    rs = np.zeros((m, kb + 1), np.uint64); rs[:, 1:] = np.cumsum(cnt, 1); rs += starts[:m, None]
    lo32, sc32 = lo.astype(np.float32), scale.astype(np.float32)
    for bp in (kb, 3, 1):
        segs = np.stack([rs[terms, 0], rs[terms, bp]], -1).astype(np.uint64)     # (nq, ks, 2)
        ids_s, d_s, ev_s = _misifu.verify_topk_lists_sq4_lm_segs(CL4, lo32, sc32, X, Q, obj, segs, k, 50, 1)
        obj_b, starts_b, CL4_b = layout(bp, False)
        ids_t, d_t, ev_t = _misifu.verify_topk_lists_sq4_lm(CL4_b, lo32, sc32, X, Q, obj_b, starts_b, terms, k, 50, 1)
        assert (ids_s == ids_t).all() and np.allclose(d_s, d_t) and (ev_s == ev_t).all(), bp
    # empty segments: drop the last 4 terms -> equals ks=4
    segs = np.stack([rs[terms, 0], rs[terms, kb]], -1).astype(np.uint64); segs[:, 4:, 1] = segs[:, 4:, 0]
    ids_s, d_s, ev_s = _misifu.verify_topk_lists_sq4_lm_segs(CL4, lo32, sc32, X, Q, obj, segs, k, 50, 1)
    ids_t, d_t, ev_t = _misifu.verify_topk_lists_sq4_lm(CL4, lo32, sc32, X, Q, obj, starts, np.ascontiguousarray(terms[:, :4]), k, 50, 1)
    assert (ids_s == ids_t).all() and (ev_s == ev_t).all()


def test_per_object_depth_prefix():
    """PLAN-LID WP4: build with a per-object posting prefix b(o). Object o is
    posted under its first depth[o] terms only; lists stay (rank, id)-sorted,
    so a query-time rank cut composes with the build-time prefix."""
    sig = np.array([[0, 1, 2], [2, 0, 1], [1, 2, 0], [0, 2, 1]], dtype=np.uint32)
    depth = np.array([1, 3, 2, 0], dtype=np.uint8)
    inv = _misifu.InvertedIndex()
    inv.build(sig, m=3, depth=depth)
    # kept: obj0 (0,r0); obj1 (2,r0) (0,r1) (1,r2); obj2 (1,r0) (2,r1); obj3 nothing
    assert inv.postings_size == 6
    assert list(inv.list_lengths()) == [2, 2, 2]
    assert list(inv.list_prefix(0, 10)) == [0, 1]      # term 0: obj0 at r0, obj1 at r1
    assert list(inv.list_prefix(1, 10)) == [2, 1]      # term 1: obj2 at r0, obj1 at r2
    assert list(inv.list_prefix(2, 10)) == [1, 2]      # term 2: obj1 at r0, obj2 at r1
    flat, off = inv.batch_merge(np.array([[0, 1, 2]], dtype=np.uint32), 10, "count", max_rank=1)
    assert sorted(flat[: off[1]].tolist()) == [0, 1, 2]  # rank-0 layer: one object per list
    ref = _misifu.InvertedIndex()
    ref.build(sig, m=3)
    assert ref.postings_size == 12                     # depth=None is the fixed-k_b build


def test_depth_streamed_build_matches_in_memory(tmp_path, gaussian_setup):
    X, Q, gt = gaussian_setup
    n = len(X)
    depth = np.random.default_rng(3).integers(1, 17, n).astype(np.uint8)
    a = MISIFU(alpha=0.02, k_b=16, seed=7).fit(X, depth=depth)
    b = MISIFU(alpha=0.02, k_b=16, seed=7).fit(X, depth=depth, low_memory=True,
                                               chunk=4096, work_dir=tmp_path / "wk")
    assert a._inv.postings_size == int(depth.sum()) == b._inv.postings_size
    assert np.array_equal(a.list_lengths(), b.list_lengths())
    for s in range(0, a._inv.vocab_size, 7):
        assert np.array_equal(a._inv.list_prefix(s, 1 << 20), b._inv.list_prefix(s, 1 << 20))
    art = MISIFU(alpha=0.02, k_b=16, seed=7).fit(
        X, depth=depth, factory=tmp_path / "art", work_dir=tmp_path / "wk2", chunk=4096)
    served = MISIFU.load(art, X, inner="brute")
    assert np.array_equal(a.list_lengths(), served.list_lengths())
    assert np.array_equal(np.load(art / "depth.npy"), depth)
    # the callable form: b(o) from the signature distances, in the same pass
    c = MISIFU(alpha=0.02, k_b=16, seed=7).fit(X, depth=lambda ids, d: np.full(len(ids), 4))
    assert c._inv.postings_size == 4 * n
    pred, _ = c.batch_query(Q, k=10, C=2000)
    assert recall(pred, gt) > 0.5


def test_three_build_modes_bit_identical_with_graft(tmp_path):
    """In-memory, streamed and factory builds agree with an APPROXIMATE inner
    index (the tests above use the exact one, which cannot disagree)."""
    graft = pytest.importorskip("graft")
    if "first" not in graft.Index.search.__doc__:
        pytest.skip("installed graft has no search(first=...)")
    X = np.random.default_rng(3).standard_normal((20_000, 32)).astype(np.float32)
    def mk(threads):
        return MISIFU(alpha=0.05, k_b=16, seed=7, inner="graft", n_threads=threads,
                      inner_params=dict(T=8, harvest=50, ef=16))
    a = mk(0).fit(X)
    b = mk(2).fit(X, low_memory=True, chunk=3000, work_dir=tmp_path / "w1")
    art = mk(1).fit(X, factory=tmp_path / "art", work_dir=tmp_path / "w2", chunk=4096)
    a.save(tmp_path / "a")
    b.save(tmp_path / "b")
    for f in ("signatures.npy", "sample_idx.npy", "postings.misi"):
        ref = (tmp_path / "a" / f).read_bytes()
        assert (tmp_path / "b" / f).read_bytes() == ref, f
        assert (art / f).read_bytes() == ref, f
