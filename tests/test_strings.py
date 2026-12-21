"""The non-vector path: misi over byte strings under the edit distance."""
import numpy as np
import pytest

from misifu import MISIFU, Strings, _misifu


def dp(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


@pytest.fixture(scope="module")
def words():
    rng = np.random.default_rng(0)
    seeds = [rng.integers(97, 123, rng.integers(6, 90), dtype=np.uint8) for _ in range(200)]
    out = set()
    for _ in range(6000):
        s = seeds[rng.integers(200)].copy()
        p = rng.integers(len(s), size=int(rng.integers(1, 6)))
        s[p] = rng.integers(97, 123, p.size)
        out.add(s.tobytes()[:len(s) - int(rng.integers(0, 3))])
    out = sorted(out)
    out = [out[i] for i in rng.permutation(len(out))]
    return Strings(out[:-50]), Strings(out[-50:])


def test_store_indexing():
    S = Strings(["ab", "", "ñu", b"xyz"])
    assert S.shape == (4,) and S[2] == "ñu".encode() and S[-1] == b"xyz"
    assert [S[1:3][i] for i in range(2)] == [b"", "ñu".encode()]
    T = S[np.array([3, 1, 0], np.uint64)]
    assert [T[i] for i in range(3)] == [b"xyz", b"", b"ab"]


def test_exact_knn_matches_dp(words):
    X, Q = words[0][:400], words[1][:8]
    ids, d = _misifu.knn_strings(X.blob, X.offsets, Q.blob, Q.offsets, 5)
    D = np.array([[dp(Q[i], X[j]) for j in range(400)] for i in range(8)])
    order = np.array([np.lexsort((np.arange(400), row))[:5] for row in D])
    assert (ids == order).all() and (d == np.take_along_axis(D, order, 1)).all()


@pytest.mark.parametrize("inner", ["brute", "graft"])
def test_string_index_end_to_end(words, inner, tmp_path):
    if inner == "graft" and not hasattr(pytest.importorskip("graft"), "StringIndex"):
        pytest.skip("installed graft has no string space")
    X, Q = words
    ix = MISIFU(alpha=0.1, k_b=16, inner=inner, n_threads=2).fit(X)
    ids, d = ix.batch_query(Q, k=10, k_s=32, C=1000)
    _, gd = _misifu.knn_strings(X.blob, X.offsets, Q.blob, Q.offsets, 10)
    assert (d <= gd[:, -1:]).mean() > 0.95                 # tie-closed recall
    i1, d1 = ix.query(Q[0], k=10, k_s=32, C=1000)
    assert (i1 == ids[0]).all() and (d1 == d[0]).all()
    ix.save(tmp_path / "a")
    back = MISIFU.load(tmp_path / "a", X, inner=inner)
    assert (back.batch_query(Q, k=10, k_s=32, C=1000)[0] == ids).all()
    with pytest.raises(ValueError):
        MISIFU.load(tmp_path / "a", np.zeros((len(X), 4), np.float32), inner="brute")
    low = MISIFU(alpha=0.1, k_b=16, inner=inner).fit(X, low_memory=True, chunk=1000,
                                                      work_dir=tmp_path / "w")
    assert (np.asarray(low.signatures) == ix.signatures).all()


def test_graft_inner_forwards_threads(monkeypatch):
    import sys, types
    seen = []
    class Idx:
        def search(self, Q, k, ef, threads): seen.append(threads)
    def build(X, **kw):
        seen.append(kw["threads"]); return Idx()
    monkeypatch.setitem(sys.modules, "graft", types.SimpleNamespace(build=build))
    from misifu import GraftInner
    g = GraftInner(n_threads=3); g.build(np.zeros((4, 2))); g.search(np.zeros((1, 2)), 1)
    g = GraftInner(n_threads=3, threads=5); g.build(np.zeros((4, 2)))
    assert seen == [3, 3, 5]
