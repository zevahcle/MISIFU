"""CoverageIndex: HSP lists and whole-signature rescoring against plain references."""
import numpy as np
import pytest

from misifu import MISIFU, CoverageIndex, Strings


def lev(a, b):
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        c = [i]
        for j, y in enumerate(b, 1):
            c.append(min(p[j] + 1, c[-1] + 1, p[j - 1] + (x != y)))
        p = c
    return p[-1]


def hsp_ref(o, S, dist, K):
    c = sorted((dist(o, s), i) for i, s in enumerate(S))[:K]
    out = []
    while c:
        h = c[0][1]
        out.append(h)
        c = [(d, i) for d, i in c[1:] if not dist(S[h], S[i]) < d]
    return out


@pytest.fixture(scope="module")
def vec():
    rng = np.random.default_rng(1)
    X = np.round(rng.normal(size=(3000, 19)) * 8).astype(np.float32)      # integers: exact distances, ties
    return X, np.round(rng.normal(size=(40, 19)) * 8).astype(np.float32)


def words(n, seed):
    rng = np.random.default_rng(seed)
    return [bytes(rng.choice(list(b"abcd"), rng.integers(3, 12)).tolist()) for _ in range(n)]


def test_hsp_vectors(vec):
    X, _ = vec
    ix = CoverageIndex(alpha=.1, K=60, inner="brute", chunk=700).fit(X)
    S = X[ix.sample_idx]
    for o in range(0, 3000, 97):
        got = ix.fwd[ix.foff[o]:ix.foff[o + 1]].tolist()
        assert got == hsp_ref(X[o], S, lambda a, b: float(((a - b) ** 2).sum()), 60)


def test_hsp_strings():
    W = words(600, 2)
    ix = CoverageIndex(alpha=.2, K=50, inner="brute").fit(Strings(W))
    S = [W[int(i)] for i in ix.sample_idx]
    for o in range(0, 600, 41):
        assert ix.fwd[ix.foff[o]:ix.foff[o + 1]].tolist() == hsp_ref(W[o], S, lev, 50)
    ids, d = ix.batch_query(Strings(W[:5]), k=1, k_s=20, C=600, kr=60)
    assert (d[:, 0] == 0).all()


@pytest.mark.parametrize("signature", ["hsp", "nearest"])
@pytest.mark.parametrize("C1", [0, 150])
def test_rescore(vec, signature, C1):
    X, Q = vec
    ix = CoverageIndex(alpha=.1, K=32, signature=signature, inner="brute").fit(X)
    n, m, kr, ks, C = len(X), len(ix.sample_idx), 100, 8, 70
    sig = [ix.fwd[ix.foff[o]:ix.foff[o + 1]] for o in range(n)]
    L = np.bincount(ix.fwd, minlength=m)
    assert (np.asarray(ix.list_lengths()) == L).all()
    terms = np.ascontiguousarray(ix.inner.search(Q, kr)[0], np.uint32)
    from misifu import _misifu
    norm = signature == "hsp"
    flat, off, _ = _misifu.batch_rescore(ix._inv, ix.foff, ix.fwd, terms, ks, C, C1, True, norm)
    for q in range(len(Q)):
        u = np.zeros(m); u[terms[q]] = np.log1p(n / L[terms[q]]) * (1 - np.log(np.arange(1, kr + 1)) / np.log(kr + 1))
        rd = set(terms[q, :ks].tolist())
        part = {o: sum(u[s] for s in sig[o] if s in rd) for o in range(n) if rd & set(sig[o].tolist())}
        c = sorted(part, key=lambda o: (-round(part[o], 4), o))      # exact ties go to the smaller id
        c = c[:C1] if C1 else c
        full = {o: u[sig[o]].sum() / (np.sqrt(len(sig[o])) if norm else 1) for o in c}
        got = flat[off[q]:off[q + 1]]
        assert len(got) == min(C, len(c))
        assert set(got.tolist()) <= set(c)
        if len(c) > C:                                  # float32 may swap near-equal scores only
            assert min(full[o] for o in got) >= sorted(full.values(), reverse=True)[C - 1] - 1e-4


def test_vote_equals_misifu(vec):
    X, Q = vec
    a = MISIFU(alpha=.1, k_b=32, inner="brute", seed=5).fit(X)
    b = CoverageIndex(alpha=.1, K=32, signature="nearest", inner="brute", seed=5).fit(X)
    ia, da = a.batch_query(Q, k=10, k_s=16, C=200, scoring="idf")
    ib, db = b.batch_query(Q, k=10, k_s=16, C=200, rescore=False)
    assert (ia == ib).all() and (da == db).all()


def test_threads(vec):
    X, Q = vec
    r = []
    for t in (1, 3, 8):
        ix = CoverageIndex(alpha=.1, K=64, inner="brute", n_threads=t).fit(X)
        r.append((ix.fwd, ix._inv.list_prefix(3, 10**6), *ix.batch_query(Q, k_s=8, C=100, kr=128, C1=300)))
    for x in r[1:]:
        assert all(np.array_equal(p, q) for p, q in zip(r[0], x))


def test_sample_member_keeps_its_hsp():
    """d(o, s) and d(h, s) must agree exactly when o is the sample point h."""
    X = np.random.default_rng(3).normal(size=(2000, 50)).astype(np.float32)
    ix = CoverageIndex(alpha=.1, K=80, inner="brute").fit(X)
    S = X[ix.sample_idx]
    for p, o in list(enumerate(ix.sample_idx.astype(int)))[::17]:
        sig = ix.fwd[ix.foff[o]:ix.foff[o + 1]].tolist()
        rest = [s for s in np.argsort(((S - X[o]) ** 2).sum(1))[:80].tolist() if s != p]
        assert sig[:2] == [p, rest[0]]                  # itself, then its nearest: nothing dropped by itself
