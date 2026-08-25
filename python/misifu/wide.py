"""Wide search: adaptive query-time navigation over the implicit graph.

Interleaves two widening operators with a patience-based stopping rule:
  (a) score-deepening  - verify the next batch down the merge ranking;
  (b) neighbor-expansion - expand best verified candidates through their
      signatures, reading rank-sorted posting-list prefixes (idf-weighted votes).
Cost is counted in true-distance evaluations; the inner search sigma(m) is
paid once at seeding, same as fixed-C search.
"""
import numpy as np


def wide_query(idx, q, k=10, k_s=64, batch=100, patience=3, expansions=4,
               r=8, prefix=16, scoring="idf", max_evals=20000, stats=False):
    """Return (ids, dists, n_evals, rounds) for the approximate k-NN of q.

    stats=True appends a diagnostics dict: provenance of the final top-k
    (operator (a) vs (b)), whether (b)-found neighbors were reachable by (a) at
    all, and the evaluation count at the last improvement (oracle-stop budget).
    """
    X = idx._X
    q = np.ascontiguousarray(q, dtype=np.float32).reshape(1, -1)
    terms, _ = idx.inner.search(q, k_s)
    ranking, _ = idx._inv.merge(np.ascontiguousarray(terms[0], np.uint32),
                                2**31 - 1, scoring)
    sigs = idx.signatures
    idf = np.log1p(X.shape[0] / np.maximum(idx._ll, 1.0))

    verified = {}                      # id -> squared L2 distance
    src = {}                           # id -> 'a' | 'b' (which operator found it)

    def verify(ids_iter, tag):
        new = [int(i) for i in ids_iter if int(i) not in verified]
        if not new:
            return
        d = ((X[np.asarray(new, dtype=np.int64)] - q) ** 2).sum(axis=1)
        verified.update(zip(new, d.astype(float)))
        for i in new:
            src[i] = tag

    merge_ptr = 0
    evals_at_improve = 0
    exp_pool = {}                      # id -> accumulated idf weight
    expanded = set()
    best_kth = np.inf
    stall = rounds = 0
    while stall < patience and len(verified) < max_evals:
        rounds += 1
        # (a) score-deepening
        verify(ranking[merge_ptr:merge_ptr + batch], 'a')
        merge_ptr += batch
        # (b) neighbor-expansion from the best unexpanded verified candidates
        done = 0
        for o in sorted(verified, key=verified.get):
            if done >= expansions:
                break
            if o in expanded:
                continue
            expanded.add(o)
            done += 1
            for s in sigs[o][:r]:
                w = idf[s]
                for oid in idx._inv.list_prefix(int(s), prefix):
                    oid = int(oid)
                    if oid not in verified:
                        exp_pool[oid] = exp_pool.get(oid, 0.0) + w
        if exp_pool:
            top = sorted(exp_pool, key=exp_pool.get, reverse=True)[:batch]
            for t in top:
                del exp_pool[t]
            verify(top, 'b')
        # progress check on the k-th best verified distance
        ds = sorted(verified.values())[:k]
        kth = ds[-1] if len(ds) >= k else np.inf
        if kth < best_kth - 1e-12:
            best_kth, stall = kth, 0
            evals_at_improve = len(verified)
        else:
            stall += 1

    ids = sorted(verified, key=verified.get)[:k]
    out = (np.asarray(ids, dtype=np.uint32),
           np.asarray([verified[i] for i in ids], dtype=np.float32),
           len(verified), rounds)
    if stats:
        rank_set = set(int(i) for i in ranking)
        from_b = [i for i in ids if src.get(i) == 'b']
        return out + (dict(
            topk_from_b=len(from_b),
            topk_from_b_unreachable_by_a=sum(1 for i in from_b
                                             if i not in rank_set),
            evals_at_last_improve=evals_at_improve), )
    return out
