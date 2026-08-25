"""Progressive merge, simulated: process posting lists in query-rank order,
stop per query when the vote ranking stabilizes (merge-side patience).

Author's proposal (2026-08-24): lists are already (rank,id)-sorted and query
terms arrive nearest-first, so truncating both is 'a smaller k_b/k_s' chosen
per query at query time. Simulation over prefix widths answers, without new
C++: (1) does vote-top-k stability predict convergence to the full-k_s
answer? (2) what does the per-query width distribution look like? (3) at
matched recall, what merge cost does the adaptive rule spend vs fixed k_s?

Fixed arms give the cost curve merge_ms(t); the adaptive arm's projected
cost per query is merge_ms(t_q) + verify_ms (its stopping width's cost --
what a native anytime scoreboard would pay, modulo checkpoint overhead).

Usage: python experiments/progressive_merge_sim.py \
         --data data/sift-128-euclidean.hdf5 --k-s-max 64 \
         --checkpoints 8 16 24 32 40 48 56 64 --C 5000 --scoring count
"""
import argparse
import json
import pathlib
import time

import h5py
import numpy as np

from misifu import MISIFU, recall
from misifu import _misifu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--normalize", action="store_true")
    ap.add_argument("--alpha", type=float, default=0.02)
    ap.add_argument("--k-b", type=int, default=64)
    ap.add_argument("--k-s-max", type=int, default=64)
    ap.add_argument("--checkpoints", type=int, nargs="+",
                    default=[8, 16, 24, 32, 40, 48, 56, 64])
    ap.add_argument("--C", type=int, default=5000)
    ap.add_argument("--scoring", default="count")
    ap.add_argument("--stab-k", type=int, default=10,
                    help="stability watched on the top-stab-k vote candidates")
    ap.add_argument("--patience", type=int, default=1,
                    help="consecutive stable checkpoints required to stop")
    ap.add_argument("--tol", type=int, default=0,
                    help="stability = overlap >= stab_k - tol (0 = identity)")
    ap.add_argument("--nq", type=int, default=10000)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    with h5py.File(args.data, "r") as f:
        X = np.ascontiguousarray(f["train"], dtype=np.float32)
        Q = np.ascontiguousarray(f["test"][: args.nq], dtype=np.float32)
        gt = np.asarray(f["neighbors"][: args.nq, : args.k])
    if args.normalize:
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    nq = Q.shape[0]
    tag = args.tag or pathlib.Path(args.data).stem.split("-")[0]

    idx = MISIFU(alpha=args.alpha, k_b=args.k_b, seed=args.seed, inner="graft")
    idx.fit(X)
    ll = np.asarray(idx.list_lengths(), dtype=np.float64)

    terms, tdists = idx.inner.search(Q, args.k_s_max)
    terms = np.ascontiguousarray(terms, np.uint32)
    # sanity: terms must arrive nearest-first for rank-ordered traversal
    td = np.asarray(tdists)
    assert np.all(td[:, :-1] <= td[:, 1:] + 1e-5), "terms not sorted by distance"

    cps = sorted(args.checkpoints)
    assert cps[-1] == args.k_s_max

    # ---- fixed arms: merge+verify at each prefix width (cost curve + recall)
    fixed = {}
    ids_by_t, votes_by_t = {}, {}
    for t in cps:
        sub = np.ascontiguousarray(terms[:, :t])
        idx._inv.batch_merge(sub[:100], args.C, args.scoring, 0)      # warm
        t0 = time.perf_counter()
        flat, off = idx._inv.batch_merge(sub, args.C, args.scoring, 0)
        merge_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        ids, _ = _misifu.verify_topk(idx._X, Q, flat, off, args.k, 0)
        verify_s = time.perf_counter() - t0
        r = recall(ids, gt)
        postings = float(ll[terms[:, :t].ravel()].sum()) / nq
        fixed[t] = dict(recall=round(r, 4),
                        merge_ms=round(merge_s / nq * 1e3, 4),
                        verify_ms=round(verify_s / nq * 1e3, 4),
                        postings_per_q=round(postings, 0))
        ids_by_t[t] = ids
        # top-stab_k vote candidates (merge output is score-sorted)
        v = np.full((nq, args.stab_k), -1, np.int64)
        for i in range(nq):
            seg = flat[off[i]:off[i + 1]][: args.stab_k]
            v[i, : len(seg)] = seg
        votes_by_t[t] = v
        print(f"fixed t={t:3d}  recall={r:.4f}  merge={fixed[t]['merge_ms']:.3f}ms"
              f"  verify={fixed[t]['verify_ms']:.3f}ms"
              f"  postings/q={postings:,.0f}", flush=True)

    full_ids = ids_by_t[cps[-1]]

    # ---- adaptive arm: stop at first checkpoint whose top-stab_k vote set
    # equals the previous checkpoint's, `patience` times in a row
    stop_t = np.full(nq, cps[-1], np.int64)
    for i in range(nq):
        streak = 0
        for j in range(1, len(cps)):
            a, b = votes_by_t[cps[j - 1]][i], votes_by_t[cps[j]][i]
            if len(np.intersect1d(a, b)) >= args.stab_k - args.tol:
                streak += 1
                if streak >= args.patience:
                    stop_t[i] = cps[j]
                    break
            else:
                streak = 0
    adaptive_ids = np.stack([ids_by_t[int(stop_t[i])][i] for i in range(nq)])
    r_adapt = recall(adaptive_ids, gt)
    match_full = float(np.mean([np.array_equal(np.sort(adaptive_ids[i]),
                                               np.sort(full_ids[i]))
                                for i in range(nq)]))
    merge_ms_t = {t: fixed[t]["merge_ms"] for t in cps}
    verify_ms = fixed[cps[-1]]["verify_ms"]
    proj_ms = float(np.mean([merge_ms_t[int(t)] for t in stop_t])) + verify_ms
    posting_frac = float(np.mean(
        [fixed[int(t)]["postings_per_q"] for t in stop_t]
    ) / fixed[cps[-1]]["postings_per_q"])

    # oracle: minimal checkpoint already agreeing with the full answer
    oracle_t = np.full(nq, cps[-1], np.int64)
    for i in range(nq):
        for t in cps:
            if np.array_equal(np.sort(ids_by_t[t][i]), np.sort(full_ids[i])):
                oracle_t[i] = t
                break
    oracle_ms = float(np.mean([merge_ms_t[int(t)] for t in oracle_t])) + verify_ms

    dist = {str(t): int((stop_t == t).sum()) for t in cps}
    print(f"\nadaptive(stab_k={args.stab_k}, tol={args.tol}, patience={args.patience}): "
          f"recall={r_adapt:.4f} (full={fixed[cps[-1]]['recall']:.4f}), "
          f"matches full answer {match_full*100:.1f}%")
    print(f"stop-width distribution: {dist}")
    print(f"postings scanned: {posting_frac*100:.1f}% of full")
    print(f"projected ms/q: {proj_ms:.3f} vs full "
          f"{merge_ms_t[cps[-1]] + verify_ms:.3f} "
          f"(oracle {oracle_ms:.3f})")

    out = pathlib.Path("experiments/results")
    path = out / f"progmerge-{tag}-a{args.alpha}-kb{args.k_b}.json"
    path.write_text(json.dumps(dict(
        vars(args), n=int(X.shape[0]), fixed=fixed,
        adaptive=dict(recall=round(r_adapt, 4), match_full=round(match_full, 4),
                      stop_dist=dist, posting_frac=round(posting_frac, 4),
                      proj_ms=round(proj_ms, 4), oracle_ms=round(oracle_ms, 4)),
    ), indent=2))
    print("saved", path)


if __name__ == "__main__":
    main()
