"""Interleaved progressive merge: verify at checkpoints, stop when the
VERIFIED top-k stabilizes — merge-side patience with the same signal
adaptive-C uses. Cached verification: each candidate costs one distance ever.
Cost model per query: merge_ms(t_stop) + verify_ns * |union of top-C sets
up to t_stop| + selection overhead (ignored, favoring the method; reported
as a caveat).
"""
import argparse, json, pathlib, time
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
    ap.add_argument("--k-s-max", type=int, default=128)
    ap.add_argument("--checkpoints", type=int, nargs="+",
                    default=[16, 32, 48, 64, 96, 128])
    ap.add_argument("--C", type=int, default=10000)
    ap.add_argument("--scoring", default="idf")
    ap.add_argument("--patience", type=int, default=1)
    ap.add_argument("--nq", type=int, default=2000)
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
    terms, _ = idx.inner.search(Q, args.k_s_max)
    terms = np.ascontiguousarray(terms, np.uint32)
    cps = sorted(args.checkpoints); assert cps[-1] == args.k_s_max

    cand_by_t, ids_by_t, merge_ms, verify_ms = {}, {}, {}, {}
    for t in cps:
        sub = np.ascontiguousarray(terms[:, :t])
        idx._inv.batch_merge(sub[:100], args.C, args.scoring, 0)
        t0 = time.perf_counter()
        flat, off = idx._inv.batch_merge(sub, args.C, args.scoring, 0)
        merge_ms[t] = (time.perf_counter() - t0) / nq * 1e3
        t0 = time.perf_counter()
        ids, _ = _misifu.verify_topk(idx._X, Q, flat, off, args.k, 0)
        verify_ms[t] = (time.perf_counter() - t0) / nq * 1e3
        cand_by_t[t] = [flat[off[i]:off[i+1]].copy() for i in range(nq)]
        ids_by_t[t] = ids
        print(f"t={t:3d} recall={recall(ids, gt):.4f} "
              f"merge={merge_ms[t]:.3f}ms verify={verify_ms[t]:.3f}ms", flush=True)

    verify_ns = verify_ms[cps[-1]] / args.C * 1e6   # ns per verified candidate
    full_ids = ids_by_t[cps[-1]]

    stop_t = np.full(nq, cps[-1], np.int64)
    n_verified = np.zeros(nq, np.int64)
    out_ids = np.empty((nq, args.k), full_ids.dtype)
    for i in range(nq):
        seen = set(cand_by_t[cps[0]][i].tolist())
        streak, chosen = 0, cps[-1]
        for j in range(1, len(cps)):
            seen.update(cand_by_t[cps[j]][i].tolist())
            if np.array_equal(np.sort(ids_by_t[cps[j-1]][i]),
                              np.sort(ids_by_t[cps[j]][i])):
                streak += 1
                if streak >= args.patience:
                    chosen = cps[j]; break
            else:
                streak = 0
        stop_t[i] = chosen
        n_verified[i] = len(seen)
        out_ids[i] = ids_by_t[chosen][i]

    r = recall(out_ids, gt)
    match = float(np.mean([np.array_equal(np.sort(out_ids[i]), np.sort(full_ids[i]))
                           for i in range(nq)]))
    proj = float(np.mean([merge_ms[int(t)] for t in stop_t])) \
         + float(n_verified.mean()) * verify_ns / 1e6
    full_cost = merge_ms[cps[-1]] + verify_ms[cps[-1]]
    dist = {str(t): int((stop_t == t).sum()) for t in cps}
    print(f"\ninterleaved(patience={args.patience}): recall={r:.4f} "
          f"(full={recall(full_ids, gt):.4f}), matches full {match*100:.1f}%")
    print(f"stop dist: {dist}")
    print(f"mean verified {n_verified.mean():,.0f} (C={args.C}); "
          f"mean stop width {stop_t.mean():.1f}")
    print(f"projected ms/q: {proj:.3f} vs full {full_cost:.3f} "
          f"({full_cost/proj:.2f}x)")

    path = pathlib.Path("experiments/results") / f"progmerge-int-{tag}.json"
    path.write_text(json.dumps(dict(vars(args), recall=round(r,4),
        match_full=round(match,4), stop_dist=dist,
        mean_verified=float(n_verified.mean()),
        proj_ms=round(proj,4), full_ms=round(full_cost,4)), indent=2))
    print("saved", path)


if __name__ == "__main__":
    main()
