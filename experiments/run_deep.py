"""Scale runs (deep-10M/100M .npy format) on the big machine.

Usage: python experiments/run_deep.py --x deep-10M.X.npy --q deep-10M.Q.npy \
         --gold deep-10M.gold.npy [--alpha 0.02] [--k-b 64] [--coverage 2] \
         --points 64:5000:idf 128:10000:idf
"""
import argparse
import json
import pathlib
import time

import numpy as np

from misifu import MISIFU, recall


def spread_iteration(idx, X, rng, delta=0.15):
    ll = np.asarray(idx.list_lengths(), dtype=float)
    m = len(idx.sample_idx)
    r = int(delta * m)
    order = np.argsort(ll)
    keep = np.delete(np.asarray(idx.sample_idx), order[-r:])   # retire hubs
    chosen = set(keep.tolist())
    new = []
    for s_pos in order[:r]:                                    # seed from idle lists
        members = idx._inv.list_prefix(int(s_pos), 100000)
        if len(members) == 0:
            cand = int(rng.integers(X.shape[0]))
        else:
            cand = int(members[rng.integers(len(members))])
        tries = 0
        while cand in chosen and tries < 10:
            cand = int(rng.integers(X.shape[0]))
            tries += 1
        chosen.add(cand)
        new.append(cand)
    return np.concatenate([keep, np.asarray(new, dtype=np.uint64)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", required=True)
    ap.add_argument("--q", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--alpha", type=float, default=0.02)
    ap.add_argument("--k-b", type=int, default=64)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--coverage", type=int, default=0, help="spread iterations")
    ap.add_argument("--inner-ef", type=int, default=0, help="0 = adapter default")
    ap.add_argument("--points", nargs="+", required=True, help="k_s:C:scoring")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    X = np.ascontiguousarray(np.load(args.x), dtype=np.float32)
    Q = np.ascontiguousarray(np.load(args.q), dtype=np.float32)
    gold = np.asarray(np.load(args.gold))[:, : args.k]
    nq = Q.shape[0]
    tag = args.tag or pathlib.Path(args.x).stem.replace(".X", "")
    print(f"{tag}: n={X.shape[0]:,} d={X.shape[1]} nq={nq}")

    inner_params = {"ef": args.inner_ef} if args.inner_ef else {}
    idx = MISIFU(alpha=args.alpha, k_b=args.k_b, seed=args.seed, inner="graft",
                 inner_params=inner_params)
    rng = np.random.default_rng(args.seed)
    t0 = time.perf_counter()
    idx.fit(X)
    stamps = [round(time.perf_counter() - t0, 1)]
    for it in range(args.coverage):
        sample = spread_iteration(idx, X, rng)
        idx.fit(X, sample_idx=sample)
        stamps.append(round(time.perf_counter() - t0, 1))
    build_s = time.perf_counter() - t0
    ll = np.asarray(idx.list_lengths(), dtype=float)
    print(f"build total {build_s:.0f}s (stamps {stamps})  m={len(idx.sample_idx):,} "
          f"skew(cv={ll.std()/ll.mean():.2f}, max/mean={ll.max()/ll.mean():.1f})")

    rows = []
    for pt in args.points:
        k_s, C, scoring = pt.split(":")
        k_s, C = int(k_s), int(C)
        idx.batch_query(Q[:100], k=args.k, k_s=k_s, C=C, scoring=scoring)  # warm
        t0 = time.perf_counter()
        ids, _ = idx.batch_query(Q, k=args.k, k_s=k_s, C=C, scoring=scoring)
        dt = time.perf_counter() - t0
        r = recall(ids, gold)
        rows.append(dict(k_s=k_s, C=C, scoring=scoring, recall=round(r, 4),
                         qps=round(nq / dt, 1)))
        print(f"k_s={k_s:3d} C={C:6d} {scoring:5s}  recall@{args.k}={r:.4f}  "
              f"{nq/dt:,.0f} qps ({dt/nq*1e3:.2f} ms/q)")

    out = pathlib.Path("experiments/results")
    out.mkdir(parents=True, exist_ok=True)
    path = out / (f"deep-{tag}-a{args.alpha}-kb{args.k_b}"
                  f"-cov{args.coverage}-ef{args.inner_ef}.json")
    path.write_text(json.dumps(dict(vars(args), n=int(X.shape[0]),
                                    build_s=round(build_s, 1),
                                    build_stamps=stamps, rows=rows), indent=2))
    print("saved", path)


if __name__ == "__main__":
    main()
