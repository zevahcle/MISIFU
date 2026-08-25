"""Hub-split rebalancing of the sample (coverage-driven selection of S).

Iterate: build -> measure list lengths -> replace idle samples with members of
overloaded lists -> rebuild. Report skew + recall per iteration.
"""
import argparse
import json
import pathlib

import h5py
import numpy as np

from misifu import MISIFU, recall


def stats(idx):
    ll = np.asarray(idx.list_lengths(), dtype=float)
    return dict(mean=round(ll.mean(), 1), cv=round(ll.std() / ll.mean(), 2),
                p99_over_mean=round(np.percentile(ll, 99) / ll.mean(), 1),
                max_over_mean=round(ll.max() / ll.mean(), 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--normalize", action="store_true")
    ap.add_argument("--alpha", type=float, default=0.02)
    ap.add_argument("--k-b", type=int, default=64)
    ap.add_argument("--k-s", type=int, default=128)
    ap.add_argument("--C", type=int, nargs="+", default=[10000, 20000])
    ap.add_argument("--scoring", default="idf")
    ap.add_argument("--nq", type=int, default=1000)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--delta", type=float, default=0.15)
    ap.add_argument("--direction", choices=["split-hubs", "spread"],
                    default="split-hubs")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    with h5py.File(args.data, "r") as f:
        X = np.ascontiguousarray(f["train"], dtype=np.float32)
        Q = np.ascontiguousarray(f["test"][: args.nq], dtype=np.float32)
        gt = np.asarray(f["neighbors"][: args.nq, : 10])
    if args.normalize:
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    tag = pathlib.Path(args.data).stem.split("-")[0]
    rng = np.random.default_rng(args.seed)

    rows = []
    idx = MISIFU(alpha=args.alpha, k_b=args.k_b, seed=args.seed, inner="graft")
    sample = None  # iteration 0: uniform random inside fit()
    for it in range(args.iters + 1):
        idx.fit(X, sample_idx=sample)
        st = stats(idx)
        recs = {}
        for C in args.C:
            ids, _ = idx.batch_query(Q, k=10, k_s=args.k_s, C=C,
                                     scoring=args.scoring)
            recs[C] = round(recall(ids, gt), 4)
        print(f"iter {it}: skew(cv={st['cv']}, p99/mean={st['p99_over_mean']}, "
              f"max/mean={st['max_over_mean']})  recall={recs}")
        rows.append(dict(iter=it, **st, recall=recs))

        # rebalance: retire idle samples, split hubs
        ll = np.asarray(idx.list_lengths(), dtype=float)
        m = len(idx.sample_idx)
        r = int(args.delta * m)
        order = np.argsort(ll)
        if args.direction == "split-hubs":
            idle = order[:r]                 # shortest lists -> retire
            hubs = order[-r:]                # longest lists -> split
        else:                                # spread: retire hubs, seed sparse
            idle = order[-r:]
            hubs = order[:r]
        keep = np.delete(np.asarray(idx.sample_idx), idle)
        new = []
        chosen = set(keep.tolist())
        for s_pos in hubs:                   # promote one member per hub list
            members = idx._inv.list_prefix(int(s_pos), 100000)
            cand = members[rng.integers(len(members))]
            tries = 0
            while (int(cand) in chosen) and tries < 10:
                cand = members[rng.integers(len(members))]
                tries += 1
            chosen.add(int(cand))
            new.append(int(cand))
        sample = np.concatenate([keep, np.asarray(new, dtype=np.uint64)])

    out = pathlib.Path("experiments/results")
    path = out / f"coverage-{tag}-a{args.alpha}-kb{args.k_b}-{args.direction}.json"
    path.write_text(json.dumps(dict(vars(args), rows=rows), indent=2))
    print("saved", path)


if __name__ == "__main__":
    main()
