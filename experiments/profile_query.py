"""Per-stage query-time breakdown + memory footprint (paper SS7 support).

Stages: (a) select lists = inner search on I_S; (b) candidates = scoreboard
merge (sub-split: accumulate vs top-C selection); (c) re-rank = verification.
"""
import argparse
import json
import pathlib
import time

import numpy as np

from misifu import MISIFU, recall, _misifu


def load(args):
    if args.data.endswith(".npy"):
        X = np.ascontiguousarray(np.load(args.x), np.float32)
        Q = np.ascontiguousarray(np.load(args.q), np.float32)
        gt = np.asarray(np.load(args.gold))[:, :10]
    else:
        import h5py
        with h5py.File(args.data, "r") as f:
            X = np.ascontiguousarray(f["train"], np.float32)
            Q = np.ascontiguousarray(f["test"][: args.nq], np.float32)
            gt = np.asarray(f["neighbors"][: args.nq, :10])
        if args.normalize:
            X /= np.linalg.norm(X, axis=1, keepdims=True)
            Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    return X, Q[: args.nq], gt[: args.nq]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="")
    ap.add_argument("--x"); ap.add_argument("--q"); ap.add_argument("--gold")
    ap.add_argument("--normalize", action="store_true")
    ap.add_argument("--alpha", type=float, default=0.02)
    ap.add_argument("--k-b", type=int, default=64)
    ap.add_argument("--k-s", type=int, default=64)
    ap.add_argument("--C", type=int, default=10000)
    ap.add_argument("--scoring", default="idf")
    ap.add_argument("--nq", type=int, default=2000)
    ap.add_argument("--tag", default="?")
    args = ap.parse_args()
    X, Q, gt = load(args)
    n, d = X.shape
    idx = MISIFU(alpha=args.alpha, k_b=args.k_b, seed=1, inner="graft").fit(X)
    m = len(idx.sample_idx)

    def t(f, reps=3):
        f()  # warm
        best = min(-(time.perf_counter() - time.perf_counter()) or 0, 0)
        best = float("inf")
        for _ in range(reps):
            t0 = time.perf_counter(); f(); best = min(best, time.perf_counter() - t0)
        return best / len(Q) * 1e3  # ms/query

    # stage (a): select the k_s inverted lists
    t_inner = t(lambda: idx.inner.search(Q, args.k_s))
    terms, _ = idx.inner.search(Q, args.k_s)
    terms = np.ascontiguousarray(terms, np.uint32)
    # stage (b): candidate list -- full, and selection-light (top_c=10) to split
    t_merge = t(lambda: idx._inv.batch_merge(terms, args.C, args.scoring, 0))
    t_accum = t(lambda: idx._inv.batch_merge(terms, 10, args.scoring, 0))
    flat, off = idx._inv.batch_merge(terms, args.C, args.scoring, 0)
    # stage (c): re-rank
    t_verify = t(lambda: _misifu.verify_topk(X, Q, flat, off, 10, 0))
    ids, _ = _misifu.verify_topk(X, Q, flat, off, 10, 0)
    total = t_inner + t_merge + t_verify

    # memory footprint (bytes)
    postings = idx._inv.postings_size
    mem = dict(
        postings_ids=postings * 4, postings_ranks=postings * 1,
        offsets=(m + 1) * 8, forward_sigs=n * args.k_b * 4,
        sample_vectors=m * d * 4,
        scoreboard_per_thread=n * 4,
        vectors_full=n * d * 4,
    )
    core_ram = mem["sample_vectors"] + mem["offsets"]  # + inner index (graft, unmeasured)
    ssd_able = mem["postings_ids"] + mem["postings_ranks"] + mem["forward_sigs"] + mem["vectors_full"]
    gb = lambda b: b / 1e9
    print(f"[{args.tag}] n={n:,} d={d} m={m:,} k_s={args.k_s} C={args.C} "
          f"recall={recall(ids, gt):.4f}")
    print(f"  (a) select lists (inner search): {t_inner:7.3f} ms/q  ({t_inner/total:5.1%})")
    print(f"  (b) candidates (merge):          {t_merge:7.3f} ms/q  ({t_merge/total:5.1%})"
          f"   [accumulate ~{t_accum:.3f}, top-C select ~{t_merge - t_accum:.3f}]")
    print(f"  (c) re-rank (verify {args.C}):   {t_verify:7.3f} ms/q  ({t_verify/total:5.1%})")
    print(f"  total {total:.3f} ms/q  ->  {1000/total:,.0f} qps/thread-pool")
    print(f"  memory: postings {gb(mem['postings_ids']+mem['postings_ranks']):.2f} GB"
          f" | forward {gb(mem['forward_sigs']):.2f} GB"
          f" | sample vecs {gb(mem['sample_vectors']):.3f} GB"
          f" | scoreboard/thread {gb(mem['scoreboard_per_thread']):.2f} GB"
          f" | full vectors {gb(mem['vectors_full']):.2f} GB")
    print(f"  RAM-min (sample+offsets, postings/vectors on SSD): {gb(core_ram):.3f} GB"
          f" | SSD-able: {gb(ssd_able):.2f} GB")
    out = pathlib.Path("experiments/results"); out.mkdir(exist_ok=True, parents=True)
    (out / f"profile-{args.tag}.json").write_text(json.dumps(
        dict(vars(args), n=n, d=d, m=m, t_inner=t_inner, t_merge=t_merge,
             t_accum=t_accum, t_verify=t_verify, mem=mem), indent=2))


if __name__ == "__main__":
    main()
