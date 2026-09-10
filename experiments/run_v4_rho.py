"""Personal-radius bounds (the no-scaling remark of the cost model).

Store one scale per object --- rho_o = d(o, s_{k_b}), the distance to the
last signature slot --- and evaluate the query-time bounds it certifies:

  upper(o) = min_{s shared} d(q,s) + rho_o
  lower(o) = max( max_{s shared} d(q,s) - rho_o,
                  rho_o - min_{s in q's terms, absent from o} d(q,s) )

Measured, per dataset:
  (a) safe-prune fraction in vote-ordered verification (chunked tau, B=100,
      matching the batched verifier's granularity);
  (b) recall@10 of lower-bound-ordered and upper-bound-ordered verification
      vs vote order at reduced budgets C' --- does the bound order beat the
      vote order?
  (c) bound tightness: mean relative slack (d_true - lower)/d_true, share
      of candidates with a nonzero lower bound, share where the absence
      form is the binding one.

Usage: python experiments/run_v4_rho.py --data data/sift-128-euclidean.hdf5
       [--normalize] [--nq 2000] [--C 5000] [--k-s 64]
"""
import argparse
import pathlib
import sys
import time

import h5py
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from manifest import write_manifest  # noqa: E402


def to_true_l2(dists, X, ref_rows, ref_ids):
    """Detect squared-vs-true convention of inner-search distances by probe
    and return true L2."""
    exact_sq = ((ref_rows - X[ref_ids]) ** 2).sum(1)
    err_sq = np.abs(dists - exact_sq).mean()
    err_lin = np.abs(dists - np.sqrt(exact_sq)).mean()
    return np.sqrt(np.maximum(dists, 0)) if err_sq <= err_lin else dists


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--normalize", action="store_true")
    ap.add_argument("--alpha", type=float, default=0.02)
    ap.add_argument("--k-b", type=int, default=64, dest="k_b")
    ap.add_argument("--k-s", type=int, default=64, dest="k_s")
    ap.add_argument("--C", type=int, default=5000)
    ap.add_argument("--nq", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=100)
    args = ap.parse_args()

    from misifu import MISIFU, recall

    with h5py.File(args.data, "r") as f:
        X = np.ascontiguousarray(f["train"], dtype=np.float32)
        Q = np.ascontiguousarray(f["test"][: args.nq], dtype=np.float32)
        gt = np.asarray(f["neighbors"][: args.nq, :10])
    if args.normalize:
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    ds = pathlib.Path(args.data).stem.split("-")[0]
    print(f"{ds}: n={X.shape[0]:,} nq={len(Q)} C={args.C} k_s={args.k_s}",
          flush=True)

    idx = MISIFU(alpha=args.alpha, k_b=args.k_b, seed=args.seed,
                 inner="graft").fit(X)

    # personal radius: distance to the last signature slot, true L2
    probe = np.random.default_rng(0).choice(X.shape[0], 64, replace=False)
    sd = np.ascontiguousarray(idx._sig_dists, dtype=np.float32)
    col0 = to_true_l2(sd[probe, 0], X, X[probe],
                      idx.sample_idx[idx.signatures[probe, 0]])
    # detection on column 0; apply the winning convention to the last column
    sq_mode = np.allclose(col0, np.sqrt(np.maximum(sd[probe, 0], 0)))
    rho_o = np.sqrt(np.maximum(sd[:, -1], 0)) if sq_mode else sd[:, -1].copy()

    # query terms + exact d(q, s) in true L2
    terms, tdists = idx.inner.search(Q, args.k_s)
    terms = np.ascontiguousarray(terms, np.uint32)
    td = np.ascontiguousarray(tdists, np.float32)
    qd = np.sqrt(np.maximum(td, 0)) if sq_mode else td

    # candidates in vote order
    flat, off = idx._inv.batch_merge(terms, args.C, "idf", 0)

    n_pruned = n_cand = 0
    slack_sum = slack_cnt = lb_pos = absence_wins = 0
    rec_rows = []
    budgets = sorted({b for b in (500, 1000, 2000, args.C) if b <= args.C})
    top_vote = {b: [] for b in budgets}
    top_lb = {b: [] for b in budgets}
    top_ub = {b: [] for b in budgets}
    t0 = time.perf_counter()
    sig = idx.signatures
    for qi in range(len(Q)):
        cand = flat[off[qi]:off[qi + 1]]
        if cand.size == 0:
            for b in budgets:
                for d_ in (top_vote, top_lb, top_ub):
                    d_[b].append(np.zeros(10, np.uint32))
            continue
        qterms, qdist = terms[qi], qd[qi]
        shared = np.isin(sig[cand], qterms)              # (C, k_b) bool
        # map shared signature slots to d(q, s)
        order = np.argsort(qterms)
        pos = np.searchsorted(qterms[order], sig[cand])
        pos = np.clip(pos, 0, args.k_s - 1)
        dq_of_slot = np.where(shared, qdist[order][pos], np.nan)
        with np.errstate(invalid="ignore"):
            min_shared = np.nanmin(dq_of_slot, axis=1)
            max_shared = np.nanmax(dq_of_slot, axis=1)
        r = rho_o[cand]
        upper = min_shared + r
        # absence: q's nearest term that o does NOT share
        has_term = np.zeros((cand.size, args.k_s), bool)
        row = np.repeat(np.arange(cand.size), args.k_b)
        mask = shared.ravel()
        has_term[row[mask], order[pos].ravel()[mask]] = True
        absent_min = np.where(~has_term, qdist[None, :], np.inf).min(axis=1)
        lb1 = max_shared - r
        lb2 = r - absent_min
        lower = np.maximum(np.maximum(lb1, lb2), 0.0)

        d_true = np.sqrt(((X[cand] - Q[qi]) ** 2).sum(1))
        # (c) tightness
        ok = d_true > 0
        slack_sum += float(((d_true[ok] - lower[ok]) / d_true[ok]).sum())
        slack_cnt += int(ok.sum())
        lb_pos += int((lower > 0).sum())
        absence_wins += int(((lb2 > lb1) & (lower > 0)).sum())
        # (a) chunked safe-prune in vote order
        tau, verified = np.inf, []
        for a in range(0, cand.size, args.chunk):
            b_ = min(cand.size, a + args.chunk)
            keep = lower[a:b_] < tau
            n_pruned += int((~keep).sum())
            verified.append(np.where(keep)[0] + a)
            v = np.concatenate(verified)
            ds_v = np.sort(d_true[v])[:10]
            tau = ds_v[-1] if ds_v.size >= 10 else np.inf
        n_cand += cand.size
        # (b) orderings at reduced budgets
        for name, key in (("vote", None), ("lb", lower), ("ub", upper)):
            orderv = np.arange(cand.size) if key is None else np.argsort(
                key, kind="stable")
            for b in budgets:
                sel = orderv[:b]
                dv = d_true[sel]
                top = sel[np.lexsort((cand[sel], dv))[:10]]
                {"vote": top_vote, "lb": top_lb, "ub": top_ub}[name][b].append(
                    cand[top].astype(np.uint32))

    def pad(rows):
        return np.stack([np.pad(x, (0, 10 - len(x)),
                                constant_values=2**32 - 1) for x in rows])
    for b in budgets:
        rec_rows.append(dict(
            budget=b,
            recall_vote=round(recall(pad(top_vote[b]), gt), 4),
            recall_lb_order=round(recall(pad(top_lb[b]), gt), 4),
            recall_ub_order=round(recall(pad(top_ub[b]), gt), 4)))
        print(rec_rows[-1], flush=True)

    results = {
        "prune_fraction": round(n_pruned / max(n_cand, 1), 4),
        "lower_positive_fraction": round(lb_pos / max(n_cand, 1), 4),
        "absence_bound_wins_fraction": round(absence_wins / max(n_cand, 1), 4),
        "mean_relative_slack": round(slack_sum / max(slack_cnt, 1), 4),
        "orderings": rec_rows,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    print(results, flush=True)
    write_manifest(
        f"v4-rho-{ds}",
        system={"name": "misi"},
        dataset={"name": ds, "n": int(X.shape[0]), "d": int(X.shape[1]),
                 "metric": "cosine" if args.normalize else "l2"},
        queries={"count": len(Q), "source": "hdf5-test", "gt": "hdf5"},
        config={"alpha": args.alpha, "k_b": args.k_b, "k_s": args.k_s,
                "C": args.C, "scoring": "idf", "chunk": args.chunk,
                "bound": "personal-radius rho_o (model.tex rem:noscale)"},
        results=results, seed=args.seed)
    print("manifest written", flush=True)


if __name__ == "__main__":
    main()
