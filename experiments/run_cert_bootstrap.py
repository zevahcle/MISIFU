"""Certificate precision: clustered bootstrap over queries of cov(b, k_s).

For each dataset the coverage indicator of every (query, true-neighbor) pair
is computed from stored signatures and EXACT top-k_s routing over the sample
(no serving, no router), for the whole (b, k_s) grid at once (prefix
intersection: a pair is covered at (b, k_s) iff the smallest routing rank
among the first b signature entries is < k_s). The per-query mean over its
k neighbors is the cluster; B bootstrap resamples of queries give the
interval. The naive binomial SE over m*k pairs is reported beside it.

Datasets: sift (1M, l2), glove (1.2M, angular via normalisation), deep10m
(prebuilt artifact data/artifact-deep10m, k_b=64, alpha=2%).
Manifests: experiments/results/v4/cert-bootstrap-<ds>.json
"""
import argparse, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, "python"); sys.path.insert(0, "experiments")
from manifest import write_manifest

B_LIST = [4, 8, 16, 32, 64]
KS_LIST = [32, 64, 128, 256, 512]
K = 10

def exact_route(Q, S, ks_max, chunk=500):
    """Ranked indices of the ks_max nearest sample points under l2."""
    S = np.ascontiguousarray(S, np.float32); s2 = (S * S).sum(1)
    out = np.empty((len(Q), ks_max), np.int64)
    for a in range(0, len(Q), chunk):
        q = np.ascontiguousarray(Q[a:a + chunk], np.float32)
        d = s2[None, :] - 2.0 * (q @ S.T)          # + |q|^2, constant per row
        part = np.argpartition(d, ks_max - 1, axis=1)[:, :ks_max]
        dp = np.take_along_axis(d, part, 1)
        order = np.argsort(dp, axis=1, kind="stable")
        out[a:a + chunk] = np.take_along_axis(part, order, 1)
    return out

def indicators(sig, gt, R, m_terms):
    """ind[i, bi, ki] = fraction of q_i's K true neighbours covered at (b, ks)."""
    rank_of = np.full(m_terms, 1 << 30, np.int32)
    ar = np.arange(R.shape[1], dtype=np.int32)
    bidx = np.array(B_LIST) - 1
    ks = np.array(KS_LIST)[None, None, :]
    ind = np.empty((len(gt), len(B_LIST), len(KS_LIST)), np.float32)
    for i in range(len(gt)):
        rank_of[R[i]] = ar
        ranks = rank_of[np.asarray(sig[gt[i, :K]])]          # (K, kb)
        cm = np.minimum.accumulate(ranks, axis=1)[:, bidx]   # (K, nb)
        ind[i] = (cm[:, :, None] < ks).mean(axis=0)
        rank_of[R[i]] = 1 << 30
    return ind

def bootstrap(ind, nboot, seed):
    rng = np.random.default_rng(seed)
    m = len(ind)
    cov = ind.mean(0)
    boots = np.empty((nboot,) + cov.shape, np.float64)
    for r in range(nboot):
        idx = rng.integers(0, m, m)
        boots[r] = ind[idx].mean(0)
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    se_boot = boots.std(0, ddof=1)
    se_naive = np.sqrt(cov * (1 - cov) / (m * K))
    return cov, lo, hi, se_boot, se_naive

def load(ds, threads):
    import h5py
    if ds == "deep10m":
        art = Path("data/artifact-deep10m")
        sig = np.load(art / "signatures.npy", mmap_mode="r")
        sidx = np.load(art / "sample_idx.npy")
        X = np.memmap("data/deep10m.fbin", np.float32, "r", offset=8).reshape(-1, 96)
        S = np.ascontiguousarray(X[np.sort(sidx)]) if np.all(np.diff(sidx) > 0) else np.ascontiguousarray(X[sidx])
        Q = np.load("data/deep-10M.Q.npy"); gt = np.load("data/deep-10M.gold.npy")[:, :K]
        meta = dict(n=10_000_000, d=96, metric="l2", alpha=0.02, k_b=64, seed=1, build="prebuilt artifact")
        return sig, S, Q, gt, meta, None
    from misifu import MISIFU
    f = {"sift": "data/sift-128-euclidean.hdf5", "glove": "data/glove-200-angular.hdf5"}[ds]
    with h5py.File(f) as h:
        X = h["train"][:].astype(np.float32); Q = h["test"][:].astype(np.float32)
        gt = h["neighbors"][:, :K].astype(np.int64)
    if ds == "glove":
        X /= np.linalg.norm(X, axis=1, keepdims=True); Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    t0 = time.time()
    idx = MISIFU(alpha=0.02, k_b=64, seed=1, inner="graft", n_threads=threads).fit(X)
    tb = time.time() - t0
    sig = idx.signatures; S = X[idx.sample_idx]
    meta = dict(n=len(X), d=X.shape[1], metric="angular" if ds == "glove" else "l2",
                alpha=0.02, k_b=64, seed=1, build=f"MISIFU.fit graft {tb:.1f}s")
    return sig, S, Q, gt, meta, tb

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="deep10m,sift,glove")
    ap.add_argument("--nboot", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    for ds in a.datasets.split(","):
        t0 = time.time()
        sig, S, Q, gt, meta, tb = load(ds, a.threads)
        t1 = time.time()
        R = exact_route(Q, S, max(KS_LIST))
        t2 = time.time()
        ind = indicators(sig, gt, R, len(S))
        t3 = time.time()
        cov, lo, hi, seb, sen = bootstrap(ind, a.nboot, a.seed)
        t4 = time.time()
        rows, macros = [], {}
        print(f"\n== {ds}: m={len(Q)} queries, k={K}, |S|={len(S)}, "
              f"load/build {t1-t0:.0f}s route {t2-t1:.0f}s ind {t3-t2:.0f}s boot {t4-t3:.0f}s")
        print(f"{'b':>3} {'ks':>4} {'cov':>7} {'ci95 lo':>8} {'ci95 hi':>8} {'se boot':>8} {'se naive':>8} {'ratio':>5}")
        for bi, b in enumerate(B_LIST):
            for ki, k in enumerate(KS_LIST):
                r = dict(b=b, k_s=k, cov=float(cov[bi, ki]), ci_lo=float(lo[bi, ki]), ci_hi=float(hi[bi, ki]),
                         se_boot=float(seb[bi, ki]), se_naive=float(sen[bi, ki]))
                r["ratio"] = r["se_boot"] / r["se_naive"] if r["se_naive"] > 0 else None
                rows.append(r)
                print(f"{b:3d} {k:4d} {r['cov']:7.4f} {r['ci_lo']:8.4f} {r['ci_hi']:8.4f} "
                      f"{r['se_boot']:8.5f} {r['se_naive']:8.5f} "
                      f"{(r['ratio'] if r['ratio'] else float('nan')):5.2f}")
                for key, v in r.items():
                    if key not in ("b", "k_s"):
                        macros[f"certboot/{ds}/b{b}-ks{k}-{key.replace('_', '-')}"] = v
        ratios = [r["ratio"] for r in rows if r["ratio"]]
        macros[f"certboot/{ds}/ratio-med"] = float(np.median(ratios))
        macros[f"certboot/{ds}/ratio-max"] = float(np.max(ratios))
        write_manifest(f"cert-bootstrap-{ds}",
                       system={"name": "solo-certificate", "routing": "exact top-ks over S", "serving": "none"},
                       dataset={"name": ds, **{k: meta[k] for k in ("n", "d", "metric")}},
                       config={"alpha": meta["alpha"], "k_b": meta["k_b"], "build": meta["build"],
                               "b_list": B_LIST, "ks_list": KS_LIST, "k": K, "nboot": a.nboot,
                               "boot_seed": a.seed, "cluster": "query"},
                       results={"rows": rows, "m_queries": int(len(Q)),
                                "timings_s": {"load_build": t1 - t0, "route": t2 - t1,
                                              "indicators": t3 - t2, "bootstrap": t4 - t3}},
                       seed=meta["seed"], macros=macros,
                       queries={"n": int(len(Q)), "k": K, "source": "dataset test split / gold"},
                       notes="Certificate precision: clustered bootstrap over queries of cov(b,k_s) "
                             "from stored signatures + exact routing; no serving.")
        sys.stdout.flush()
    Path("V4_CERTBOOT_DONE").touch()

if __name__ == "__main__":
    main()
