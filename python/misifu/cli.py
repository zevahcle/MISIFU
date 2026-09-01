"""Command-line wrapper: build, serve and benchmark an index without writing
Python.

    misifu build   vectors.npy --alpha 0.02 --k-b 64 -o my-index
    misifu bench   my-index vectors.npy --queries q.npy --gold gt.npy
    misifu query   my-index vectors.npy --queries q.npy -k 10
    misifu info    my-index

Datasets may be .npy, .fbin/.bin (int32 n, d header then float32 rows) or
ann-benchmarks .hdf5. Everything is memory-mapped where the format allows, so
the resident cost of building or serving is the sample, not the database.
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np


# ---------------------------------------------------------------- dataset I/O

def _load_hdf5(path, key):
    import h5py
    with h5py.File(path, "r") as f:
        return np.ascontiguousarray(f[key][:])


def load_vectors(path, mmap=True):
    """Load a vector file. Returns a float32 (n, d) array, memory-mapped when
    the format and `mmap` allow it (so it never has to fit in RAM)."""
    p = str(path)
    if p.endswith(".npy"):
        X = np.load(p, mmap_mode="r" if mmap else None)
        if X.dtype != np.float32:
            X = np.ascontiguousarray(X, dtype=np.float32)
        return X
    if p.endswith((".fbin", ".bin")):
        n, d = np.fromfile(p, dtype=np.int32, count=2)
        return np.memmap(p, dtype=np.float32, mode="r", offset=8,
                         shape=(int(n), int(d)))
    if p.endswith((".hdf5", ".h5")):
        return _load_hdf5(p, "train")
    raise ValueError(f"unrecognised vector format: {p} "
                     "(expected .npy, .fbin/.bin or .hdf5)")


def load_queries(path, dataset_path=None):
    p = str(path) if path else None
    if p is None and dataset_path and str(dataset_path).endswith((".hdf5", ".h5")):
        return _load_hdf5(dataset_path, "test")
    if p is None:
        raise ValueError("--queries is required for non-hdf5 datasets")
    if p.endswith((".hdf5", ".h5")):
        return _load_hdf5(p, "test")
    return np.ascontiguousarray(load_vectors(p, mmap=False), dtype=np.float32)


def load_gold(path, dataset_path=None):
    if path is None and dataset_path and str(dataset_path).endswith((".hdf5", ".h5")):
        return _load_hdf5(dataset_path, "neighbors")
    if path is None:
        return None
    p = str(path)
    if p.endswith((".hdf5", ".h5")):
        return _load_hdf5(p, "neighbors")
    return np.load(p)


def normalize(X):
    X = np.ascontiguousarray(X, dtype=np.float32)
    n = np.linalg.norm(X, axis=1, keepdims=True)
    np.divide(X, np.maximum(n, 1e-12), out=X)
    return X


# ------------------------------------------------------------------ commands

def cmd_build(a):
    from . import MISIFU

    X = load_vectors(a.dataset)
    if a.normalize:
        X = normalize(np.asarray(X))
    print(f"dataset {a.dataset}: n={X.shape[0]:,} d={X.shape[1]} "
          f"({'memmap' if isinstance(X, np.memmap) else 'in RAM'})",
          file=sys.stderr)

    idx = MISIFU(alpha=a.alpha, k_b=a.k_b, inner=a.inner, cap=a.cap,
                 seed=a.seed, n_threads=a.threads)
    print(f"building: alpha={a.alpha} k_b={a.k_b} rho={idx.rho:.0f} "
          f"inner={a.inner} mode="
          f"{'factory' if a.factory else ('low-memory' if a.low_memory else 'in-memory')}",
          file=sys.stderr)

    t0 = time.perf_counter()
    if a.factory:
        idx.fit(X, low_memory=True, chunk=a.chunk, work_dir=a.work_dir,
                factory=a.out)
    else:
        idx.fit(X, low_memory=a.low_memory, chunk=a.chunk, work_dir=a.work_dir)
        idx.save(a.out)
    dt = time.perf_counter() - t0
    print(f"built in {dt:.1f}s -> {a.out}", file=sys.stderr)
    return 0


def _open(a):
    """Shared loader for the commands that serve an existing artifact."""
    from . import MISIFU

    X = load_vectors(a.dataset)
    if a.normalize:
        X = normalize(np.asarray(X))
    t0 = time.perf_counter()
    idx = MISIFU.load(a.index, X, inner=a.inner, n_threads=a.threads,
                      residency=getattr(a, "residency", "ram"))
    print(f"loaded {a.index} in {time.perf_counter() - t0:.1f}s "
          f"({getattr(a, 'residency', 'ram')} residency; the inner index is "
          f"rebuilt from the sample)", file=sys.stderr)
    return idx


def cmd_query(a):
    idx = _open(a)
    Q = load_queries(a.queries, a.dataset)
    if a.normalize:
        Q = normalize(Q)
    t0 = time.perf_counter()
    ids, d = idx.batch_query(Q, k=a.k, k_s=a.k_s, C=a.C, scoring=a.scoring,
                             max_rank=a.max_rank)
    dt = time.perf_counter() - t0
    print(f"{len(Q)} queries in {dt:.3f}s = {len(Q) / dt:,.0f} qps",
          file=sys.stderr)
    if a.out:
        np.save(a.out, ids)
        print(f"neighbour ids -> {a.out}", file=sys.stderr)
    else:
        for i, row in enumerate(ids[:a.show]):
            print(f"q{i}: " + " ".join(str(int(v)) for v in row))
    return 0


def cmd_bench(a):
    from . import recall

    idx = _open(a)
    Q = load_queries(a.queries, a.dataset)
    if a.normalize:
        Q = normalize(Q)
    gold = load_gold(a.gold, a.dataset)
    if gold is None:
        print("bench needs ground truth: pass --gold, or use an .hdf5 dataset",
              file=sys.stderr)
        return 2
    gold = gold[:, :a.k]

    print(f"{'k_s':>5} {'C':>8} {'recall@%d' % a.k:>10} {'qps':>10} {'ms/q':>8}")
    for k_s in a.k_s_list:
        for C in a.C_list:
            idx.batch_query(Q[:min(64, len(Q))], k=a.k, k_s=k_s, C=C,
                            scoring=a.scoring, max_rank=a.max_rank)  # warm
            t0 = time.perf_counter()
            ids, _ = idx.batch_query(Q, k=a.k, k_s=k_s, C=C,
                                     scoring=a.scoring, max_rank=a.max_rank)
            dt = time.perf_counter() - t0
            r = recall(ids, gold)
            print(f"{k_s:>5} {C:>8} {r:>10.4f} {len(Q) / dt:>10,.0f} "
                  f"{1000 * dt / len(Q):>8.3f}")
    return 0


def cmd_info(a):
    d = pathlib.Path(a.index)
    meta = json.loads((d / "meta.json").read_text())
    ll = np.load(d / "sample_idx.npy")
    m = len(ll)
    n, dim = meta["n"], meta["d"]
    sample_gb = m * dim * 4 / 2**30
    print(f"artifact       {d}")
    print(f"objects n      {n:,}")
    print(f"dimension d    {dim}")
    print(f"sample |S|     {m:,}  (alpha = {meta['alpha']})")
    print(f"signature k_b  {meta['k_b']}   posting cap: "
          f"{meta['cap'] or 'uncapped'}")
    print(f"resolution rho {meta['k_b'] / meta['alpha']:.0f}")
    print(f"seed           {meta['seed']}")
    for f in ("postings.misi", "signatures.npy", "sample_idx.npy"):
        p = d / f
        if p.exists():
            print(f"  {f:<18} {p.stat().st_size / 2**30:8.3f} GiB")
    print(f"\nresident when serving ~ sample vectors ({sample_gb:.2f} GiB) "
          f"+ inner index + posting offsets;\nthe database itself is "
          f"memory-mapped and touched only to verify candidates.")
    return 0


# -------------------------------------------------------------------- parser

def _common(p, index=True):
    if index:
        p.add_argument("index", help="artifact directory")
    p.add_argument("dataset", help="the vectors the artifact was built on")
    p.add_argument("--inner", default="brute",
                   help="inner index: brute | graft (default: brute)")
    p.add_argument("--threads", type=int, default=0,
                   help="0 = all cores (default)")
    p.add_argument("--normalize", action="store_true",
                   help="L2-normalize rows (use for angular/cosine data)")
    p.add_argument("--residency", default="ram", choices=["ram", "disk"],
                   help="disk: mmap postings + memmap signatures; queries "
                        "use the O(k_s*rho)-transient merge")


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="misifu", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="build an index artifact")
    b.add_argument("dataset")
    b.add_argument("-o", "--out", required=True, help="artifact directory")
    b.add_argument("--alpha", type=float, default=0.02, help="sample fraction")
    b.add_argument("--k-b", type=int, default=64, dest="k_b",
                   help="signature size, frozen into the index")
    b.add_argument("--inner", default="brute")
    b.add_argument("--cap", type=int, default=0, help="posting-list cap")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--threads", type=int, default=0)
    b.add_argument("--normalize", action="store_true")
    b.add_argument("--low-memory", action="store_true", dest="low_memory",
                   help="stream signatures and sort the inverted file on disk")
    b.add_argument("--factory", action="store_true",
                   help="write the artifact straight to disk; the postings "
                        "never enter RAM (implies --low-memory)")
    b.add_argument("--chunk", type=int, default=262_144)
    b.add_argument("--work-dir", default=None, dest="work_dir",
                   help="scratch directory for the low-memory build")
    b.set_defaults(fn=cmd_build)

    q = sub.add_parser("query", help="run queries against an artifact")
    _common(q)
    q.add_argument("--queries", default=None)
    q.add_argument("-k", type=int, default=10)
    q.add_argument("--k-s", type=int, default=None, dest="k_s",
                   help="query-side neighbourhood (default: k_b)")
    q.add_argument("-C", type=int, default=5000,
                   help="verification budget (the recall/cost dial)")
    q.add_argument("--scoring", default="idf", choices=["count", "idf",
                                                        "rank", "rank_idf"])
    q.add_argument("--max-rank", type=int, default=0, dest="max_rank")
    q.add_argument("--out", default=None, help="write neighbour ids to .npy")
    q.add_argument("--show", type=int, default=5)
    q.set_defaults(fn=cmd_query)

    n = sub.add_parser("bench", help="recall and throughput over a (k_s, C) grid")
    _common(n)
    n.add_argument("--queries", default=None)
    n.add_argument("--gold", default=None, help="ground-truth neighbour ids")
    n.add_argument("-k", type=int, default=10)
    n.add_argument("--k-s", type=int, nargs="+", default=[64],
                   dest="k_s_list")
    n.add_argument("-C", type=int, nargs="+", default=[1000, 5000, 20000],
                   dest="C_list")
    n.add_argument("--scoring", default="idf", choices=["count", "idf",
                                                        "rank", "rank_idf"])
    n.add_argument("--max-rank", type=int, default=0, dest="max_rank")
    n.set_defaults(fn=cmd_bench)

    i = sub.add_parser("info", help="describe an artifact and its resident cost")
    i.add_argument("index")
    i.set_defaults(fn=cmd_info)

    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
