"""Memory-limited serving, MISIFU arm.

Runs INSIDE an enforced cgroup scope (systemd-run --user --scope
-p MemoryMax=... -p MemorySwapMax=0). Evicts its own inputs first
(posix_fadvise DONTNEED), loads the artifact disk-resident, serves batch
QPS at several operating points plus a serial-latency pass, and reports
its cgroup's memory.peak and its VmHWM at exit.

Usage:
  systemd-run --user --scope -p MemoryMax=4G -p MemorySwapMax=0 \
    .venv/bin/python experiments/run_v4_e5.py \
      --artifact /mnt/claude/graft-work/v4-artifacts/deep100m-u-s1 \
      --x /mnt/claude/data/deep-100M.X.npy \
      --q /mnt/claude/data/deep-100M.Q.npy \
      --gold /mnt/claude/data/deep-100M.gold.npy --budget-tag 4G
"""
import argparse
import os
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from manifest import write_manifest  # noqa: E402


def evict(path):
    try:
        fd = os.open(path, os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)
    except OSError as e:
        print(f"evict {path}: {e}", file=sys.stderr)


def cgroup_peak_gb():
    try:
        rel = pathlib.Path("/proc/self/cgroup").read_text().strip().split("::")[-1]
        peak = pathlib.Path(f"/sys/fs/cgroup{rel}/memory.peak").read_text()
        return round(int(peak) / 2**30, 3)
    except Exception as e:
        print(f"cgroup peak: {e}", file=sys.stderr)
        return None


def vmhwm_gb():
    for line in pathlib.Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM"):
            return round(int(line.split()[1]) / 2**20, 3)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--x", required=True)
    ap.add_argument("--q", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--budget-tag", required=True, dest="budget")
    ap.add_argument("--points", nargs="+", default=["64:5000", "64:10000",
                                                    "128:20000"])
    ap.add_argument("--nq", type=int, default=2000)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--lat-nq", type=int, default=200, dest="lat_nq")
    ap.add_argument("--host", default="d0")
    args = ap.parse_args()

    from misifu import MISIFU, recall

    art = pathlib.Path(args.artifact)
    for f in ("postings.misi", "signatures.npy", "sample_idx.npy"):
        evict(str(art / f))
    evict(args.x)

    X = np.load(args.x, mmap_mode="r")
    try:                       # honest disk-serving config: 384 B random reads
        import mmap as _mmap   # must not drag 64 KB of fault-around each
        X._mmap.madvise(_mmap.MADV_RANDOM)
        print("MADV_RANDOM set on vector mapping", flush=True)
    except Exception as e:
        print(f"madvise unavailable: {e}", flush=True)
    Q = np.ascontiguousarray(np.load(args.q), dtype=np.float32)[: args.nq]
    gt = np.load(args.gold)[: args.nq, :10]

    t0 = time.perf_counter()
    idx = MISIFU.load(art, X, inner="graft", residency="disk")
    load_s = time.perf_counter() - t0
    print(f"[{args.budget}] loaded disk-resident in {load_s:.0f}s "
          f"(VmHWM {vmhwm_gb()} GB)", flush=True)

    rows = []
    for pt in args.points:
        ks, C = (int(v) for v in pt.split(":"))
        idx.batch_query(Q[:256], k=10, k_s=ks, C=C, scoring="idf")   # warm
        qps_samples, ids = [], None
        for rep in range(args.reps):
            t = time.perf_counter()
            ids, _ = idx.batch_query(Q, k=10, k_s=ks, C=C, scoring="idf")
            qps_samples.append(len(Q) / (time.perf_counter() - t))
            print(f"[{args.budget}] ks={ks} C={C} rep{rep}: "
                  f"{qps_samples[-1]:.1f} qps", flush=True)
        rec = recall(ids, gt)
        qs = sorted(qps_samples)
        # serial latency on a subsample
        lat = []
        for qi in range(min(args.lat_nq, len(Q))):
            t = time.perf_counter()
            idx.query(Q[qi], k=10, k_s=ks, C=C, scoring="idf")
            lat.append(time.perf_counter() - t)
        lat = np.sort(np.array(lat)) * 1000
        # --lat-nq 0 skips the serial pass (a cap tight enough to make it
        # cost more than the throughput measurement it accompanies)
        row = dict(k_s=ks, C=C, recall=round(rec, 4),
                   qps=round(qs[len(qs) // 2], 1),
                   qps_min=round(qs[0], 1), qps_max=round(qs[-1], 1))
        if len(lat):
            row["lat_ms_p50"] = round(float(lat[len(lat) // 2]), 2)
            row["lat_ms_p99"] = round(float(lat[int(len(lat) * 0.99) - 1]), 2)
        rows.append(row)
        lat_s = (f" p50={row['lat_ms_p50']}ms p99={row['lat_ms_p99']}ms"
                 if len(lat) else "")
        print(f"[{args.budget}] ks={ks} C={C}: r={rec:.4f} "
              f"qps={qs[len(qs)//2]:.0f}{lat_s}", flush=True)

    results = {"load_s": round(load_s, 1), "rows": rows,
               "vm_hwm_gb": vmhwm_gb(), "cgroup_peak_gb": cgroup_peak_gb()}
    print(results, flush=True)
    write_manifest(
        f"v4-e5-misi-deep100M-{args.budget}",
        system={"name": "misi"},
        dataset={"name": "deep", "n": 100_000_000, "d": 96, "metric": "l2"},
        queries={"count": len(Q), "source": "deep1b-queries", "gt": "exact"},
        config={"alpha": 0.02, "k_b": 64, "inner": "graft", "scoring": "idf",
                "residency": "disk", "merge": "radix",
                "cgroup_memory_max": args.budget, "swap": "off",
                "inputs_evicted": True, "threads": "all",
                "artifact": str(art)},
        results=results, hardware={"host": args.host}, seed=1)
    print("manifest written", flush=True)


if __name__ == "__main__":
    main()
