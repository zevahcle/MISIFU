"""Collect the depth-1 vs depth-2 serving points at 10^9 into one manifest.

Stage 3 tests resident(n, L) = alpha^L n c_r by building the level and
serving through it. Two things the measurement added to that model, both
recorded here because the model as published omits them:

  * the dedupe scratch was n bits per thread -- 7.45 GiB across 64 threads at
    10^9, against a depth-2 router of 189 MiB -- and set the floor until it
    was sized to the candidate count instead (commit: max_cand);
  * the rank-starts array is Theta(alpha n) and does NOT recurse: 1,373 MiB
    resident until compacted to CSR offsets (153 MiB) and left on disk.

After both, the resident budget is router (alpha^L n c_r, still linear in
n -- recursion divides the constant by 50 per level, it does not remove it)
plus per-thread scratch proportional to threads x candidates-per-query, which
is n-independent only at a fixed operating point (LOG 2026-09-25: at fixed
recall the candidate count grows with n). Rows carry their thread count and
query count and are never mixed across them.

  scp 'd0:/mnt/claude/graft-work/deep1b/d2serve-*.json' <dir>
  python experiments/ingest_deep1b_stage3.py <dir>
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from manifest import write_manifest  # noqa: E402

GB = {"16G": 16.0, "12G": 12.0, "8G": 8.0, "4G": 4.0, "2G": 2.0, "1G": 1.0,
      "768M": 0.75, "512M": 0.5}


def main(dirname):
    d = pathlib.Path(dirname)
    rows = sorted((json.loads(p.read_text()) for p in d.glob("d2serve-*.json")),
                  key=lambda r: (r["depth"], -GB.get(r["cap"], 0), r["k_s"],
                                 -r["threads"]))
    for r in rows:
        r["cap_gb"] = GB.get(r["cap"])
        r["resident_b_per_object"] = round(r["cap_gb"] * 2 ** 30 / r["n"], 3)

    d1 = [r for r in rows if r["depth"] == 1]
    d2 = [r for r in rows if r["depth"] == 2]
    best = min((r for r in d2), key=lambda r: r["cap_gb"])

    write_manifest(
        "deep1b-stage3-depth2",
        system={"name": "solo",
                "index": "depth-2: 400k-point level-2 router (189 MiB) over a "
                         "20M-point level-1 vocabulary served as an ordinary "
                         "SOLO index (SQ4 stream on NVMe), object level on a "
                         "rotational array; CSR offsets mmapped"},
        dataset={"name": "deep", "n": 1_000_000_000, "d": 96, "metric": "l2"},
        queries={"source": "query.public.10K.fbin",
                 "gt": "deep_new_groundtruth.public.10K.bin"},
        config={"alpha": 0.02, "b": 8, "b_router": 8, "k_s2": 256,
                "protocol": "E5", "swap": "off", "io_path": "pread",
                "router_flat_mib": 9882.3, "router_depth2_mib": 188.7,
                "starts_resident_mib_before": 1373, "starts_mmap_mib": 153},
        results={"rows": rows,
                 "router_ratio": round(9882.3 / 188.7, 1),
                 "floor": {"cap_gb": best["cap_gb"], "threads": best["threads"],
                           "recall": best["recall"], "qps": best["qps"],
                           "b_per_object": best["resident_b_per_object"]}},
        seed=1,
        macros={"deep1b/d2/router-mib": 188.7,
                "deep1b/d2/router-ratio": round(9882.3 / 188.7, 1),
                "deep1b/d2/qps-16g": next(r["qps"] for r in d2
                                          if r["cap"] == "16G"),
                "deep1b/d1/qps-16g": next(r["qps"] for r in d1
                                          if r["cap"] == "16G"),
                "deep1b/d1/qps-8g": next(r["qps"] for r in d1
                                         if r["cap"] == "8G"),
                "deep1b/d2/floor-gb": best["cap_gb"],
                "deep1b/d2/floor-recall": best["recall"],
                "deep1b/d2/floor-qps": best["qps"],
                "deep1b/d2/floor-b-per-object": best["resident_b_per_object"]},
        notes="2026-11-12: the depth-1 rows at 16/12/8 GB and the depth-2 16 GB control "
              "re-measured with the patched GRAFT router (per-thread scratch reused across "
              "calls, graft-ann d5a6ebc; the 09-24 rows routed 500 queries per call and "
              "carried 1.45 s per call = 2.9 ms per query of a per-call allocation; the "
              "09-24 drop files are kept in pre-scratch/). With the patch depth 1 and depth 2 "
              "serve at the same rate at 16 GB (25.9 vs 25.4 qps; route 10.9 vs 9.1 ms; the "
              "scan term, 24-30 ms, varies with the array between days) and depth 1 still "
              "collapses below its footprint: 1.84 / 0.40 qps at 12 / 8 GB, all of it in "
              "routing (the mapped 9.65 GiB graph paging), recall unchanged. Rows at "
              "different thread counts or query counts are not comparable to each other.")
    print(f"{len(rows)} rows; router {9882.3/188.7:.0f}x smaller")
    for r in rows:
        print(f"  depth {r['depth']} cap {r['cap']:>5} t={r['threads']:<3} "
              f"ks={r['k_s']:<4} nq={r['nq']:<4} recall {r['recall']} "
              f"qps {r['qps']:>6} -> {r['resident_b_per_object']} B/object")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
