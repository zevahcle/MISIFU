"""Collect the Deep-1B stage 2 serving points into one manifest.

Each operating point ran in its own capped scope and dropped one JSON
(misi2/deep1b_serve_d0.py). This gathers them, attaches the certificate
value for the matching (b, k_s) computed on the SAME queries, and records
the gap -- which is the number the stage exists to produce: coverage is
the ceiling recall can reach, so coverage minus recall is what the SQ4
screen costs, isolated from routing.

  scp 'd0:/mnt/claude/graft-work/deep1b/serve-*.json' <dir>
  python experiments/ingest_deep1b_stage2.py <dir>
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from manifest import write_manifest  # noqa: E402

# coverage on the served queries, from tools/cert_matched.py (b = 8):
# the 10k column is stage 1's published certificate, the 500 column is what
# the served queries actually cover -- the comparison recall must be made to
CERT = {(500, 256): 0.9870, (500, 512): 0.9944,
        (1000, 256): 0.9877, (1000, 512): 0.9948,
        (10000, 256): 0.9885, (10000, 512): 0.9955}


def main(dirname):
    d = pathlib.Path(dirname)
    rows = []
    for p in sorted(d.glob("serve-*.json")):
        r = json.loads(p.read_text())
        # Points measured before MADV_RANDOM was set on the gathered
        # mappings are not comparable to anything: the kernel was reading
        # 128 KiB of readahead per 384-byte vector, so they measured the
        # array saturated on pages nobody asked for (LOG 2026-09-24 b).
        if not r.get("madv_random"):
            continue
        cov = CERT.get((r["nq"], r["k_s"]))
        if cov is not None:
            r["coverage_same_queries"] = cov
            r["screen_loss"] = round(cov - r["recall"], 4)
        rows.append(r)
    rows.sort(key=lambda r: (r["k_s"], r["R"], not r["sorted_lists"]))

    two = {(r["k_s"], r["R"]): r for r in rows
           if not r["cascade"] and r.get("io_path", "mmap") == "mmap"}
    pre = {(r["k_s"], r["R"]): r for r in rows if r.get("io_path") == "pread"}
    io_path_effect = [
        {"k_s": k[0], "R": k[1],
         "recall_mmap": two[k]["recall"], "recall_pread": pre[k]["recall"],
         "qps_mmap": two[k]["qps"], "qps_pread": pre[k]["qps"],
         "scan_ms_mmap": two[k]["scan_ms_per_query"],
         "scan_ms_pread": pre[k]["scan_ms_per_query"],
         "io_mb_per_query": pre[k]["io_mb_per_query"],
         "gain": round(pre[k]["qps"] / two[k]["qps"], 3)}
        for k in sorted(set(pre) & set(two))]
    casc = {(r["k_s"], r["R"], r["R2"]): r for r in rows if r["cascade"]}
    cascade_effect = [
        {"k_s": k[0], "R": k[1], "R2": k[2],
         "recall_two_stage": two[(k[0], k[1])]["recall"],
         "recall_cascade": casc[k]["recall"],
         "qps_two_stage": two[(k[0], k[1])]["qps"],
         "qps_cascade": casc[k]["qps"],
         "gain": round(casc[k]["qps"] / two[(k[0], k[1])]["qps"], 3)}
        for k in sorted(casc) if (k[0], k[1]) in two]

    write_manifest(
        "deep1b-stage2-serve-b8-capped",
        system={"name": "solo",
                "index": "SQ4 list-major stream, rank-ordered, b=8, on a "
                         "rotational hardware RAID; router mmapped"},
        dataset={"name": "deep", "n": 1_000_000_000, "d": 96, "metric": "l2"},
        queries={"count": 500, "source": "query.public.10K.fbin",
                 "gt": "deep_new_groundtruth.public.10K.bin"},
        config={"alpha": 0.02, "b": 8, "k_b_built": 16, "qclip": 0.1,
                "ef_router": 4, "threads": 64, "protocol": "E5",
                "cgroup_memory_max": "16G", "swap": "off",
                "residency": "disk (rotational array)",
                "stream_gb": 358, "obj_gb": 30, "router_gb": 9.65},
        results={"rows": rows, "cascade_effect": cascade_effect,
                 "io_path_effect": io_path_effect,
                 "certificate": [{"nq": k[0], "k_s": k[1], "coverage": v}
                                 for k, v in sorted(CERT.items())]},
        seed=1,
        macros={"deep1b/recall-ks512": two[(512, 2000)]["recall"],
                "deep1b/qps-ks512": two[(512, 2000)]["qps"],
                "deep1b/qps-ks512-cascade": casc[(512, 2000, 64)]["qps"],
                "deep1b/qps-ks512-pread": pre[(512, 2000)]["qps"],
                "deep1b/qps-ks512-r500-pread": pre[(512, 500)]["qps"],
                "deep1b/recall-ks512-r500": pre[(512, 500)]["recall"],
                "deep1b/io-mb-ks512": pre[(512, 2000)]["io_mb_per_query"],
                "deep1b/recall-ks256": two[(256, 2000)]["recall"],
                "deep1b/qps-ks256-cascade": casc[(256, 2000, 64)]["qps"],
                "deep1b/router-gb": 9.65,
                "deep1b/screen-loss-ks512": two[(512, 8000)]["screen_loss"]},
        notes="Stage 2F, corrected. Two bugs were found and both are in the "
              "measurement, not the index. (1) An earlier single-process "
              "sweep evicted with posix_fadvise before each point, but the "
              "stream stayed mmapped and Linux will not drop a mapped page, "
              "so it measured page cache. (2) MADV_RANDOM was not set on the "
              "gathered mappings, so the kernel pulled 128 KiB of readahead "
              "for every 384-byte vector the refine touched and saturated the "
              "array on pages nobody asked for -- worth 2.3x at R=2000 and "
              "4.9x at R=8000. Only these madvised rows are comparable. With "
              "readahead fixed the refine costs 0.0149 ms/candidate (8.7x "
              "cheaper) and the scan, not the refine, is 74% of the query. "
              "serve_stream_sq4_segs then reads the identical artifact with "
              "counted preads instead of through the mapping: same answers, "
              "1.9-3.4x the throughput, and the scan drops to 12.3 ms -- the "
              "device floor. Routing is now 29% of the query, which is what "
              "stage 3 addresses.")
    for c in io_path_effect:
        print(f"  ks={c['k_s']} R={c['R']}: mmap {c['qps_mmap']} -> pread "
              f"{c['qps_pread']} qps ({c['gain']}x), recall "
              f"{c['recall_mmap']} / {c['recall_pread']}")
    for c in cascade_effect:
        print(f"  ks={c['k_s']} R={c['R']} R2={c['R2']}: "
              f"{c['qps_two_stage']} -> {c['qps_cascade']} qps ({c['gain']}x), "
              f"recall {c['recall_two_stage']} -> {c['recall_cascade']}")
    print(f"{len(rows)} comparable points")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
