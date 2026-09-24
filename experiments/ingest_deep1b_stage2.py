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
        cov = CERT.get((r["nq"], r["k_s"]))
        if cov is not None:
            r["coverage_same_queries"] = cov
            r["screen_loss"] = round(cov - r["recall"], 4)
        rows.append(r)
    rows.sort(key=lambda r: (r["k_s"], r["R"], not r["sorted_lists"]))

    srt = {(r["k_s"], r["R"]): r for r in rows if r["sorted_lists"]}
    raw = {(r["k_s"], r["R"]): r for r in rows if not r["sorted_lists"]}
    order_effect = [
        {"k_s": k[0], "qps_sorted": srt[k]["qps"], "qps_score_order": raw[k]["qps"],
         "ratio": round(srt[k]["qps"] / raw[k]["qps"], 3)}
        for k in sorted(set(srt) & set(raw))]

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
        results={"rows": rows, "order_effect": order_effect,
                 "certificate": [{"nq": k[0], "k_s": k[1], "coverage": v}
                                 for k, v in sorted(CERT.items())]},
        seed=1,
        macros={"deep1b/recall-ks512-r2000": rows and srt[(512, 2000)]["recall"],
                "deep1b/qps-ks512-r2000": srt[(512, 2000)]["qps"],
                "deep1b/qps-ks512-r500": srt[(512, 500)]["qps"],
                "deep1b/recall-ks512-r500": srt[(512, 500)]["recall"],
                "deep1b/router-gb": 9.65,
                "deep1b/screen-loss-ks512": srt[(512, 8000)]["screen_loss"]},
        notes="Stage 2F. Every point ran cold in its own scope: an earlier "
              "single-process sweep evicted with posix_fadvise before each "
              "point, but the stream stayed mmapped and Linux will not drop a "
              "mapped page, so it measured page cache (383 qps at 9.3 MB/query "
              "off a rotational array). Throughput is flat in k_s and linear "
              "in R: the scan is not the cost, the exact refine is.")
    print(f"{len(rows)} points; order effect {order_effect}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
