"""Collect the stage-4 serving points at 10^9 into one manifest (LOG
2026-09-26 c): the depth-2 router rebuilt over 8-bit-quantized points (E1 of
MEMO-020) and the depth-3 route, each against a same-day depth-2 float
control at the same cap and thread count.

  scp 'd0:/mnt/claude/graft-work/deep1b/s4serve-*.json' <dir>
  python experiments/ingest_deep1b_stage4.py <dir>
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from manifest import write_manifest  # noqa: E402

GB = {"16G": 16.0, "512M": 0.5, "256M": 0.25, "128M": 0.125, "96M": 0.09375}


def main(dirname):
    d = pathlib.Path(dirname)
    rows = [json.loads(p.read_text()) for p in sorted(d.glob("s4serve-*.json"))]
    for r in rows:
        r["cap_gb"] = GB[r["cap"]]
        r["resident_b_per_object"] = round(r["cap_gb"] * 2 ** 30 / r["n"], 3)
        r["variant"] = ("depth 3" if r["depth"] == 3 else
                        "depth 2, 8-bit router" if r["router2"] == "sq8" else
                        "depth 2 (control)")
    # the one point that did not finish: depth 2 at 128 MB / 4 threads was
    # OOM-killed (rc=137, campaign_logs/stage4.log) where depth 3 served
    tmpl = next(r for r in rows if r["depth"] == 3 and r["cap"] == "128M" and r["threads"] == 4)
    rows.append({**{k: tmpl[k] for k in ("n", "k_s", "k_s2", "R", "R1", "cap", "nq",
                                          "threads", "cap_gb", "resident_b_per_object")},
                 "depth": 2, "router2": "float", "k_s3": None, "R2": None,
                 "variant": "depth 2 (control)", "outcome": "OOM-killed",
                 "resident_router_mib": 188.7, "complete": False})
    rows.sort(key=lambda r: (-r["cap_gb"], -r["threads"], r["depth"], r["router2"]))

    def at(cap, thr, depth, r2=None):
        return next((r for r in rows if r["cap"] == cap and r["threads"] == thr
                     and r["depth"] == depth and (r2 is None or r["router2"] == r2)), None)
    macros = {}
    c16, q16, d16 = at("16G", 64, 2, "float"), at("16G", 64, 2, "sq8"), at("16G", 64, 3)
    if c16 and q16:
        macros["s4/e1-cov-diff-16g"] = round(q16["coverage_same_queries"] - c16["coverage_same_queries"], 4)
        macros["s4/e1-recall-diff-16g"] = round(q16["recall"] - c16["recall"], 4)
        macros["s4/e1-route-ms-float"] = c16["route_ms_per_query"]
        macros["s4/e1-route-ms-sq8"] = q16["route_ms_per_query"]
    if c16 and d16:
        macros["s4/d3-cov-diff-16g"] = round(d16["coverage_same_queries"] - c16["coverage_same_queries"], 4)
        macros["s4/d3-recall-diff-16g"] = round(d16["recall"] - c16["recall"], 4)
        macros["s4/d3-route-ms"] = d16["route_ms_per_query"]
        macros["s4/d2-route-ms"] = c16["route_ms_per_query"]
        macros["s4/d3-router-mib"] = d16["resident_router_mib"]
        macros["s4/d3-router-ratio"] = round(c16["resident_router_mib"] / d16["resident_router_mib"])
        macros["s4/d3-extra-io-mb"] = d16["router2_io_mb_per_query"]
        macros["s4/d3-qps-16g"] = d16["qps"]
        macros["s4/d2-qps-16g"] = c16["qps"]
    done3 = [r for r in rows if r["depth"] == 3]
    if done3:
        fl = min(done3, key=lambda r: r["cap_gb"])
        macros.update({"s4/d3-floor-cap-mb": round(fl["cap_gb"] * 1024),
                       "s4/d3-floor-threads": fl["threads"],
                       "s4/d3-floor-recall": fl["recall"], "s4/d3-floor-qps": fl["qps"],
                       "s4/d3-floor-b-per-object": fl["resident_b_per_object"]})
    done2 = [r for r in rows if r["depth"] == 2 and r["router2"] == "float"
             and r.get("complete", True)]
    if done2:
        fl = min(done2, key=lambda r: r["cap_gb"])
        macros.update({"s4/d2-floor-cap-mb": round(fl["cap_gb"] * 1024),
                       "s4/d2-floor-threads": fl["threads"],
                       "s4/d2-floor-recall": fl["recall"], "s4/d2-floor-qps": fl["qps"]})
    write_manifest(
        "deep1b-stage4-q8-depth3",
        system={"name": "solo",
                "index": "as deep1b-stage3-depth2, plus (a) router2 rebuilt over per-dim "
                         "uniform SQ8-dequantized S2 (GRAFT stores float32: resident "
                         "saving analytic, 61 vs 171 MiB), (b) depth 3: S3 = 2% of S2 "
                         "(8,000 pts, 3.6 MiB GRAFT), S2's lists as an SQ4 stream on NVMe "
                         "(146 MiB), third hop by the same pread kernel"},
        dataset={"name": "deep", "n": 1_000_000_000, "d": 96, "metric": "l2"},
        queries={"source": "query.public.10K.fbin",
                 "gt": "deep_new_groundtruth.public.10K.bin"},
        config={"alpha": 0.02, "b": 8, "b_router": 8, "k_s": 512, "k_s2": 256, "k_s3": 128,
                "R": 2000, "R1": 2048, "R2": 2048, "protocol": "E5", "swap": "off",
                "io_path": "pread", "router_quantizer": "per-dimension uniform, min/max, "
                "dequantized (misi2/router_screen_study.py sq())"},
        results={"rows": rows}, seed=1, macros=macros,
        notes="Coverage is computed on the served queries from the stored kb16 "
              "signatures (first 8 columns = the b=8 postings). Rows at different "
              "thread or query counts are never compared; every variant has a "
              "same-day depth-2 float control at its own cap and thread count.")


if __name__ == "__main__":
    main(sys.argv[1])
