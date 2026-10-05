"""Collect the stage-5 serving points at 10^9 into one manifest: the depth-2
router served from a u8 image (graft-ann branch int8-router: the float image
re-encoded as u8 rows on one global grid, graph byte-identical), each beside
a same-day depth-2 float control at the same cap, thread and query count.

  scp 'd0:/mnt/claude/graft-work/deep1b/s5serve-*.json' <dir>
  python experiments/ingest_deep1b_stage5.py <dir> [campaign_logs/stage5.log]
"""
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from manifest import write_manifest  # noqa: E402

GB = {"16G": 16.0, "512M": 0.5, "256M": 0.25, "128M": 0.125, "96M": 0.09375, "64M": 0.0625}


def main(dirname, logname=None):
    d = pathlib.Path(dirname)
    rows = [json.loads(p.read_text()) for p in sorted(d.glob("s5serve-*.json"))]
    for r in rows:
        r["cap_gb"] = GB[r["cap"]]
        r["resident_b_per_object"] = round(r["cap_gb"] * 2 ** 30 / r["n"], 3)
        r["variant"] = "depth 2, u8 router" if r["router2"] == "u8" else "depth 2 (control)"
        r["complete"] = True
    # points the chain attempted that left no drop file (OOM kill / timeout)
    if logname and pathlib.Path(logname).exists():
        text = pathlib.Path(logname).read_text()
        have = {(r["cap"], r["threads"], r["router2"]) for r in rows}
        for cap, thr, r2 in re.findall(r"OOM_OR_FAIL cap=(\S+) threads=(\d+) --depth 2 --router2 (\S+)", text):
            if (cap, int(thr), r2) not in have:
                rows.append({"n": 1_000_000_000, "depth": 2, "router2": r2, "cap": cap,
                             "threads": int(thr), "cap_gb": GB[cap],
                             "resident_b_per_object": round(GB[cap] * 2 ** 30 / 1e9, 3),
                             "variant": "depth 2, u8 router" if r2 == "u8" else "depth 2 (control)",
                             "outcome": "OOM-killed or timed out", "complete": False})
    rows.sort(key=lambda r: (-r["cap_gb"], -r["threads"], r["router2"] != "float"))

    def at(cap, thr, r2):
        return next((r for r in rows if r["cap"] == cap and r["threads"] == thr
                     and r["router2"] == r2 and r.get("complete", True)), None)
    macros = {}
    u8 = [r for r in rows if r["router2"] == "u8" and r.get("complete", True)]
    fl = [r for r in rows if r["router2"] == "float" and r.get("complete", True)]
    if u8 and fl:
        macros["s5/u8-router-mib"] = u8[0]["resident_router_mib"]
        macros["s5/float-router-mib"] = fl[0]["resident_router_mib"]
        macros["s5/router-ratio"] = round(fl[0]["resident_router_mib"] / u8[0]["resident_router_mib"], 2)
    for cap, thr in {(r["cap"], r["threads"]) for r in rows}:
        a, b = at(cap, thr, "u8"), at(cap, thr, "float")
        key = f"s5/{cap.lower()}-t{thr}"
        if a:
            macros[f"{key}-u8-recall"] = a["recall"]
            macros[f"{key}-u8-cov"] = a["coverage_same_queries"]
            macros[f"{key}-u8-qps"] = a["qps"]
            macros[f"{key}-u8-route-ms"] = a["route_ms_per_query"]
        if a and b:
            macros[f"{key}-recall-diff"] = round(a["recall"] - b["recall"], 4)
            macros[f"{key}-cov-diff"] = round(a["coverage_same_queries"] - b["coverage_same_queries"], 4)
            macros[f"{key}-route-ms-float"] = b["route_ms_per_query"]
    if u8:
        floor = min(u8, key=lambda r: (r["cap_gb"], -r["threads"]))
        macros["s5/u8-floor-cap-mb"] = round(floor["cap_gb"] * 1024)
        macros["s5/u8-floor-threads"] = floor["threads"]
        macros["s5/u8-floor-recall"] = floor["recall"]
        macros["s5/u8-floor-qps"] = floor["qps"]
        macros["s5/u8-floor-b-per-object"] = floor["resident_b_per_object"]
    write_manifest(
        "deep1b-stage5-u8-router",
        system={"name": "solo",
                "index": "as deep1b-stage4: depth-2 route, the 400k-point router2 image "
                         "re-encoded by graft.convert_mmap as u8 rows on one global affine "
                         "grid (graph sections byte-identical to the float image); integer "
                         "beam search with the query quantized on the same grid"},
        dataset={"name": "deep", "n": 1_000_000_000, "d": 96, "metric": "l2"},
        queries={"source": "deep1b track queries", "gt": "published", "nq": "500 at 16G, 200 under caps"},
        config={"alpha": 0.02, "b": 8, "k_s": 512, "k_s2": 256, "R": 2000, "R1": 2048,
                "router2": "float | u8 (same graph)", "protocol": "E5, one process per point"},
        results={"rows": rows}, seed=1, macros=macros,
        notes="Every u8 point has a same-day float control at the same cap, thread "
              "and query count; rows at different thread or query counts are never "
              "compared. graft-ann branch int8-router (6ee8e3d) on d0.")
    for r in rows:
        print(f"{r['cap']:>5} t{r['threads']:<3} {r['router2']:<6} "
              + (f"recall {r['recall']} cov {r['coverage_same_queries']} qps {r['qps']} "
                 f"route {r['route_ms_per_query']} ms router {r['resident_router_mib']} MiB"
                 if r.get("complete", True) else r["outcome"]))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
