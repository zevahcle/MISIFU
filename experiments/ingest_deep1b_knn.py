"""Deep-1B 10-NN graph by the self-join (PLAN-BATCH WP4): the progress record
of the d0 run, plus the read-only analysis of its outputs, into one manifest.

The job (misi2/deep1b_knn_d0.py on d0, 2026-11-01 -> 11-07) routes the 10^9
base points in rounds of 10^6 to their k_s = 512 nearest sample points and
scans the routed lists once per round with the batched SQ4 kernel (K+1 = 11
kept, heap_factor 2, R = 2000), drops self, refines in f32, and checkpoints
the 10 ids and distances per point plus four per-row statistics
(d(q, s_(1)), d(q, s_(8)), d(q, s_(512)), LID_32). Recall is measured on
1,000 random base points (seed 1, self excluded) against exact GT.

  scp d0:/mnt/raid/deep1b/knn/knn1b-ks512-hf2-progress.json \
      experiments/results/misi2/deep1b-knn1b-ks512-hf2-progress.json
  scp d0:/mnt/raid/deep1b/knn/analyze_knn1b.out logs/knn1b/
  python experiments/ingest_deep1b_knn.py \
      experiments/results/misi2/deep1b-knn1b-ks512-hf2-progress.json logs/knn1b/analyze_knn1b.out
"""
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from manifest import write_manifest  # noqa: E402


def parse_analysis(text):
    """The analysis script's stdout (logs/knn1b/analyze_knn1b.out) -> dict."""
    a = {}
    m = re.search(r"selfmissed files (\d+) ids (\d+)", text)
    a["selfmissed_files"], a["selfmissed_recorded"] = int(m.group(1)), int(m.group(2))
    m = re.search(r"ties \(all ten kept at distance 0\) (\d+), routing misses (\d+) \(([\d.e+-]+) of (\d+) rows", text)
    a["selfmissed_ties"], a["selfmissed_routing"] = int(m.group(1)), int(m.group(2))
    a["routing_miss_rate"], a["rows_covered"] = float(m.group(3)), int(m.group(4))
    m = re.search(r"rows with d_1 = 0: (\d+) \(([\d.e+-]+)\); rows with all ten at 0: (\d+) \(([\d.e+-]+)\)", text)
    a["dup_rows"], a["dup_rate"] = int(m.group(1)), float(m.group(2))
    a["dup_cluster11_rows"], a["dup_cluster11_rate"] = int(m.group(3)), float(m.group(4))
    q = {}
    for key, label in [("lid32", "LID_32 quantiles 1/10/50/90/99"), ("d_s1", r"d\(q,s1\) quantiles"),
                       ("d_s8", r"d\(q,s8\) quantiles"), ("d_s512", r"d\(q,s512\) quantiles"),
                       ("d_10", r"kNN d_10 quantiles \(sampled\)")]:
        m = re.search(label + r":\s*\[([^\]]*)\]", text)
        q[key] = [float(v) for v in m.group(1).split(",")]
    a["quantiles_q01_q10_q50_q90_q99"] = q
    a["sampling"] = "1 in 200 rows"
    return a


def main(progress_path, analysis_path=None):
    p = json.loads(pathlib.Path(progress_path).read_text())
    rounds = p["rounds"]
    assert len(rounds) == p["n"] // p["round"], "incomplete run"
    route = [r["route_s"] for r in rounds]
    scan = [r["scan_s"] for r in rounds]
    sm = [r["self_missed"] for r in rounds]
    pairs = sum(r["pairs"] for r in rounds)
    hits, ngt = p["gt_recall"]["hits"], p["gt_recall"]["n"]
    recall = hits / (p["k"] * ngt)
    compute_h = (sum(route) + sum(scan) + sum(r["write_s"] for r in rounds)) / 3600
    summary = {
        "rounds": len(rounds), "recall_at_10": round(recall, 4), "gt_points": ngt, "gt_hits": hits,
        "route_s_mean": round(sum(route) / len(route), 1), "route_s_mean_warm": round(sum(route[1:]) / (len(route) - 1), 1),
        "route_s_max": max(route), "scan_s_mean": round(sum(scan) / len(scan), 1), "scan_s_max": max(scan),
        "route_h": round(sum(route) / 3600, 1), "scan_h": round(sum(scan) / 3600, 1), "compute_h": round(compute_h, 1),
        "load_s": p["load_s"], "pairs_screened": pairs, "pairs_per_s_scan": round(pairs / sum(scan)),
        "sharing_mean": round(sum(r["sharing"] for r in rounds) / len(rounds), 2),
        "self_missed_total": p["self_missed"], "self_missed_rate": p["self_missed"] / p["n"],
        "self_missed_per_round_min_median_max": [min(sm), sorted(sm)[len(sm) // 2], max(sm)],
        "self_missed_by_decile_of_rounds": [round(sum(sm[i * 100:(i + 1) * 100]) / 100) for i in range(10)],
        "rss_gb_first_last": [rounds[0]["rss_gb"], rounds[-1]["rss_gb"]],
        "wall_clock": {"start": rounds[0]["t"], "end": rounds[-1]["t"],
                       "dead_h": 20.5, "dead_reason": "one restart for the selfmissed patch (resume from the progress file)"},
    }
    analysis = parse_analysis(pathlib.Path(analysis_path).read_text()) if analysis_path else {}
    macros = {
        "deep1b-knn/recall": summary["recall_at_10"], "deep1b-knn/gt-points": ngt,
        "deep1b-knn/compute-h": summary["compute_h"], "deep1b-knn/route-h": summary["route_h"],
        "deep1b-knn/scan-h": summary["scan_h"], "deep1b-knn/round-s": round(summary["route_s_mean_warm"] + summary["scan_s_mean"]),
        "deep1b-knn/pairs": pairs, "deep1b-knn/pairs-per-s": summary["pairs_per_s_scan"],
        "deep1b-knn/sharing": summary["sharing_mean"], "deep1b-knn/self-missed-rate": round(summary["self_missed_rate"], 6),
    }
    if analysis:
        macros.update({"deep1b-knn/routing-miss-rate": analysis["routing_miss_rate"],
                       "deep1b-knn/dup-rate": analysis["dup_rate"], "deep1b-knn/dup-cluster11-rate": analysis["dup_cluster11_rate"],
                       "deep1b-knn/lid32-median": analysis["quantiles_q01_q10_q50_q90_q99"]["lid32"][2]})
    write_manifest(
        "deep1b-knn-graph",
        system={"name": "solo",
                "index": "stage-2 artifact (b=8, alpha=0.02, SQ4 list-major stream q=0.1), obj, stream and f32 base "
                         "resident; flat GRAFT router over the 2e7 sample, ef = k_s; kernel verify_topk_lists_sq4_batch; "
                         "script misi2/deep1b_knn_d0.py (d0)"},
        dataset={"name": "deep", "n": p["n"], "d": 96, "metric": "l2"},
        queries={"base": "every base point routed as a query in rounds of 10^6 (self dropped from the K+1 kept)",
                 "gt": f"exact 10-NN of {ngt} random base points (seed 1, self excluded) by blocked BLAS, ties broken by id"},
        config={"alpha": 0.02, "b": 8, "k": p["k"], "k_s": p["k_s"], "router_ef": p["router_ef"], "R": p["R"],
                "heap_factor": p["hf"], "kept_per_query": p["k"] + 1, "round": p["round"], "threads": p["threads"],
                "numa": "interleave=all, one process", "cap": "none",
                "stats_per_row": ["d(q,s_(1))", "d(q,s_(8))", "d(q,s_(512))", "LID_32 (MLE on the 32 nearest routed sample distances)"],
                "outputs": "ids int32 [n,10], d f32 [n,10], stats f32 [n,4] memmaps + per-round selfmissed id files, d0 RAID"},
        results={"summary": summary, "analysis": analysis, "rounds": rounds},
        seed=1, macros=macros,
        notes="self_missed = rows whose own id was not among the 11 kept: duplicate ties (all ten kept at distance 0) "
              "or routing misses (none of the point's 8 signature lists among its 512 routed lists); the analysis "
              "splits them from the per-round id files (rounds 1-4 ran before those files existed). LID_32's mean "
              "is degenerate (zero routed distances); quote the median. Wall clock includes 20.5 h dead for one "
              "restart. LOG 2026-11-01 (o) and 2026-11-07 (p).")
    print(json.dumps(summary, indent=1))
    if analysis:
        print(json.dumps({k: v for k, v in analysis.items() if k != "quantiles_q01_q10_q50_q90_q99"}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
