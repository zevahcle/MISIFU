"""Deep-1B all in RAM, one 10^9 process (misi2/deep1b_ragged_d0.py, d0,
2026-11-09; LOG 11-09 q): the batched kernel on a ragged routing (a depth
per query), the screen floor by decile of d_10, and the depth-2 route under
the batched scan (PLAN-BATCH B3).

  A. lid7's 10^6 base points: fixed k_s 512 vs a per-point depth (mean 502,
     p99 1,218, max 8,192) at the fixed arm's posting mass; dense / CSR
     inversion; the padded [10^6, 8192] inversion as a probe; recall on
     5,000 exact-GT points.
  C. 10^5 of the points on the fixed routing, kernel at (R, hf) =
     (2000, 2), (2000, 8), (8000, 2), (8000, 8), recall by decile of d_10.
  B. Q = 10^5 base points, k_s 1024 / 2048, flat route (ef = k_s) vs the
     depth-2 route (router2 ef 256 -> the sample's own lists -> top-k_s,
     R1 2048), batched kernel at hf 1 / 2 / 8; per-query kernel on the
     public 10K at k_s 2048 as the in-process control.

  scp d0:/mnt/claude/graft-work/deep1b/ragged-sweep.json experiments/results/misi2/ragged-sweep-deep1b.json
  python experiments/ingest_deep1b_ragged.py experiments/results/misi2/ragged-sweep-deep1b.json
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from manifest import write_manifest  # noqa: E402


def mean(xs):
    return sum(xs) / len(xs)


def main(path):
    s = json.loads(pathlib.Path(path).read_text())
    A, B, C = s["rows"]["A"], s["rows"]["B"], s["rows"]["C"]
    mac = {}

    # --- A: fixed vs ragged, the kernel timed alone
    fixed = [r for r in A if r["arm"] == "fixed"]
    rag = [r for r in A if r["arm"] == "ragged-lid64"]
    probe = next(r for r in A if r["arm"] == "ragged-padded-inversion-probe")
    kf, kr = mean([r["kernel_s"] for r in fixed]), mean([r["kernel_s"] for r in rag])
    mac["deep1b-bulk/A/fixed-kernel-s"] = round(kf, 1)
    mac["deep1b-bulk/A/ragged-kernel-s"] = round(kr, 1)
    mac["deep1b-bulk/A/fixed-pairs-per-s"] = mean([r["pairs_per_s"] for r in fixed])
    mac["deep1b-bulk/A/ragged-pairs-per-s"] = mean([r["pairs_per_s"] for r in rag])
    mac["deep1b-bulk/A/ragged-kernel-ratio-equal-pairs"] = round(
        (kr / rag[0]["pairs"]) / (kf / fixed[0]["pairs"]), 3)
    mac["deep1b-bulk/A/fixed-route-s"] = fixed[0]["route_s"]
    mac["deep1b-bulk/A/ragged-route-s"] = rag[0]["route_s"]
    mac["deep1b-bulk/A/fixed-invert-s"] = fixed[0]["invert_s"]
    mac["deep1b-bulk/A/csr-invert-s"] = rag[0]["invert_s"]
    mac["deep1b-bulk/A/padded-invert-s"] = probe["invert_s"]
    mac["deep1b-bulk/A/padded-ns-per-dummy"] = probe["ns_per_dummy_entry"]
    mac["deep1b-bulk/A/padded-dummies"] = probe["dummy_entries"]
    mac["deep1b-bulk/A/fixed-recall"] = fixed[0]["recall"]
    mac["deep1b-bulk/A/ragged-recall"] = rag[0]["recall"]
    mac["deep1b-bulk/A/ragged-mass-ratio"] = round(rag[0]["mass_mean"] / fixed[0]["mass_mean"], 3)
    mac["deep1b-bulk/A/ragged-depth-mean"] = rag[0]["depth_mean"]
    mac["deep1b-bulk/A/ragged-depth-p99"] = rag[0]["depth_p99"]
    mac["deep1b-bulk/A/ragged-depth-max"] = rag[0]["depth_max"]
    mac["deep1b-bulk/A/fixed-sharing"] = fixed[0]["sharing"]
    mac["deep1b-bulk/A/fixed-round-s"] = round(fixed[0]["route_s"] + fixed[0]["invert_s"] + kf)
    mac["deep1b-bulk/A/ragged-round-s"] = round(rag[0]["route_s"] + rag[0]["invert_s"] + kr)
    mac["deep1b-bulk/A/ragged-round-ratio"] = round(
        mac["deep1b-bulk/A/ragged-round-s"] / mac["deep1b-bulk/A/fixed-round-s"], 2)

    # --- C: the screen floor by decile of d_10
    for r in C:
        t = f"deep1b-bulk/C/R{r['R']}-hf{r['heap_factor']}"
        mac[t + "-recall"] = r["recall"]
        mac[t + "-misses"] = r["misses"]
        mac[t + "-kernel-s"] = r["kernel_s"]
        mac[t + "-densest-decile"] = r["recall_by_decile_of_d10_densest_first"][0]
        mac[t + "-sparsest-decile"] = r["recall_by_decile_of_d10_densest_first"][-1]
    c0 = next(r for r in C if r["R"] == 2000 and r["heap_factor"] == 2)
    c3 = next(r for r in C if r["R"] == 8000 and r["heap_factor"] == 8)
    mac["deep1b-bulk/C/screen-misses"] = c0["misses"] - c3["misses"]
    mac["deep1b-bulk/C/routing-misses"] = c3["misses"]
    mac["deep1b-bulk/C/gt-neighbours"] = 50000
    mac["deep1b-bulk/C/exact-screen-cost-ratio"] = round(c3["kernel_s"] / c0["kernel_s"], 1)

    # --- B: per-query control and the batched arms
    pq = [r for r in B if r["mode"] == "per-query"]
    pq_qps, pq_rec = mean([r["qps"] for r in pq]), pq[0]["recall"]
    mac["deep1b-bulk/B/pq-qps"] = round(pq_qps)
    mac["deep1b-bulk/B/pq-recall"] = pq_rec
    mac["deep1b-bulk/B/pq-route-ms"] = pq[0]["route_ms_per_query"]
    mac["deep1b-bulk/B/pq-pairs-per-s"] = mean([r["pairs_per_s"] for r in pq])
    rows = []
    for r in B:
        if r["mode"] != "batched":
            continue
        r = dict(r)
        r["speedup_over_per_query"] = round(r["qps"] / pq_qps, 2)
        r["kernel_rate_over_per_query"] = round(r["pairs_per_s"] / mac["deep1b-bulk/B/pq-pairs-per-s"], 2)
        rows.append(r)
        t = f"deep1b-bulk/B/{r['route']}-ks{r['k_s']}-hf{r['heap_factor']}"
        mac[t + "-qps"] = r["qps"]
        mac[t + "-recall"] = r["recall"]
        mac[t + "-speedup"] = r["speedup_over_per_query"]
        mac[t + "-kernel-rate"] = r["kernel_rate_over_per_query"]
        mac[f"deep1b-bulk/B/{r['route']}-ks{r['k_s']}-route-ms"] = r["route_ms_per_query"]
        mac[f"deep1b-bulk/B/{r['route']}-ks{r['k_s']}-sharing"] = r["sharing"]
    # the equal-recall point of the depth-2 arm at k_s 2048: linear between hf 2 and hf 8
    d2 = {r["heap_factor"]: r for r in rows if r["route"] == "depth2" and r["k_s"] == 2048}
    lo, hi = d2[2], d2[8]
    f = (pq_rec - lo["recall"]) / (hi["recall"] - lo["recall"])
    eq = lo["qps"] + f * (hi["qps"] - lo["qps"])
    mac["deep1b-bulk/B/depth2-ks2048-equal-recall-qps"] = round(eq)
    mac["deep1b-bulk/B/depth2-ks2048-equal-recall-speedup"] = round(eq / pq_qps, 2)
    fl = {r["heap_factor"]: r for r in rows if r["route"] == "flat" and r["k_s"] == 2048}
    mac["deep1b-bulk/B/depth2-vs-flat-pairs-pct"] = round(
        100 * abs(d2[2]["pairs"] - fl[2]["pairs"]) / fl[2]["pairs"], 1)

    write_manifest(
        "deep1b-bulk-depth2",
        system={"name": "solo",
                "index": "stage-2 artifact (b=8, alpha=0.02, SQ4 list-major stream q=0.1), obj, stream and "
                         "f32 base resident; flat GRAFT router over the 2e7 sample (ef = k_s) and the depth-2 "
                         "route (GRAFT router over a 2% sample of the sample, ef 256, the sample's own SQ4 "
                         "lists, R1 2048); kernels verify_topk_lists_sq4_lm_segs (per-query) and "
                         "verify_topk_lists_sq4_batch with invert_routing / invert_routing_csr",
                "commit": "3516c06"},
        dataset={"name": "deep", "n": 1_000_000_000, "d": 96, "metric": "l2"},
        queries={"base": "10^6 base points (the LID run's set, seed 1), exact GT on 5,000 of them by blocked "
                         "BLAS (self excluded, ties by id); parts B and C use 10^5 of them incl. the GT points",
                 "public": "deep1b public 10K, published GT (the per-query control of part B)"},
        config={"alpha": 0.02, "b": 8, "k": 10, "kept_per_query": 11, "R": 2000, "threads": 64,
                "numa": "interleave=all, one process", "cap": "none",
                "A": {"fixed": "k_s 512, ef 512, dense inversion", "ragged": "depth = LID_64 rule at the fixed "
                      "arm's posting mass (c 1.272, 1/8-octave grid, <= 8192), CSR inversion; the same routing "
                      "padded to width 8192 with an empty dummy list inverted as a probe", "heap_factor": 2},
                "C": {"k_s": 512, "R": [2000, 8000], "heap_factor": [2, 8], "batch": 100000},
                "B": {"k_s": [1024, 2048], "route": ["flat", "depth2"], "heap_factor": [1, 2, 8],
                      "batch": 100000, "control": "per-query kernel, public 10K, k_s 2048, flat ef 2048, 2 reps"}},
        results={"A": A, "C": C, "B": {"per_query": pq, "batched": rows}},
        seed=1, macros=mac,
        notes="qps = Q / (route_s + scan_s) incl. the inversion; speedup_over_per_query = qps / the in-process "
              "per-query control (public queries; recall on base points differs from public by < 0.001 at k_s "
              "512). sharing = records summed over queries / distinct records. Part A's ratio at equal pairs = "
              "(kernel_s / pairs) ragged over fixed. Script misi2/deep1b_ragged_d0.py (d0, 2026-11-09, one "
              "load of 865 GB, 4 h). Part B re-measured 2026-11-12 with the patched GRAFT router (per-thread scratch reused across calls, graft-ann d5a6ebc; the 11-09 control carried 0.145 ms per query of a per-call allocation), parts A and C from 11-09; part A's ragged route (57 router calls) still carries ~80 s of that allocation, its kernel rows do not. LOG 2026-11-09 (q), 2026-11-12 (b).")
    for k in sorted(mac):
        print(f"{k:55s} {mac[k]}")


if __name__ == "__main__":
    main(sys.argv[1])
