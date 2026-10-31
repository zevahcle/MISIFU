"""Deep-1B all in RAM: the batched kernel (PLAN-BATCH WP2) against the
per-query kernel at 10^9. Two sweeps on d0, same resident arrays:

  sweep 1 (deep1b-batch-d0-s1.json): keep heap per query, heap_factor 8,
          public 10K + 10^5 and 10^6 base points, k_s 512/1024/2048;
  sweep 2 (deep1b-batch-hf-d0-s1.json): compaction-buffer kernel,
          heap_factor 1/2/8, public 10K + 10^5 base points, k_s 512/2048;
  sweep 3 (deep1b-batch-hf2-d0-s1.json): compaction kernel with the per-query
          state padded to a cache line, same grid as sweep 2.

  scp d0:/mnt/claude/graft-work/deep1b/batch-sweep.json experiments/results/misi2/deep1b-batch-d0-s1.json
  scp d0:/mnt/claude/graft-work/deep1b/batch-hf-sweep.json experiments/results/misi2/deep1b-batch-hf-d0-s1.json
  scp d0:/mnt/claude/graft-work/deep1b/batch-hf2-sweep.json experiments/results/misi2/deep1b-batch-hf2-d0-s1.json
  python experiments/ingest_deep1b_batch.py experiments/results/misi2
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from manifest import write_manifest  # noqa: E402

FILES = [("deep1b-batch-d0-s1.json", "heap"), ("deep1b-batch-hf-d0-s1.json", "compaction"),
         ("deep1b-batch-hf2-d0-s1.json", "compaction-padded")]


def main(dirname):
    d = pathlib.Path(dirname)
    rows = []
    for f, kernel in FILES:
        p = d / f
        if not p.exists():
            print(f"(missing {f}, skipped)")
            continue
        for r in json.loads(p.read_text())["rows"]:
            r["kernel"] = "per-query" if r["mode"] == "per-query" else kernel
            r["source_file"] = f
            rows.append(r)
    rows.sort(key=lambda r: (r["k_s"], r["source"], r["batch"], r["mode"], r.get("heap_factor", 0), r["kernel"]))
    macros = {}
    pq = {}
    for r in rows:
        if r["mode"] == "per-query":
            pq.setdefault((r["k_s"], r["source_file"]), r)
    for r in rows:
        tag = (f"deep1b-batch/{r['kernel']}-{r['source']}-ks{r['k_s']}-Q{r['batch']}"
               + (f"-hf{r['heap_factor']}" if r["mode"] == "batched" else ""))
        macros[tag + "-recall"] = r["recall"]
        macros[tag + "-qps-scan"] = r["qps_scan_only"]
        macros[tag + "-pairs-per-s"] = r["pairs_per_s"]
        macros[tag + "-sharing"] = r.get("sharing_factor", 1.0)
        macros[tag + "-route-ms"] = r["route_ms_per_query"]
        ref = pq.get((r["k_s"], r["source_file"]))
        if r["mode"] == "batched" and ref:
            r["speedup_over_per_query_scan"] = round(r["qps_scan_only"] / ref["qps_scan_only"], 3)
            macros[tag + "-speedup"] = r["speedup_over_per_query_scan"]
    write_manifest(
        "deep1b-batch-solo",
        system={"name": "solo",
                "index": "stage-2 artifact (b=8, alpha=0.02, SQ4 list-major stream q=0.1), obj, stream and "
                         "f32 base resident; flat GRAFT router over the 2e7 sample, ef = k_s; kernels "
                         "verify_topk_lists_sq4_lm_segs (per-query) and verify_topk_lists_sq4_batch (batched)"},
        dataset={"name": "deep", "n": 1_000_000_000, "d": 96, "metric": "l2"},
        queries={"public": "deep1b public 10K, published GT",
                 "base": "10^6 random base points (seed 1) routed as queries; exact GT on the first 1,000 "
                         "by blocked BLAS (self excluded)"},
        config={"alpha": 0.02, "b": 8, "k_s": [512, 1024, 2048], "R": 2000, "k": 10,
                "heap_factor": "records kept per query = R x heap_factor; 8 = b reproduces the per-query screen",
                "kernel": "heap = per-query keep heap (sweep 1); compaction = append buffer of 1.5 H keys, "
                          "nth_element when full (sweep 2); compaction-padded = the same with the "
                          "per-query (worst, lock, count) state on its own cache line (sweep 3)",
                "threads": 64, "reps": 3, "numa": "interleave=all, one process", "cap": "none"},
        results={"rows": rows}, seed=1, macros=macros,
        notes="sharing_factor = records summed over queries / distinct records of the batch's selected "
              "lists (bytes a batch saves). qps_scan_only excludes the route; qps includes it at the "
              "measured route ms per query. speedup_over_per_query_scan compares scan-only qps with the "
              "per-query row of the same k_s and sweep. Script misi2/deep1b_batch_d0.py (d0).")
    for r in rows:
        print(f"{r['kernel']:10s} {r['source']:6s} ks{r['k_s']:<5d} Q{r['batch']:<8d} hf{r.get('heap_factor','-'):<3} "
              f"recall {r['recall']:.4f} scan-qps {r['qps_scan_only']:8.1f} pairs/s {r['pairs_per_s']/1e6:6.0f}M "
              f"share {r.get('sharing_factor',1):7.2f} x{r.get('speedup_over_per_query_scan','-')}")


if __name__ == "__main__":
    main(sys.argv[1])
