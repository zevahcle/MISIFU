"""Collect the depth-1 vs depth-2 capped serving points at 10^8 into one
manifest (LOG 2026-09-25 b, 2026-09-26).

The 2026-08-28 capped rows (q1b-blocks-deep100M-{cap}) had the flat router's
image in page cache outside the scope's accounting; with the image evicted
before mapping the flat router thrashes at 1 GB. These points serve the same
object level (b=16 SQ8 leaf blocks, serve_blocks_sq with candidate-sized
dedupe) through a depth-2 route -- a 40k-point router over the 2M-point
vocabulary, whose posting lists are an SQ4 stream on NVMe -- and through the
flat router, both under evict-before-map, one process per cap.

  scp 'd0:/mnt/claude/graft-work/misi2-cache/d2-100m/serve-*.json' <dir>
  python experiments/ingest_deep100m_depth2.py <dir>
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from manifest import write_manifest  # noqa: E402

GB = {"4G": 4.0, "2G": 2.0, "1500M": 1.5, "1250M": 1.25, "1G": 1.0,
      "768M": 0.75, "512M": 0.5, "384M": 0.375, "256M": 0.25}


def main(dirname):
    d = pathlib.Path(dirname)
    rows, peaks = [], {}
    for p in sorted(d.glob("serve-*.json")):
        doc = json.loads(p.read_text())
        for r in doc["rows"]:
            r["complete"] = True
            r["cap_gb"] = GB.get(r["cap"])
            r["cgroup_peak_gb"] = doc["cgroup_peak_gb"]
            r["resident_b_per_object"] = round(r["cap_gb"] * 2 ** 30 / r["n"], 3)
            rows.append(r)
    # why a drop-file lacks its ks=512 row (from campaign_logs/d2-100m.log):
    # the flat router at 1 GB thrashed past the 40-min timeout (rc=124); the
    # depth-2 points below 1 GB were OOM-killed at ks=512 (rc=137) -- the
    # larger pass set's buffers and in-flight reads, not the router.
    WHY = {(1, "1G"): "timed out (thrashing)", (2, "768M"): "OOM-killed",
           (2, "512M"): "OOM-killed", (2, "384M"): "OOM-killed",
           (2, "256M"): "OOM-killed"}
    for p in sorted(d.glob("serve-*.json")):
        doc = json.loads(p.read_text())
        if not doc.get("complete", True):
            r0 = doc["rows"][0]
            rows.append({**{k: r0[k] for k in ("n", "depth", "cap", "k_s2", "R", "R1",
                                                "b", "b_router", "nq", "threads",
                                                "resident_router_mib")},
                         "k_s": 512, "cap_gb": GB.get(r0["cap"]),
                         "resident_b_per_object": round(GB[r0["cap"]] * 2 ** 30 / r0["n"], 3),
                         "outcome": WHY.get((r0["depth"], r0["cap"]), "did not finish"),
                         "complete": False})
    rows.sort(key=lambda r: (r["depth"], -r["cap_gb"], r["k_s"]))
    d2 = [r for r in rows if r["depth"] == 2]
    r2 = d2[0]["resident_router_mib"] if d2 else None
    r1 = next((r["resident_router_mib"] for r in rows if r["depth"] == 1), None)
    macros = {}
    for ks in (256, 512):
        done = [r for r in d2 if r["complete"] and r["k_s"] == ks]
        if not done:
            continue
        fl = min(done, key=lambda r: (r["cap_gb"], -r["threads"]))
        macros.update({f"deep100m/d2/floor{ks}-cap-gb": fl["cap_gb"],
                       f"deep100m/d2/floor{ks}-recall": fl["recall"],
                       f"deep100m/d2/floor{ks}-qps-warm": fl["qps_warm"],
                       f"deep100m/d2/floor{ks}-threads": fl["threads"],
                       f"deep100m/d2/floor{ks}-b-per-object": fl["resident_b_per_object"]})
    write_manifest(
        "deep100m-depth2-capped",
        system={"name": "solo",
                "index": "depth-2: 40k-point level-2 router over the 2M-point "
                         "vocabulary served as an ordinary SOLO index (SQ4 "
                         "stream on NVMe, pread); object level b=16 SQ8 leaf "
                         "blocks on NVMe (serve_blocks_sq, candidate-sized "
                         "dedupe); depth-1 rows use the flat 2M router"},
        dataset={"name": "deep", "n": 100_000_000, "d": 96, "metric": "l2"},
        queries={"source": "deep-100M.Q.npy", "gt": "deep-100M.gold.npy"},
        config={"alpha": 0.02, "b": 16, "b_router": 8, "k_s2": 128, "R": 100,
                "R1": 2048, "threads": 16, "protocol": "E5",
                "router_cache_at_start": "evict",
                "dedupe": "max_cand passed; Dedupe keeps the n-bit bitmap at "
                          "10^8 because 2^ceil(log2(2 max_cand)) x 8 B exceeds "
                          "n/8 (LOG 2026-09-26)",
                "swap": "off", "router_flat_mib": r1, "router_depth2_mib": r2},
        results={"rows": rows},
        seed=1, macros=macros,
        notes="Rows at the same threads and nq (16, 1000) as the 2026-08-28 "
              "q1b rows; those had the router image cached outside the scope "
              "(LOG 2026-09-25 b) and are superseded for the resident claim.")


if __name__ == "__main__":
    main(sys.argv[1])
