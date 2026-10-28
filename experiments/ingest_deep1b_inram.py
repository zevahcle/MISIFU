"""Deep-1B all in RAM on one 1.5 TB machine: SOLO (b=8 SQ4 stream + f32
refine, every array resident, flat router) and hnswlib M=32 built at 10^9,
same 10K public queries, published ground truth, 64 threads, NUMA interleave.
Two manifests, the SOLO one merging the first sweep (router ef = 4 k_s) with
the router-ef sweep (ef = 1, 2, 4 x k_s; k_s up to 2048).

  scp d0:/mnt/claude/graft-work/deep1b/{inram-sweep,inram-router-sweep,hnsw-M32-n1000000000-sweep}.json <dir>
  python experiments/ingest_deep1b_inram.py <dir>
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from manifest import write_manifest  # noqa: E402

FILES = {"solo": ["deep1b-inram-d0-s1.json", "deep1b-inram-router-d0-s1.json",
                  "deep1b-inram-levers-d0-s1.json"],
         "hnsw": ["deep1b-hnsw-m32-inram-d0-s1.json"]}
TOL = 0.0004    # a SOLO row "matches" an hnswlib row if its recall is within this below, or above


def main(dirname):
    d = pathlib.Path(dirname)
    solo = []
    for f in FILES["solo"]:
        for r in json.loads((d / f).read_text())["rows"]:
            r.setdefault("route", "d1")
            r.setdefault("cascade", False)
            if r["route"] == "d1":
                r.setdefault("router_ef_mult", 4.0)
                r.setdefault("router_ef", 4 * r["k_s"])
            else:                                   # depth-2 route: router2 ef, then the S1 level
                r["router_ef"] = r["router2_ef"]
                r["router_ef_mult"] = round(r["router2_ef"] / r["k_s2"], 1)
            r["source"] = f
            solo.append(r)
    # the first sweep's (k_s, R, ef=4k_s) rows were re-measured in the router sweep; keep both, flag the repeat
    seen = {}
    for r in solo:
        key = (r["k_s"], r["R"], r["router_ef_mult"], r["route"], r.get("R2"))
        r["repeat_of_first_sweep"] = key in seen
        seen.setdefault(key, r)
    solo.sort(key=lambda r: (r["k_s"], r["route"], r["router_ef_mult"], r["R"], r.get("R2") or 0))
    hn = json.loads((d / FILES["hnsw"][0]).read_text())
    hrows = hn["rows"]

    macros = {}
    for r in solo:
        k = (f"deep1b-inram/solo-{r['route']}-ks{r['k_s']}-R{r['R']}-efm{r['router_ef_mult']:g}"
             + (f"-R2{r['R2']}" if r.get("R2") else ""))
        macros[k + "-recall"] = r["recall"]
        macros[k + "-qps"] = r["qps"]
        macros[k + "-route-ms"] = r["route_ms_per_query"]
    macros["deep1b-inram/solo-rss-gb"] = max(r["rss_gb"] for r in solo)
    macros["deep1b-inram/solo-load-s"] = solo[0]["load_s"]
    for r in hrows:
        macros[f"deep1b-inram/hnsw-ef{r['ef']}-recall"] = r["recall"]
        macros[f"deep1b-inram/hnsw-ef{r['ef']}-qps"] = r["qps"]
    macros["deep1b-inram/hnsw-build-h"] = round(hrows[0]["build_s"] / 3600, 1)
    macros["deep1b-inram/hnsw-rss-gb"] = hrows[0]["rss_gb"]
    # matched-recall comparison: for each hnswlib row, the fastest SOLO row at recall >= hnsw recall - TOL
    matched = []
    for h in hrows:
        cands = [r for r in solo if r["recall"] >= h["recall"] - TOL]
        if not cands:
            continue
        s = max(cands, key=lambda r: r["qps"])
        matched.append({"hnsw_ef": h["ef"], "hnsw_recall": h["recall"], "hnsw_qps": h["qps"],
                        "solo_k_s": s["k_s"], "solo_R": s["R"], "solo_router_ef": s["router_ef"],
                        "solo_route": s["route"], "solo_source": s["source"],
                        "solo_recall": s["recall"], "solo_qps": s["qps"],
                        "hnsw_over_solo": round(h["qps"] / s["qps"], 2)})
        macros[f"deep1b-inram/match-ef{h['ef']}-ratio"] = round(h["qps"] / s["qps"], 2)
        macros[f"deep1b-inram/match-ef{h['ef']}-solo-qps"] = s["qps"]
        macros[f"deep1b-inram/match-ef{h['ef']}-solo-recall"] = s["recall"]

    write_manifest(
        "deep1b-inram-solo",
        system={"name": "solo",
                "index": "stage-2 artifact (b=8, alpha=0.02, SQ4 list-major stream q=0.1) with obj, "
                         "the stream and the f32 base loaded whole by plain reads; flat GRAFT router "
                         "over the 2e7 sample mmapped and touched once; in-RAM kernel "
                         "verify_topk_lists_sq4_lm_segs"},
        dataset={"name": "deep", "n": 1_000_000_000, "d": 96, "metric": "l2"},
        queries={"source": "deep1b public 10K", "gt": "published", "nq": 10_000},
        config={"alpha": 0.02, "b": 8, "k_s": [512, 1024, 2048, 4096], "R": [500, 2000],
                "router_ef": "mult x k_s, mult in {1, 2, 4}; the first sweep (k_s 64..1024) at mult 4",
                "route": "d1 = flat router over 2e7; d2 / d2x4 = router2 over 4e5 at ef 256 / 1024, "
                         "then the S1 level (k_s2 = 256 lists, R1 = max(2048, k_s)) resident",
                "cascade": "rows with R2: SQ4 screen keep-R, SQ8 re-rank (96 GB codes resident), "
                           "f32 refine of R2",
                "threads": 64, "reps": 3, "numa": "interleave=all, one process", "cap": "none"},
        results={"rows": solo, "matched_recall_vs_hnswlib": matched}, seed=1, macros=macros,
        notes="qps = nq / (route + median scan of 3 reps). Rows with repeat_of_first_sweep are a "
              "re-measurement of an earlier sweep's point (same day, same process class; the levers "
              "process held 865 GB against 760 and runs ~5% slower -- compare within a source file). "
              "Scripts misi2/deep1b_inram_d0.py, misi2/deep1b_inram_levers_d0.py, "
              "misi2/inram_chain_d0.sh (d0).")
    write_manifest(
        "deep1b-inram-hnswlib-M32",
        system={"name": "hnswlib", "version": hn.get("version", "0.8.0"),
                "index": "M=32 ef_construction=200 random_seed=100, built at 10^9 in one process "
                         "(42.35 h, 64 threads) and served without saving"},
        dataset={"name": "deep", "n": 1_000_000_000, "d": 96, "metric": "l2"},
        queries={"source": "deep1b public 10K", "gt": "published", "nq": 10_000},
        config={"M": 32, "ef_construction": 200, "ef_sweep": [r["ef"] for r in hrows], "threads": 64,
                "reps": 3, "numa": "interleave=all", "saturation_rule": "dR<5e-4 and R>0.5, not met at ef=4000"},
        results={"rows": hrows}, seed=100, macros={},
        notes="rss_gb is ru_maxrss and includes the memmapped base pages touched during the build "
              "(up to 384 GB); the graph alone projects to ~870 GB from the 675 GB RssAnon read at "
              "78% built (lower bound 796 GB). Script misi2/hnsw_deep1b_d0.py (d0).")
    for m in matched:
        print(f"hnsw ef{m['hnsw_ef']:<5} {m['hnsw_recall']} @ {m['hnsw_qps']:>6}  |  solo {m['solo_route']} ks{m['solo_k_s']} "
              f"R{m['solo_R']} ef{m['solo_router_ef']} {m['solo_recall']} @ {m['solo_qps']:>7}  ratio {m['hnsw_over_solo']}")


if __name__ == "__main__":
    main(sys.argv[1])
