"""Fastest timed setting per system at each recall target: chosen on queries 1-5000, reported on 5001-10000."""
import json, sys
import numpy as np
for f in sys.argv[1:]:
    d = json.load(open(f)); print("==", f, "load", d["load"]); print("builds", {k: round(v["total"]) for k, v in d["builds"].items()})
    rows = [r for r in d["rows"] if r["timed"]]
    fam = sorted({(r["system"], bool(r.get("rescore", True))) for r in rows})
    for t in (.80, .85, .90, .93, .95, .97, .98, .99, .995):
        print(f"-- recall >= {t}")
        for s, resc in fam:
            c = [r for r in rows if (r["system"], bool(r.get("rescore", True))) == (s, resc) and r["recall_tune"] >= t]
            if not c: continue
            r = max(c, key=lambda r: r["qps"]); q = r["qps_all"]
            print(f"  {s:12s} {'long' if resc else 'vote':5s} qps {r['qps']:7.0f} [{min(q):.0f}-{max(q):.0f}] recall {r['recall']:.4f}", {k: r[k] for k in ("k_s", "C", "kr", "C1", "ef") if k in r}, {k: round(v, 2) for k, v in r["stages"].items()})
    print("max recall", {f"{s}/{'long' if x else 'vote'}": max(r["recall"] for r in d["rows"] if (r["system"], bool(r.get("rescore", True))) == (s, x)) for s, x in fam})
    sp = [max(r["qps_all"]) / min(r["qps_all"]) for r in rows]; print("spread max/min: median %.2f p90 %.2f max %.2f" % (np.median(sp), np.quantile(sp, .9), max(sp)))
