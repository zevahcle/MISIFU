"""Cheapest total distances of the estimate's one-pass job at each recall, against the rivals of onepass.py. Usage: compare_estimate.py estimate.json rivals.json..."""
import json, sys
R = json.load(open(sys.argv[1])); V = [r for f in sys.argv[2:] for r in json.load(open(f))["rows"]]
for s in R["screen"]: print("screen", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()})
for r in R["rows"][:1]: print({k: v for k, v in r.items() if k != "recall"})
key = lambda r: {k: r[k] for k in ("alpha", "b", "ef", "ks", "C", "both", "K", "rho", "M", "efc", "T", "k_s") if k in r}
for t in (.9, .95, .98, .99):
    print("== recall", t)
    for nm, S in [("estimate one-sided", [r for r in R["rows"] if not r["both"]]), ("estimate both sides", [r for r in R["rows"] if r["both"]])] + [(s, [r for r in V if r["system"] == s]) for s in sorted({r["system"] for r in V})]:
        S = [r for r in S if r["recall"] >= t]
        if S: b = min(S, key=lambda r: r["total_dist"]); q = min(S, key=lambda r: r["total_s"]); print(f"  {nm:20s} {b['total_dist']:7.0f} dist {b['total_s']:7.1f} s  recall {b['recall']:.4f} {key(b)} | fastest {q['total_s']:.1f} s")
        else: print(f"  {nm:20s} not reached, best {max([r['recall'] for r in R['rows'] if nm.startswith('estimate')] or [0]):.4f}")
