"""PLANv4 W1: figures from v4 manifests. fig_pareto.pdf, fig_scale.pdf."""
import json
import pathlib
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent.parent
V4 = ROOT / "experiments" / "results" / "v4"
FIGS = ROOT / "MISIpaper" / "figs"
FIGS.mkdir(parents=True, exist_ok=True)
M = {p.name: json.loads(p.read_text()) for p in V4.glob("*.json")}

plt.rcParams.update({"font.size": 8, "axes.grid": True,
                     "grid.alpha": 0.3, "figure.dpi": 150})


def pareto(points):
    """points: (recall, qps). Return the staircase of non-dominated points."""
    pts = sorted(points, key=lambda p: (-p[1], -p[0]))
    out, best_r = [], -1
    for r, q in pts:
        if r > best_r:
            out.append((r, q))
            best_r = r
    return sorted(out)


def pool(ds, sysname):
    from make_tables import pool_e1
    return [(r["recall"], r["qps"]) for r in pool_e1(ds)[sysname]]


def fig_pareto():
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6))
    styles = {"misi": dict(color="black", marker="o", ms=3),
              "napp": dict(color="0.45", marker="s", ms=3),
              "hnswlib": dict(color="0.7", marker="^", ms=3),
              "graft": dict(color="0.7", marker="v", ms=3, ls="--")}
    for ax, ds, title in ((axes[0], "sift", "SIFT1M"),
                          (axes[1], "glove", "GloVe-200")):
        for sysname, st in styles.items():
            fr = pareto(pool(ds, sysname))
            if not fr:
                continue
            ax.plot([r for r, _ in fr], [q for _, q in fr],
                    label={"misi": "misi", "napp": "NAPP",
                           "hnswlib": "hnswlib", "graft": "GRAFT"}[sysname], lw=1, **st)
        ax.set_yscale("log")
        ax.set_xlabel("recall@10")
        ax.set_title(title, fontsize=8)
        ax.set_xlim(0.86 if ds == "sift" else 0.55, 1.005)
    axes[0].set_ylabel("QPS (10 threads, log)")
    axes[0].legend(frameon=False, fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIGS / "fig_pareto.pdf")
    print("fig_pareto.pdf")


def fig_scale():
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.4))
    # left: recall vs C at three scales (ks=64; 100M ks=64 from E5 parity rows)
    ax = axes[0]
    shades = {"deep1M": ("0.75", "$10^6$"), "deep10M": ("0.45", "$10^7$")}
    for tag, (c, lbl) in shades.items():
        per_c = defaultdict(list)
        for s in range(1, 6):
            m = M[f"v4-e4-{tag}-a0.02-kb64-s{s}.json"]
            for r in m["results"]["rows"]:
                if r["k_s"] == 64:
                    per_c[r["C"]].append(r["recall"])
        Cs = sorted(per_c)
        mu = [np.mean(per_c[C]) for C in Cs]
        sd = [np.std(per_c[C]) for C in Cs]
        ax.errorbar(Cs, mu, yerr=sd, color=c, marker="o", ms=3, lw=1,
                    label=lbl + " (5 seeds)")
    e5 = M["v4-e5-misi-deep100M-16G.json"]["results"]["rows"]
    Cs = [r["C"] for r in e5 if r["k_s"] == 64]
    rs = [r["recall"] for r in e5 if r["k_s"] == 64]
    ax.plot(Cs, rs, color="black", marker="s", ms=3, lw=1,
            label="$10^8$ (1 seed)")
    ax.axhline(0.99, color="0.85", lw=0.8, zorder=0)
    ax.set_xscale("log")
    ax.set_xlabel("verification budget $C$")
    ax.set_ylabel("recall@10")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    # right: C99 vs n, fitted slope
    ax = axes[1]
    ns = np.array([1e6, 1e7, 1e8])
    c99 = np.array([5000, 10000, 20000])
    g = np.polyfit(np.log10(ns), np.log10(c99), 1)
    ax.loglog(ns, c99, "ko-", ms=4, lw=1)
    xs = np.array([7e5, 1.5e8])
    ax.loglog(xs, 10 ** (g[1] + g[0] * np.log10(xs)), "--", color="0.6",
              lw=0.8, label=f"$C \\propto n^{{{g[0]:.2f}}}$")
    ax.set_xlabel("$n$")
    ax.set_ylabel("$C_{0.99}$")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGS / "fig_scale.pdf")
    print("fig_scale.pdf")


if __name__ == "__main__":
    fig_pareto()
    fig_scale()
