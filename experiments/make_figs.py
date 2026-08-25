"""Paper figures from experiments/results (PDF, matplotlib).
Palette: Okabe-Ito subset, CVD-validated; markers double as identity."""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

C_MISI, C_DISK, C_HNSW, C_GRAFT = "#0072B2", "#D55E00", "#009E73", "#CC79A7"
plt.rcParams.update({
    "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.grid": True, "grid.linewidth": 0.4, "grid.alpha": 0.25,
    "legend.frameon": False, "pdf.fonttype": 42,
})
FIG = pathlib.Path("paper/figs"); FIG.mkdir(parents=True, exist_ok=True)

# ---------------- Fig 1: QPS vs recall, deep-10M and deep-100M ----------------
d10_misi = [(.9908, 801), (.9918, 766), (.9941, 430), (.9964, 740), (.9981, 412)]
d10_disk = [(.8370, 11247), (.9072, 9422), (.9383, 8040), (.9661, 6410),
            (.9812, 4992), (.9876, 4006), (.9936, 2846), (.9959, 2162)]
d100_misi = [(.9813, 336), (.9902, 302), (.9967, 175)]
d100_disk = [(.7662, 10435), (.8497, 8936), (.8901, 8040), (.9315, 5913),
             (.9554, 4413), (.9682, 3720), (.9815, 2739), (.9874, 2113)]
d100_hnsw = [(.7565, 51263), (.8849, 25269), (.9468, 15573), (.9774, 8490),
             (.9906, 4508), (.9961, 2353)]
# GRAFT measured 2026-08-24 on the same Xeon (graftfull-deep-*.json):
# 10M: fixed T16/h400; 100M: T8/h400/patience64 (GRAFT's own 1e8 default).
d10_graft = [(.8123, 22349), (.9304, 18761), (.9740, 14097), (.9919, 10666),
             (.9974, 6717), (.9990, 4049)]
d100_graft = [(.7373, 2523), (.8751, 2586), (.9388, 2361), (.9738, 2173),
              (.9893, 1834), (.9956, 1006)]

# Resident RAM required to SERVE Deep-100M (paper Table:memory, measured).
RAM_MIN = {"MISI": 0.78, "DiskANN": 9.60, "HNSW": 66.0, "GRAFT": 64.0}


def pareto(pts):                          # keep only non-dominated points
    out, best = [], 0
    for r, q in sorted(pts, reverse=True):
        if q > best:
            out.append((r, q)); best = q
    return sorted(out)


fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.35))
for ax, misi, disk, hnsw, grf, title in [
        (axes[0], d10_misi, d10_disk, None, d10_graft, "Deep-10M"),
        (axes[1], d100_misi, d100_disk, d100_hnsw, d100_graft, "Deep-100M")]:
    for pts, c, mk_, name in [(disk, C_DISK, "s", "DiskANN (SSD)"),
                              (hnsw, C_HNSW, "^", "HNSW (in-RAM)"),
                              (grf, C_GRAFT, "D", "GRAFT (in-RAM)"),
                              (misi, C_MISI, "o", "MISI")]:
        if pts is None: continue
        x, y = zip(*pareto(pts))
        ax.plot(x, y, marker=mk_, color=c, lw=1.2, ms=3.5,
                markerfacecolor="white", markeredgewidth=1.0, label=name)
    ax.set_yscale("log"); ax.set_xlim(0.75, 1.005)
    ax.set_xlabel("recall@10"); ax.set_title(title, fontsize=8.5)
    ax.axvline(0.99, color="0.6", lw=0.5, ls=":")
axes[0].set_ylabel("queries / second (64 threads)")
axes[1].legend(loc="lower left", fontsize=7)
axes[1].set_yticklabels([])

# (c) the axis the first two panels hide: what the hardware admits at all.
ax = axes[2]
B = np.logspace(np.log10(0.4), np.log10(200), 400)
ax.axvspan(RAM_MIN["MISI"], RAM_MIN["HNSW"], color=C_MISI, alpha=0.07, lw=0)
for name, qps, c in [("MISI", 302, C_MISI), ("GRAFT", 1006, C_GRAFT),
                     ("HNSW", 4508, C_HNSW)]:
    rmin = RAM_MIN[name]
    ax.plot(B, np.where(B >= rmin, qps, np.nan), color=c, lw=1.8)
    ax.plot([rmin], [qps], marker="|", color=c, ms=10, mew=1.8)
    ax.annotate(f"{name}\n{rmin:g} GB", (rmin, qps), fontsize=7, color=c,
                textcoords="offset points", xytext=(3, 6), va="bottom")
ax.annotate("DiskANN never reaches 0.99\n(its ceiling is 0.9874)", (0.5, 11000),
            fontsize=6.8, color=C_DISK, va="top", ha="left")
for gb, lab in [(4, "Pi 4"), (16, "laptop"), (64, "server")]:
    ax.axvline(gb, color="0.7", lw=0.5, ls=":")
    ax.annotate(lab, (gb, 92), fontsize=6.5, color="0.45", rotation=90,
                ha="right", va="bottom")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(0.4, 200); ax.set_ylim(85, 22000)
ax.set_xlabel("RAM available to serve (GB)")
ax.set_ylabel("QPS at recall $\\geq$0.99")
ax.set_title("Deep-100M: what runs at all", fontsize=8.5)
fig.tight_layout()
fig.savefig(FIG / "qps_recall.pdf"); plt.close(fig)

# ---------------- Fig 2: scale — verified fraction and build time -------------
ns = [1e6, 1e7, 1e8]
frac = [5e-3, 5e-4, 1.5e-4]           # fraction verified for ~0.99 recall
build = [22, 302, 5250]
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.2))
axes[0].loglog(ns, frac, marker="o", color=C_MISI, lw=1.2, ms=4,
               markerfacecolor="white")
axes[0].set_xlabel("database size $n$")
axes[0].set_ylabel("fraction verified\nfor $\\approx$0.99 recall")
for n_, f_, lab in zip(ns, frac, ["0.5%", "0.05%", "0.015%"]):
    axes[0].annotate(lab, (n_, f_), textcoords="offset points",
                     xytext=(6, 4), fontsize=7.5)
axes[1].loglog(ns, build, marker="o", color=C_MISI, lw=1.2, ms=4,
               markerfacecolor="white")
axes[1].loglog(ns, [build[0] * (x / ns[0]) for x in ns], color="0.7", lw=0.8,
               ls="--")
axes[1].annotate("linear", (ns[1], build[0] * 10), color="0.5", fontsize=7.5)
axes[1].set_xlabel("database size $n$")
axes[1].set_ylabel("build time (s)")
fig.tight_layout()
fig.savefig(FIG / "scale.pdf"); plt.close(fig)

# ---------------- Fig 3: coverage-driven sampling -----------------------------
Cs = [5000, 10000, 20000]
glove_rand = [.8605, .9063, .9395]; glove_cov = [.8848, .9229, .9481]
deep_rand = [.9686, .9832, .9949];  deep_cov = [.9813, .9902, .9967]
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.2), sharex=True)
for ax, r, c, title in [(axes[0], glove_rand, glove_cov, "GloVe-200 ($10^6$)"),
                        (axes[1], deep_rand, deep_cov, "Deep-100M ($10^8$)")]:
    ax.plot(Cs, r, marker="o", color="0.45", lw=1.2, ms=3.5,
            markerfacecolor="white", label="uniform sample")
    ax.plot(Cs, c, marker="o", color=C_MISI, lw=1.2, ms=3.5,
            markerfacecolor="white", label="coverage-driven (2 it.)")
    ax.set_xscale("log")
    ax.set_xticks(Cs); ax.set_xticklabels(["5k", "10k", "20k"])
    ax.minorticks_off()
    ax.set_xlabel("verification budget $C$")
    ax.set_title(title, fontsize=8.5)
axes[0].set_ylabel("recall@10")
axes[0].legend(fontsize=7.5, loc="lower right")
fig.tight_layout()
fig.savefig(FIG / "coverage.pdf"); plt.close(fig)

# ---------------- Fig 4: hardness histogram (if data present) -----------------
hp = pathlib.Path("experiments/results/hardness-deep10m.json")
if hp.exists():
    e = np.asarray(json.loads(hp.read_text())["evals"])
    fig, ax = plt.subplots(figsize=(3.3, 2.2))
    ax.hist(e, bins=40, color=C_MISI, alpha=0.85, edgecolor="white", lw=0.4)
    for q, lab in [(50, "p50"), (95, "p95")]:
        v = np.percentile(e, q)
        ax.axvline(v, color="0.3", lw=0.7, ls=":")
        ax.annotate(f"{lab}={v:,.0f}", (v, ax.get_ylim()[1] * 0.9),
                    fontsize=7.5, rotation=90, va="top", ha="right")
    ax.set_xlabel("distance evaluations per query (adaptive-$C$)")
    ax.set_ylabel("queries")
    fig.tight_layout()
    fig.savefig(FIG / "hardness.pdf"); plt.close(fig)
    print("hardness fig written")
print("figures written to paper/figs/")
