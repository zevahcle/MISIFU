"""Feedback variant chosen on queries 1-500 per (arm, k_s, base, C); recall reported on 501-1000, with paired bootstrap."""
import sys
import numpy as np
rng = np.random.default_rng(0)
X = sys.argv[1] if len(sys.argv) > 1 else "feedback"  # or feedback-oracle
for d in ("glove", "sift"):
    z = np.load(f"experiments/results/signature/{X}-{d}-s1.npz"); fb = [str(x) for x in z["feedback"]]; bs = [str(x) for x in z["base"]]; none = fb.index("none")
    v = [i for i in range(len(fb)) if i != none]
    for arm in ("near64", "hsp_K256"):
        for x, ks in enumerate(z["ks"]):
            for c, C in enumerate(z["C"]):
                if C not in (2000, 5000, 10000, 20000): continue
                o = []
                for b, B in enumerate(bs):
                    H = z[arm][:, x, b, :, c].astype(float); j = v[int(np.argmax(H[:500, v].mean(0)))]; t = H[500:]; D = t[:, j] - t[:, none]
                    s = D[rng.integers(0, 500, (2000, 500))].mean(1); o.append(f"{B}: {t[:, none].mean():.4f} {D.mean():+.4f} [{np.quantile(s,.025):+.3f},{np.quantile(s,.975):+.3f}] {fb[j]}")
                if d == "glove" or C in (2000, 10000): print(d, arm, "ks", ks, "C", C, "|", " | ".join(o))
    # best test-half gain over every variant and setting: an optimistic bound
    for b, B in enumerate(bs):
        g = [(z[a][:, :, b, i, c].mean() - z[a][:, :, b, none, c].mean(), a, fb[i], int(z["C"][c])) for a in ("near64", "hsp_K256") for i in v for c in range(5)]
        print(d, "best mean gain over k_s, all queries", B, max(g))
