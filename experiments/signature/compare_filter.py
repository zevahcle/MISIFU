"""Filter vs plain vote at equal postings. Score chosen on queries 1-500 (per arm, k_s, C), reported on 501-1000."""
import sys, json, numpy as np
ds = sys.argv[1]; z = np.load(f"experiments/results/signature/nn-filter-{ds}-s1.npz"); sc = list(z["scores"]); ks = z["ks"]; C = list(z["C"])
V = {c: np.load(f"experiments/results/signature/reverse-hsp2-{ds}-s1-cov{c}.npz") for c in (0, 2) if not (ds == "sift" and c == 0)}
if ds == "sift": V[0] = np.load("experiments/results/signature/reverse-hsp-sift-s1.npz")
VC = [1000, 2000, 5000, 10000, 20000]; t, r = slice(0, 500), slice(500, 1000)
def vote(z0, arms, P, c): # best plain vote among arms at postings P, report half
    o = [np.interp(np.log(P), np.log(z0[a + "/post"][r].mean(0)), z0[a][r].mean(0)[:, c], left=np.nan, right=np.nan) for a in arms if a in z0.files]; return np.nanmax(o)
near = ["near16", "near32", "near64", "near128"]
rows = json.load(open(f"experiments/results/signature/nn-filter-{ds}-s1.json"))["rows"]
print("tables: recall on report half; [chosen score]; vote = same arm, same k_s; bestU/bestC = best nearest plain vote at equal postings, uniform/coverage")
for pool in (0, 1):
    print(["ALL candidates", "TOP 50k by vote"][pool])
    for a in [k for k in z.files if k + "/post" in z.files]:
        H = z[a]; cand = z[a + "/cand"]
        for i, k in enumerate(ks):
            P = z[a + "/post"][r].mean(0)[i]; out = []
            for c in (2, 3, 4):
                T = H[t, i, :, :, pool, c].mean(0); v, n = np.unravel_index(T.argmax(), T.shape); x = H[r, i, v, n, pool, c]; b = H[r, i, 0, 0, 0, c]; d = x - b
                out.append(f"C{C[c]//1000}k {x.mean():.4f} [{sc[v]}{'/n' if n else ''}] vote {b.mean():.4f} d={d.mean():+.3f}({d.std()/500**.5:.3f}) bestU {vote(V[0], near, P, c):.4f} bestC {vote(V[2], near, P, c):.4f}")
            print(f"{a:9s} k_s={k:3d} P={P:8.0f} cand={cand[r].mean(0)[i]:7.0f} |", " | ".join(out[:2]))
print("\nall scores, all queries, C=10k, near64 and hsp_K256, k_s=64, no-norm / norm, all candidates")
for a in ("near32", "near64", "hsp_K256"):
    print(a, {s: (round(float(z[a][:, 2, v, 0, 0, 3].mean()), 4), round(float(z[a][:, 2, v, 1, 0, 3].mean()), 4)) for v, s in enumerate(sc)})
