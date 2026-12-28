"""HSP arms (uniform or coverage sample) minus the best nearest-b over both samples, at equal postings and C.
python experiments/signature/compare_control.py glove 1 [postings ...]"""
import sys, numpy as np
ds, sd = sys.argv[1:3]; Ts = [float(x) for x in sys.argv[3:]] or [125e3, 250e3, 500e3, 1e6]
Z = {c: np.load(f"experiments/results/signature/reverse-hsp2-{ds}-s{sd}-cov{c}.npz") for c in (0, 2) if ds != "sift" or c == 2}
if ds == "sift": Z[0] = np.load("experiments/results/signature/reverse-hsp-sift-s1.npz")
A = {(c, k): (z[k], z[k + "/post"]) for c, z in Z.items() for k in z.files if not k.endswith("/post") and "K1024" not in k}
nq = 1000; W = np.random.default_rng(0).multinomial(nq, np.full(nq, 1 / nq), 200) / nq; W[0] = np.full(nq, 1 / nq)
idx = [2, 3, 4, 5, 6]; print("columns: C = 5k 10k 20k 50k reach; (se)")
def curve(key, w, t):
    r, p = A[key]; lp = np.log(w @ p); R = np.tensordot(w, r, 1); return np.array([np.interp(np.log(t), lp, R[:, c], left=np.nan, right=np.nan) for c in idx])
for t in Ts:
    V = {k: np.array([curve(k, w, t) for w in W]) for k in A}
    near = {k: v for k, v in V.items() if k[1] in ("near16", "near32", "near64", "near128") and not np.isnan(v[0, 0])}
    if not near: continue
    S = np.stack(list(near.values())); best = S.max(0); arg = S[:, 0].argmax(0); ks = list(near)
    print(f"\n{ds} s{sd} postings {t:,.0f} best nearest", np.round(best[0], 4), [f"cov{ks[i][0]}:{ks[i][1][4:]}" for i in arg])
    for c in (0, 2):
        cc = [v for k, v in near.items() if k[0] == c]
        if cc: print(f"   nearest, cov{c} only  ", np.round(np.stack(cc).max(0)[0], 4))
    for k, v in V.items():
        if k in near or np.isnan(v[0, 0]) or "near" in k[1] and "rev" not in k[1]: continue
        d = v - best; print(f"   cov{k[0]} {k[1]:20s}", " ".join(f"{x:+.4f}({s:.4f})" for x, s in zip(d[0], np.nanstd(d, 0))))
