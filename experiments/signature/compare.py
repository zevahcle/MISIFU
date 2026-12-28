"""Recall of each arm minus the best nearest-b arm, at equal mean postings (log-interpolated) and equal C.
Paired bootstrap over queries. python experiments/signature/compare.py FILE.npz"""
import sys, numpy as np
z = np.load(sys.argv[1]); CS = [1000, 2000, 5000, 10000, 20000, 50000, "reach"]
arms = [k for k in z.files if not k.endswith("/post")]; nq = len(z[arms[0]]); rng = np.random.default_rng(0)
base = [x for x in arms if x in ("near16", "near32", "near64")]
def curve(x, w, t): # recall per C at postings t; nan outside the measured range
    p = np.log(w @ z[x + "/post"]); r = np.tensordot(w, z[x], 1)
    return np.array([np.interp(np.log(t), p, r[:, c], left=np.nan, right=np.nan) for c in range(r.shape[1])])
Ts = [float(x) for x in sys.argv[2:]] or [1e5, 2e5, 4e5, 8e5]
one = np.full(nq, 1 / nq); W = rng.multinomial(nq, one, 200) / nq
for t in Ts:
    b = np.array([curve(x, one, t) for x in base]); best = np.nanmax(b, 0)
    print(f"\npostings {t:,.0f}; C =", CS); print(f"{'best nearest':20s}", np.round(best, 4), [base[i][4:] for i in np.nanargmax(b, 0)])
    bw = np.array([np.nanmax([curve(x, w, t) for x in base], 0) for w in W])
    for x in arms:
        if x in base: continue
        d = curve(x, one, t) - best; se = np.std([curve(x, w, t) - q for w, q in zip(W, bw)], 0)
        print(f"{x:20s}", " ".join(f"{u:+.4f}({s:.4f})" for u, s in zip(d, se)))
