"""The estimate of estimate_query.py from DISTANCES ONLY (no coordinates), for any metric.

D2 = "squared distance" fed to the geometry: names d or sqrt(d) (= squared distances of the metrics d^.5, d^.25; d^2 was useless in the trial), eigenvalues below |lam| x mean dropped; Jensen-Shannon: the divergence, whose
square root is a metric that embeds in a Hilbert space; l2: check against estimate_query.py. Object o on its 64 nearest sample points: G z = r with
G, r the double-centred D2; w = z - mean(z) + 1/64; D2(q,o) ~ sum w_j D2(q,s_j) + c0. The query is treated the same on its kq nearest sample points,
which supplies the D2(q,s) it did not measure. Settings are chosen on half the queries and reported on the other half.
Recall is tie-closed: any object at distance <= the true 10th counts. Search costs are counted with hnswlib over the sample (M 16, efC 200).
"""
import argparse, ctypes, json, os, pathlib, platform, subprocess, tempfile, time
import h5py, numpy as np
here = pathlib.Path(__file__).resolve().parent; R = here.parents[1]
ap = argparse.ArgumentParser(); ap.add_argument("--data", choices=["names", "sift-js", "sift-l2", "gist-l2", "msmarco-l2"], required=True); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=1_000_000); ap.add_argument("--nq", type=int, default=1000)
ap.add_argument("--alpha", type=float, default=.02); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--threads", type=int, default=10); ap.add_argument("--rival", type=int, default=1); ap.add_argument("--local", type=int, default=0, help="1: also the 2020 method (local_simplex.cpp) and two ablations"); a = ap.parse_args(); T = a.threads
tmp = pathlib.Path(tempfile.mkdtemp()); cc = ["c++", "-std=c++17", "-O3", "-march=native", "-shared", "-fPIC"]
subprocess.check_call(cc + [str(here / "estimate.cpp"), "-o", str(tmp / "e.so")]); subprocess.check_call(cc + ["-ffast-math", "-fno-finite-math-only", f"-I{R}/GRAFT/hnswlib", f"-I{R}/include", str(here / "metric.cpp"), "-o", str(tmp / "m.so")])
subprocess.check_call(cc + [str(here / "local_simplex.cpp"), "-o", str(tmp / "l.so")]); LS = ctypes.CDLL(str(tmp / "l.so"))
E, M = ctypes.CDLL(str(tmp / "e.so")), ctypes.CDLL(str(tmp / "m.so")); M.count.restype = ctypes.c_uint64; M.hnsw_build.restype = ctypes.c_void_p
P = lambda x: x.ctypes.data_as(ctypes.c_void_p); I = ctypes.c_int64; F = ctypes.c_float; V = ctypes.c_void_p
def log(*m): print(time.strftime("%H:%M:%S"), *m, flush=True)
if a.data == "names":
    from misifu import Strings
    w = sorted(set((R / "data/geonames/ascii.txt").read_bytes().split(b"\n")) - {b""}); pm = np.random.default_rng(1).permutation(len(w)); A = Strings([w[i] for i in pm[: a.n + a.nq]]); del w; n = a.n; M.set_strings(P(A.blob), P(A.offsets)); PW = (.5, 1); LAM = (-.03, -.1)
else:
    if a.data == "msmarco-l2": f = R / "data/msmarco"; X = np.concatenate([np.fromfile(f / "base-1M.bin", np.float32, 768 * a.n, offset=8), np.fromfile(f / "query.bin", np.float32, 768 * a.nq, offset=8)]).reshape(-1, 768); X /= np.linalg.norm(X, axis=1, keepdims=True)
    else: h = h5py.File(R.parent / "proximity-bench/data/gist-960-euclidean.hdf5" if a.data == "gist-l2" else R / "data/sift-128-euclidean.hdf5"); X = np.concatenate([h["train"][: a.n], h["test"][: a.nq]]).astype(np.float32)
    n = len(X) - a.nq; js = a.data == "sift-js"
    if js: X /= X.sum(1, keepdims=True)
    M.set_vectors(1 if js else 2, P(X), I(len(X)), X.shape[1], T); PW = (1,); LAM = (1e-3, 1e-2, 1e-1)
from concurrent.futures import ThreadPoolExecutor
POOL = ThreadPoolExecutor(T)
u = lambda x: np.ascontiguousarray(x, np.uint32)
def block(x, y): x, y = u(x), u(y); o = np.empty((len(x), len(y)), np.float32); M.block(P(x), I(len(x)), P(y), I(len(y)), P(o), T); return o
m = int(a.alpha * n); b = 64; KP = min(4096, m); sid = np.sort(np.random.default_rng(a.seed).choice(n, m, replace=False)); SS = np.concatenate([block(sid[i:i+2000], sid) for i in range(0, m, 2000)]); log(a.data, "n", n, "m", m)
def weights(Dss, dos, lam): # batch: Dss [.,k,k], dos [.,k], both D2
    k = dos.shape[1]; rm = Dss.mean(2); gm = rm.mean(1); G = -.5 * (Dss - rm[:, :, None] - rm[:, None] + gm[:, None, None]); r = -.5 * (dos - dos.mean(1, keepdims=True) - rm + gm[:, None])
    tr = np.trace(G, axis1=1, axis2=2) / k
    if lam > 0: G[:, np.arange(k), np.arange(k)] += (lam * tr + 1e-9)[:, None]; z = np.linalg.solve(G, r[:, :, None])[:, :, 0]
    else: # indefinite Gram matrix: keep eigenvalues above |lam| * mean only, with a ridge of the same size
        parts = np.array_split(np.arange(len(G)), min(len(G), 4 * T)); ev = list(POOL.map(lambda x: np.linalg.eigh(G[x]), parts)); L_ = np.concatenate([e[0] for e in ev]); U = np.concatenate([e[1] for e in ev])
        t = -lam * np.abs(tr)[:, None] + 1e-9; c = np.einsum("ijk,ij->ik", U, r); z = np.einsum("ijk,ik->ij", U, np.where(L_ > t, c / (np.maximum(L_, t) + t), 0))
    w = z - z.mean(1, keepdims=True) + 1 / k
    V_ = .5 * np.einsum("ij,ijk,ik->i", w, Dss, w); hd = (w * dos).sum(1); return w, hd - 2 * V_, hd - V_
fwd = np.empty((n, b), np.int32); fd = np.empty((n, b), np.float32); CF = [(p, l) for p in PW for l in LAM]; W = {c: (np.empty((n, b), np.float32), np.empty(n, np.float32)) for c in CF}
for i in range(0, n, 4000):
    D = block(np.arange(i, min(i + 4000, n)), sid); o = np.argpartition(D, b, axis=1)[:, :b]; o = np.take_along_axis(o, np.argsort(np.take_along_axis(D, o, 1), axis=1, kind="stable"), 1)
    f = fwd[i:i+4000] = o; v = np.take_along_axis(D, o, 1); fd[i:i+4000] = v; G = SS[f[:, :, None], f[:, None]].astype(np.float64)
    for p, l in CF: W[p, l][0][i:i+4000], W[p, l][1][i:i+4000], _ = weights(G ** p, v.astype(np.float64) ** p, l)
    if i % 200000 == 0: log("objects", i)
L = np.bincount(fwd.ravel(), minlength=m); off = np.concatenate([[0], np.cumsum(L)]); ids = np.argsort(fwd.ravel(), kind="stable") // b; idf = np.log(1 + n / np.maximum(L, 1)).astype(np.float32)
def affine(c, v, k): w, c0 = W[k]; o = np.empty(len(c), np.float32); v = np.ascontiguousarray(v, np.float32); E.affine(P(c), I(len(c)), P(fwd), b, P(w), b, P(c0), P(v), P(o), T); return o
def ranks(sc, good): # ranks of the first 10 objects at distance <= the true 10th
    g = sc[good]; o = np.sort(sc); lo = len(sc) - np.searchsorted(o, g, side="right"); return lo, g
qid = np.arange(n, n + a.nq); M.count(); H = M.hnsw_build(P(u(sid)), I(m), 16, 200, T); sb = M.count() / n; cost = {}; dqs = block(qid, sid); M.count()
for ef in sorted({32, 64, 128, 256, KP}):
    if ef <= m: o = np.empty((a.nq, ef), np.float32); M.hnsw_search(V(H), P(u(qid)), I(a.nq), ef, ef, T, P(o)); cost[ef] = [M.count() / a.nq, float((o <= np.partition(dqs, ef - 1, axis=1)[:, ef - 1:ef] + 1e-7).mean())]
log("sample search ef -> [distances, recall]", {k: (round(v[0]), round(v[1], 4)) for k, v in cost.items()}, "sample graph, distances per object", round(sb, 1))
KQ = (32, 64, 128); LQ = (64, 128, 256) if a.local else (); TOL = (1e-4, 1e-2, .1); shared = {kq: [] for kq in LQ}; tim = {"ours": [], "2020": []}
def local(c, rk, kq, D, p, tol, T=T): o = np.empty((len(c), 4), np.float32); LS.local_simplex(P(c), I(len(c)), P(fwd), P(fd), b, P(rk), kq, P(D), P(SS), I(m), F(p), F(tol), P(o), T); return o.astype(np.float64)
Rk = {}; kth = np.empty(a.nq, np.float32); allq = np.arange(n); res = {}
for i, q in enumerate(qid):
    dt = block([q], allq)[0]; kth[i] = np.partition(dt, 9)[9]; D = dqs[i]; o = np.argsort(D, kind="stable"); rk = np.empty(m, np.int32); rk[o] = np.arange(m, dtype=np.int32); c = np.unique(np.concatenate([ids[off[s]:off[s + 1]] for s in o[:64]])).astype(np.int32); good = np.flatnonzero(dt[c] <= kth[i] + 1e-7); s = {}
    for kp in (64, KP):
        f = np.empty((len(c), 12), np.float32); E.features(P(c), I(len(c)), P(fwd), P(fd), b, P(rk), P(D), P(idf), 64, kp, F(D[o[63]]), F(D[o[kp - 1]]), P(f), T); s["vote"] = f[:, 0].copy(); s["grad64" if kp == 64 else "grad4096"] = f[:, 1].copy()
    nv = s["vote"] / s["vote"].max()
    for k in CF:
        p, l = k; tag = f"p{p}-{l:g}"; D2 = D.astype(np.float64) ** p; s[f"all-{tag}"] = affine(c, D2, k)
        for kq in KQ:
            f = o[:kq]; w, c0, hq = weights(SS[np.ix_(f, f)][None].astype(np.float64) ** p, D2[f][None], l); e = np.maximum((SS[f].astype(np.float64) ** p).T @ w[0] + c0[0], D2[f[-1]]); e[f] = D2[f]; x = affine(c, e, k); s[f"q{kq}-{tag}"] = x; s[f"q{kq}-{tag}+vote"] = x / D2[f[-1]] + .5 * nv; res.setdefault(f"q{kq}-{tag}", []).append(hq[0] / max(D2[o[0]], 1e-9))
    for kq in LQ:
        for p in PW:
            for tol in TOL:
                h, df, ao, aq = local(c, rk, kq, D, p, tol).T; lo = np.sqrt(df + (np.sqrt(ao) - np.sqrt(aq)) ** 2); up = np.sqrt(df + (np.sqrt(ao) + np.sqrt(aq)) ** 2); ze = np.sqrt(df + ao + aq); mn = (lo + up) / 2; t = f"L{kq}-p{p}-{tol:g}-"
                with np.errstate(divide="ignore"): g1 = np.log(h) # h = 1: divided by 0 -> ranked last
                g2 = np.log(1 + h); s[t + "lwb"] = -lo; s[t + "upb"] = -up; s[t + "mean"] = -mn; s[t + "zen"] = -ze
                for nm, v in (("mean", mn), ("zen", ze)): s[t + nm + "/log(h)"] = np.where(h > 1, -v / np.where(g1 > 0, g1, 1), -1e30 - v); s[t + nm + "/log(1+h)"] = -v / g2
                s[t + "zen2+vote"] = -ze ** 2 / D[o[kq - 1]].astype(np.float64) ** p + .5 * nv
        shared[kq].append(float(np.median(h[good])) if len(good) else 0.)
    if a.local: # ablation: our fixed weights, the query's missing distances replaced by its kq-th instead of estimated
        for k_ in CF:
            for kq in (64, 128): D2 = D.astype(np.float64) ** k_[0]; e = np.minimum(D2, D2[o[kq - 1]]); x = affine(c, e, k_); t = f"fill{kq}-p{k_[0]}-{k_[1]:g}"; s[t] = x; s[t + "+vote"] = x / D2[o[kq - 1]] + .5 * nv
        if i < 50: # one thread, ns per candidate
            v = np.ascontiguousarray(D2, np.float32); w_, c_ = W[CF[0]]; z = np.empty(len(c), np.float32); t0 = time.perf_counter(); E.affine(P(c), I(len(c)), P(fwd), b, P(w_), b, P(c_), P(v), P(z), 1); t1 = time.perf_counter(); local(c, rk, 64, D, 1, 1e-4, 1); t2 = time.perf_counter(); tim["ours"].append((t1 - t0) / len(c) * 1e9); tim["2020"].append((t2 - t1) / len(c) * 1e9)
    for k, x in s.items():
        ok = np.isfinite(x); x = np.where(ok, x, -np.inf); od = np.argsort(-x, kind="stable"); r = np.full(10, 10 ** 9); g = np.flatnonzero(np.isin(od, good, kind="table"))[:10]; r[:len(g)] = g; Rk.setdefault(k, []).append(r)
    if i % 200 == 0: log("query", i, "candidates", len(c))
TG = (.8, .9, .95, .99, .995); half = np.random.default_rng(7).permutation(a.nq); A1, A2 = half[: a.nq // 2], half[a.nq // 2:]; Rk = {k: np.array(v) for k, v in Rk.items()}
need = lambda r, t: int(np.sort(r.ravel())[int(np.ceil(t * r.size - 1e-9)) - 1]) + 1
summ = {k: dict(top32=float((v < 32).mean()), C={t: need(v, t) for t in TG}) for k, v in Rk.items()}; [log(f"{k:20s} top32 {v['top32']:.3f} C@", v["C"]) for k, v in summ.items()]
log("unexplained share of the nearest sample point's D2, median", {k: round(float(np.median(v)), 3) for k, v in res.items()}); best = {}
fam = {"vote": (["vote"], 64), "grad64": (["grad64"], 64), "grad4096": (["grad4096"], KP), **{f"est{kq}": ([k for k in Rk if k.startswith(f"q{kq}-")], kq) for kq in KQ}, **{f"2020-{kq}": ([k for k in Rk if k.startswith(f"L{kq}-") and not k.endswith("vote")], kq) for kq in LQ}, **{f"2020+vote-{kq}": ([k for k in Rk if k.startswith(f"L{kq}-")], kq) for kq in LQ}, **({f"fill{kq}": ([k for k in Rk if k.startswith(f"fill{kq}-")], kq) for kq in (64, 128)} if a.local else {})}
if a.local: log("shared points, median over true neighbours", {k: float(np.median(v)) for k, v in shared.items()}, "ns per candidate, one thread", {k: round(float(np.median(v))) for k, v in tim.items()})
for t in (.9, .95, .99):
    for f, (ks, kq) in fam.items():
        k = min(ks, key=lambda k: need(Rk[k][A1], t)); ef = max(kq, 64); c = need(Rk[k][A2], t); best[f"{t}/{f}"] = dict(setting=k, C=c, total=c + cost[ef][0])
    log(t, "held-out totals (search + C)", {f: (round(best[f"{t}/{f}"]["total"]), best[f"{t}/{f}"]["C"], best[f"{t}/{f}"]["setting"]) for f in fam})
riv = []
if a.rival:
    for Mh, efc in ((12, 40), (16, 200)):
        M.count(); t0 = time.time(); H = M.hnsw_build(P(u(allq)), I(n), Mh, efc, T); bd = M.count() / n; bt = time.time() - t0
        for ef in (16, 32, 64, 100, 150, 200, 300, 500, 800): o = np.empty((a.nq, 10), np.float32); M.hnsw_search(V(H), P(u(qid)), I(a.nq), 10, ef, T, P(o)); riv.append(dict(M=Mh, efc=efc, build=bd, build_s=bt, ef=ef, dist=M.count() / a.nq, recall=float((o <= kth[:, None] + 1e-7).mean()))); log("hnsw", {k: round(v, 4) for k, v in riv[-1].items()})
        M.hnsw_free(V(H))
out = pathlib.Path(a.out); np.savez_compressed(out.with_suffix(".npz"), **Rk); out.write_text(json.dumps(dict(script="experiments/signature/estimate_metric.py", args=vars(a), n=n, m=m, search_cost=cost, sample_graph=sb, summary=summ, held_out=best, shared={k: float(np.median(v)) for k, v in shared.items()}, ns_per_candidate={k: float(np.median(v)) if v else None for k, v in tim.items()}, hnsw=riv, machine=platform.platform()), indent=1)); log("done")
