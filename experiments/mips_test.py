"""MISI on non-metric data: MIPS (inner-product similarity) on deep-5M.
Inner index = brute-force GPU GEMM (exact, ordinal). Signatures, inverted
file, idf voting unchanged; verification ranks by dot product. Recall
against exact MIPS ground truth."""
import time

import numpy as np
import cupy as cp

from misifu import _misifu

N, D, KB, KS, C, ALPHA, NQ = 5_000_000, 96, 64, 64, 10_000, 0.02, 1000
import sys
HARD = "--hard" in sys.argv          # break normalization: lognormal norms
REDUCE = "--reduce" in sys.argv      # Neyshabur-Srebro MIPS->cosine reduction
Xm = np.memmap("data/deep10m.fbin", dtype=np.float32, mode="r", offset=8,
               shape=(10_000_000, D))[:N]
if HARD:
    scale = np.random.default_rng(7).lognormal(0.0, 0.5, N).astype(np.float32)
    X = np.ascontiguousarray(Xm) * scale[:, None]
    print(f"HARD MIPS: norms x lognormal(0,0.5); norm ratio p99/p1 = "
          f"{np.percentile(scale,99)/np.percentile(scale,1):.1f}", flush=True)
else:
    X = Xm
if REDUCE:
    assert HARD
    norms = np.linalg.norm(X, axis=1)
    M = norms.max()
    aug = np.sqrt(np.maximum(0.0, 1.0 - (norms / M) ** 2)).astype(np.float32)
    X = np.concatenate([X / M, aug[:, None]], 1)     # ||x'|| = 1: sphere
    D = D + 1
    print(f"reduction applied: augmented dim {D}", flush=True)
Q = np.load("data/deep-10M.Q.npy").astype(np.float32)[:NQ]
if REDUCE:
    Q = np.concatenate([Q, np.zeros((len(Q), 1), np.float32)], 1)
rng = np.random.default_rng(1)
m = int(ALPHA * N)
sample_idx = np.sort(rng.choice(N, m, replace=False))
Sg = cp.asarray(np.ascontiguousarray(X[sample_idx]))

# ---- exact MIPS ground truth (tiled GEMM, similarity = dot, maximize) ----
Qg = cp.asarray(Q)
pd_, pi_ = [], []
for s in range(0, N, 100_000):
    Xt = cp.asarray(np.ascontiguousarray(X[s:s + 100_000]))
    sim = Qg @ Xt.T
    sel = cp.argpartition(-sim, 10, axis=1)[:, :10]
    pd_.append(cp.asnumpy(cp.take_along_axis(sim, sel, 1)))
    pi_.append(cp.asnumpy(sel) + s)
    del Xt, sim, sel
ad, ai = np.concatenate(pd_, 1), np.concatenate(pi_, 1)
gt = np.take_along_axis(ai, np.argsort(-ad, 1)[:, :10], 1)
del pd_, pi_, ad, ai
cp.get_default_memory_pool().free_all_blocks()
print("MIPS gt done", flush=True)

# ---- signatures: top-KB sample points BY DOT (brute GPU inner) ----
t0 = time.time()
sig = np.empty((N, KB), np.uint32)
XC, SC = 4_096, 25_000                     # double tiling for the 6 GB card
for s in range(0, N, XC):
    Xt = cp.asarray(np.ascontiguousarray(X[s:s + XC]))
    rows = Xt.shape[0]
    best_s = cp.full((rows, KB), -cp.inf, cp.float32)
    best_i = cp.zeros((rows, KB), cp.int64)
    for ms in range(0, m, SC):
        sim = Xt @ Sg[ms:ms + SC].T
        cat_s = cp.concatenate([best_s, sim], 1)
        del sim
        sel = cp.argpartition(-cat_s, KB, axis=1)[:, :KB]   # rows x KB
        new_s = cp.take_along_axis(cat_s, sel, 1)
        del cat_s
        old_ids = cp.take_along_axis(best_i, cp.minimum(sel, KB - 1), 1)
        best_i = cp.where(sel < KB, old_ids, ms + (sel - KB))
        best_s = new_s
        del sel, new_s, old_ids
    ordered = cp.take_along_axis(best_i, cp.argsort(-best_s, 1), 1)
    sig[s:s + rows] = cp.asnumpy(ordered).astype(np.uint32)
    del Xt, best_s, best_i, ordered
print(f"signatures in {time.time()-t0:.0f}s", flush=True)

inv = _misifu.InvertedIndex()
inv.build(sig, m)
ll = np.asarray(inv.list_lengths(), float)
print(f"inverted built; skew max/mean = {ll.max()/ll.mean():.1f}", flush=True)

# ---- query: terms by dot vs sample; idf merge; verify by dot ----
simq = cp.asnumpy(Qg @ Sg.T)
terms = np.argsort(-simq, 1)[:, :KS].astype(np.uint32)
t0 = time.time()
flat, off = inv.batch_merge(np.ascontiguousarray(terms), C, "idf", 0)
hits = 0
for qi in range(NQ):
    cand = flat[off[qi]:off[qi + 1]].astype(np.int64)
    sims = np.ascontiguousarray(X[cand]) @ Q[qi]
    top = cand[np.argsort(-sims)[:10]]
    hits += len(np.intersect1d(top, gt[qi]))
dt = time.time() - t0
print(f"MIPS-MISI: recall@10 = {hits/(NQ*10):.4f}   "
      f"({dt/NQ*1e3:.1f} ms/q, CPU verify)", flush=True)
