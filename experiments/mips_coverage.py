"""Hard-MIPS + coverage-driven spread resampling: can retiring hub samples
rescue the degenerate-neighborhood regime?"""
import time

import numpy as np
import cupy as cp

from misifu import _misifu

N, D, KB, KS, C, ALPHA, NQ, ITERS = 5_000_000, 96, 64, 64, 10_000, 0.02, 500, 3
Xm = np.memmap("data/deep10m.fbin", dtype=np.float32, mode="r", offset=8,
               shape=(10_000_000, D))[:N]
scale = np.random.default_rng(7).lognormal(0.0, 0.5, N).astype(np.float32)
X = np.ascontiguousarray(Xm) * scale[:, None]
Q = np.load("data/deep-10M.Q.npy").astype(np.float32)[:NQ]
rng = np.random.default_rng(1)
m = int(ALPHA * N)

Qg = cp.asarray(Q)
pd_, pi_ = [], []
for s in range(0, N, 100_000):
    Xt = cp.asarray(X[s:s + 100_000])
    sim = Qg @ Xt.T
    sel = cp.argpartition(-sim, 10, axis=1)[:, :10]
    pd_.append(cp.asnumpy(cp.take_along_axis(sim, sel, 1)))
    pi_.append(cp.asnumpy(sel) + s)
    del Xt, sim, sel
gt = np.take_along_axis(np.concatenate(pi_, 1),
                        np.argsort(-np.concatenate(pd_, 1), 1)[:, :10], 1)
del pd_, pi_
cp.get_default_memory_pool().free_all_blocks()
print("gt done", flush=True)


def build_and_eval(sample_idx):
    Sg = cp.asarray(np.ascontiguousarray(X[sample_idx]))
    sig = np.empty((N, KB), np.uint32)
    XC, SC = 4096, 25_000
    for s in range(0, N, XC):
        Xt = cp.asarray(X[s:s + XC]); rows = Xt.shape[0]
        best_s = cp.full((rows, KB), -cp.inf, cp.float32)
        best_i = cp.zeros((rows, KB), cp.int64)
        for ms in range(0, m, SC):
            simt = Xt @ Sg[ms:ms + SC].T
            cat_s = cp.concatenate([best_s, simt], 1)
            del simt
            sel = cp.argpartition(-cat_s, KB, axis=1)[:, :KB]
            new_s = cp.take_along_axis(cat_s, sel, 1)
            del cat_s
            old_ids = cp.take_along_axis(best_i, cp.minimum(sel, KB - 1), 1)
            best_i = cp.where(sel < KB, old_ids, ms + (sel - KB))
            best_s = new_s
            del sel, new_s, old_ids
        sig[s:s + rows] = cp.asnumpy(
            cp.take_along_axis(best_i, cp.argsort(-best_s, 1), 1)).astype(np.uint32)
        del Xt, best_s, best_i
    inv = _misifu.InvertedIndex()
    inv.build(sig, m)
    ll = np.asarray(inv.list_lengths(), float)
    simq = cp.asnumpy(Qg @ Sg.T)
    del Sg
    cp.get_default_memory_pool().free_all_blocks()
    terms = np.argsort(-simq, 1)[:, :KS].astype(np.uint32)
    flat, off = inv.batch_merge(np.ascontiguousarray(terms), C, "idf", 0)
    hits = 0
    for qi in range(NQ):
        cand = flat[off[qi]:off[qi + 1]].astype(np.int64)
        sims = X[cand] @ Q[qi]
        hits += len(np.intersect1d(cand[np.argsort(-sims)[:10]], gt[qi]))
    return inv, ll, hits / (NQ * 10)


sample = np.sort(rng.choice(N, m, replace=False))
for it in range(ITERS + 1):
    t0 = time.time()
    inv, ll, rec = build_and_eval(sample)
    print(f"iter {it}: skew max/mean={ll.max()/ll.mean():.1f} "
          f"cv={ll.std()/ll.mean():.2f}  recall@10={rec:.4f}  "
          f"({time.time()-t0:.0f}s)", flush=True)
    if it == ITERS:
        break
    r = int(0.15 * m)
    order = np.argsort(ll)
    keep = np.delete(sample, order[-r:])           # retire hub samples
    chosen = set(keep.tolist())
    new = []
    for s_pos in order[:r]:                        # seed from idle lists
        members = inv.list_prefix(int(s_pos), 1 << 20)
        cand = int(members[rng.integers(len(members))]) if len(members) else \
            int(rng.integers(N))
        tries = 0
        while cand in chosen and tries < 10:
            cand = int(rng.integers(N)); tries += 1
        chosen.add(cand); new.append(cand)
    sample = np.sort(np.concatenate([keep, np.asarray(new)]))
