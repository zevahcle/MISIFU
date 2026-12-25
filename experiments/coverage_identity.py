"""Is coverage re-sampling identical across thread counts and machines?

Repeats run_v4_e1.py's re-sampling step on SIFT-1M, seed 1, printing hashes of
the list lengths, of argsort's order (default and stable) and of the new sample.
Usage: coverage_identity.py DATA THREADS [THREADS ...]
"""
import hashlib, platform, sys
import h5py, numpy as np
from misifu import MISIFU
h = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:12]
X = h5py.File(sys.argv[1])["train"][:].astype(np.float32)
print(platform.machine(), "numpy", np.__version__)
def resample(idx, ll, order, seed, delta=.15):
    rng = np.random.default_rng(seed); r = int(delta * len(ll))
    keep = np.delete(np.asarray(idx.sample_idx), order[-r:])
    chosen, new = set(keep.tolist()), []
    for s in order[:r]:
        mem = idx._inv.list_prefix(int(s), 100000)
        c = mem[rng.integers(len(mem))]; t = 0
        while int(c) in chosen and t < 10:
            c = mem[rng.integers(len(mem))]; t += 1
        chosen.add(int(c)); new.append(int(c))
    return np.concatenate([keep, np.asarray(new, dtype=np.uint64)])
for th in map(int, sys.argv[2:]):
    idx = MISIFU(alpha=.02, k_b=64, seed=1, inner="graft", n_threads=th); idx.fit(X)
    ll = np.asarray(idx.list_lengths(), dtype=float)
    print(f"threads {th}: signatures {h(idx.signatures)} lengths {h(ll)} distinct {len(np.unique(ll))}/{len(ll)}")
    for kind in (None, "stable"):
        o = np.argsort(ll, kind=kind)
        s = resample(idx, ll, o, 1)
        idx2 = MISIFU(alpha=.02, k_b=64, seed=1, inner="graft", n_threads=th); idx2.fit(X, sample_idx=s)
        print(f"   argsort {kind}: order {h(o)} sample {h(s)} rebuilt signatures {h(idx2.signatures)}", flush=True)
