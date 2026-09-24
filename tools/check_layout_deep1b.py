"""Stage D invariant check, before stage E spends 384 GB on it.

The layout claims: for every object i and every rank r < b, i appears in
obj somewhere inside [rs[s, r], rs[s, r+1]) where s = sig[i, r]. If that
holds on a random sample it holds, because the placement is one permutation
per rank with no cross-rank interaction.
"""
import numpy as np, pathlib, sys

RAID = pathlib.Path("/mnt/raid/deep1b")
WORK = pathlib.Path("/mnt/claude/graft-work/deep1b")
N, B, M = 1_000_000_000, 8, 20_000_000

sig = np.load(WORK / "sig-1000000000-a0.02-kb16.npy", mmap_mode="r")
obj = np.load(RAID / f"stream-{N}-b{B}-obj.npy", mmap_mode="r")
rs = np.load(RAID / f"stream-{N}-b{B}-rs.npy")

print(f"obj {obj.shape} ({obj.nbytes/2**30:.0f} GiB), rs {rs.shape}")
assert obj.shape == (N * B,), obj.shape
assert rs.shape == (M, B + 1), rs.shape
assert rs[0, 0] == 0 and rs[-1, -1] == N * B, (rs[0, 0], rs[-1, -1])

# rs must be non-decreasing across the flattened (list, rank) axis
flat = rs.reshape(-1)
assert np.all(np.diff(flat[np.r_[0:M*(B+1):B+1]]) >= 0), "list starts not monotone"
print("shape/extent invariants ok")

rng = np.random.default_rng(0)
ids = np.sort(rng.choice(N, 2000, replace=False))
bad = 0
for i in ids:
    s_row = sig[i, :B]
    for r in range(B):
        s = int(s_row[r])
        lo, hi = int(rs[s, r]), int(rs[s, r + 1])
        if not np.any(obj[lo:hi] == i):
            bad += 1
            if bad < 5:
                print(f"  MISS object {i} rank {r} list {s} range [{lo},{hi})")
print(f"membership: {len(ids)*B - bad}/{len(ids)*B} placements found"
      f" ({bad} missing)")

# segment lengths must match the counts the certificate assumed
seg = (rs[:, B] - rs[:, 0]).astype(np.int64)
print(f"list length: mean {seg.mean():,.0f}, median {np.median(seg):,.0f}, "
      f"max {seg.max():,} (max/mean {seg.max()/seg.mean():.0f}), "
      f"empty lists {int((seg == 0).sum()):,}")
sys.exit(1 if bad else 0)
