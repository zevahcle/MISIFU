"""Derive the compact list-offset arrays the serving path actually needs.

Stage 3I found the next resident term after the router: `rs`, the rank-starts
array, is (|S|, b+1) uint64 -- 1.44 GB at |S| = 20M -- and it was loaded whole.
That is 7.6x the depth-2 router it is meant to be subsidising, and it is
Theta(alpha n), so unlike the router it does NOT shrink with recursion depth:
resident(n, L) = alpha^L n c_r is incomplete without it (LOG 2026-09-24 e).

Two observations shrink it 9x and take it off the resident budget entirely.

  1. Serving at a fixed b reads exactly two of the b+1 columns, rs[:, 0] and
     rs[:, b] -- the whole-list extent.
  2. Lists are laid out contiguously, so rs[s, b] == rs[s+1, 0]. One array of
     |S|+1 offsets carries both columns: the ordinary CSR form.

|S|+1 uint64 is 160 MB at 20M, and the serving path touches k_s of those
entries per query, so it can stay on disk and be read rather than held.

The full rs is kept: it is what makes b and a per-rank frontier query-time
dials (sec:kernels), and experiments that use them need it.

Usage: python misi2/deep1b_compact_starts_d0.py
"""
import pathlib

import numpy as np

RAID = pathlib.Path("/mnt/raid/deep1b")
WORK = pathlib.Path("/mnt/claude/graft-work/deep1b")
N, B, BR, QCLIP = 1_000_000_000, 8, 8, 0.1
NS1 = 20_000_000

JOBS = [
    ("object level", RAID / f"stream-{N}-b{B}-rs.npy",
     RAID / f"stream-{N}-b{B}-starts.npy", B),
    ("router level", WORK / f"stream1-{NS1}-b{BR}-rs.npy",
     WORK / f"stream1-{NS1}-b{BR}-starts.npy", BR),
]

for name, src, dst, b in JOBS:
    rs = np.load(src)
    m = len(rs)
    # the contiguity the compaction relies on, checked rather than assumed
    assert np.array_equal(rs[1:, 0], rs[:-1, b]), f"{name}: lists not contiguous"
    starts = np.empty(m + 1, np.uint64)
    starts[:m] = rs[:, 0]
    starts[m] = rs[-1, b]
    assert np.all(np.diff(starts.astype(np.int64)) >= 0), f"{name}: not monotone"
    np.save(dst, starts)
    print(f"{name}: {src.name} {rs.nbytes/2**20:,.0f} MiB -> {dst.name} "
          f"{starts.nbytes/2**20:,.0f} MiB "
          f"({rs.nbytes/starts.nbytes:.1f}x), {m:,} lists, "
          f"{int(starts[m]):,} records", flush=True)
