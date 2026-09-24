"""Is the 0.004 between the certificate and the served recall the screen,
or the query subset?

Stage 1 computed coverage on the track's 10,000 queries; stage 2F served the
first 500 of them. Recall saturates at 0.9916 as R grows to 8,000, while the
certificate for b=8/k_s=512 reads 0.9955. Either the SQ4 screen is losing
0.4% of true neighbours that ARE in the candidate set (a real finding about
4-bit codes at 10^9), or those queries simply cover differently from the full
set (a bookkeeping artifact).

Coverage on exactly the served queries settles it: coverage is the ceiling
recall can reach, computed from stored state alone.
"""
import json, pathlib, sys
import numpy as np
sys.path.insert(0, "python")
import graft

RAID = pathlib.Path("/mnt/raid/deep1b")
WORK = pathlib.Path("/mnt/claude/graft-work/deep1b")
N, K, B, EF, ALPHA = 1_000_000_000, 10, 8, 4, 0.02

nq_f, dq = np.fromfile(RAID / "query.public.10K.fbin", dtype=np.uint32, count=2)
Q = np.fromfile(RAID / "query.public.10K.fbin", dtype=np.float32, offset=8,
                count=int(nq_f) * int(dq)).reshape(int(nq_f), int(dq))
gt = np.fromfile(RAID / "deep_new_groundtruth.public.10K.bin", dtype=np.int32,
                 offset=8, count=int(nq_f) * 100).reshape(int(nq_f), 100)[:, :K]
sig = np.load(WORK / f"sig-{N}-a{ALPHA}-kb16.npy", mmap_mode="r")
router = graft.load_mmap(str(WORK / f"router-{N}-a{ALPHA}.graft"))

for nq in (500, 1000, int(nq_f)):
    q = np.ascontiguousarray(Q[:nq], np.float32)
    for ks in (256, 512):
        tg = router.search(q, k=ks, ef=max(64, EF * ks), threads=64)[0]
        hit = 0
        for i in range(nq):
            routed = set(int(x) for x in tg[i])
            for nb in gt[i]:
                if routed & set(int(s) for s in sig[int(nb), :B]):
                    hit += 1
        print(json.dumps({"nq": nq, "k_s": ks, "b": B,
                          "coverage": round(hit / (nq * K), 4)}), flush=True)
