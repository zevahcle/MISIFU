"""Are the in-memory, streamed and factory builds bit-identical with GRAFT as
the (approximate) inner index? alpha 2%, k_b 64. Each mode runs in its own
process, with its own thread count and chunk size; artifacts are compared by
sha256. Needs a GRAFT with search(first=).

  .venv/bin/python experiments/build_modes_identity.py sift200k|deep10m WORKDIR [--ef EF]

Writes experiments/results/v4/build-modes-<data>-ef<EF>.json. WORKDIR receives
the artifacts (about 20 GB for deep10m) and is left for the caller to delete.
"""
import argparse, hashlib, json, pathlib, platform, resource, subprocess, sys, time
import numpy as np

MODES = {"sift200k": [("memory", 8, None), ("streamed", 4, 50_000), ("factory", 1, 30_000)],
         "deep10m": [("memory", 10, None), ("streamed", 8, 262_144), ("factory", 4, 1_000_000)]}
FILES = ("sample_idx.npy", "signatures.npy", "postings.misi")
ap = argparse.ArgumentParser()
ap.add_argument("data", choices=MODES)
ap.add_argument("work", type=pathlib.Path)
ap.add_argument("--ef", type=int, default=256)
ap.add_argument("--mode", type=int)
a = ap.parse_args()


def load():
    if a.data == "sift200k":
        import h5py
        return h5py.File("data/sift-128-euclidean.hdf5")["train"][:200_000]
    return np.memmap("data/deep10m.fbin", np.float32, "r", offset=8, shape=(10_000_000, 96))


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


if a.mode is not None:                                   # child: one build
    from misifu import MISIFU
    mode, threads, chunk = MODES[a.data][a.mode]
    art = a.work / mode
    ix = MISIFU(alpha=.02, k_b=64, seed=1, inner="graft", n_threads=threads,
                inner_params=dict(ef=a.ef, T=16, harvest=400))
    t = time.time()
    if mode == "memory":
        ix.fit(load())
    elif mode == "streamed":
        ix.fit(load(), low_memory=True, chunk=chunk, work_dir=a.work / "wd-s")
    else:
        ix.fit(load(), factory=art, chunk=chunk, work_dir=a.work / "wd-f")
    sec = time.time() - t
    if mode != "factory":
        ix.save(art)
    print(json.dumps(dict(mode=mode, threads=threads, chunk=chunk, seconds=sec,
                          peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                          / (2**30 if sys.platform == "darwin" else 2**20),
                          sha256={f: sha(art / f) for f in FILES})))
    sys.exit()

a.work.mkdir(parents=True, exist_ok=True)
rows = []
for i in range(3):
    r = subprocess.run([sys.executable, __file__, a.data, str(a.work), "--ef", str(a.ef),
                        "--mode", str(i)], stdout=subprocess.PIPE, text=True, check=True)
    rows.append(json.loads(r.stdout.strip().splitlines()[-1]))
    print(json.dumps(rows[-1]), flush=True)
sig = [np.load(a.work / r["mode"] / "signatures.npy", mmap_mode="r") for r in rows]
for r, s in zip(rows, sig):
    r["objects_differing_from_memory"] = sum(
        int((np.asarray(s[i:i + 500_000]) != np.asarray(sig[0][i:i + 500_000])).any(1).sum())
        for i in range(0, len(s), 500_000))
import graft
same = all(r["sha256"] == rows[0]["sha256"] for r in rows)
out = dict(script="experiments/build_modes_identity.py", date=time.strftime("%Y-%m-%d"),
           data=a.data, n=len(sig[0]), alpha=.02, k_b=64, seed=1, inner_ef=a.ef,
           graft=dict(T=16, harvest=400, file=pathlib.Path(graft.__file__).parent.name,
                      commit=subprocess.run(["git", "-C", "../graft-ann-blackbox", "rev-parse",
                                             "--short", "HEAD"], capture_output=True,
                                            text=True).stdout.strip()),
           machine=platform.platform(), bit_identical=same, builds=rows)
pathlib.Path(f"experiments/results/v4/build-modes-{a.data}-ef{a.ef}.json").write_text(
    json.dumps(out, indent=1))
print("bit identical:", same, [r["objects_differing_from_memory"] for r in rows])
