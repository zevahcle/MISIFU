"""Are the in-memory, streamed and factory builds bit-identical with GRAFT as
the (approximate) inner index? SIFT-200k prefix, alpha 2%, k_b 64; the three
modes run at different thread counts. Prints sha256 of each artifact file.

  PYTHONPATH=<graft with search(first=)> .venv/bin/python experiments/build_modes_identity.py
"""
import hashlib, pathlib, tempfile
import h5py, numpy as np, graft
from misifu import MISIFU

print("graft:", graft.__file__)
X = h5py.File("data/sift-128-euclidean.hdf5")["train"][:200_000]
FILES = ("signatures.npy", "postings.misi")
sha = lambda d: [hashlib.sha256((pathlib.Path(d) / f).read_bytes()).hexdigest()[:16] for f in FILES]
for ef in (None, 64):
    mk = lambda t: MISIFU(alpha=.02, k_b=64, seed=0, inner="graft", n_threads=t,
                          inner_params=dict(ef=ef, T=16, harvest=400))
    with tempfile.TemporaryDirectory() as td:
        td = pathlib.Path(td)
        a = mk(8).fit(X); a.save(td / "a")
        b = mk(4).fit(X, low_memory=True, chunk=50_000, work_dir=td / "w1"); b.save(td / "b")
        c = mk(1).fit(X, factory=td / "c", chunk=30_000, work_dir=td / "w2")
        diff = lambda s: int((np.asarray(s) != a.signatures).any(1).sum())
        print(f"ef {ef or 256}")
        print("  in-memory  8 threads           ", *sha(td / "a"))
        print("  streamed   4 threads, 50k chunk", *sha(td / "b"), "objects differing:", diff(b.signatures))
        print("  factory    1 thread,  30k chunk", *sha(c), "objects differing:", diff(np.load(c / "signatures.npy")))
