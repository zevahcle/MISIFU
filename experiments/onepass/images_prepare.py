"""EMNIST ByClass (NIST, gzip.zip) -> distinct 14x14 images with integer masses summing to 2^20: data/emnist/w14.npz (xy = 16*row+col, w, off)."""
import gzip, zipfile, numpy as np
z = zipfile.ZipFile("data/emnist/gzip.zip"); g = lambda s: np.frombuffer(gzip.decompress(z.read(f"gzip/emnist-byclass-{s}-images-idx3-ubyte.gz")), np.uint8, offset=16).reshape(-1, 28, 28)
A = np.concatenate([g("train"), g("test")]); P = A.reshape(-1, 14, 2, 14, 2).astype(np.uint16).sum((2, 4)).reshape(-1, 196); N = len(P); P = P[P.sum(1) > 0]
P = np.unique(P, axis=0); s = P.sum(1, keepdims=True).astype(np.float64); x = P * (2**20 / s); w = np.floor(x).astype(np.int32); r = 2**20 - w.sum(1)
o = np.argsort(-(x - w), axis=1, kind="stable"); rk = np.argsort(o, axis=1); w += rk < r[:, None]; w[P == 0] = 0; w[np.arange(len(w)), P.argmax(1)] += 2**20 - w.sum(1)
i, j = np.nonzero(w); off = np.concatenate([[0], np.cumsum(np.bincount(i, minlength=len(w)))]).astype(np.int64); assert (w.sum(1) == 2**20).all() and w.min() >= 0
np.savez("data/emnist/w14.npz", xy=(16 * (j // 14) + j % 14).astype(np.uint8), w=w[i, j].astype(np.int32), off=off); k = np.diff(off)
print("images", N, "distinct non-empty", len(w), "points per image: mean %.1f, percentiles 5/50/95 %s, max %d" % (k.mean(), np.percentile(k, [5, 50, 95]), k.max()))
