"""A database of byte strings: the non-vector object store.

``Strings`` stands where the float matrix stands in MISIFU: it has a length, a
``shape`` of (n,), and indexing by a slice or an id array returns another
``Strings``. The distance is the edit distance over bytes (UTF-8 for str).
"""
import numpy as np


class Strings:
    metric = "levenshtein"

    def __init__(self, strings=None, *, blob=None, offsets=None):
        if strings is not None:
            if isinstance(strings, (str, bytes)):
                raise TypeError("expected a sequence of strings, got a single string")
            enc = [s.encode() if isinstance(s, str) else bytes(s) for s in strings]
            offsets = np.zeros(len(enc) + 1, np.int64)
            np.cumsum([len(b) for b in enc], out=offsets[1:])
            blob = np.frombuffer(b"".join(enc), np.uint8)
        self.blob = np.ascontiguousarray(blob, np.uint8)
        self.offsets = np.ascontiguousarray(offsets, np.int64)
        o = self.offsets
        if o.ndim != 1 or o.size < 1 or o[0] != 0 or o[-1] != self.blob.size \
                or (np.diff(o) < 0).any():
            raise ValueError("offsets must be non-decreasing, from 0 to len(blob)")

    def __len__(self):
        return self.offsets.size - 1

    @property
    def shape(self):
        return (len(self),)

    def __getitem__(self, key):
        o = self.offsets
        if isinstance(key, (int, np.integer)):
            i = range(len(self))[key]
            return self.blob[o[i]:o[i + 1]].tobytes()
        if isinstance(key, slice):
            a, b, step = key.indices(len(self))
            if step == 1:
                b = max(a, b)
                return Strings(blob=self.blob[o[a]:o[b]], offsets=o[a:b + 1] - o[a])
            key = np.arange(a, b, step)
        ids = np.asarray(key).astype(np.int64)
        lens = o[ids + 1] - o[ids]
        off = np.zeros(ids.size + 1, np.int64)
        np.cumsum(lens, out=off[1:])
        src = np.repeat(o[ids] - off[:-1], lens) + np.arange(off[-1])
        return Strings(blob=self.blob[src], offsets=off)


def as_store(X):
    """The dataset or query batch in the form the core consumes: a Strings
    store unchanged, a sequence of str/bytes packed, anything else as a
    contiguous float32 matrix."""
    if isinstance(X, Strings):
        return X
    if isinstance(X, (list, tuple)) and X and isinstance(X[0], (str, bytes)):
        return Strings(X)
    return np.ascontiguousarray(X, dtype=np.float32)
