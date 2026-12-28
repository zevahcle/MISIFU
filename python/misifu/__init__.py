"""MISIFU — Metric Inverted Sample-Index For Ultrascale.

The index combinator: sample S at rate alpha, compute every
object's signature (its k_b nearest sample points) with a pluggable high-recall
inner index, store the signatures inverted, answer queries by shared-neighbor
counting plus true-distance verification.
"""
import json
import pathlib
import tempfile

import numpy as np

from . import _misifu
from .inner import BruteInner, GraftInner, resolve_inner
from .strings import Strings, as_store
from .coverage import CoverageIndex
from .wide import wide_query

__all__ = ["MISIFU", "CoverageIndex", "BruteInner", "GraftInner", "Strings", "recall",
           "wide_query"]


class MISIFU:
    """Shared-neighbor inverted index over a linear-size sample.

    The database is a float matrix (squared L2) or a Strings store (edit
    distance); queries are of the same kind.

    Parameters
    ----------
    alpha : sample fraction (|S| = alpha * n). The two natural dials are the
        resolution rho = k_b/alpha and the confidence k_b; alpha follows.
    k_b : build-side signature size (frozen into the index).
    inner : 'brute' | 'graft' | object with build(X)/search(Q, k) -> (ids, dists).
    cap : posting-list cap (0 = uncapped); overlong lists keep closest postings.
    """

    def __init__(self, alpha=0.01, k_b=32, inner="brute", cap=0, seed=0,
                 n_threads=0, inner_params=None, bounds=False):
        self.alpha, self.k_b, self.cap = alpha, k_b, cap
        self.bounds = bounds  # store quantized d(o,s) for triangle bounds
        self.seed, self.n_threads = seed, n_threads
        self.inner = resolve_inner(inner, n_threads=n_threads,
                                   **(inner_params or {}))
        self._inv = _misifu.InvertedIndex()
        self._X = None
        self.sample_idx = None
        self.obj_weight = None

    # ---- build (bulk insertion; embarrassingly parallel in the inner index) ----
    def fit(self, X, sample_idx=None, low_memory=False, chunk=262_144,
            work_dir=None, factory=None, depth=None):
        """sample_idx: optional explicit sample (coverage-driven selection);
        default is uniform random at rate alpha.

        depth: optional per-object posting prefix b(o) <= k_b (PLAN-LID
        WP4). Either an array of n integers or a callable
        depth(ids, dists) -> integers, applied to the inner search's output
        (per chunk in the streamed build), e.g. b(o) from the LID of the
        signature distances. Object o is posted under its first depth[o]
        terms only; the lists stay rank-sorted, so query-time rank cuts
        compose with it. None = k_b for every object.

        low_memory=True: X may be a np.memmap; signatures are
        computed in chunks and streamed to disk, and the inverted file is
        built by an external bucketed sort. Results are bit-identical to
        the in-memory build.

        factory=<dir> (implies low_memory): stream the finished index
        DIRECTLY to a save()-compatible artifact directory without ever
        holding the postings in RAM. Hard RAM floor = sample + inner index
        + one chunk + one bucket, independent of n. Returns the artifact
        path; use MISIFU.load() to serve."""
        if factory is not None:
            low_memory = True
        X = as_store(X)
        if isinstance(X, Strings) and self.bounds:
            raise NotImplementedError("bounds=True is implemented for vectors only")
        n = X.shape[0]
        if sample_idx is not None:
            self.sample_idx = np.sort(np.asarray(sample_idx)).astype(np.uint64)
            m = len(self.sample_idx)
        else:
            m = int(self.alpha * n)
            rng = np.random.default_rng(self.seed)
            self.sample_idx = np.sort(rng.choice(n, size=m,
                                                 replace=False)).astype(np.uint64)
        if m <= self.k_b:
            raise ValueError(f"sample too small: m={m} <= k_b={self.k_b}; "
                             f"raise alpha or lower k_b")
        self.inner.build(X[self.sample_idx])

        def depth_of(ids, dists, a, b):             # the per-object prefix, uint8
            if depth is None:
                return None
            d = depth(ids, dists) if callable(depth) else np.asarray(depth)[a:b]
            return np.clip(np.asarray(d), 0, self.k_b).astype(np.uint8)

        self.depth = None
        if low_memory:
            wd = pathlib.Path(work_dir or tempfile.mkdtemp(prefix="misi_"))
            wd.mkdir(parents=True, exist_ok=True)
            sig_path = wd / "signatures.npy"
            sig = np.lib.format.open_memmap(sig_path, mode="w+",
                                            dtype=np.uint32, shape=(n, self.k_b))
            depth_path = ""
            if depth is not None:                    # raw n x uint8, read by the factory
                depth_path = str(wd / "depth.u8")
                dep = np.memmap(depth_path, dtype=np.uint8, mode="w+", shape=(n,))
            search_chunk = getattr(self.inner, "search_chunk",
                                   lambda Q, k, first: self.inner.search(Q, k))
            for a in range(0, n, chunk):            # streamed signature pass
                b = min(n, a + chunk)
                ids, dists = search_chunk(X[a:b], self.k_b, a)
                sig[a:b] = ids
                sig.flush()                          # cap dirty pages
                if depth is not None:
                    dep[a:b] = depth_of(ids, dists, a, b)
            del sig
            if depth is not None:
                dep.flush(); del dep
                self.depth = np.memmap(depth_path, dtype=np.uint8, mode="r", shape=(n,))
            with open(sig_path, "rb") as fin:       # npy header length
                assert fin.read(6) == b"\x93NUMPY"
                fin.seek(8)
                header = 10 + int.from_bytes(fin.read(2), "little")
            if factory is not None:
                art = pathlib.Path(factory)
                art.mkdir(parents=True, exist_ok=True)
                self._inv.build_external(str(sig_path), n, self.k_b, m,
                                         str(wd), self.cap, 1 << 30, header,
                                         str(art / "postings.misi"), depth_path)
                import shutil
                shutil.copy(sig_path, art / "signatures.npy")
                np.save(art / "sample_idx.npy", self.sample_idx)
                if depth is not None:
                    np.save(art / "depth.npy", np.asarray(self.depth))
                (art / "meta.json").write_text(json.dumps(dict(
                    alpha=self.alpha, k_b=self.k_b, cap=self.cap,
                    seed=self.seed, n=int(n), **self._kind(X),
                    per_object_depth=depth is not None)))
                return art
            self._inv.build_external(str(sig_path), n, self.k_b, m, str(wd),
                                     self.cap, 1 << 30, header, "", depth_path)
            self.signatures = np.load(sig_path, mmap_mode="r")
            self._sig_dists = None
        else:
            sig, self._sig_dists = self.inner.search(X, self.k_b)  # n inner searches
            sig = np.ascontiguousarray(sig, dtype=np.uint32)
            self.depth = depth_of(sig, self._sig_dists, 0, n)
            self._inv.build(sig, m, self.cap, self.n_threads, self.depth)
            self.signatures = sig                   # forward file (implicit graph)
        if self.bounds:
            if low_memory:
                raise ValueError("bounds=True requires the in-memory build")
            self._attach_bounds(X, self.signatures)
        self._ll = np.asarray(self._inv.list_lengths(), dtype=np.float64)
        self._X = X
        return self

    # ---- query: one inner search + integer merge + C verifications ----
    def query(self, q, k=10, k_s=None, C=1000, scoring="count",
              patience=None, batch=100, C_max=20000):
        """Return (ids, squared_l2_distances) of the approximate k-NN of q.

        scoring: 'count' (plain shared neighbors) or 'idf' (hub-discounted votes).
        patience: if set, C is ignored and verification proceeds down the score
        ranking in batches, stopping after `patience` batches without
        improvement of the k-th best distance (adaptive C).
        Portable across datasets, unlike a tuned C; budget adapts per query.
        """
        if isinstance(self._X, Strings):
            if patience is not None:
                raise NotImplementedError("patience is implemented for vectors only")
            q = Strings([q])
        else:
            q = np.ascontiguousarray(q, dtype=np.float32).reshape(1, -1)
        terms, _ = self.inner.search(q, k_s or self.k_b)  # k_s: query-time recall knob
        if patience is None:                              # native single-query path
            if getattr(self, "residency", "ram") == "disk":
                flat, off = self._inv.batch_merge_radix(
                    np.ascontiguousarray(terms, np.uint32), C, scoring,
                    self.n_threads, 0)
            else:
                flat, off = self._inv.batch_merge(
                    np.ascontiguousarray(terms, np.uint32), C, scoring,
                    self.n_threads)
            ids, d = self._verify(q, flat, off, k)
            keep = ids[0] != np.iinfo(np.uint32).max
            self.last_evals = int(off[1] - off[0])
            return ids[0][keep], d[0][keep]
        top_c = C_max
        cand, _scores = self._inv.merge(np.ascontiguousarray(terms[0], np.uint32),
                                        top_c, scoring)
        if cand.size == 0:
            return np.empty(0, np.uint32), np.empty(0, np.float32)
        if False:
            pass
        else:                                             # adaptive-C verification
            d = np.empty(0, np.float32)
            best_kth, stall, used = np.inf, 0, 0
            while stall < patience and used < cand.size:
                nxt = min(used + batch, cand.size)
                d = np.concatenate([d, ((self._X[cand[used:nxt]] - q) ** 2).sum(axis=1)])
                used = nxt
                ds = np.sort(d)[:k]
                kth = ds[-1] if ds.size >= k else np.inf
                if kth < best_kth - 1e-12:
                    best_kth, stall = kth, 0
                else:
                    stall += 1
            cand = cand[:used]
        order = np.lexsort((cand, d))[:k]                 # deterministic ties
        self.last_evals = int(d.size)                     # per-query budget (hardness)
        return cand[order], d[order]

    def batch_query(self, Q, k=10, k_s=None, C=1000, scoring="count",
                    patience=None, batch=100, max_rank=0, use_obj_weight=False,
                    use_bounds=False, gen_r=0, gen_rank=0):
        """Batched queries. patience=None takes the fast path: batched inner
        search -> C++ scoreboard batch_merge -> threaded C++ verification
        (exact same results as per-query fixed-C queries).
        scoring: count | idf | rank | rank_idf (rank-agreement weighting).
        max_rank: scan only postings with build rank < max_rank (cost knob).
        use_obj_weight: apply compute_obj_weight() normalizer."""
        if isinstance(self._X, Strings) and (patience is not None or use_bounds):
            raise NotImplementedError("patience and bounds are implemented for "
                                      "vectors only")
        if patience is not None:                     # adaptive-C stays per-query
            out_i, out_d = [], []
            for q in Q:
                i, d = self.query(q, k=k, k_s=k_s, C=C, scoring=scoring,
                                  patience=patience, batch=batch)
                out_i.append(np.pad(i, (0, k - i.size), constant_values=2**32 - 1))
                out_d.append(np.pad(d.astype(np.float32), (0, k - d.size),
                                    constant_values=np.inf))
            return np.stack(out_i), np.stack(out_d)
        Q = as_store(Q)
        terms, tdists = self.inner.search(Q, k_s or self.k_b)
        terms = np.ascontiguousarray(terms, np.uint32)
        if gen_r:                        # generate-and-score path
            flat, off = self._inv.batch_merge_gen(
                terms, gen_r, C, scoring, self.signatures, self.n_threads,
                gen_rank)
            return self._verify(Q, flat, off, k)
        if use_bounds:
            qdist = np.sqrt(np.maximum(np.ascontiguousarray(tdists, np.float32), 0))
            flat, off, lb, _ub = self._inv.batch_merge_bounds(
                terms, qdist, C, scoring, self.n_threads, max_rank)
            ids, d, evals = _misifu.verify_topk_pruned(
                self._X, Q, flat, lb, off, k, self.n_threads)
            self.last_evals = evals          # per-query evaluations after pruning
            self.last_candidates = np.diff(off)
            return ids, d
        # The dense scoreboard wins below ~5e7 objects; the radix-partitioned
        # merge (L2-resident slices, n-independent state) wins above — and is
        # mandatory in disk residency, where an O(n) scoreboard would defeat
        # the resident-set bound.
        if ((self._X.shape[0] >= 50_000_000
             or getattr(self, "residency", "ram") == "disk")
                and scoring in ("count", "idf") and not use_obj_weight):
            flat, off = self._inv.batch_merge_radix(
                terms, C, scoring, self.n_threads, max_rank)
        else:
            flat, off = self._inv.batch_merge(
                terms, C, scoring, self.n_threads,
                max_rank, self.obj_weight if use_obj_weight else None)
        return self._verify(Q, flat, off, k)

    def _verify(self, Q, flat, off, k):
        """Exact top-k among each query's candidates, by the true distance."""
        X = self._X
        if isinstance(X, Strings):
            return _misifu.verify_topk_strings(X.blob, X.offsets, Q.blob, Q.offsets,
                                               flat, off, k, self.n_threads)
        return _misifu.verify_topk(X, Q, flat, off, k, self.n_threads)

    @staticmethod
    def _kind(X):
        """The dataset's kind, recorded in meta.json and checked at load."""
        return dict(metric=X.metric) if isinstance(X, Strings) else dict(d=int(X.shape[1]))

    def _attach_bounds(self, X, sig):
        """Quantize signature distances for triangle bounds.
        Inner-index distance convention is auto-detected (squared vs true L2)
        by checking a sample against exact recomputation."""
        d = np.ascontiguousarray(self._sig_dists, dtype=np.float32)
        probe = np.random.default_rng(0).choice(X.shape[0], 64, replace=False)
        exact_sq = ((X[probe] - X[self.sample_idx[sig[probe, 0]]]) ** 2).sum(1)
        err_sq = np.abs(d[probe, 0] - exact_sq).mean()
        err_lin = np.abs(d[probe, 0] - np.sqrt(exact_sq)).mean()
        true_l2 = np.sqrt(np.maximum(d, 0)) if err_sq <= err_lin else d
        self._inv.attach_distances(np.ascontiguousarray(true_l2, np.float32))

    # ---- persistence: build on one machine, serve on another ----
    def save(self, directory):
        """Save the index artifact (NOT the vectors: they belong to the
        dataset and are supplied again at load time)."""
        d = pathlib.Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self._inv.save(str(d / "postings.misi"))
        np.save(d / "signatures.npy", self.signatures)
        np.save(d / "sample_idx.npy", self.sample_idx)
        (d / "meta.json").write_text(json.dumps(dict(
            alpha=self.alpha, k_b=self.k_b, cap=self.cap, seed=self.seed,
            n=int(self._X.shape[0]), **self._kind(self._X))))
        return d

    @classmethod
    def load(cls, directory, X, inner="graft", n_threads=0, inner_params=None,
             residency="ram"):
        """Load an artifact and attach the dataset X (memmap acceptable for
        verification-only access). The inner index is rebuilt from the sample
        (seconds to minutes; deterministic given the artifact's seed).

        residency="disk": postings are mmap-ed read-only instead of loaded,
        signatures stay a memmap, and queries route through the
        O(k_s*rho)-transient radix merge — resident state is the sample
        vectors + inner index + offset table. Serve with X as a np.memmap
        and an enforced cgroup memory limit for an honest measurement."""
        d = pathlib.Path(directory)
        meta = json.loads((d / "meta.json").read_text())
        self = cls(alpha=meta["alpha"], k_b=meta["k_b"], inner=inner,
                   cap=meta["cap"], seed=meta["seed"], n_threads=n_threads,
                   inner_params=inner_params)
        X = as_store(X)
        want = {key: meta[key] for key in ("d", "metric") if key in meta}
        if X.shape[0] != meta["n"] or cls._kind(X) != want:
            raise ValueError(f"dataset mismatch: artifact expects n={meta['n']} "
                             f"{want}, got n={X.shape[0]} {cls._kind(X)}")
        self.residency = residency
        self.sample_idx = np.load(d / "sample_idx.npy")
        if residency == "disk":
            self.signatures = np.load(d / "signatures.npy", mmap_mode="r")
            self._inv.load_mmap(str(d / "postings.misi"))
        elif residency == "ram":
            self.signatures = np.load(d / "signatures.npy")
            self._inv.load(str(d / "postings.misi"))
        else:
            raise ValueError(f"residency must be 'ram' or 'disk', "
                             f"got {residency!r}")
        self.inner.build(X[self.sample_idx])
        self._ll = np.asarray(self._inv.list_lengths(), dtype=np.float64)
        self._X = X
        return self

    def compute_obj_weight(self, beta=0.5):
        """Company-hubness normalizer: down-weight objects
        whose signature terms are hubs. H(o) = mean list length of o's terms,
        normalized; weight = H^-beta. One pass, construction-time data only."""
        H = self._ll[self.signatures].mean(axis=1)
        H /= H.mean()
        self.obj_weight = (H ** -beta).astype(np.float32)
        return self.obj_weight

    # ---- diagnostics ----
    def list_lengths(self):
        """Posting-list length distribution — the posting-skew measurement."""
        return self._inv.list_lengths()

    @property
    def rho(self):
        """Resolution dial: expected posting-list length k_b/alpha."""
        return self.k_b / self.alpha


def recall(pred_ids, gt_ids):
    """Mean recall@k of predictions vs ground truth (both nq x k)."""
    hits = sum(len(np.intersect1d(p, g)) for p, g in zip(pred_ids, gt_ids))
    return hits / float(gt_ids.shape[0] * gt_ids.shape[1])
