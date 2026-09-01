#pragma once
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <limits>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

#include "parallel.hpp"

namespace misifu {

// Exact kNN of each query row among the base rows, squared L2, float32
// row-major. Serves as (a) the brute-force inner index (exact signatures for
// tests/small samples) and (b) ground truth for recall evaluation. The MISIFU
// core itself is metric-agnostic — it consumes signatures only; this is a
// convenience for the vector workhorse datasets.
// Deterministic: ties broken by smaller id.
inline void knn_l2(const float* base, uint64_t nb, const float* queries, uint64_t nq,
                   uint32_t dim, uint32_t k, uint32_t* out_ids, float* out_d,
                   unsigned n_threads = 0) {
  if (k == 0 || k > nb) throw std::invalid_argument("require 0 < k <= #base");
  parallel_for(nq, n_threads, [&](uint64_t qb, uint64_t qe) {
    std::vector<std::pair<float, uint32_t>> heap;  // max-heap of k best
    for (uint64_t q = qb; q < qe; ++q) {
      const float* qv = queries + q * dim;
      heap.clear();
      auto worse = [](const std::pair<float, uint32_t>& a,
                      const std::pair<float, uint32_t>& b) {
        return a.first != b.first ? a.first < b.first : a.second < b.second;
      };
      for (uint64_t i = 0; i < nb; ++i) {
        const float* bv = base + i * dim;
        float d = 0.f;
        for (uint32_t j = 0; j < dim; ++j) {
          float t = qv[j] - bv[j];
          d += t * t;
        }
        std::pair<float, uint32_t> p{d, uint32_t(i)};
        if (heap.size() < k) {
          heap.push_back(p);
          std::push_heap(heap.begin(), heap.end(), worse);
        } else if (worse(p, heap.front())) {
          std::pop_heap(heap.begin(), heap.end(), worse);
          heap.back() = p;
          std::push_heap(heap.begin(), heap.end(), worse);
        }
      }
      std::sort_heap(heap.begin(), heap.end(), worse);
      for (uint32_t i = 0; i < k; ++i) {
        out_ids[q * k + i] = heap[i].second;
        out_d[q * k + i] = heap[i].first;
      }
    }
  });
}

// Threaded verification: for each query, exact top-k (squared L2) among its
// candidate slice. Missing slots padded with id=UINT32_MAX, d=inf.
// Deterministic: ties by smaller id.
inline void verify_topk(const float* X, uint32_t dim, const float* Q, uint64_t nq,
                        const uint32_t* cand_flat, const uint64_t* cand_off,
                        uint32_t k, uint32_t* out_ids, float* out_d,
                        unsigned n_threads = 0) {
  parallel_for(nq, n_threads, [&](uint64_t qb, uint64_t qe) {
    std::vector<std::pair<float, uint32_t>> heap;
    auto worse = [](const std::pair<float, uint32_t>& a,
                    const std::pair<float, uint32_t>& b) {
      return a.first != b.first ? a.first < b.first : a.second < b.second;
    };
    for (uint64_t qi = qb; qi < qe; ++qi) {
      const float* qv = Q + qi * dim;
      heap.clear();
      for (uint64_t i = cand_off[qi]; i < cand_off[qi + 1]; ++i) {
        uint32_t id = cand_flat[i];
        const float* xv = X + uint64_t(id) * dim;
        float d = 0.f;
        for (uint32_t j = 0; j < dim; ++j) {
          float t = qv[j] - xv[j];
          d += t * t;
        }
        std::pair<float, uint32_t> p{d, id};
        if (heap.size() < k) {
          heap.push_back(p);
          std::push_heap(heap.begin(), heap.end(), worse);
        } else if (worse(p, heap.front())) {
          std::pop_heap(heap.begin(), heap.end(), worse);
          heap.back() = p;
          std::push_heap(heap.begin(), heap.end(), worse);
        }
      }
      std::sort_heap(heap.begin(), heap.end(), worse);
      for (uint32_t i = 0; i < k; ++i) {
        bool have = i < heap.size();
        out_ids[qi * k + i] = have ? heap[i].second : uint32_t(-1);
        out_d[qi * k + i] = have ? heap[i].first
                                 : std::numeric_limits<float>::infinity();
      }
    }
  });
}

// Fused scan-serve kernel (the SOLO bounded-assignment path): for each query,
// walk its k_s touched posting lists straight from the CSR, dedupe with an
// epoch-stamped visited array (4 B/object/thread), and keep the exact top-k
// by squared L2 -- gather + unique + verify in one pass, no materialized
// candidate buffer. Deterministic: ties by smaller id.
inline void verify_topk_lists(const float* X, uint32_t dim, uint64_t n,
                              const float* Q, uint64_t nq,
                              const uint32_t* postings,  // CSR data
                              const uint64_t* starts,    // m+1 offsets
                              const uint32_t* terms,     // nq * ks routed
                              uint32_t ks, uint32_t k,
                              uint32_t* out_ids, float* out_d,
                              uint64_t* out_evals,       // nq or nullptr
                              unsigned n_threads = 0) {
  parallel_for(nq, n_threads, [&](uint64_t qb, uint64_t qe) {
    // bitmap visited set: 1 bit/object/thread (12.5 MB at n=1e8) with
    // touched-id clearing after each query -- 32x smaller than epoch
    // stamps and cache-resident, which the memory-capped serving
    // regime requires (anonymous pages don't reclaim under MemoryMax).
    std::vector<uint64_t> seen((n + 63) / 64, 0);
    std::vector<uint32_t> touched;
    touched.reserve(1 << 16);
    std::vector<std::pair<float, uint32_t>> heap;
    auto worse = [](const std::pair<float, uint32_t>& a,
                    const std::pair<float, uint32_t>& b) {
      return a.first != b.first ? a.first < b.first : a.second < b.second;
    };
    for (uint64_t qi = qb; qi < qe; ++qi) {
      for (uint32_t id : touched) seen[id >> 6] &= ~(1ull << (id & 63));
      touched.clear();
      const float* qv = Q + qi * dim;
      heap.clear();
      uint64_t evals = 0;
      for (uint32_t t = 0; t < ks; ++t) {
        const uint32_t term = terms[qi * ks + t];
        const uint64_t e = starts[term + 1];
        for (uint64_t i = starts[term]; i < e; ++i) {
#if defined(__GNUC__) || defined(__clang__)
          if (i + 8 < e) __builtin_prefetch(&seen[postings[i + 8] >> 6]);
          if (i + 4 < e)
            __builtin_prefetch(X + uint64_t(postings[i + 4]) * dim);
#endif
          const uint32_t id = postings[i];
          const uint64_t w = seen[id >> 6], b = 1ull << (id & 63);
          if (w & b) continue;
          seen[id >> 6] = w | b;
          touched.push_back(id);
          const float* xv = X + uint64_t(id) * dim;
          float d = 0.f;
          for (uint32_t j = 0; j < dim; ++j) {
            float tt = qv[j] - xv[j];
            d += tt * tt;
          }
          ++evals;
          std::pair<float, uint32_t> p{d, id};
          if (heap.size() < k) {
            heap.push_back(p);
            std::push_heap(heap.begin(), heap.end(), worse);
          } else if (worse(p, heap.front())) {
            std::pop_heap(heap.begin(), heap.end(), worse);
            heap.back() = p;
            std::push_heap(heap.begin(), heap.end(), worse);
          }
        }
      }
      std::sort_heap(heap.begin(), heap.end(), worse);
      for (uint32_t i = 0; i < k; ++i) {
        bool have = i < heap.size();
        out_ids[qi * k + i] = have ? heap[i].second : uint32_t(-1);
        out_d[qi * k + i] = have ? heap[i].first
                                 : std::numeric_limits<float>::infinity();
      }
      if (out_evals) out_evals[qi] = evals;
    }
  });
}

// SQ8-screened scan-serve (SOLO, quantized serving): identical walk to
// verify_topk_lists, but distances are computed on global-affine u8
// codes (int SSD, ~4x less traffic + int SIMD); the best R survivors
// are refined with full-precision rows and the exact top-k of the
// refined set is returned. Screen is deterministic (int ties by id);
// refine uses the verify_topk tie convention. sq distance fits i32 for
// dim <= 33k (dim * 255^2 < 2^31).
inline void verify_topk_lists_sq(const uint8_t* C, float lo, float scale,
                                 const float* X, uint32_t dim, uint64_t n,
                                 const float* Q, uint64_t nq,
                                 const uint32_t* postings,
                                 const uint64_t* starts,
                                 const uint32_t* terms, uint32_t ks,
                                 uint32_t k, uint32_t R,
                                 uint32_t* out_ids, float* out_d,
                                 uint64_t* out_evals,
                                 unsigned n_threads = 0) {
  if (R < k) R = k;
  parallel_for(nq, n_threads, [&](uint64_t qb, uint64_t qe) {
    std::vector<uint64_t> seen((n + 63) / 64, 0);
    std::vector<uint32_t> touched;
    touched.reserve(1 << 16);
    std::vector<uint8_t> qc(dim);
    std::vector<uint64_t> screen;         // packed (int_d << 32 | id)
    screen.reserve(R + 1);
    std::vector<std::pair<float, uint32_t>> heap;
    auto worse = [](const std::pair<float, uint32_t>& a,
                    const std::pair<float, uint32_t>& b) {
      return a.first != b.first ? a.first < b.first : a.second < b.second;
    };
    for (uint64_t qi = qb; qi < qe; ++qi) {
      for (uint32_t id : touched) seen[id >> 6] &= ~(1ull << (id & 63));
      touched.clear();
      const float* qv = Q + qi * dim;
      for (uint32_t j = 0; j < dim; ++j) {
        float t = (qv[j] - lo) / scale;
        qc[j] = uint8_t(t < 0.f ? 0.f : (t > 255.f ? 255.f : t + 0.5f));
      }
      screen.clear();
      uint32_t worst = uint32_t(-1);
      uint64_t evals = 0;
      for (uint32_t t = 0; t < ks; ++t) {
        const uint32_t term = terms[qi * ks + t];
        const uint64_t e = starts[term + 1];
        for (uint64_t i = starts[term]; i < e; ++i) {
#if defined(__GNUC__) || defined(__clang__)
          if (i + 8 < e) __builtin_prefetch(&seen[postings[i + 8] >> 6]);
          if (i + 4 < e)
            __builtin_prefetch(C + uint64_t(postings[i + 4]) * dim);
#endif
          const uint32_t id = postings[i];
          const uint64_t w = seen[id >> 6], b = 1ull << (id & 63);
          if (w & b) continue;
          seen[id >> 6] = w | b;
          touched.push_back(id);
          const uint8_t* cv = C + uint64_t(id) * dim;
          int32_t d = 0;
          for (uint32_t j = 0; j < dim; ++j) {
            int32_t t2 = int32_t(qc[j]) - int32_t(cv[j]);
            d += t2 * t2;
          }
          ++evals;
          if (uint32_t(d) >= worst && screen.size() >= R) continue;
          uint64_t p = (uint64_t(uint32_t(d)) << 32) | id;
          screen.push_back(p);
          std::push_heap(screen.begin(), screen.end());
          if (screen.size() > R) {
            std::pop_heap(screen.begin(), screen.end());
            screen.pop_back();
          }
          if (screen.size() == R) worst = uint32_t(screen.front() >> 32);
        }
      }
      // full-precision refine of the survivors
      heap.clear();
      for (uint64_t p : screen) {
        const uint32_t id = uint32_t(p);
        const float* xv = X + uint64_t(id) * dim;
        float d = 0.f;
        for (uint32_t j = 0; j < dim; ++j) {
          float t2 = qv[j] - xv[j];
          d += t2 * t2;
        }
        std::pair<float, uint32_t> pr{d, id};
        if (heap.size() < k) {
          heap.push_back(pr);
          std::push_heap(heap.begin(), heap.end(), worse);
        } else if (worse(pr, heap.front())) {
          std::pop_heap(heap.begin(), heap.end(), worse);
          heap.back() = pr;
          std::push_heap(heap.begin(), heap.end(), worse);
        }
      }
      std::sort_heap(heap.begin(), heap.end(), worse);
      for (uint32_t i = 0; i < k; ++i) {
        bool have = i < heap.size();
        out_ids[qi * k + i] = have ? heap[i].second : uint32_t(-1);
        out_d[qi * k + i] = have ? heap[i].first
                                 : std::numeric_limits<float>::infinity();
      }
      if (out_evals) out_evals[qi] = evals;
    }
  });
}

// Disk serving (SOLO, disk serving): posting-ordered leaf blocks on storage.
// Block for list t = counts[t] records of (u32 id | u8 code[dim]) at
// byte offset starts[t]*(4+dim). Per query: pread each touched block
// SEQUENTIALLY into a thread-local buffer (bounded anonymous memory,
// no page-fault amplification), int-SSD screen keep-R (duplicates
// allowed; collapsed before refine), then pread the survivors' f32
// rows and return the exact top-k. IO is explicit and counted.
// Deterministic (screen ties by id; refine ties by id).
inline void serve_blocks_sq(int fd_blocks, const uint64_t* starts,
                            uint64_t max_list, int fd_x, uint64_t x_hdr,
                            float lo, float scale, uint32_t dim,
                            const float* Q, uint64_t nq,
                            const uint32_t* terms, uint32_t ks,
                            uint32_t k, uint32_t R,
                            uint32_t* out_ids, float* out_d,
                            uint64_t* out_io, uint64_t n_for_dedupe,
                            unsigned n_threads = 0) {
  if (R < k) R = k;
  const uint64_t rec = 4ull + dim;
  parallel_for(nq, n_threads, [&](uint64_t qb, uint64_t qe) {
    std::vector<uint8_t> buf(max_list * rec);
    std::vector<uint8_t> qc(dim);
    std::vector<float> row(dim);
    std::vector<uint64_t> screen;
    screen.reserve(R + 1);
    // dedupe BEFORE the R-heap: near neighbors are the MOST duplicated
    // (j ~ 13 lists at 100M), so an undeduped heap fills with copies of
    // the few closest ids and drops true neighbors below the R cut.
    std::vector<uint64_t> seen((n_for_dedupe + 63) / 64, 0);
    std::vector<uint32_t> touched;
    touched.reserve(1 << 16);
    std::vector<uint32_t> surv;
    std::vector<std::pair<float, uint32_t>> heap;
    auto worse = [](const std::pair<float, uint32_t>& a,
                    const std::pair<float, uint32_t>& b) {
      return a.first != b.first ? a.first < b.first : a.second < b.second;
    };
    for (uint64_t qi = qb; qi < qe; ++qi) {
      for (uint32_t id : touched) seen[id >> 6] &= ~(1ull << (id & 63));
      touched.clear();
      const float* qv = Q + qi * dim;
      for (uint32_t j = 0; j < dim; ++j) {
        float t = (qv[j] - lo) / scale;
        qc[j] = uint8_t(t < 0.f ? 0.f : (t > 255.f ? 255.f : t + 0.5f));
      }
      screen.clear();
      uint32_t worst = uint32_t(-1);
      uint64_t io = 0;
      for (uint32_t t = 0; t < ks; ++t) {
        const uint32_t term = terms[qi * ks + t];
        const uint64_t nrec = starts[term + 1] - starts[term];
        const uint64_t bytes = nrec * rec;
        uint64_t got = 0;
        while (got < bytes) {
          ssize_t r = pread(fd_blocks, buf.data() + got, bytes - got,
                            (off_t)(starts[term] * rec + got));
          if (r <= 0) break;
          got += (uint64_t)r;
        }
        io += got;
        const uint64_t nr = got / rec;
        for (uint64_t i = 0; i < nr; ++i) {
          const uint8_t* p = buf.data() + i * rec;
          uint32_t id;
          __builtin_memcpy(&id, p, 4);
          const uint64_t w = seen[id >> 6], bset = 1ull << (id & 63);
          if (w & bset) continue;
          seen[id >> 6] = w | bset;
          touched.push_back(id);
          const uint8_t* cv = p + 4;
          int32_t d = 0;
          for (uint32_t j = 0; j < dim; ++j) {
            int32_t t2 = int32_t(qc[j]) - int32_t(cv[j]);
            d += t2 * t2;
          }
          if (uint32_t(d) >= worst && screen.size() >= R) continue;
          uint64_t pk = (uint64_t(uint32_t(d)) << 32) | id;
          screen.push_back(pk);
          std::push_heap(screen.begin(), screen.end());
          if (screen.size() > R) {
            std::pop_heap(screen.begin(), screen.end());
            screen.pop_back();
          }
          if (screen.size() == R) worst = uint32_t(screen.front() >> 32);
        }
      }
      surv.clear();
      for (uint64_t pk : screen) surv.push_back(uint32_t(pk));
      std::sort(surv.begin(), surv.end());
      surv.erase(std::unique(surv.begin(), surv.end()), surv.end());
      heap.clear();
      for (uint32_t id : surv) {
        uint64_t got = 0;
        const uint64_t bytes = uint64_t(dim) * 4;
        while (got < bytes) {
          ssize_t r = pread(fd_x, (uint8_t*)row.data() + got, bytes - got,
                            (off_t)(x_hdr + uint64_t(id) * bytes + got));
          if (r <= 0) break;
          got += (uint64_t)r;
        }
        io += got;
        float d = 0.f;
        for (uint32_t j = 0; j < dim; ++j) {
          float t2 = qv[j] - row[j];
          d += t2 * t2;
        }
        std::pair<float, uint32_t> pr{d, id};
        if (heap.size() < k) {
          heap.push_back(pr);
          std::push_heap(heap.begin(), heap.end(), worse);
        } else if (worse(pr, heap.front())) {
          std::pop_heap(heap.begin(), heap.end(), worse);
          heap.back() = pr;
          std::push_heap(heap.begin(), heap.end(), worse);
        }
      }
      std::sort_heap(heap.begin(), heap.end(), worse);
      for (uint32_t i = 0; i < k; ++i) {
        bool have = i < heap.size();
        out_ids[qi * k + i] = have ? heap[i].second : uint32_t(-1);
        out_d[qi * k + i] = have ? heap[i].first
                                 : std::numeric_limits<float>::infinity();
      }
      if (out_io) out_io[qi] = io;
    }
  });
}

// Bounded verification: candidates arrive score-ordered with a
// safe lower bound on their true distance. Once k candidates are held, any
// candidate whose LB^2 >= current k-th squared distance cannot enter the
// result — skip its distance evaluation. Exact: results identical to full
// verification. out_evals: distance evaluations actually spent per query.
inline void verify_topk_pruned(const float* X, uint32_t dim, const float* Q,
                               uint64_t nq, const uint32_t* cand_flat,
                               const float* cand_lb, const uint64_t* cand_off,
                               uint32_t k, uint32_t* out_ids, float* out_d,
                               uint32_t* out_evals, unsigned n_threads = 0) {
  parallel_for(nq, n_threads, [&](uint64_t qb, uint64_t qe) {
    std::vector<std::pair<float, uint32_t>> heap;
    auto worse = [](const std::pair<float, uint32_t>& a,
                    const std::pair<float, uint32_t>& b) {
      return a.first != b.first ? a.first < b.first : a.second < b.second;
    };
    for (uint64_t qi = qb; qi < qe; ++qi) {
      const float* qv = Q + qi * dim;
      heap.clear();
      uint32_t evals = 0;
      for (uint64_t i = cand_off[qi]; i < cand_off[qi + 1]; ++i) {
        if (heap.size() == k) {
          float lb = cand_lb[i];
          if (lb > 0.f && lb * lb >= heap.front().first) continue;  // pruned
        }
        uint32_t id = cand_flat[i];
        const float* xv = X + uint64_t(id) * dim;
        float d = 0.f;
        for (uint32_t j = 0; j < dim; ++j) {
          float t = qv[j] - xv[j];
          d += t * t;
        }
        ++evals;
        std::pair<float, uint32_t> pr{d, id};
        if (heap.size() < k) {
          heap.push_back(pr);
          std::push_heap(heap.begin(), heap.end(), worse);
        } else if (worse(pr, heap.front())) {
          std::pop_heap(heap.begin(), heap.end(), worse);
          heap.back() = pr;
          std::push_heap(heap.begin(), heap.end(), worse);
        }
      }
      std::sort_heap(heap.begin(), heap.end(), worse);
      for (uint32_t i = 0; i < k; ++i) {
        bool have = i < heap.size();
        out_ids[qi * k + i] = have ? heap[i].second : uint32_t(-1);
        out_d[qi * k + i] = have ? heap[i].first
                                 : std::numeric_limits<float>::infinity();
      }
      out_evals[qi] = evals;
    }
  });
}

}  // namespace misifu
