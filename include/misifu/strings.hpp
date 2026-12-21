// Byte strings under the edit distance: exact k-NN and candidate verification.
// The string counterparts of knn_l2 / verify_topk (brute.hpp): same padding
// (id UINT32_MAX, d = inf) and the same tie rule (smaller id).
// levenshtein.hpp is vendored from graft-ann (src/levenshtein.hpp).
#pragma once
#include <algorithm>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "levenshtein.hpp"
#include "parallel.hpp"

namespace misifu {

struct StringStore {
  const uint8_t* blob;
  const int64_t* off;  // n+1
  lev::Str operator[](uint64_t i) const {
    return {blob + off[i], int32_t(off[i + 1] - off[i])};
  }
};

// ids == nullptr: candidates are 0..count-1 (brute force).
inline void topk_one(const StringStore& X, lev::Str q, const uint32_t* ids,
                     uint64_t count, uint32_t k,
                     std::vector<std::pair<float, uint32_t>>& heap,
                     uint32_t* out_ids, float* out_d) {
  heap.clear();
  const lev::Pattern pat(q);
  for (uint64_t i = 0; i < count; ++i) {
    const uint32_t id = ids ? ids[i] : uint32_t(i);
    const std::pair<float, uint32_t> p{float(pat.distance(X[id])), id};
    if (heap.size() < k) {
      heap.push_back(p);
      std::push_heap(heap.begin(), heap.end());
    } else if (p < heap.front()) {
      std::pop_heap(heap.begin(), heap.end());
      heap.back() = p;
      std::push_heap(heap.begin(), heap.end());
    }
  }
  std::sort_heap(heap.begin(), heap.end());
  for (uint32_t i = 0; i < k; ++i) {
    const bool have = i < heap.size();
    out_ids[i] = have ? heap[i].second : uint32_t(-1);
    out_d[i] = have ? heap[i].first : std::numeric_limits<float>::infinity();
  }
}

inline void knn_strings(const StringStore& X, uint64_t n, const StringStore& Q,
                        uint64_t nq, uint32_t k, uint32_t* out_ids, float* out_d,
                        unsigned n_threads = 0) {
  parallel_for(nq, n_threads, [&](uint64_t qb, uint64_t qe) {
    std::vector<std::pair<float, uint32_t>> heap;
    for (uint64_t q = qb; q < qe; ++q)
      topk_one(X, Q[q], nullptr, n, k, heap, out_ids + q * k, out_d + q * k);
  });
}

inline void verify_topk_strings(const StringStore& X, const StringStore& Q,
                                uint64_t nq, const uint32_t* cand_flat,
                                const uint64_t* cand_off, uint32_t k,
                                uint32_t* out_ids, float* out_d,
                                unsigned n_threads = 0) {
  parallel_for(nq, n_threads, [&](uint64_t qb, uint64_t qe) {
    std::vector<std::pair<float, uint32_t>> heap;
    for (uint64_t q = qb; q < qe; ++q)
      topk_one(X, Q[q], cand_flat + cand_off[q], cand_off[q + 1] - cand_off[q], k,
               heap, out_ids + q * k, out_d + q * k);
  });
}

}  // namespace misifu
