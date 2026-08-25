#pragma once
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <limits>
#include <vector>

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
