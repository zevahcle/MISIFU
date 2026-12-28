// Coverage lists + rescoring by the whole signature.
//   build: post each object under the half-space proximal (HSP) subset of its K
//          nearest sample points instead of its k_b nearest;
//   query: rank kr sample points, read the lists of the first k_s only, then
//          score every candidate by ALL its stored sample points.
// Distance evaluations and comparisons only; objects are independent.
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "inverted_index.hpp"
#include "parallel.hpp"
#include "strings.hpp"

namespace misifu {

// Squared L2 with 16 independent accumulators, so it vectorises without -ffast-math.
inline float l2_lanes(const float* a, const float* b, uint32_t dim) {
  float s[16] = {0};
  uint32_t j = 0;
  for (; j + 16 <= dim; j += 16)
    for (int l = 0; l < 16; ++l) { float t = a[j + l] - b[j + l]; s[l] += t * t; }
  float d = 0;
  for (; j < dim; ++j) { float t = a[j] - b[j]; d += t * t; }
  for (int l = 0; l < 16; ++l) d += s[l];
  return d;
}

// Point sets. a.to(i, b)(j) = distance from a's i-th point to b's j-th, always with the
// same routine: HSP compares d(h, s) with d(o, s), and when o is itself a sample point
// the two must be equal, not equal up to rounding.
struct VecSet {
  const float* X; uint32_t dim;
  struct To { const float* a; const VecSet* b; float operator()(uint32_t j) const { return l2_lanes(a, b->X + uint64_t(j) * b->dim, b->dim); } };
  To to(uint64_t i, const VecSet& b) const { return {X + i * dim, &b}; }
};
struct StrSet {
  StringStore X;
  struct To { lev::Pattern p; const StringStore* b; float operator()(uint32_t j) const { return float(p.distance((*b)[j])); } };
  To to(uint64_t i, const StrSet& b) const { return {lev::Pattern(X[i]), &b.X}; }
};

// HSP of object first + o over its K sample points ids[o] (any order). Writes the picks,
// nearest first, over the head of out (n x K) and their number to deg.
template <class Set>
void hsp_select(const Set& X, uint64_t first, const Set& S, const uint32_t* ids, uint64_t n, uint32_t K,
                uint32_t* out, uint16_t* deg, unsigned n_threads) {
  parallel_for(n, n_threads, [&](uint64_t b, uint64_t e) {
    std::vector<std::pair<float, uint32_t>> a(K);
    for (uint64_t o = b; o < e; ++o) {
      { const auto dx = X.to(first + o, S);
        for (uint32_t i = 0; i < K; ++i) a[i] = {dx(ids[o * K + i]), ids[o * K + i]}; }
      std::sort(a.begin(), a.end());
      uint32_t alive = K, g = 0;
      while (alive) {
        const uint32_t h = a[0].second;
        out[o * K + g++] = h;
        const auto dh = S.to(h, S);
        uint32_t w = 0;
        for (uint32_t i = 1; i < alive; ++i) if (!(dh(a[i].second) < a[i].first)) a[w++] = a[i];
        alive = w;
      }
      deg[o] = uint16_t(g);
    }
  });
}

struct RescoreParams {
  uint32_t k_s;      // lists read
  uint32_t C;        // candidates returned for verification
  uint64_t C1;       // rescore only the C1 best partial scores (0 = every candidate)
  bool rescore;      // false: the plain idf vote over the k_s lists
  bool normalize;    // divide by sqrt(signature size)
};

// terms: nq x kr sample points, nearest first. foff/fwd: signatures by object (CSR).
// Weight of the sample point at rank r: idf * (1 - log(r+1)/log(kr+1)); plain idf when
// not rescoring. Candidates are returned unordered; ties are broken by id, so the set is
// deterministic. ns[0..2]: summed thread time of list reading, rescoring, selection.
inline void batch_rescore(const InvertedIndex& ix, const uint64_t* loff, const uint32_t* lids,
                          const uint64_t* foff, const uint32_t* fwd, const uint32_t* terms,
                          uint64_t nq, uint32_t kr, const RescoreParams& p, unsigned n_threads,
                          std::vector<uint32_t>& flat, std::vector<uint64_t>& off, double* ns) {
  const uint64_t n = ix.db_size(); const uint32_t m = ix.vocab_size();
  if (p.k_s == 0 || p.k_s > kr) throw std::invalid_argument("need 0 < k_s <= ranked sample points");
  for (uint64_t i = 0; i < nq * kr; ++i) if (terms[i] >= m) throw std::invalid_argument("query term out of range");
  std::vector<float> idf(m), grade(kr, 1.f), inv(65536);
  for (uint32_t s = 0; s < m; ++s) idf[s] = loff[s + 1] > loff[s] ? float(std::log1p(double(n) / double(loff[s + 1] - loff[s]))) : 0.f;
  if (p.rescore) for (uint32_t r = 0; r < kr; ++r) grade[r] = float(1 - std::log(r + 1.0) / std::log(kr + 1.0));
  for (uint32_t l = 1; l < 65536; ++l) inv[l] = float(1 / std::sqrt(double(l)));
  std::vector<std::vector<uint32_t>> per(nq);
  std::atomic<uint64_t> T0{0}, T1{0}, T2{0};
  parallel_for(nq, n_threads, [&](uint64_t qb, uint64_t qe) {
    using clk = std::chrono::steady_clock;
    static thread_local std::vector<float> score;
    if (score.size() < n) score.assign(n, 0.f);
    std::vector<float> u(m, 0.f);
    std::vector<uint32_t> touched;
    std::vector<std::pair<float, uint32_t>> cand;
    const auto better = [](const std::pair<float, uint32_t>& a, const std::pair<float, uint32_t>& b) {
      return a.first != b.first ? a.first > b.first : a.second < b.second; };
    uint64_t t0 = 0, t1 = 0, t2 = 0;
    for (uint64_t q = qb; q < qe; ++q) {
      const uint32_t* t = terms + q * kr;
      const auto c0 = clk::now();
      touched.clear();
      const uint32_t kk = p.rescore ? kr : p.k_s;
      for (uint32_t r = 0; r < kk; ++r) u[t[r]] = idf[t[r]] * grade[r];
      for (uint32_t r = 0; r < p.k_s; ++r) {
        const float w = u[t[r]];
        const uint64_t e = loff[t[r] + 1];
        for (uint64_t i = loff[t[r]]; i < e; ++i) {
          if (i + 16 < e) __builtin_prefetch(&score[lids[i + 16]], 1, 1);
          float& x = score[lids[i]];
          if (x == 0.f) touched.push_back(lids[i]);
          x += w;
        }
      }
      cand.clear(); cand.reserve(touched.size());
      for (size_t i = 0; i < touched.size(); ++i) {
        if (i + 16 < touched.size()) __builtin_prefetch(&score[touched[i + 16]], 1, 1);
        cand.emplace_back(score[touched[i]], touched[i]); score[touched[i]] = 0.f;
      }
      const auto c1 = clk::now();
      if (p.rescore) {
        if (p.C1 && cand.size() > p.C1) { std::nth_element(cand.begin(), cand.begin() + p.C1, cand.end(), better); cand.resize(p.C1); }
        for (size_t i = 0; i < cand.size(); ++i) {
          if (i + 24 < cand.size()) __builtin_prefetch(&foff[cand[i + 24].second], 0, 1);
          if (i + 12 < cand.size()) { const uint32_t* f = fwd + foff[cand[i + 12].second]; __builtin_prefetch(f, 0, 1); __builtin_prefetch(f + 16, 0, 1); __builtin_prefetch(f + 32, 0, 1); }
          const uint64_t a = foff[cand[i].second], b = foff[cand[i].second + 1];
          float x0 = 0, x1 = 0, x2 = 0, x3 = 0; uint64_t j = a;   // four chains: the additions overlap
          for (; j + 4 <= b; j += 4) { x0 += u[fwd[j]]; x1 += u[fwd[j + 1]]; x2 += u[fwd[j + 2]]; x3 += u[fwd[j + 3]]; }
          for (; j < b; ++j) x0 += u[fwd[j]];
          const float x = (x0 + x1) + (x2 + x3);
          cand[i].first = p.normalize ? x * inv[std::min<uint64_t>(b - a, 65535)] : x;
        }
      }
      const auto c2 = clk::now();
      if (cand.size() > p.C) { std::nth_element(cand.begin(), cand.begin() + p.C, cand.end(), better); cand.resize(p.C); }
      per[q].reserve(cand.size()); for (auto& c : cand) per[q].push_back(c.second);
      std::sort(per[q].begin(), per[q].end());   // memory order for verification
      for (uint32_t r = 0; r < kk; ++r) u[t[r]] = 0.f;
      const auto c3 = clk::now();
      t0 += (c1 - c0).count(); t1 += (c2 - c1).count(); t2 += (c3 - c2).count();
    }
    T0 += t0; T1 += t1; T2 += t2;
  });
  const double u = 1e9 * double(std::chrono::steady_clock::period::num) / double(std::chrono::steady_clock::period::den);
  ns[0] = T0 * u; ns[1] = T1 * u; ns[2] = T2 * u;
  off.assign(nq + 1, 0); for (uint64_t q = 0; q < nq; ++q) off[q + 1] = off[q] + per[q].size();
  flat.clear(); flat.reserve(off[nq]); for (auto& v : per) flat.insert(flat.end(), v.begin(), v.end());
}

// verify_topk with the vectorised distance and prefetching. Ties by smaller id.
inline void verify_topk_lanes(const float* X, uint32_t dim, const float* Q, uint64_t nq, const uint32_t* cf,
                              const uint64_t* co, uint32_t k, uint32_t* out_ids, float* out_d, unsigned n_threads) {
  parallel_for(nq, n_threads, [&](uint64_t qb, uint64_t qe) {
    std::vector<std::pair<float, uint32_t>> h;
    for (uint64_t q = qb; q < qe; ++q) {
      h.clear();
      for (uint64_t i = co[q]; i < co[q + 1]; ++i) {
        if (i + 4 < co[q + 1]) for (uint32_t b = 0; b < dim; b += 32) __builtin_prefetch(X + uint64_t(cf[i + 4]) * dim + b, 0, 1);
        const std::pair<float, uint32_t> p{l2_lanes(Q + q * dim, X + uint64_t(cf[i]) * dim, dim), cf[i]};
        if (h.size() < k) { h.push_back(p); std::push_heap(h.begin(), h.end()); }
        else if (p < h.front()) { std::pop_heap(h.begin(), h.end()); h.back() = p; std::push_heap(h.begin(), h.end()); }
      }
      std::sort_heap(h.begin(), h.end());
      for (uint32_t i = 0; i < k; ++i) {
        out_ids[q * k + i] = i < h.size() ? h[i].second : uint32_t(-1);
        out_d[q * k + i] = i < h.size() ? h[i].first : std::numeric_limits<float>::infinity();
      }
    }
  });
}

}  // namespace misifu
