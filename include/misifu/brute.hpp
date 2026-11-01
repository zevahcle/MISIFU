#pragma once
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <limits>
#include <type_traits>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif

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

// Integer SSD of two u8 codes. NEON: |a-b| (u8, exact), then squared and
// summed by UDOT (4 products per u32 lane; 255^2*4 per step, no overflow
// below 2^32/65025 dims) -- 3 ops per 16 dims; on one core the stream
// screen is instruction-bound, not byte-bound, so this is the lever (the
// vmull/vpadal form is 6 ops per 16 dims and ~1.5x slower; 4-bit packed
// codes cost the same instructions and only halve the bytes). Fallback
// without DOTPROD: vmull/vpadal. Portable fallback auto-vectorizes on x86
// (-O3, SSE2 baseline). D > 0 fixes the dimension at compile time (the
// loop unrolls fully: ~20% on a d=128 stream); D = 0 reads it at runtime.
template <uint32_t D>
static inline uint32_t ssd_u8_t(const uint8_t* a, const uint8_t* b,
                                uint32_t dim_rt) {
  const uint32_t dim = D ? D : dim_rt;
  uint32_t d = 0, j = 0;
#if defined(__ARM_NEON)
  uint32x4_t acc0 = vdupq_n_u32(0), acc1 = vdupq_n_u32(0);
#if defined(__ARM_FEATURE_DOTPROD)
  for (; j + 32 <= dim; j += 32) {
    uint8x16_t d0 = vabdq_u8(vld1q_u8(a + j), vld1q_u8(b + j));
    uint8x16_t d1 = vabdq_u8(vld1q_u8(a + j + 16), vld1q_u8(b + j + 16));
    acc0 = vdotq_u32(acc0, d0, d0);
    acc1 = vdotq_u32(acc1, d1, d1);
  }
  for (; j + 16 <= dim; j += 16) {
    uint8x16_t d0 = vabdq_u8(vld1q_u8(a + j), vld1q_u8(b + j));
    acc0 = vdotq_u32(acc0, d0, d0);
  }
  if (j + 8 <= dim) {                    // d = 200 = 6*32 + 8
    uint8x8_t d0 = vabd_u8(vld1_u8(a + j), vld1_u8(b + j));
    uint32x2_t t = vdot_u32(vdup_n_u32(0), d0, d0);
    acc1 = vaddq_u32(acc1, vcombine_u32(t, vdup_n_u32(0)));
    j += 8;
  }
#else
  for (; j + 32 <= dim; j += 32) {
    uint8x16_t d0 = vabdq_u8(vld1q_u8(a + j), vld1q_u8(b + j));
    uint8x16_t d1 = vabdq_u8(vld1q_u8(a + j + 16), vld1q_u8(b + j + 16));
    acc0 = vpadalq_u16(acc0, vmull_u8(vget_low_u8(d0), vget_low_u8(d0)));
    acc0 = vpadalq_u16(acc0, vmull_u8(vget_high_u8(d0), vget_high_u8(d0)));
    acc1 = vpadalq_u16(acc1, vmull_u8(vget_low_u8(d1), vget_low_u8(d1)));
    acc1 = vpadalq_u16(acc1, vmull_u8(vget_high_u8(d1), vget_high_u8(d1)));
  }
  for (; j + 16 <= dim; j += 16) {
    uint8x16_t d0 = vabdq_u8(vld1q_u8(a + j), vld1q_u8(b + j));
    acc0 = vpadalq_u16(acc0, vmull_u8(vget_low_u8(d0), vget_low_u8(d0)));
    acc0 = vpadalq_u16(acc0, vmull_u8(vget_high_u8(d0), vget_high_u8(d0)));
  }
#endif
  d = vaddvq_u32(vaddq_u32(acc0, acc1));
#elif defined(__AVX2__)
  // |a-b| as u8 (max-min), widened to i16, squared and pair-summed into
  // i32 lanes by madd (255^2 * 2 < 2^31); two accumulators, 32 dims/iter.
  __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
  for (; j + 32 <= dim; j += 32) {
    const __m256i x = _mm256_loadu_si256((const __m256i*)(a + j));
    const __m256i y = _mm256_loadu_si256((const __m256i*)(b + j));
    const __m256i df = _mm256_sub_epi8(_mm256_max_epu8(x, y), _mm256_min_epu8(x, y));
    const __m256i lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(df));
    const __m256i hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(df, 1));
    acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(lo, lo));
    acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(hi, hi));
  }
  for (; j + 16 <= dim; j += 16) {
    const __m128i x = _mm_loadu_si128((const __m128i*)(a + j));
    const __m128i y = _mm_loadu_si128((const __m128i*)(b + j));
    const __m128i df = _mm_sub_epi8(_mm_max_epu8(x, y), _mm_min_epu8(x, y));
    const __m256i w = _mm256_cvtepu8_epi16(df);
    acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(w, w));
  }
  {
    const __m256i s = _mm256_add_epi32(acc0, acc1);
    const __m128i h = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
    const __m128i h2 = _mm_add_epi32(h, _mm_shuffle_epi32(h, 0x4e));
    const __m128i h3 = _mm_add_epi32(h2, _mm_shuffle_epi32(h2, 0xb1));
    d = uint32_t(_mm_cvtsi128_si32(h3));
  }
#endif
  for (; j < dim; ++j) {
    int32_t t = int32_t(a[j]) - int32_t(b[j]);
    d += uint32_t(t * t);
  }
  return d;
}
static inline uint32_t ssd_u8(const uint8_t* a, const uint8_t* b,
                              uint32_t dim) {
  return ssd_u8_t<0>(a, b, dim);
}

// Run fn(std::integral_constant<uint32_t, D>{}) with D = dim when dim is a
// common embedding width (the kernel body unrolls at compile time), else
// D = 0 (runtime dim). Streams are instruction-bound on one core; the
// unrolled walk is ~20% faster than the runtime-dim loop at d = 128.
template <class F>
static inline void dispatch_dim(uint32_t dim, F&& fn) {
  switch (dim) {
#define MISIFU_DIM_CASE(D) \
  case D: fn(std::integral_constant<uint32_t, D>{}); break;
    MISIFU_DIM_CASE(64) MISIFU_DIM_CASE(96) MISIFU_DIM_CASE(100)
    MISIFU_DIM_CASE(128) MISIFU_DIM_CASE(200) MISIFU_DIM_CASE(256)
    MISIFU_DIM_CASE(384) MISIFU_DIM_CASE(512) MISIFU_DIM_CASE(768)
    MISIFU_DIM_CASE(960) MISIFU_DIM_CASE(1024) MISIFU_DIM_CASE(1536)
#undef MISIFU_DIM_CASE
    default: fn(std::integral_constant<uint32_t, 0>{});
  }
}

// 4-bit codes, packed two per byte in 32-dim groups: group g (dims 32g..
// 32g+31) is 16 bytes, byte i = dim 32g+i (low nibble) | dim 32g+16+i << 4,
// so one and/shift unpacks two contiguous 16-dim halves that line up with
// the query's u8 codes. The tail group of s < 32 dims packs the same way
// with half = ceil(s/2) bytes (byte i = dim i | dim i+half << 4, the last
// high nibble unused when s is odd). Codes 0..15 -> SSD <= 225 per dim.
static inline uint32_t sq4_bytes(uint32_t dim) {
  return (dim / 32) * 16 + (dim % 32 + 1) / 2;
}
inline void pack_sq4(const uint8_t* C, uint32_t dim, uint64_t n,
                     uint8_t* out) {
  const uint32_t bpr = sq4_bytes(dim), full = dim / 32, s = dim % 32,
                 half = (s + 1) / 2;
  for (uint64_t r = 0; r < n; ++r) {
    const uint8_t* c = C + r * dim;
    uint8_t* o = out + r * bpr;
    for (uint32_t g = 0; g < full; ++g)
      for (uint32_t i = 0; i < 16; ++i)
        o[g * 16 + i] = uint8_t((c[g * 32 + i] & 15) | (c[g * 32 + 16 + i] << 4));
    for (uint32_t i = 0; i < half; ++i) {
      const uint32_t j = full * 32 + i, j2 = j + half;
      o[full * 16 + i] = uint8_t((c[j] & 15) | ((j2 < dim ? c[j2] : 0) << 4));
    }
  }
}
// Build the list-major 4-bit stream in one parallel pass: for every posting
// record, gather its object's row, quantize `code_dim` dimensions on the
// affine grid (lo, scale), pack to nibbles, and -- for a MIPS sphere
// augmentation -- record the query-independent term X[id][code_dim]^2 in code
// units as the screen's per-record bias.
//
// Rounding is half-up (t + 0.5), identical to the query-side quantize of the
// serving kernels; numpy's np.round is half-to-even, which differs on exact
// ties (7 codes in 19.2M measured) -- build and query must share one rule.
// This is the build-side counterpart of verify_topk_lists_sq4_lm_segs, and it
// is the step that dominates artifact construction at scale: n*b random reads
// of 4*xdim bytes. In numpy it is a single-threaded fancy-index gather (18.8k
// records/s on a 307 GB base at 10^8); parallel over records it is bound by
// the machine's random-gather bandwidth instead.
inline void pack_stream(const float* X, uint32_t xdim, uint32_t code_dim,
                        const uint32_t* postings, uint64_t nrec,
                        const float* lo, const float* scale, float step2,
                        uint8_t* out, uint32_t* bias, unsigned n_threads = 0) {
  const uint32_t bpr = sq4_bytes(code_dim);
  parallel_for(nrec, n_threads, [&](uint64_t a, uint64_t b) {
    std::vector<uint8_t> c(code_dim);
    for (uint64_t r = a; r < b; ++r) {
      const float* xv = X + uint64_t(postings[r]) * xdim;
      for (uint32_t j = 0; j < code_dim; ++j) {
        const float t = (xv[j] - lo[j]) / scale[j];
        c[j] = uint8_t(t < 0.f ? 0.f : (t > 15.f ? 15.f : t + 0.5f));
      }
      pack_sq4(c.data(), code_dim, 1, out + r * bpr);
      if (bias) {
        // in double: at 10^8 records a float32 rounding drift of one code
        // unit is common, and the bias is compared against an integer SSD
        const double a_x = xdim > code_dim ? double(xv[code_dim]) : 0.0;
        bias[r] = uint32_t(a_x * a_x / double(step2) + 0.5);
      }
    }
  });
}

// Integer SSD of a u8 query code (values 0..15, dim entries) against one
// packed 4-bit record. NEON+UDOT: per 16 bytes (32 dims) one load, and,
// shift, two |a-b|, two UDOT = 7 ops -- the same instruction count per
// dim as the 8-bit screen, half the bytes. D as in ssd_u8_t.
template <uint32_t D>
static inline uint32_t ssd_u4_t(const uint8_t* a, const uint8_t* b,
                                uint32_t dim_rt) {
  const uint32_t dim = D ? D : dim_rt;
  const uint32_t full = dim / 32, s = dim % 32, half = (s + 1) / 2;
  uint32_t d = 0, g = 0;
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
  const uint8x16_t m = vdupq_n_u8(0x0f);
  uint32x4_t acc0 = vdupq_n_u32(0), acc1 = vdupq_n_u32(0);
  for (; g < full; ++g) {
    const uint8x16_t p = vld1q_u8(b + g * 16);
    const uint8x16_t d0 = vabdq_u8(vld1q_u8(a + g * 32), vandq_u8(p, m));
    const uint8x16_t d1 = vabdq_u8(vld1q_u8(a + g * 32 + 16), vshrq_n_u8(p, 4));
    acc0 = vdotq_u32(acc0, d0, d0);
    acc1 = vdotq_u32(acc1, d1, d1);
  }
  d = vaddvq_u32(vaddq_u32(acc0, acc1));
#elif defined(__AVX2__)
  // 16 packed bytes -> 32 nibbles (low nibbles = dims 0..15 of the group,
  // high = 16..31) laid next to the 32 query codes; |diff| <= 15 so
  // maddubs (u8 x s8 -> pair-summed i16, <= 450) squares it exactly, then
  // madd with ones accumulates into i32 lanes.
  {
    const __m128i m4 = _mm_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
    for (; g < full; ++g) {
      const __m128i p = _mm_loadu_si128((const __m128i*)(b + g * 16));
      const __m128i lo = _mm_and_si128(p, m4);
      const __m128i hi = _mm_and_si128(_mm_srli_epi16(p, 4), m4);
      const __m256i y = _mm256_set_m128i(hi, lo);
      const __m256i x = _mm256_loadu_si256((const __m256i*)(a + g * 32));
      const __m256i df = _mm256_sub_epi8(_mm256_max_epu8(x, y), _mm256_min_epu8(x, y));
      const __m256i sq = _mm256_maddubs_epi16(df, df);
      if (g & 1) acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(sq, ones));
      else       acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(sq, ones));
    }
    const __m256i s = _mm256_add_epi32(acc0, acc1);
    const __m128i h = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
    const __m128i h2 = _mm_add_epi32(h, _mm_shuffle_epi32(h, 0x4e));
    const __m128i h3 = _mm_add_epi32(h2, _mm_shuffle_epi32(h2, 0xb1));
    d = uint32_t(_mm_cvtsi128_si32(h3));
  }
#else
  for (; g < full; ++g)
    for (uint32_t i = 0; i < 16; ++i) {
      const uint8_t p = b[g * 16 + i];
      const int32_t t0 = int32_t(a[g * 32 + i]) - int32_t(p & 15);
      const int32_t t1 = int32_t(a[g * 32 + 16 + i]) - int32_t(p >> 4);
      d += uint32_t(t0 * t0 + t1 * t1);
    }
#endif
  const uint8_t* tb = b + full * 16;
  const uint8_t* ta = a + full * 32;
  for (uint32_t i = 0; i < half; ++i) {
    const int32_t t0 = int32_t(ta[i]) - int32_t(tb[i] & 15);
    d += uint32_t(t0 * t0);
    if (i + half < s) {
      const int32_t t1 = int32_t(ta[i + half]) - int32_t(tb[i] >> 4);
      d += uint32_t(t1 * t1);
    }
  }
  return d;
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
          const uint32_t d = ssd_u8(qc.data(), cv, dim);
          ++evals;
          if (d >= worst && screen.size() >= R) continue;
          uint64_t p = (uint64_t(d) << 32) | id;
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

// Dedupe scratch whose size follows the candidate count, not n.
//
// The obvious structure is a bitmap of n bits, and up to 10^8 it is the right
// one: 12 MB per thread and a single load per probe. At 10^9 it is 116 MiB per
// thread -- 7.45 GiB across 64 threads, against a depth-2 router of 189 MiB --
// so the resident floor stops being a property of the index and becomes a
// property of the scratch (LOG 2026-09-24 d). A query touches at most
// max_cand records, so an open-addressed set of >= 2*max_cand slots cannot
// exceed load factor 0.5, and a per-query generation stamp retires the
// clearing pass as well. Pass max_cand = 0 to keep the bitmap.
struct Dedupe {
  std::vector<uint64_t> bits;
  std::vector<uint32_t> key, gen;
  std::vector<uint32_t> touched;
  uint32_t mask = 0, full_mask = 0, cur = 0;
  bool hashed = false;

  void init(uint64_t n, uint64_t max_cand) {
    const uint64_t bm_bytes = (n + 63) / 64 * 8;
    uint64_t cap = 16;
    while (cap < 2 * max_cand) cap <<= 1;
    const bool was_hashed = hashed;
    hashed = (max_cand > 0 && cap * 8 < bm_bytes);
    if (hashed) {
      // Allocated lazily in next_query() and KEPT across calls (the kernels
      // hold one Dedupe per pool thread, thread_local): a table sized to the
      // call's deepest query, assigned by every thread at every call, is a
      // page-fault storm -- 64 threads x 128 MiB at 10^9 for one 7.5M-
      // candidate query, ~2 s per call whether the call has 50 queries or
      // 5,000 (LIDSOLO LOG 2026-10-31 r). Each thread grows to the largest
      // query it meets, once per process.
      if (!was_hashed) { key.clear(); gen.clear(); cur = 0; }
      bits.clear(); bits.shrink_to_fit();
      full_mask = uint32_t(cap - 1); mask = 0;
    } else {
      if (was_hashed) { key.clear(); key.shrink_to_fit(); gen.clear(); gen.shrink_to_fit(); }
      if (bits.size() != (n + 63) / 64) bits.assign((n + 63) / 64, 0);
      for (uint32_t id : touched) bits[id >> 6] &= ~(1ull << (id & 63));
      touched.clear();
      touched.reserve(1 << 16);
    }
  }
  // cand_hint > 0: the records THIS query can touch. The probes then use a
  // prefix of the table sized to the query (>= 2*cand_hint slots, load factor
  // <= 0.5 still), not to the deepest query of the call: with per-query depths
  // one 7.5M-candidate query otherwise makes every query probe a 128 MiB table
  // instead of 16 MiB, and the same fixed scan runs 2.3x slower (LIDSOLO LOG
  // 2026-10-31 r, Deep-1B). The generation stamps make any mask change safe.
  void next_query(uint64_t cand_hint = 0) {
    if (hashed) {
      if (++cur == 0) {                 // wrapped: the stamps are stale
        std::fill(gen.begin(), gen.end(), 0);
        cur = 1;
      }
      uint64_t c = 16;
      if (cand_hint > 0) { while (c < 2 * cand_hint) c <<= 1; c = std::min<uint64_t>(c, uint64_t(full_mask) + 1); }
      else c = uint64_t(full_mask) + 1;
      if (c > key.size()) {               // grow once per thread to the largest query it meets
        key.assign(c, 0);
        gen.assign(c, 0);
        cur = 1;
      }
      mask = uint32_t(c - 1);
    } else {
      for (uint32_t id : touched) bits[id >> 6] &= ~(1ull << (id & 63));
      touched.clear();
    }
  }
  inline bool insert(uint32_t id) {      // true iff newly seen this query
    if (!hashed) {
      const uint64_t w = bits[id >> 6], b = 1ull << (id & 63);
      if (w & b) return false;
      bits[id >> 6] = w | b;
      touched.push_back(id);
      return true;
    }
    uint32_t h = uint32_t(id * 2654435761u) & mask;
    while (gen[h] == cur) {
      if (key[h] == id) return false;
      h = (h + 1) & mask;
    }
    gen[h] = cur;
    key[h] = id;
    return true;
  }
};

// List-major SQ8 streaming scan-serve (SOLO serving; the RAM twin of the
// leaf-block layout): CL holds, for CSR record i, the u8 code of object
// postings[i], so the codes of one posting list are contiguous and the
// screen over a touched list is a sequential stream instead of one random
// gather per object (the gather is the dominant cost of verify_topk_lists_sq:
// ~33 ns/object at d=128 against ~5 ns of int8 arithmetic). Duplicates are
// scanned -- a record in a stream is cheaper than a bitmap probe -- and
// rejected at heap entry, so the R-heap never holds copies. Refine gathers
// the f32 rows of the R survivors only. Results identical to
// verify_topk_lists_sq (same screen order per list, same tie rules).
// out_evals counts records screened (duplicates included).
// Generic list-major walk: records of `bpr` bytes in CL (list-major, one
// per posting), screened by screen(qc, record) (Screen<D> is a template on
// the compile-time dim), query codes produced by quantize(qv, qc). Shared
// by the 8-bit and the packed 4-bit kernels below; their results follow
// the same tie rules.
// seg(qi, t) -> {s, e}: the t-th record segment [s, e) of query qi (a
// whole posting list, or its rank prefix when lists are rank-ordered).
template <template <uint32_t> class ScreenT, class Quantize, class Seg>
inline void verify_topk_lists_lm_impl(const uint8_t* CL, uint32_t bpr,
                                      Quantize quantize, const float* X,
                                      uint32_t dim, uint64_t n,
                                      const float* Q, uint64_t nq,
                                      const uint32_t* postings, Seg seg,
                                      uint32_t ks, uint32_t k, uint32_t R,
                                      uint32_t* out_ids, float* out_d,
                                      uint64_t* out_evals,
                                      unsigned n_threads,
                                      const uint32_t* bias = nullptr,
                                      uint32_t xdim = 0,
                                      const uint8_t* C8 = nullptr,
                                      float lo8 = 0.f, float scale8 = 1.f,
                                      uint32_t R2 = 0, uint64_t max_cand = 0) {
  // bias: optional per-RECORD constant added to the screen's integer SSD
  // (MIPS by sphere augmentation puts a query-independent term a_x^2 in the
  // distance; quantizing it as a dimension is hopeless -- its range dwarfs
  // the data dimensions' -- so it is carried as a bias in code units, read
  // sequentially with the record instead of gathered per object).
  // xdim: dimension of the f32 rows used for the exact refinement, when it
  // exceeds the coded dimension (the augmented coordinate is stored exactly
  // in X and is zero in Q, so the refined order is the exact ip order).
  // C8: optional OBJECT-major 8-bit codes (n x dim, global affine lo8/scale8)
  // interposed between the screen and the exact refine. The screen reads the
  // stream sequentially and is cheap; the refine gathers f32 rows by object
  // id and is not, so at 10^9 it is 94% of the query (LOG 2026-09-24). The
  // middle stage cuts the number of f32 gathers from R to R2 at the cost of
  // R gathers from an array 4x smaller -- worth it only when C8 lives on
  // faster storage than X, which is exactly the case it exists for.
  if (xdim == 0) xdim = dim;
  if (C8 && R2 == 0) R2 = k;
  if (C8 && R2 < k) R2 = k;
  if (R < k) R = k;
  parallel_for(nq, n_threads, [&](uint64_t qb, uint64_t qe) {
    static thread_local Dedupe seen;   // scratch persists across calls (see Dedupe::init)
    seen.init(n, max_cand);
    std::vector<uint8_t> qc(dim);
    std::vector<uint8_t> q8(C8 ? dim : 0);
    std::vector<uint64_t> screen, mid;
    screen.reserve(R + 1);
    if (C8) mid.reserve(R2 + 1);
    std::vector<std::pair<float, uint32_t>> heap;
    auto worse = [](const std::pair<float, uint32_t>& a,
                    const std::pair<float, uint32_t>& b) {
      return a.first != b.first ? a.first < b.first : a.second < b.second;
    };
    for (uint64_t qi = qb; qi < qe; ++qi) {
      uint64_t cand_q = 0;
      for (uint32_t t = 0; t < ks; ++t) {
        const auto se = seg(qi, t);
        cand_q += se.second - se.first;
      }
      seen.next_query(cand_q);
      const float* qv = Q + qi * xdim;
      quantize(qv, qc.data());
      screen.clear();
      uint64_t evals = 0;
      dispatch_dim(dim, [&](auto DC) {
        constexpr uint32_t D = decltype(DC)::value;
        uint32_t worst = uint32_t(-1);
        for (uint32_t t = 0; t < ks; ++t) {
          const auto se = seg(qi, t);
          const uint64_t s = se.first, e = se.second;
          const uint8_t* cv = CL + s * bpr;
          evals += e - s;
          // Lists are short streams (n b / m records, ~50 KB at SIFT
          // b=8); the hardware prefetcher restarts on each. Touching the
          // head of the next list hides its ramp-up (~5-10%); prefetching
          // more, or interleaving a second stream, defeats the prefetcher
          // and loses.
          if (t + 1 < ks) {
            const uint8_t* nx = CL + seg(qi, t + 1).first * bpr;
            for (uint32_t c = 0; c < 8; ++c) __builtin_prefetch(nx + c * 64);
          }
          for (uint64_t i = s; i < e; ++i, cv += bpr) {
            uint32_t d = ScreenT<D>::ssd(qc.data(), cv, dim);
            if (bias) d += bias[i];
            if (d >= worst) continue;    // worst = UINT32_MAX until R held
            const uint32_t id = postings[i];
            if (!seen.insert(id)) continue;
            screen.push_back((uint64_t(d) << 32) | id);
            std::push_heap(screen.begin(), screen.end());
            if (screen.size() > R) {
              std::pop_heap(screen.begin(), screen.end());
              screen.pop_back();
            }
            if (screen.size() == R) worst = uint32_t(screen.front() >> 32);
          }
        }
      });
      if (C8) {
        for (uint32_t j = 0; j < dim; ++j) {
          float t = (qv[j] - lo8) / scale8;
          q8[j] = uint8_t(t < 0.f ? 0.f : (t > 255.f ? 255.f : t + 0.5f));
        }
        mid.clear();
        dispatch_dim(dim, [&](auto DC) {
          constexpr uint32_t D = decltype(DC)::value;
          for (uint64_t p : screen) {
            const uint32_t id = uint32_t(p);
            const uint32_t d8 =
                ssd_u8_t<D>(q8.data(), C8 + uint64_t(id) * dim, dim);
            mid.push_back((uint64_t(d8) << 32) | id);
            std::push_heap(mid.begin(), mid.end());
            if (mid.size() > R2) {
              std::pop_heap(mid.begin(), mid.end());
              mid.pop_back();
            }
          }
        });
        screen.swap(mid);
      }
      if (C8) {
        for (uint32_t j = 0; j < dim; ++j) {
          float t = (qv[j] - lo8) / scale8;
          q8[j] = uint8_t(t < 0.f ? 0.f : (t > 255.f ? 255.f : t + 0.5f));
        }
        mid.clear();
        dispatch_dim(dim, [&](auto DC) {
          constexpr uint32_t D = decltype(DC)::value;
          for (uint64_t p : screen) {
            const uint32_t id = uint32_t(p);
            const uint32_t d8 =
                ssd_u8_t<D>(q8.data(), C8 + uint64_t(id) * dim, dim);
            mid.push_back((uint64_t(d8) << 32) | id);
            std::push_heap(mid.begin(), mid.end());
            if (mid.size() > R2) {
              std::pop_heap(mid.begin(), mid.end());
              mid.pop_back();
            }
          }
        });
        screen.swap(mid);
      }
      heap.clear();
      for (uint64_t p : screen) {
        const uint32_t id = uint32_t(p);
        const float* xv = X + uint64_t(id) * xdim;
        float d = 0.f;
        for (uint32_t j = 0; j < xdim; ++j) {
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
template <uint32_t D> struct ScreenU8 {
  static inline uint32_t ssd(const uint8_t* a, const uint8_t* b, uint32_t dim) {
    return ssd_u8_t<D>(a, b, dim);
  }
};
template <uint32_t D> struct ScreenU4 {
  static inline uint32_t ssd(const uint8_t* a, const uint8_t* b, uint32_t dim) {
    return ssd_u4_t<D>(a, b, dim);
  }
};

inline void verify_topk_lists_sq_lm(const uint8_t* CL, float lo, float scale,
                                    const float* X, uint32_t dim, uint64_t n,
                                    const float* Q, uint64_t nq,
                                    const uint32_t* postings,
                                    const uint64_t* starts,
                                    const uint32_t* terms, uint32_t ks,
                                    uint32_t k, uint32_t R,
                                    uint32_t* out_ids, float* out_d,
                                    uint64_t* out_evals,
                                    unsigned n_threads = 0) {
  auto quantize = [&](const float* qv, uint8_t* qc) {
    for (uint32_t j = 0; j < dim; ++j) {
      float t = (qv[j] - lo) / scale;
      qc[j] = uint8_t(t < 0.f ? 0.f : (t > 255.f ? 255.f : t + 0.5f));
    }
  };
  auto seg = [&](uint64_t qi, uint32_t t) {
    const uint32_t term = terms[qi * ks + t];
    return std::pair<uint64_t, uint64_t>{starts[term], starts[term + 1]};
  };
  verify_topk_lists_lm_impl<ScreenU8>(CL, dim, quantize, X, dim, n, Q, nq,
                                      postings, seg, ks, k, R, out_ids,
                                      out_d, out_evals, n_threads);
}

// Packed 4-bit twin: CL4[i] = sq4_bytes(dim) bytes (pack_sq4 layout) of
// postings[i]; codes are per-dimension affine, c_j = round((x_j - lo[j])
// / scale[j]) clipped to 0..15 (a global quantizer is the constant
// arrays). The screen is the symmetric integer SSD of the query's codes
// against the record's; refine is f32 as above. Half the bytes of the
// 8-bit stream at the same instruction count per dim.
inline void verify_topk_lists_sq4_lm(const uint8_t* CL4, const float* lo,
                                     const float* scale, const float* X,
                                     uint32_t dim, uint64_t n,
                                     const float* Q, uint64_t nq,
                                     const uint32_t* postings,
                                     const uint64_t* starts,
                                     const uint32_t* terms, uint32_t ks,
                                     uint32_t k, uint32_t R,
                                     uint32_t* out_ids, float* out_d,
                                     uint64_t* out_evals,
                                     unsigned n_threads = 0) {
  auto quantize = [&](const float* qv, uint8_t* qc) {
    for (uint32_t j = 0; j < dim; ++j) {
      float t = (qv[j] - lo[j]) / scale[j];
      qc[j] = uint8_t(t < 0.f ? 0.f : (t > 15.f ? 15.f : t + 0.5f));
    }
  };
  auto seg = [&](uint64_t qi, uint32_t t) {
    const uint32_t term = terms[qi * ks + t];
    return std::pair<uint64_t, uint64_t>{starts[term], starts[term + 1]};
  };
  verify_topk_lists_lm_impl<ScreenU4>(CL4, sq4_bytes(dim), quantize, X, dim,
                                      n, Q, nq, postings, seg, ks, k, R,
                                      out_ids, out_d, out_evals, n_threads);
}

// Segment form of the 4-bit kernel (rank-ordered lists): segs[(qi*ks+t)*2]
// = {s, e} is the t-th record segment of query qi -- the rank prefix
// [starts_r[term][0], starts_r[term][b(t)]) of a rank-ordered list, so b
// (and a frontier b(t), and a per-query ks via empty segments) are
// query-time dials on one layout. Same screen/refine as above.
inline void verify_topk_lists_sq4_lm_segs(const uint8_t* CL4, const float* lo,
                                          const float* scale, const float* X,
                                          uint32_t dim, uint64_t n,
                                          const float* Q, uint64_t nq,
                                          const uint32_t* postings,
                                          const uint64_t* segs, uint32_t ks,
                                          uint32_t k, uint32_t R,
                                          uint32_t* out_ids, float* out_d,
                                          uint64_t* out_evals,
                                          unsigned n_threads = 0,
                                          const uint32_t* bias = nullptr,
                                          uint32_t xdim = 0,
                                          const uint8_t* C8 = nullptr,
                                          float lo8 = 0.f, float scale8 = 1.f,
                                          uint32_t R2 = 0,
                                          uint64_t max_cand = 0) {
  auto quantize = [&](const float* qv, uint8_t* qc) {
    for (uint32_t j = 0; j < dim; ++j) {
      float t = (qv[j] - lo[j]) / scale[j];
      qc[j] = uint8_t(t < 0.f ? 0.f : (t > 15.f ? 15.f : t + 0.5f));
    }
  };
  auto seg = [&](uint64_t qi, uint32_t t) {
    const uint64_t* p = segs + (qi * ks + t) * 2;
    return std::pair<uint64_t, uint64_t>{p[0], p[1]};
  };
  verify_topk_lists_lm_impl<ScreenU4>(CL4, sq4_bytes(dim), quantize, X, dim,
                                      n, Q, nq, postings, seg, ks, k, R,
                                      out_ids, out_d, out_evals, n_threads,
                                      bias, xdim, C8, lo8, scale8, R2,
                                      max_cand);
}

// Disk serving (SOLO, disk serving): posting-ordered leaf blocks on storage.
// Block for list t = counts[t] records of (u32 id | u8 code[dim]) at
// byte offset starts[t]*(4+dim). Per query: pread each touched block
// SEQUENTIALLY into a thread-local buffer (bounded anonymous memory,
// no page-fault amplification), int-SSD screen keep-R (duplicates
// allowed; collapsed before refine), then pread the survivors' f32
// rows and return the exact top-k. IO is explicit and counted.
// Deterministic (screen ties by id; refine ties by id).
// Explicit-pread twin of verify_topk_lists_sq4_lm_segs: the SAME artifact
// (rank-ordered SQ4 list-major stream + its object-id array), read with
// counted preads into thread-local buffers instead of through the mapping.
//
// At 10^9 under a 16 GB cap the mapped path scans at 211 MB/s while a pread
// of the identical segments reaches 1,020 MB/s on the same array (LOG
// 2026-09-24 c). A fault services one page at a time and, when the cgroup is
// full, must reclaim one first; a pread asks for the whole segment at once
// and lands it in anonymous memory the cap already accounts for. The scan
// knows every segment it wants before the query starts, so nothing is lost
// by asking explicitly -- which is the same property the architecture claims
// everywhere else, spent here on the syscall instead of the page table.
//
// max_seg is the longest segment in records; the caller has it from the
// layout (rs[:, b] - rs[:, 0]).max()).
inline void serve_stream_sq4_segs(int fd_cl, uint64_t cl_hdr, int fd_obj,
                                  uint64_t obj_hdr, int fd_x, uint64_t x_hdr,
                                  const float* lo, const float* scale,
                                  uint32_t dim, const float* Q, uint64_t nq,
                                  const uint64_t* segs, uint32_t ks,
                                  uint32_t k, uint32_t R, uint64_t max_seg,
                                  uint64_t n_for_dedupe, uint32_t* out_ids,
                                  float* out_d, uint64_t* out_io,
                                  unsigned n_threads = 0,
                                  uint64_t max_cand = 0) {
  if (R < k) R = k;
  const uint32_t bpr = sq4_bytes(dim);
  parallel_for(nq, n_threads, [&](uint64_t qb, uint64_t qe) {
    std::vector<uint8_t> buf(max_seg * bpr);
    std::vector<uint32_t> ids(max_seg);
    std::vector<uint8_t> qc(dim);
    std::vector<float> row(dim);
    std::vector<uint64_t> screen;
    screen.reserve(R + 1);
    // dedupe before the R-heap: a near neighbour is the most duplicated
    // object across touched lists, so an undeduped heap fills with copies
    // of the few closest ids and drops true neighbours below the cut
    Dedupe seen;
    seen.init(n_for_dedupe, max_cand);
    std::vector<uint32_t> surv;
    std::vector<std::pair<float, uint32_t>> heap;
    auto worse = [](const std::pair<float, uint32_t>& a,
                    const std::pair<float, uint32_t>& b) {
      return a.first != b.first ? a.first < b.first : a.second < b.second;
    };
    auto read_all = [](int fd, uint8_t* dst, uint64_t bytes, uint64_t off) {
      uint64_t got = 0;
      while (got < bytes) {
        ssize_t r = pread(fd, dst + got, bytes - got, (off_t)(off + got));
        if (r <= 0) break;
        got += (uint64_t)r;
      }
      return got;
    };
    for (uint64_t qi = qb; qi < qe; ++qi) {
      seen.next_query();
      const float* qv = Q + qi * dim;
      for (uint32_t j = 0; j < dim; ++j) {
        float t = (qv[j] - lo[j]) / scale[j];
        qc[j] = uint8_t(t < 0.f ? 0.f : (t > 15.f ? 15.f : t + 0.5f));
      }
      screen.clear();
      uint64_t io = 0;
      dispatch_dim(dim, [&](auto DC) {
        constexpr uint32_t D = decltype(DC)::value;
        uint32_t worst = uint32_t(-1);
        for (uint32_t t = 0; t < ks; ++t) {
          const uint64_t* sp = segs + (qi * ks + t) * 2;
          const uint64_t s = sp[0], e = sp[1];
          if (e <= s) continue;
          uint64_t nrec = e - s;
          if (nrec > max_seg) nrec = max_seg;      // caller under-reported
          io += read_all(fd_cl, buf.data(), nrec * bpr, cl_hdr + s * bpr);
          io += read_all(fd_obj, (uint8_t*)ids.data(), nrec * 4,
                         obj_hdr + s * 4);
          const uint8_t* cv = buf.data();
          for (uint64_t i = 0; i < nrec; ++i, cv += bpr) {
            uint32_t d = ssd_u4_t<D>(qc.data(), cv, dim);
            if (d >= worst) continue;
            const uint32_t id = ids[i];
            if (!seen.insert(id)) continue;
            screen.push_back((uint64_t(d) << 32) | id);
            std::push_heap(screen.begin(), screen.end());
            if (screen.size() > R) {
              std::pop_heap(screen.begin(), screen.end());
              screen.pop_back();
            }
            if (screen.size() == R) worst = uint32_t(screen.front() >> 32);
          }
        }
      });
      surv.clear();
      for (uint64_t pk : screen) surv.push_back(uint32_t(pk));
      std::sort(surv.begin(), surv.end());          // refine in id order
      heap.clear();
      for (uint32_t id : surv) {
        const uint64_t bytes = uint64_t(dim) * 4;
        io += read_all(fd_x, (uint8_t*)row.data(), bytes,
                       x_hdr + uint64_t(id) * bytes);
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

inline void serve_blocks_sq(int fd_blocks, const uint64_t* starts,
                            uint64_t max_list, int fd_x, uint64_t x_hdr,
                            float lo, float scale, uint32_t dim,
                            const float* Q, uint64_t nq,
                            const uint32_t* terms, uint32_t ks,
                            uint32_t k, uint32_t R,
                            uint32_t* out_ids, float* out_d,
                            uint64_t* out_io, uint64_t n_for_dedupe,
                            unsigned n_threads = 0, uint64_t max_cand = 0) {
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
    // max_cand > 0 sizes the scratch by the candidates a query can touch
    // instead of by n (see Dedupe); 0 keeps the n-bit bitmap.
    Dedupe seen;
    seen.init(n_for_dedupe, max_cand);
    std::vector<uint32_t> surv;
    std::vector<std::pair<float, uint32_t>> heap;
    auto worse = [](const std::pair<float, uint32_t>& a,
                    const std::pair<float, uint32_t>& b) {
      return a.first != b.first ? a.first < b.first : a.second < b.second;
    };
    for (uint64_t qi = qb; qi < qe; ++qi) {
      seen.next_query();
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
          if (!seen.insert(id)) continue;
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
