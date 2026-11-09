#pragma once
// Batched (bulk) serving over the rank-ordered SQ4 list-major stream
// (PLAN-BATCH): a batch of queries is answered list by list. The batch's
// routing is inverted (list -> the queries that selected it), every selected
// list is streamed from memory ONCE and scored against each of its c
// queries while it sits in cache, so the bytes a list costs are paid once
// per batch instead of once per query. Per-query serving is the c = 1 end of
// this; the per-query kernel's screen arithmetic, tie rules and refine are
// reused unchanged, so at heap_factor = b the answers are identical to
// verify_topk_lists_sq4_lm_segs (tests/test_batch_kernel.py).
//
// Duplicates: an object sits in up to b of a query's lists and the per-list
// walk cannot see what another list (another thread) already inserted, so
// the per-query keep heap holds RECORDS, size H = R * heap_factor, and is
// collapsed to distinct objects before the refine. With heap_factor = b the
// R best distinct objects are guaranteed to survive (they occupy at most
// R*b records, every one of them among the H best); smaller factors trade
// memory (nq * H * 8 B) for an approximate screen set.
//
// The keep set is NOT a heap. A query's records arrive from many threads
// and many lists, so its keep structure is cold in every cache when touched
// (10K queries x 128 KB of heaps at R = 2000, heap_factor 8), and a heap
// pays log H cache misses per insertion: at 10^9 the batched scan ran at
// half the per-query kernel's pair rate while reading a third of its bytes
// (LOG 2026-10-29). Instead: an append-only buffer of CAP = 1.5 H keys per
// query; a record whose key beats the threshold is one store under the
// query's byte spinlock; when the buffer is full it is COMPACTED in place
// (nth_element to the H smallest, sequential memory, prefetch-friendly) and
// the threshold becomes the H-th smallest key. Amortised O(1) per admitted
// record, no pointer chasing. The threshold is a relaxed atomic read on the
// fast path (it only ever decreases, so a stale value admits a record the
// next compaction drops -- never loses one). It is the full (d, id) key, so
// the final H smallest keys are exactly determined whatever the list order
// or thread count: the batch is deterministic. (The per-query kernel
// thresholds on d alone and keeps the first-seen ids among boundary ties,
// so the two agree exactly except when a boundary tie of the SQ4 screen
// reaches the top-k -- small R only; tests/test_batch_kernel.py.)
#include <algorithm>
#include <atomic>
#include <memory>
#include <thread>

#include "brute.hpp"

namespace misifu {

// terms[nq, ks] -> CSR list_off[m + 1], list_q[nq * ks] (query ids per list,
// ascending within a list).
inline void invert_routing(const uint32_t* terms, uint64_t nq, uint32_t ks,
                           uint32_t m, uint64_t* list_off, uint32_t* list_q,
                           unsigned n_threads) {
  std::unique_ptr<std::atomic<uint64_t>[]> cnt(new std::atomic<uint64_t>[m]);
  for (uint32_t t = 0; t < m; ++t) cnt[t].store(0, std::memory_order_relaxed);
  const uint64_t total = nq * ks;
  parallel_for(total, n_threads, [&](uint64_t b, uint64_t e) {
    for (uint64_t i = b; i < e; ++i) {
      if (terms[i] >= m) throw std::out_of_range("invert_routing: term >= m");
      cnt[terms[i]].fetch_add(1, std::memory_order_relaxed);
    }
  });
  list_off[0] = 0;
  for (uint32_t t = 0; t < m; ++t) list_off[t + 1] = list_off[t] + cnt[t].load();
  for (uint32_t t = 0; t < m; ++t) cnt[t].store(list_off[t], std::memory_order_relaxed);
  parallel_for(nq, n_threads, [&](uint64_t qb, uint64_t qe) {
    for (uint64_t q = qb; q < qe; ++q)
      for (uint32_t j = 0; j < ks; ++j) {
        const uint64_t pos = cnt[terms[q * ks + j]].fetch_add(1, std::memory_order_relaxed);
        list_q[pos] = uint32_t(q);
      }
  });
  parallel_for(m, n_threads, [&](uint64_t b, uint64_t e) {
    for (uint64_t t = b; t < e; ++t)
      std::sort(list_q + list_off[t], list_q + list_off[t + 1]);
  });
}

// Ragged routing (a depth per query): terms_flat[q_off[nq]] holds query q's
// list ids at terms_flat[q_off[q] .. q_off[q + 1]). Same output as
// invert_routing on the dense [nq, ks] layout when every depth is ks. The
// alternative -- padding the short rows with a dummy empty list -- costs one
// contended atomic per dummy entry in the count pass and another in the
// placement pass, plus the sort of the dummy list: at 10^6 points padded to
// 8,192 that is ~8e9 entries through one cache line, ~30 min, and it was
// read as a 7x slowdown of the scan kernel (LIDSOLO LOG 2026-11-08 t).
inline void invert_routing_csr(const uint32_t* terms_flat, const uint64_t* q_off,
                               uint64_t nq, uint32_t m, uint64_t* list_off,
                               uint32_t* list_q, unsigned n_threads) {
  std::unique_ptr<std::atomic<uint64_t>[]> cnt(new std::atomic<uint64_t>[m]);
  for (uint32_t t = 0; t < m; ++t) cnt[t].store(0, std::memory_order_relaxed);
  const uint64_t total = q_off[nq];
  parallel_for(total, n_threads, [&](uint64_t b, uint64_t e) {
    for (uint64_t i = b; i < e; ++i) {
      if (terms_flat[i] >= m) throw std::out_of_range("invert_routing_csr: term >= m");
      cnt[terms_flat[i]].fetch_add(1, std::memory_order_relaxed);
    }
  });
  list_off[0] = 0;
  for (uint32_t t = 0; t < m; ++t) list_off[t + 1] = list_off[t] + cnt[t].load();
  for (uint32_t t = 0; t < m; ++t) cnt[t].store(list_off[t], std::memory_order_relaxed);
  parallel_for(nq, n_threads, [&](uint64_t qb, uint64_t qe) {
    for (uint64_t q = qb; q < qe; ++q)
      for (uint64_t i = q_off[q]; i < q_off[q + 1]; ++i) {
        const uint64_t pos = cnt[terms_flat[i]].fetch_add(1, std::memory_order_relaxed);
        list_q[pos] = uint32_t(q);
      }
  });
  parallel_for(m, n_threads, [&](uint64_t b, uint64_t e) {
    for (uint64_t t = b; t < e; ++t)
      std::sort(list_q + list_off[t], list_q + list_off[t + 1]);
  });
}

// list_segs[m, 2] = the record range [s, e) scanned for list t (rank prefix
// of the rank-ordered list, rs[t, 0] .. rs[t, b]); list_off / list_q from
// invert_routing. Returns the records screened (sum over lists of
// c * |L|: one screen per (query, record) pair, duplicates included, so the
// per-query evals of the per-query kernel sum to the same number).
inline uint64_t verify_topk_lists_sq4_batch(
    const uint8_t* CL4, const float* lo, const float* scale, const float* X,
    uint32_t dim, const float* Q, uint64_t nq, const uint32_t* postings,
    const uint64_t* list_segs, const uint64_t* list_off,
    const uint32_t* list_q, uint32_t m, uint32_t k, uint32_t R,
    uint32_t heap_factor, uint32_t* out_ids, float* out_d,
    unsigned n_threads, const uint8_t* C8 = nullptr, float lo8 = 0.f,
    float scale8 = 1.f, uint32_t R2 = 0) {
  if (R < k) R = k;
  if (heap_factor < 1) heap_factor = 1;
  if (C8 && R2 < k) R2 = k;
  if (n_threads == 0) n_threads = std::max(1u, std::thread::hardware_concurrency());
  const uint32_t bpr = sq4_bytes(dim);
  const uint64_t H = uint64_t(R) * heap_factor;

  // query codes once for the whole batch
  std::vector<uint8_t> QC(nq * dim);
  parallel_for(nq, n_threads, [&](uint64_t qb, uint64_t qe) {
    for (uint64_t q = qb; q < qe; ++q)
      for (uint32_t j = 0; j < dim; ++j) {
        float t = (Q[q * dim + j] - lo[j]) / scale[j];
        QC[q * dim + j] = uint8_t(t < 0.f ? 0.f : (t > 15.f ? 15.f : t + 0.5f));
      }
  });

  const uint64_t CAP = H + std::max<uint64_t>(H / 2, 16);   // compaction buffer per query
  std::vector<uint64_t> buf(nq * CAP);
  // per-query state on its own cache line: the lock, the count and the
  // threshold are touched on every admission by whichever thread holds
  // the list, and packed arrays would bounce one line between 64 queries
  struct alignas(64) QState {
    std::atomic<uint64_t> worst;
    std::atomic<uint8_t> lock;
    uint32_t cnt;
  };
  std::vector<QState> qs(nq);
  for (uint64_t q = 0; q < nq; ++q) {
    qs[q].worst.store(uint64_t(-1), std::memory_order_relaxed);
    qs[q].lock.store(0, std::memory_order_relaxed);
    qs[q].cnt = 0;
  }

  // ---- the scan: lists outer (dynamic chunks, id order = the stream's
  // order), the list's queries inner; the list is read from memory by the
  // first query and from cache by the rest.
  std::atomic<uint64_t> next{0};
  std::atomic<uint64_t> screened{0};
  const uint64_t CHUNK = 64;
  auto worker = [&]() {
    uint64_t my_screened = 0;
    for (;;) {
      const uint64_t b = next.fetch_add(CHUNK, std::memory_order_relaxed);
      if (b >= m) break;
      const uint64_t e = std::min<uint64_t>(b + CHUNK, m);
      for (uint64_t t = b; t < e; ++t) {
        const uint64_t qb = list_off[t], qe = list_off[t + 1];
        if (qb == qe) continue;
        const uint64_t s = list_segs[t * 2], se = list_segs[t * 2 + 1];
        if (se <= s) continue;
        my_screened += (se - s) * (qe - qb);
        dispatch_dim(dim, [&](auto DC) {
          constexpr uint32_t D = decltype(DC)::value;
          for (uint64_t qi = qb; qi < qe; ++qi) {
            const uint32_t q = list_q[qi];
            const uint8_t* qc = QC.data() + uint64_t(q) * dim;
            QState& st = qs[q];
            uint64_t w = st.worst.load(std::memory_order_relaxed);
            const uint8_t* cv = CL4 + s * bpr;
            uint64_t* bp = buf.data() + uint64_t(q) * CAP;
            for (uint64_t i = s; i < se; ++i, cv += bpr) {
              const uint32_t d = ScreenU4<D>::ssd(qc, cv, dim);
              if ((uint64_t(d) << 32) >= w) continue;      // d alone decides unless d == worst d
              const uint64_t key = (uint64_t(d) << 32) | postings[i];
              if (key >= w) continue;
              while (st.lock.exchange(1, std::memory_order_acquire)) {}
              uint32_t c = st.cnt;
              bp[c++] = key;
              if (c == CAP) {                               // compact: keep the H smallest
                std::nth_element(bp, bp + (H - 1), bp + CAP);
                c = uint32_t(H);
                w = bp[H - 1];
                st.worst.store(w, std::memory_order_relaxed);
              }
              st.cnt = c;
              st.lock.store(0, std::memory_order_release);
            }
          }
        });
      }
    }
    screened.fetch_add(my_screened, std::memory_order_relaxed);
  };
  {
    std::vector<std::thread> th;
    th.reserve(n_threads);
    for (unsigned i = 0; i < n_threads; ++i) th.emplace_back(worker);
    for (auto& t : th) t.join();
  }

  // ---- collapse + refine, per query (the per-query kernel's tie rules)
  parallel_for(nq, n_threads, [&](uint64_t qb, uint64_t qe) {
    std::vector<uint64_t> screen, mid;
    std::vector<uint8_t> q8(C8 ? dim : 0);
    std::vector<std::pair<float, uint32_t>> top;
    auto worse = [](const std::pair<float, uint32_t>& a,
                    const std::pair<float, uint32_t>& b) {
      return a.first != b.first ? a.first < b.first : a.second < b.second;
    };
    for (uint64_t q = qb; q < qe; ++q) {
      uint64_t* bp = buf.data() + q * CAP;
      std::sort(bp, bp + qs[q].cnt);                // ascending (d, id)
      const uint32_t keep = std::min<uint64_t>(qs[q].cnt, H);   // the H smallest records, as a heap would hold
      screen.clear();
      for (uint32_t i = 0; i < keep; ++i) {
        if (!screen.empty() && uint32_t(screen.back()) == uint32_t(bp[i])) continue;
        screen.push_back(bp[i]);
        if (screen.size() == R) break;
      }
      const float* qv = Q + q * dim;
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
            const uint32_t d8 = ssd_u8_t<D>(q8.data(), C8 + uint64_t(id) * dim, dim);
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
      top.clear();
      for (uint64_t p : screen) {
        const uint32_t id = uint32_t(p);
        const float* xv = X + uint64_t(id) * dim;
        float d = 0.f;
        for (uint32_t j = 0; j < dim; ++j) {
          const float t2 = qv[j] - xv[j];
          d += t2 * t2;
        }
        std::pair<float, uint32_t> pr{d, id};
        if (top.size() < k) {
          top.push_back(pr);
          std::push_heap(top.begin(), top.end(), worse);
        } else if (worse(pr, top.front())) {
          std::pop_heap(top.begin(), top.end(), worse);
          top.back() = pr;
          std::push_heap(top.begin(), top.end(), worse);
        }
      }
      std::sort_heap(top.begin(), top.end(), worse);
      for (uint32_t i = 0; i < k; ++i) {
        const bool have = i < top.size();
        out_ids[q * k + i] = have ? top[i].second : uint32_t(-1);
        out_d[q * k + i] = have ? top[i].first : std::numeric_limits<float>::infinity();
      }
    }
  });
  return screened.load();
}

}  // namespace misifu
