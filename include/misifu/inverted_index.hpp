#pragma once
#include <atomic>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

#include "parallel.hpp"
#include <cmath>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cstdio>
#include <cstring>
#include <string>

namespace misifu {

// Scoring modes. Plain shared count is the baseline. Idf keeps every posting
// but discounts votes from long (hub) lists: w(s) = log(1 + n/|L(s)|). Chosen
// after the 2026-08-21 negative result: capping long lists *removes* true
// postings and hurts recall, so hubs must be discounted, not truncated.
enum class Scoring : uint8_t { Count = 0, Idf = 1, Rank = 2, RankIdf = 3, RankSoft = 4 };
// Rank modes: weight a shared term by agreement of
// build-side rank r_o (stored per posting) and query-side rank r_q (the term's
// position): w = 1/(1 + r_q + r_o), optionally x idf. "Select closer in rank".

// The outer index of MISIFU: a CSR inverted index whose
// vocabulary is the sample S (positions [0, m)) and whose documents are the
// database objects [0, n). Posting = (object id, rank of the term in the
// object's signature). Built from precomputed signatures — the inner index that
// produced them is a black box (composability).
//
// Determinism: the final structure is independent of thread count — lists
// are sorted by (rank, id) after the parallel scatter.
class InvertedIndex {
 public:
  InvertedIndex() = default;
  InvertedIndex(const InvertedIndex&) = delete;
  InvertedIndex& operator=(const InvertedIndex&) = delete;
  ~InvertedIndex() { reset_map(); }
  // signatures: row-major n x k_b, entries are sample positions in [0, m).
  // cap: max posting-list length; 0 = uncapped. Overlong lists keep the
  // lowest-rank (closest) postings — hub/skew mitigation designed in from day
  // one. NOTE(scale): the build materializes a packed 8B/posting
  // temp buffer; fine to ~10^8 objects, revisit for 10^9 (streaming scatter).
  // depth (optional, n entries): the per-object posting prefix b(o) <= k_b.
  // Object o is posted under its first depth[o] signature terms only (0 =
  // not posted; values above k_b are clipped). PLAN-LID WP4: b(o) from the
  // object's own LID, read off the signature distances the inner search
  // returns anyway. Lists stay (rank, id)-sorted, so a query-time rank cut
  // (max_rank, the rank segments of the list-major stream) composes with
  // the build-time prefix: rank r of a list holds the objects with b(o) > r.
  // nullptr = k_b for every object (the fixed-b index, bit-identical to
  // before).
  void build(const uint32_t* signatures, uint64_t n, uint32_t k_b, uint32_t m,
             uint32_t cap = 0, unsigned n_threads = 0,
             const uint8_t* depth = nullptr) {
    reset_map();
    if (k_b == 0 || k_b > 256) throw std::invalid_argument("k_b must be in [1,256]");
    if (m == 0) throw std::invalid_argument("m must be positive");
    n_ = n; k_b_ = k_b; m_ = m;
    auto kb_of = [&](uint64_t o) -> uint32_t {
      return depth ? std::min<uint32_t>(depth[o], k_b_) : k_b_;
    };

    // 1. Count list lengths (validate terms on the way).
    auto cnt = std::make_unique<std::atomic<uint64_t>[]>(m);
    for (uint32_t j = 0; j < m; ++j) cnt[j].store(0, std::memory_order_relaxed);
    std::atomic<bool> bad{false};
    parallel_for(n_, n_threads, [&](uint64_t b, uint64_t e) {
      for (uint64_t o = b; o < e; ++o) {
        const uint32_t kb = kb_of(o);
        for (uint32_t r = 0; r < kb; ++r) {
          uint32_t s = signatures[o * k_b_ + r];
          if (s >= m_) { bad.store(true, std::memory_order_relaxed); return; }
          cnt[s].fetch_add(1, std::memory_order_relaxed);
        }
      }
    });
    if (bad.load()) throw std::invalid_argument("signature entry out of range [0, m)");

    // 2. Offsets (prefix sum) + reset counters into scatter cursors.
    offsets_.assign(m + 1, 0);
    for (uint32_t j = 0; j < m; ++j)
      offsets_[j + 1] = offsets_[j] + cnt[j].load(std::memory_order_relaxed);
    for (uint32_t j = 0; j < m; ++j) cnt[j].store(offsets_[j], std::memory_order_relaxed);

    // 3. Scatter packed postings: key = rank<<32 | id (sortable as uint64).
    std::vector<uint64_t> tmp(offsets_[m]);
    parallel_for(n_, n_threads, [&](uint64_t b, uint64_t e) {
      for (uint64_t o = b; o < e; ++o) {
        const uint32_t kb = kb_of(o);
        for (uint32_t r = 0; r < kb; ++r) {
          uint32_t s = signatures[o * k_b_ + r];
          uint64_t pos = cnt[s].fetch_add(1, std::memory_order_relaxed);
          tmp[pos] = (uint64_t(r) << 32) | uint64_t(o);
        }
      }
    });

    // 4. Sort each list by (rank, id) → deterministic regardless of interleaving.
    parallel_for(m_, n_threads, [&](uint64_t b, uint64_t e) {
      for (uint64_t j = b; j < e; ++j)
        std::sort(tmp.begin() + offsets_[j], tmp.begin() + offsets_[j + 1]);
    });

    // 5. Apply cap (keep closest = lowest rank) and unpack into final CSR.
    std::vector<uint64_t> final_off(m + 1, 0);
    for (uint32_t j = 0; j < m; ++j) {
      uint64_t len = offsets_[j + 1] - offsets_[j];
      if (cap) len = std::min<uint64_t>(len, cap);
      final_off[j + 1] = final_off[j] + len;
    }
    ids_.resize(final_off[m]);
    ranks_.resize(final_off[m]);
    parallel_for(m_, n_threads, [&](uint64_t b, uint64_t e) {
      for (uint64_t j = b; j < e; ++j) {
        uint64_t len = final_off[j + 1] - final_off[j];
        for (uint64_t i = 0; i < len; ++i) {
          uint64_t p = tmp[offsets_[j] + i];
          ids_[final_off[j] + i] = uint32_t(p & 0xffffffffu);
          ranks_[final_off[j] + i] = uint8_t(p >> 32);
        }
      }
    });
    offsets_ = std::move(final_off);
  }

  // Merge the posting lists of the query's k_s terms; return the top_c
  // candidates by accumulated vote (ties: smaller id first). No distance
  // evaluations happen here — this is counting/weighted counting.
  void merge(const uint32_t* terms, uint32_t k_s, uint32_t top_c, Scoring scoring,
             std::vector<uint32_t>& out_ids, std::vector<float>& out_scores) const {
    out_ids.clear();
    out_scores.clear();
    uint64_t total = 0;
    for (uint32_t t = 0; t < k_s; ++t) {
      if (terms[t] >= m_) throw std::invalid_argument("query term out of range [0, m)");
      total += offsets_[terms[t] + 1] - offsets_[terms[t]];
    }
    // Gather + sort + run-length: cache-friendly, deterministic, O(total) memory
    // (~k_s·rho postings) instead of an O(n) scoreboard. Each posting is packed
    // as (id << 32 | weight bits): sorting the packed word groups by id and
    // fixes a deterministic accumulation order for the weights.
    std::vector<uint64_t> buf;
    buf.reserve(total);
    for (uint32_t t = 0; t < k_s; ++t) {
      uint64_t len = offsets_[terms[t] + 1] - offsets_[terms[t]];
      float w = 1.0f;
      if (scoring == Scoring::Idf && len > 0)
        w = float(std::log1p(double(n_) / double(len)));
      uint32_t wb;
      std::memcpy(&wb, &w, sizeof wb);
      for (uint64_t i = offsets_[terms[t]]; i < offsets_[terms[t] + 1]; ++i)
        buf.push_back((uint64_t(idsp()[i]) << 32) | wb);
    }
    std::sort(buf.begin(), buf.end());
    std::vector<std::pair<float, uint32_t>> cand;  // (score, id)
    for (uint64_t i = 0; i < buf.size();) {
      uint32_t id = uint32_t(buf[i] >> 32);
      float s = 0.f;
      uint64_t j = i;
      for (; j < buf.size() && uint32_t(buf[j] >> 32) == id; ++j) {
        float w;
        uint32_t wb = uint32_t(buf[j] & 0xffffffffu);
        std::memcpy(&w, &wb, sizeof w);
        s += w;
      }
      cand.emplace_back(s, id);
      i = j;
    }
    uint32_t c = std::min<uint64_t>(top_c, cand.size());
    std::partial_sort(cand.begin(), cand.begin() + c, cand.end(),
                      [](const auto& a, const auto& b) {
                        return a.first != b.first ? a.first > b.first : a.second < b.second;
                      });
    out_ids.reserve(c);
    out_scores.reserve(c);
    for (uint32_t i = 0; i < c; ++i) {
      out_ids.push_back(cand[i].second);
      out_scores.push_back(cand[i].first);
    }
  }

  // Batch scoreboard merge — the QPS path. One dense score array per thread
  // (n floats; fine to ~10^8-10^9 in RAM, revisit for larger), reset via the
  // touched list. Exact same scores as merge(); WAND-style skipping does not
  // apply here (uniform within-list weights + huge top_c => no prunable bound);
  // a TA-style admission cutoff is the future refinement if selection dominates.
  // Deterministic: accumulation order is the term order, ties broken by id.
  // max_rank: scan only postings with rank < max_rank (0 = all). Lists are
  // rank-sorted, so this is an early break — a query-time cost knob, unlike
  // build-time capping (which destroys postings and recall).
  // obj_weight: optional per-object multiplier (company-hubness normalizer);
  // nullptr = 1.0 everywhere.
  // qdist (optional): nq x k_s true-L2 d(q, s) per query term. When given and
  // distances are attached, out_lb receives a safe per-candidate lower bound
  // on d(q, o) (max over shared terms of the outward-rounded triangle bound),
  // aligned with out_flat. Verification can then skip candidates whose LB
  // already exceeds the current k-th distance — provably no recall change.
  void batch_merge(const uint32_t* terms, uint32_t nq, uint32_t k_s,
                   uint32_t top_c, Scoring scoring, unsigned n_threads,
                   std::vector<uint32_t>& out_flat,
                   std::vector<uint64_t>& out_off,
                   uint32_t max_rank = 0,
                   const float* obj_weight = nullptr,
                   const float* qdist = nullptr,
                   std::vector<float>* out_lb = nullptr,
                   std::vector<float>* out_ub = nullptr) const {
    const bool bounds = qdist && has_distances() && out_lb;
    std::vector<std::vector<uint32_t>> per_q(nq);
    std::vector<std::vector<float>> per_q_lb(bounds ? nq : 0);
    std::vector<std::vector<float>> per_q_ub(bounds && out_ub ? nq : 0);
    parallel_for(nq, n_threads, [&](uint64_t qb, uint64_t qe) {
      std::vector<float> score(n_, 0.f);
      std::vector<float> lb(bounds ? n_ : 0, 0.f);
      std::vector<float> ub(bounds && out_ub ? n_ : 0, 0.f);
      std::vector<uint32_t> touched;
      std::vector<std::pair<float, uint32_t>> cand;
      for (uint64_t qi = qb; qi < qe; ++qi) {
        touched.clear();
        for (uint32_t t = 0; t < k_s; ++t) {
          uint32_t s = terms[qi * k_s + t];
          if (s >= m_) throw std::invalid_argument("query term out of range");
          uint64_t b = offsets_[s], e = offsets_[s + 1];
          float w_idf = 1.0f;
          if ((scoring == Scoring::Idf || scoring == Scoring::RankIdf) && e > b)
            w_idf = float(std::log1p(double(n_) / double(e - b)));
          bool rank_mode = scoring == Scoring::Rank || scoring == Scoring::RankIdf;
          bool soft_mode = scoring == Scoring::RankSoft;
          if (soft_mode && e > b)
            w_idf = float(std::log1p(double(n_) / double(e - b)));
          for (uint64_t i = b; i < e; ++i) {
            uint8_t r_o = ranksp()[i];
            if (max_rank && r_o >= max_rank) break;  // rank-sorted: safe early exit
            if (i + 16 < e) __builtin_prefetch(&score[idsp()[i + 16]], 1, 1);
            float w = w_idf;
            if (rank_mode) w *= 1.0f / (1.0f + float(t) + float(r_o));
            if (soft_mode) w *= 16.0f / (16.0f + float(t) + float(r_o));
            uint32_t id = idsp()[i];
            if (score[id] == 0.f) {
              touched.push_back(id);
              if (bounds) lb[id] = 0.f;
              if (bounds && out_ub)
                ub[id] = std::numeric_limits<float>::max();
            }
            score[id] += w;
            if (bounds) {
              float dq = qdist[qi * k_s + t];
              float b_lo = lo_tab_[qdp()[i]], b_hi = hi_tab_[qdp()[i]];
              float l = dq - b_hi;               // d(q,o) >= d(q,s) - d(s,o)_hi
              float l2 = b_lo - dq;              // d(q,o) >= d(s,o)_lo - d(q,s)
              if (l2 > l) l = l2;
              if (l > lb[id]) lb[id] = l;
              if (out_ub) {
                float u = dq + b_hi;
                if (u < ub[id]) ub[id] = u;
              }
            }
          }
        }
        cand.clear();
        cand.reserve(touched.size());
        for (uint32_t id : touched)
          cand.emplace_back(obj_weight ? score[id] * obj_weight[id] : score[id],
                            id);
        uint32_t c = std::min<uint64_t>(top_c, cand.size());
        std::partial_sort(cand.begin(), cand.begin() + c, cand.end(),
                          [](const auto& a, const auto& b) {
                            return a.first != b.first ? a.first > b.first
                                                     : a.second < b.second;
                          });
        auto& out = per_q[qi];
        out.reserve(c);
        for (uint32_t i = 0; i < c; ++i) out.push_back(cand[i].second);
        if (bounds) {
          auto& olb = per_q_lb[qi];
          olb.reserve(c);
          for (uint32_t i = 0; i < c; ++i) olb.push_back(lb[cand[i].second]);
          if (out_ub) {
            auto& oub = per_q_ub[qi];
            oub.reserve(c);
            for (uint32_t i = 0; i < c; ++i) oub.push_back(ub[cand[i].second]);
          }
        }
        for (uint32_t id : touched) score[id] = 0.f;
      }
    });
    out_off.assign(nq + 1, 0);
    for (uint32_t qi = 0; qi < nq; ++qi)
      out_off[qi + 1] = out_off[qi] + per_q[qi].size();
    out_flat.clear();
    out_flat.reserve(out_off[nq]);
    for (auto& v : per_q) out_flat.insert(out_flat.end(), v.begin(), v.end());
    if (bounds) {
      out_lb->clear();
      out_lb->reserve(out_off[nq]);
      for (auto& v : per_q_lb) out_lb->insert(out_lb->end(), v.begin(), v.end());
      if (out_ub) {
        out_ub->clear();
        out_ub->reserve(out_off[nq]);
        for (auto& v : per_q_ub) out_ub->insert(out_ub->end(), v.begin(), v.end());
      }
    }
  }

  // Attach true-L2 signature distances d(o, s) and quantize to
  // 1 byte/posting (log bins). Bin edges are decoded outward (lo for LB, hi
  // for UB) so triangle bounds derived from them are always safe.
  // sig_d: n x k_b true (not squared) L2 distances, row o = distances to the
  // terms of o's signature in rank order — exactly the inner search output.
  void attach_distances(const float* sig_d) {
    float lo = std::numeric_limits<float>::max(), hi = 0.f;
    for (uint64_t i = 0; i < n_ * k_b_; ++i) {
      float d = sig_d[i];
      if (d > 0.f && d < lo) lo = d;
      if (d > hi) hi = d;
    }
    if (hi <= 0.f) throw std::invalid_argument("all signature distances are zero");
    qlo_ = lo * 0.5f;
    qstep_ = std::log(hi / qlo_) / 254.0;  // bins 1..254 log-spaced; 0 = zero-dist
    for (int b = 0; b < 256; ++b) {
      lo_tab_[b] = b == 0 ? 0.f : float(qlo_ * std::exp(qstep_ * (b - 1)));
      hi_tab_[b] = b == 0 ? 0.f : float(qlo_ * std::exp(qstep_ * b));
    }
    hi_tab_[255] = std::numeric_limits<float>::max();  // overflow bin: no UB claim
    qd_.resize(ids_.size());
    parallel_for(m_, 0, [&](uint64_t bb, uint64_t ee) {
      for (uint64_t j = bb; j < ee; ++j)
        for (uint64_t i = offsets_[j]; i < offsets_[j + 1]; ++i) {
          float d = sig_d[uint64_t(ids_[i]) * k_b_ + ranks_[i]];
          uint8_t bin = 0;
          if (d > 0.f) {
            double x = std::log(double(d) / qlo_) / qstep_ + 1.0;
            bin = uint8_t(std::min(255.0, std::max(1.0, std::ceil(x))));
            while (bin > 1 && lo_tab_[bin - 1] * 1.0000001f >= d) --bin;  // safety
            while (hi_tab_[bin] < d) ++bin;                               // safety
          }
          qd_[i] = bin;
        }
    });
  }
  bool has_distances() const { return qdv_ != nullptr || !qd_.empty(); }

  // External (low-memory) build. Signatures are streamed from a
  // raw file (n x k_b uint32, row-major); postings pass through B term-range
  // bucket files on disk; each bucket is counting-sorted in RAM and written
  // sequentially into the final arrays. Peak RAM: one bucket (~bucket_bytes)
  // + the offsets array. Output is BIT-IDENTICAL to build(): same (rank, id)
  // order, same cap rule.
  // out_path (factory mode): stream the final index straight to a save()-
  // compatible file instead of materializing ids_/ranks_ in RAM. Hard RAM
  // floor becomes one bucket + offsets, independent of n. The object itself
  // stays empty; load(out_path) afterwards if serving is wanted here.
  // depth_path (optional): raw n x uint8 file of per-object posting prefixes,
  // the streamed twin of build()'s `depth` (same semantics, same output);
  // the factory reads it alongside the signatures in the same two passes.
  void build_external(const std::string& sig_path, uint64_t n, uint32_t k_b,
                      uint32_t m, const std::string& tmp_dir, uint32_t cap = 0,
                      uint64_t bucket_bytes = 1ull << 30,
                      uint64_t skip_bytes = 0,
                      const std::string& out_path = "",
                      const std::string& depth_path = "") {
    reset_map();
    if (k_b == 0 || k_b > 256) throw std::invalid_argument("k_b must be in [1,256]");
    n_ = n; k_b_ = k_b; m_ = m;
    FILE* sf = std::fopen(sig_path.c_str(), "rb");
    if (!sf) throw std::runtime_error("cannot open signatures: " + sig_path);
    std::fseek(sf, long(skip_bytes), SEEK_SET);
    FILE* df = nullptr;
    if (!depth_path.empty()) {
      df = std::fopen(depth_path.c_str(), "rb");
      if (!df) throw std::runtime_error("cannot open depth file: " + depth_path);
    }
    const uint64_t CHUNK = 1 << 20;  // rows per read
    std::vector<uint32_t> buf(CHUNK * k_b);
    std::vector<uint8_t> dbuf(df ? CHUNK : 0);
    auto read_depth = [&](uint64_t rows, const char* pass) {
      if (df && std::fread(dbuf.data(), 1, rows, df) != rows)
        throw std::runtime_error(std::string("short read in depth file (") + pass + ")");
    };
    auto kb_of = [&](uint64_t r) -> uint32_t {
      return df ? std::min<uint32_t>(dbuf[r], k_b_) : k_b_;
    };
    // pass 1: count list lengths
    std::vector<uint64_t> counts(m, 0);
    uint64_t done = 0;
    while (done < n) {
      uint64_t rows = std::min(CHUNK, n - done);
      if (std::fread(buf.data(), 4, rows * k_b, sf) != rows * k_b)
        throw std::runtime_error("short read in signatures (pass 1)");
      read_depth(rows, "pass 1");
      for (uint64_t r = 0; r < rows; ++r) {
        const uint32_t kb = kb_of(r);
        for (uint32_t k = 0; k < kb; ++k) {
          uint32_t s = buf[r * k_b + k];
          if (s >= m_) throw std::invalid_argument("signature entry out of range");
          ++counts[s];
        }
      }
      done += rows;
    }
    offsets_.assign(m + 1, 0);
    for (uint32_t j = 0; j < m; ++j) offsets_[j + 1] = offsets_[j] + counts[j];
    // bucket layout: contiguous term ranges of ~bucket_bytes of packed postings
    const uint64_t per = bucket_bytes / 16;  // packed posting = 16B in bucket
    std::vector<uint32_t> bstart{0};
    {
      uint64_t acc = 0;
      for (uint32_t j = 0; j < m; ++j) {
        acc += counts[j];
        if (acc >= per) { bstart.push_back(j + 1); acc = 0; }
      }
      if (bstart.back() != m) bstart.push_back(m);
    }
    uint32_t B = uint32_t(bstart.size() - 1);
    // pass 2: append packed (term, rank<<32|id) to bucket files
    std::vector<FILE*> bf(B);
    std::vector<std::vector<uint64_t>> wbuf(B);  // small per-bucket write buffers
    for (uint32_t b = 0; b < B; ++b) {
      bf[b] = std::fopen((tmp_dir + "/misi_bucket_" + std::to_string(b)).c_str(), "wb");
      if (!bf[b]) throw std::runtime_error("cannot open bucket file");
      wbuf[b].reserve(8192);
    }
    std::vector<uint32_t> term2b(m);
    for (uint32_t b = 0; b < B; ++b)
      for (uint32_t j = bstart[b]; j < bstart[b + 1]; ++j) term2b[j] = b;
    std::fseek(sf, long(skip_bytes), SEEK_SET);
    if (df) std::rewind(df);
    done = 0;
    auto flushb = [&](uint32_t b) {
      if (!wbuf[b].empty()) {
        std::fwrite(wbuf[b].data(), 8, wbuf[b].size(), bf[b]);
        wbuf[b].clear();
      }
    };
    while (done < n) {
      uint64_t rows = std::min(CHUNK, n - done);
      if (std::fread(buf.data(), 4, rows * k_b, sf) != rows * k_b)
        throw std::runtime_error("short read in signatures (pass 2)");
      read_depth(rows, "pass 2");
      for (uint64_t r = 0; r < rows; ++r) {
        uint64_t o = done + r;
        const uint32_t kb = kb_of(r);
        for (uint32_t k = 0; k < kb; ++k) {
          uint32_t s = buf[r * k_b + k];
          uint32_t b = term2b[s];
          wbuf[b].push_back(uint64_t(s));
          wbuf[b].push_back((uint64_t(k) << 32) | o);
          if (wbuf[b].size() >= 8192) flushb(b);
        }
      }
      done += rows;
    }
    std::fclose(sf);
    if (df) std::fclose(df);
    for (uint32_t b = 0; b < B; ++b) { flushb(b); std::fclose(bf[b]); }
    // final lengths (with cap) -> final offsets
    std::vector<uint64_t> final_off(m + 1, 0);
    for (uint32_t j = 0; j < m; ++j) {
      uint64_t len = counts[j];
      if (cap) len = std::min<uint64_t>(len, cap);
      final_off[j + 1] = final_off[j] + len;
    }
    const bool factory = !out_path.empty();
    FILE* of = nullptr;
    uint64_t ids_base = 0, ranks_base = 0;
    if (factory) {
      of = std::fopen(out_path.c_str(), "wb");
      if (!of) throw std::runtime_error("cannot open out_path: " + out_path);
      const uint64_t magic = 0x4D495349464C4531ull, has_qd = 0;
      std::fwrite(&magic, 8, 1, of);
      std::fwrite(&n_, 8, 1, of);
      std::fwrite(&k_b_, 4, 1, of);
      std::fwrite(&m_, 4, 1, of);
      std::fwrite(&has_qd, 8, 1, of);
      std::fwrite(final_off.data(), 8, m + 1, of);
      ids_base = 32 + uint64_t(m + 1) * 8;
      ranks_base = ids_base + final_off[m] * 4;
      // pre-size the file
      std::fseek(of, long(ranks_base + final_off[m] - 1), SEEK_SET);
      std::fputc(0, of);
    } else {
      ids_.resize(final_off[m]);
      ranks_.resize(final_off[m]);
    }
    std::vector<uint32_t> out_ids_buf;
    std::vector<uint8_t> out_rk_buf;
    // pass 3: per bucket, counting-scatter + per-list sort + cap + emit
    for (uint32_t b = 0; b < B; ++b) {
      std::string bp = tmp_dir + "/misi_bucket_" + std::to_string(b);
      FILE* f = std::fopen(bp.c_str(), "rb");
      std::fseek(f, 0, SEEK_END);
      uint64_t np2 = uint64_t(std::ftell(f)) / 16;
      std::rewind(f);
      std::vector<uint64_t> raw(np2 * 2);
      if (std::fread(raw.data(), 8, np2 * 2, f) != np2 * 2)
        throw std::runtime_error("short read in bucket");
      std::fclose(f);
      std::remove(bp.c_str());
      uint32_t t0 = bstart[b], t1 = bstart[b + 1];
      std::vector<uint64_t> cur(t1 - t0);
      uint64_t base = offsets_[t0];
      for (uint32_t j = t0; j < t1; ++j) cur[j - t0] = offsets_[j] - base;
      std::vector<uint64_t> packed(np2);
      {
        std::vector<uint64_t> c2(cur);
        for (uint64_t i = 0; i < np2; ++i) {
          uint32_t s = uint32_t(raw[2 * i]);
          packed[c2[s - t0]++] = raw[2 * i + 1];
        }
      }
      if (factory) { out_ids_buf.clear(); out_rk_buf.clear(); }
      for (uint32_t j = t0; j < t1; ++j) {
        uint64_t lb = offsets_[j] - base, le = offsets_[j + 1] - base;
        std::sort(packed.begin() + lb, packed.begin() + le);
        uint64_t len = le - lb;
        if (cap) len = std::min<uint64_t>(len, cap);
        uint64_t fo = final_off[j];
        for (uint64_t i = 0; i < len; ++i) {
          uint64_t p = packed[lb + i];
          if (factory) {
            out_ids_buf.push_back(uint32_t(p & 0xffffffffu));
            out_rk_buf.push_back(uint8_t(p >> 32));
          } else {
            ids_[fo + i] = uint32_t(p & 0xffffffffu);
            ranks_[fo + i] = uint8_t(p >> 32);
          }
        }
      }
      if (factory) {
        uint64_t seg = final_off[t0];
        std::fseek(of, long(ids_base + seg * 4), SEEK_SET);
        std::fwrite(out_ids_buf.data(), 4, out_ids_buf.size(), of);
        std::fseek(of, long(ranks_base + seg), SEEK_SET);
        std::fwrite(out_rk_buf.data(), 1, out_rk_buf.size(), of);
      }
    }
    if (factory) {
      std::fclose(of);
      n_ = 0; k_b_ = 0; m_ = 0;   // object intentionally left empty
      offsets_.clear();
    } else {
      offsets_ = std::move(final_off);
    }
  }

  // Stratified counting with truncated IDs. Level 1
  // accumulates per-list (block = id >> shift, multiplicity) runs into a
  // dense 2^b counter array (L1/L2-resident); block counts are deterministic
  // upper bounds on any member's score, so thresholding admits no false
  // dismissals. Level 2 decodes only surviving blocks: fine lists are
  // re-sorted by id, so each (list, block) is a contiguous segment addressed
  // by the coarse entry itself — the coarse list IS the collision-decode
  // index. Hub lists cost at most 2^b in level 1 regardless of length.
  void build_strata(unsigned bits) {
    strat_bits_ = bits;
    unsigned idbits = 1;                     // bits needed for ids in [0, n)
    while ((uint64_t(1) << idbits) < n_) ++idbits;
    strat_shift_ = idbits > bits ? idbits - bits : 0;
    if (strat_shift_ > 16)
      throw std::invalid_argument("remainder exceeds 16 bits; increase bits");
    const unsigned shift = strat_shift_;
    const uint32_t nb = uint32_t(((n_ - 1) >> shift) + 1);
    fine_q_.resize(ids_.size());             // quotiented: 2B remainders
    coarse_off_.assign(m_ + 1, 0);
    // per list: sort ids, emit (block, count, fine_offset) runs
    std::vector<uint64_t> tmp_cnt(m_, 0);
    parallel_for(m_, 0, [&](uint64_t b0, uint64_t e0) {
      std::vector<uint32_t> buf;
      for (uint64_t j = b0; j < e0; ++j) {
        uint64_t lb = offsets_[j], le = offsets_[j + 1];
        buf.assign(idsp() + lb, idsp() + le);
        std::sort(buf.begin(), buf.end());
        uint64_t runs = 0;
        for (uint64_t i = 0; i < buf.size();) {
          uint32_t blk = buf[i] >> shift;
          uint64_t k = i;
          while (k < buf.size() && (buf[k] >> shift) == blk) ++k;
          ++runs;
          i = k;
        }
        for (uint64_t i = 0; i < buf.size(); ++i)   // store remainders only
          fine_q_[lb + i] = uint16_t(buf[i] & ((1u << shift) - 1));
        tmp_cnt[j] = runs;
      }
    });
    for (uint32_t j = 0; j < m_; ++j)
      coarse_off_[j + 1] = coarse_off_[j] + tmp_cnt[j];
    coarse_blk_.resize(coarse_off_[m_]);
    coarse_cnt_.resize(coarse_off_[m_]);
    coarse_pos_.resize(coarse_off_[m_]);
    parallel_for(m_, 0, [&](uint64_t b0, uint64_t e0) {
      std::vector<uint32_t> buf;
      for (uint64_t j = b0; j < e0; ++j) {
        uint64_t lb = offsets_[j], le = offsets_[j + 1];
        buf.assign(idsp() + lb, idsp() + le);
        std::sort(buf.begin(), buf.end());
        uint64_t w = coarse_off_[j];
        for (uint64_t i = 0; i < buf.size();) {
          uint32_t blk = buf[i] >> shift;
          uint64_t k = i;
          while (k < buf.size() && (buf[k] >> shift) == blk) ++k;
          coarse_blk_[w] = blk;
          coarse_cnt_[w] = uint16_t(std::min<uint64_t>(k - i, 65535));
          coarse_pos_[w] = uint32_t(i);
          ++w;
          i = k;
        }
      }
    });
    (void)nb;
  }

  // Stratified merge: level-1 coarse accumulate + block selection with slack,
  // level-2 exact fine counting inside surviving blocks only.
  void batch_merge_strat(const uint32_t* terms, uint32_t nq, uint32_t k_s,
                         uint32_t top_c, Scoring scoring, unsigned n_threads,
                         std::vector<uint32_t>& out_flat,
                         std::vector<uint64_t>& out_off,
                         uint32_t slack = 4) const {
    if (strat_bits_ == 0) throw std::runtime_error("call build_strata first");
    if (scoring != Scoring::Count && scoring != Scoring::Idf)
      throw std::invalid_argument("strat merge supports count/idf");
    const unsigned shift = strat_shift_;
    const uint32_t nb = uint32_t(((n_ - 1) >> shift) + 1);
    std::vector<std::vector<uint32_t>> per_q(nq);
    parallel_for(nq, n_threads, [&](uint64_t qb, uint64_t qe) {
      std::vector<float> acc(nb);
      std::vector<float> wlist;
      std::vector<std::pair<float, uint32_t>> blocks;
      std::vector<float> local;
      std::vector<std::pair<float, uint32_t>> cand;
      for (uint64_t qi = qb; qi < qe; ++qi) {
        const uint32_t* qt = terms + qi * k_s;
        wlist.assign(k_s, 1.0f);
        for (uint32_t t = 0; t < k_s; ++t) {
          uint32_t s = qt[t];
          if (s >= m_) throw std::invalid_argument("term out of range");
          uint64_t len = offsets_[s + 1] - offsets_[s];
          if (scoring == Scoring::Idf && len > 0)
            wlist[t] = float(std::log1p(double(n_) / double(len)));
        }
        // level 1: coarse accumulate (dense, cache-resident)
        std::fill(acc.begin(), acc.end(), 0.f);
        for (uint32_t t = 0; t < k_s; ++t) {
          uint32_t s = qt[t];
          float w = wlist[t];
          for (uint64_t i = coarse_off_[s]; i < coarse_off_[s + 1]; ++i)
            acc[coarse_blk_[i]] += w * float(coarse_cnt_[i]);
        }
        // block selection: branch-and-bound (author's no-false-dismissal
        // construction). Blocks in descending coarse order; coarse is an
        // upper bound on any member's score, so once the running top_c-th
        // FINE score >= the next block's coarse bound, no remaining block
        // can contribute — exact stop. (slack retained as a hard cap.)
        blocks.clear();
        for (uint32_t bkt = 0; bkt < nb; ++bkt)
          if (acc[bkt] > 0.f) blocks.emplace_back(acc[bkt], bkt);
        std::sort(blocks.begin(), blocks.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
        // level 2: fine counting inside surviving blocks
        const uint32_t bsz = uint32_t(uint64_t(1) << shift);
        local.assign(bsz, 0.f);
        cand.clear();
        std::vector<float> topheap;          // min-heap of best top_c fine scores
        (void)slack;                          // B&B is exact; no budget cap
        uint64_t spent = 0;
        for (auto& [score_b, bkt] : blocks) {
          if (topheap.size() >= top_c && score_b < topheap.front()) break;
          const uint32_t base = bkt << shift;
          for (uint32_t t = 0; t < k_s; ++t) {
            uint32_t s = qt[t];
            // locate this block's segment via the coarse index
            uint64_t cb = coarse_off_[s], ce = coarse_off_[s + 1];
            const uint32_t* cbeg = coarse_blk_.data() + cb;
            const uint32_t* cend = coarse_blk_.data() + ce;
            const uint32_t* hit = std::lower_bound(cbeg, cend, bkt);
            if (hit == cend || *hit != bkt) continue;
            uint64_t idx = cb + uint64_t(hit - cbeg);
            uint64_t fb = offsets_[s] + coarse_pos_[idx];
            uint64_t fe = (idx + 1 < ce) ? offsets_[s] + coarse_pos_[idx + 1]
                                         : offsets_[s + 1];
            float w = wlist[t];
            for (uint64_t i = fb; i < fe; ++i) {
              local[fine_q_[i]] += w;         // remainder IS the local index
              ++spent;
            }
          }
          for (uint32_t l = 0; l < bsz; ++l)
            if (local[l] > 0.f) {
              float sc = local[l];
              cand.emplace_back(sc, base + l);
              local[l] = 0.f;
              if (topheap.size() < top_c) {
                topheap.push_back(sc);
                std::push_heap(topheap.begin(), topheap.end(), std::greater<float>());
              } else if (sc > topheap.front()) {
                std::pop_heap(topheap.begin(), topheap.end(), std::greater<float>());
                topheap.back() = sc;
                std::push_heap(topheap.begin(), topheap.end(), std::greater<float>());
              }
            }
        }
        uint32_t c = std::min<uint64_t>(top_c, cand.size());
        std::partial_sort(cand.begin(), cand.begin() + c, cand.end(),
                          [](const auto& a, const auto& b) {
                            return a.first != b.first ? a.first > b.first
                                                     : a.second < b.second;
                          });
        auto& out = per_q[qi];
        out.reserve(c);
        for (uint32_t i = 0; i < c; ++i) out.push_back(cand[i].second);
      }
    });
    out_off.assign(nq + 1, 0);
    for (uint32_t qi = 0; qi < nq; ++qi)
      out_off[qi + 1] = out_off[qi] + per_q[qi].size();
    out_flat.clear();
    out_flat.reserve(out_off[nq]);
    for (auto& v : per_q) out_flat.insert(out_flat.end(), v.begin(), v.end());
  }

  // Radix-partitioned counting union. Gather the (id, weight)
  // stream once (sequential reads), partition by id high bits into buckets,
  // count each bucket against a reused L2-resident scoreboard slice. Same
  // multiset-union-with-multiplicity semantics and output as batch_merge;
  // transient state is O(k_s*rho) + one slice --- no O(n) array, which the
  // SSD-resident deployment requires. count/idf scoring.
  void batch_merge_radix(const uint32_t* terms, uint32_t nq, uint32_t k_s,
                         uint32_t top_c, Scoring scoring, unsigned n_threads,
                         std::vector<uint32_t>& out_flat,
                         std::vector<uint64_t>& out_off,
                         uint32_t max_rank = 0) const {
    if (scoring != Scoring::Count && scoring != Scoring::Idf)
      throw std::invalid_argument("batch_merge_radix supports count/idf");
    // bucket shift: slice of ~2^18 entries (1 MB of floats) or fewer
    unsigned shift = 0;
    while ((uint64_t(1) << (shift + 18)) < n_) ++shift;
    const uint32_t nbuck = uint32_t((n_ >> shift) ? ((n_ - 1) >> shift) + 1 : 1);
    const uint32_t slice = uint32_t(uint64_t(1) << shift);
    std::vector<std::vector<uint32_t>> per_q(nq);
    parallel_for(nq, n_threads, [&](uint64_t qb, uint64_t qe) {
      std::vector<uint64_t> buf;                    // packed (id << 32 | w bits)
      std::vector<uint32_t> bcount(nbuck + 1);
      std::vector<uint64_t> part;                   // bucket-partitioned copy
      std::vector<float> sb(slice, 0.f);            // reused L2-resident slice
      std::vector<uint32_t> touched;
      std::vector<std::pair<float, uint32_t>> cand;
      for (uint64_t qi = qb; qi < qe; ++qi) {
        const uint32_t* qt = terms + qi * k_s;
        buf.clear();
        for (uint32_t t = 0; t < k_s; ++t) {
          uint32_t s = qt[t];
          if (s >= m_) throw std::invalid_argument("query term out of range");
          uint64_t b = offsets_[s], e = offsets_[s + 1];
          float w = 1.0f;
          if (scoring == Scoring::Idf && e > b)
            w = float(std::log1p(double(n_) / double(e - b)));
          uint32_t wb;
          std::memcpy(&wb, &w, sizeof wb);
          for (uint64_t i = b; i < e; ++i) {
            if (max_rank && ranksp()[i] >= max_rank) break;
            buf.push_back((uint64_t(idsp()[i]) << 32) | wb);
          }
        }
        // partition by bucket (single counting pass + scatter)
        std::fill(bcount.begin(), bcount.end(), 0);
        for (uint64_t p : buf) ++bcount[(uint32_t(p >> 32) >> shift) + 1];
        for (uint32_t bkt = 0; bkt < nbuck; ++bkt) bcount[bkt + 1] += bcount[bkt];
        part.resize(buf.size());
        {
          std::vector<uint32_t> cur(bcount.begin(), bcount.end() - 1);
          for (uint64_t p : buf) part[cur[uint32_t(p >> 32) >> shift]++] = p;
        }
        // count each bucket against the slice scoreboard
        cand.clear();
        for (uint32_t bkt = 0; bkt < nbuck; ++bkt) {
          touched.clear();
          const uint32_t base = bkt << shift;
          for (uint32_t i = bcount[bkt]; i < bcount[bkt + 1]; ++i) {
            uint64_t p = part[i];
            uint32_t local = uint32_t(p >> 32) - base;
            float w;
            uint32_t wb = uint32_t(p & 0xffffffffu);
            std::memcpy(&w, &wb, sizeof w);
            if (sb[local] == 0.f) touched.push_back(local);
            sb[local] += w;
          }
          for (uint32_t local : touched) {
            cand.emplace_back(sb[local], base + local);
            sb[local] = 0.f;
          }
        }
        uint32_t c = std::min<uint64_t>(top_c, cand.size());
        std::partial_sort(cand.begin(), cand.begin() + c, cand.end(),
                          [](const auto& a, const auto& b) {
                            return a.first != b.first ? a.first > b.first
                                                     : a.second < b.second;
                          });
        auto& out = per_q[qi];
        out.reserve(c);
        for (uint32_t i = 0; i < c; ++i) out.push_back(cand[i].second);
      }
    });
    out_off.assign(nq + 1, 0);
    for (uint32_t qi = 0; qi < nq; ++qi)
      out_off[qi + 1] = out_off[qi] + per_q[qi].size();
    out_flat.clear();
    out_flat.reserve(out_off[nq]);
    for (auto& v : per_q) out_flat.insert(out_flat.end(), v.begin(), v.end());
  }

  // Sketch accumulator. Phase 1: two-row
  // count-min over hashed ids --- 2 x 2^18 float counters, L2-resident at ANY
  // n; bucket values upper-bound true scores, so thresholding admits no false
  // negatives (collisions cost extra exact work, never correctness). Phase 2:
  // survivors (estimate >= tau, deduped) are scored EXACTLY through their
  // forward signatures against an L1-resident term table, then top-C selected
  // with the standard (score desc, id) rule. tau targets ~slack*top_c
  // survivors via a sampled bucket-value quantile. No O(n) state anywhere ---
  // the CPU realization of the GPU kernel shape (per-query private sketch).
  void batch_merge_sketch(const uint32_t* terms, uint32_t nq, uint32_t k_s,
                          uint32_t top_c, Scoring scoring,
                          const uint32_t* sigs, unsigned n_threads,
                          std::vector<uint32_t>& out_flat,
                          std::vector<uint64_t>& out_off,
                          uint32_t max_rank = 0, uint32_t slack = 4) const {
    if (scoring != Scoring::Count && scoring != Scoring::Idf)
      throw std::invalid_argument("batch_merge_sketch supports count/idf");
    constexpr uint32_t LOGH = 18, H = 1u << LOGH;
    std::vector<std::vector<uint32_t>> per_q(nq);
    parallel_for(nq, n_threads, [&](uint64_t qb, uint64_t qe) {
      std::vector<float> sk1(H), sk2(H);
      std::vector<float> wlist;
      std::vector<uint32_t> sset;       // survivor open-addressing set
      std::vector<std::pair<float, uint32_t>> scored;
      uint32_t tcap = 4;
      while (tcap < 4 * k_s) tcap <<= 1;
      std::vector<uint32_t> tkey(tcap);
      std::vector<float> tval(tcap);
      auto h1 = [](uint32_t id) { return (id * 2654435761u) >> (32 - LOGH); };
      auto h2 = [](uint32_t id) { return (id * 0x9E3779B1u) >> (32 - LOGH); };
      for (uint64_t qi = qb; qi < qe; ++qi) {
        const uint32_t* qt = terms + qi * k_s;
        std::fill(sk1.begin(), sk1.end(), 0.f);
        std::fill(sk2.begin(), sk2.end(), 0.f);
        // per-list weights + term table for the exact phase
        std::fill(tkey.begin(), tkey.end(), uint32_t(-1));
        wlist.assign(k_s, 1.0f);
        for (uint32_t t = 0; t < k_s; ++t) {
          uint32_t s = qt[t];
          if (s >= m_) throw std::invalid_argument("query term out of range");
          uint64_t len = offsets_[s + 1] - offsets_[s];
          if (scoring == Scoring::Idf && len > 0)
            wlist[t] = float(std::log1p(double(n_) / double(len)));
          uint32_t h = (s * 2654435761u) & (tcap - 1);
          while (tkey[h] != uint32_t(-1) && tkey[h] != s) h = (h + 1) & (tcap - 1);
          tkey[h] = s;
          tval[h] = wlist[t];
        }
        // phase 1: sketch accumulate (sequential posting stream, L2 counters)
        for (uint32_t t = 0; t < k_s; ++t) {
          uint32_t s = qt[t];
          float w = wlist[t];
          uint64_t b = offsets_[s], e = offsets_[s + 1];
          for (uint64_t i = b; i < e; ++i) {
            if (max_rank && ranksp()[i] >= max_rank) break;
            uint32_t id = idsp()[i];
            sk1[h1(id)] += w;
            sk2[h2(id)] += w;
          }
        }
        // threshold: sampled quantile of sk1 targeting ~slack*top_c buckets
        uint64_t target = uint64_t(slack) * top_c;
        float tau = 0.f;
        if (target < H) {
          std::vector<float> sample;
          sample.reserve(4096);
          uint32_t step = H / 4096;
          for (uint32_t i = 0; i < H; i += step) sample.push_back(sk1[i]);
          uint64_t keep = std::max<uint64_t>(1, target * sample.size() / H);
          if (keep < sample.size()) {
            std::nth_element(sample.begin(), sample.end() - keep, sample.end());
            tau = 0.8f * sample[sample.size() - keep];  // safety margin
          }
        }
        // phase 2a: survivor collection (second stream, dedup via open set).
        // Capacity from the actual posting count: distinct survivors can
        // never exceed it, so the probe loop always finds a slot even when
        // tau undershoots.
        uint64_t stream_total = 0;
        for (uint32_t t = 0; t < k_s; ++t)
          stream_total += offsets_[qt[t] + 1] - offsets_[qt[t]];
        uint32_t scap = 4;
        while (scap < 2 * (stream_total + 16)) scap <<= 1;
        sset.assign(scap, uint32_t(-1));
        scored.clear();
        for (uint32_t t = 0; t < k_s; ++t) {
          uint32_t s = qt[t];
          uint64_t b = offsets_[s], e = offsets_[s + 1];
          for (uint64_t i = b; i < e; ++i) {
            if (max_rank && ranksp()[i] >= max_rank) break;
            uint32_t id = idsp()[i];
            float est = std::min(sk1[h1(id)], sk2[h2(id)]);
            if (est < tau) continue;
            uint32_t h = (id * 2654435761u) & (scap - 1);
            while (sset[h] != uint32_t(-1) && sset[h] != id) h = (h + 1) & (scap - 1);
            if (sset[h] == uint32_t(-1)) {
              sset[h] = id;
              // phase 2b: exact score via forward signature
              const uint32_t* row = sigs + uint64_t(id) * k_b_;
              float sc = 0.f;
              for (uint32_t r = 0; r < k_b_; ++r) {
                uint32_t sr = row[r];
                uint32_t hh = (sr * 2654435761u) & (tcap - 1);
                while (tkey[hh] != uint32_t(-1)) {
                  if (tkey[hh] == sr) { sc += tval[hh]; break; }
                  hh = (hh + 1) & (tcap - 1);
                }
              }
              scored.emplace_back(sc, id);
            }
          }
        }
        uint32_t c = std::min<uint64_t>(top_c, scored.size());
        std::partial_sort(scored.begin(), scored.begin() + c, scored.end(),
                          [](const auto& a, const auto& b) {
                            return a.first != b.first ? a.first > b.first
                                                     : a.second < b.second;
                          });
        auto& out = per_q[qi];
        out.reserve(c);
        for (uint32_t i = 0; i < c; ++i) out.push_back(scored[i].second);
      }
    });
    out_off.assign(nq + 1, 0);
    for (uint32_t qi = 0; qi < nq; ++qi)
      out_off[qi + 1] = out_off[qi] + per_q[qi].size();
    out_flat.clear();
    out_flat.reserve(out_off[nq]);
    for (auto& v : per_q) out_flat.insert(out_flat.end(), v.begin(), v.end());
  }

  // Generate-and-score merge (DivideSkip/prefix-filtering family).
  // Candidates are generated from the R shortest (rarest, highest-idf) of the
  // query's terms only; each candidate's score is then computed EXACTLY by
  // streaming its forward signature against an L1-resident query-term weight
  // table. No n-sized scoreboard: the working set is the candidate set,
  // independent of n. Loss: candidates sharing only the k_s - R commonest
  // terms are never generated — their score is bounded by the sum of those
  // terms' (low, idf) weights.
  // gen_rank == 0: generate from the gen_r globally-rarest query terms, full
  // lists ("rare" mode — loses recall in dense regions, kept for the record).
  // gen_rank > 0: generate from the first gen_r terms in query-rank order,
  // reading only each list's rank-prefix (build rank < gen_rank): mutually-
  // near generation ("near" mode). Scoring is exact either way.
  void batch_merge_gen(const uint32_t* terms, uint32_t nq, uint32_t k_s,
                       uint32_t gen_r, uint32_t top_c, Scoring scoring,
                       const uint32_t* sigs /* n x k_b forward file */,
                       unsigned n_threads,
                       std::vector<uint32_t>& out_flat,
                       std::vector<uint64_t>& out_off,
                       uint32_t gen_rank = 0) const {
    if (scoring != Scoring::Count && scoring != Scoring::Idf)
      throw std::invalid_argument("batch_merge_gen supports count/idf");
    std::vector<std::vector<uint32_t>> per_q(nq);
    parallel_for(nq, n_threads, [&](uint64_t qb, uint64_t qe) {
      std::vector<uint32_t> order(k_s);
      std::vector<uint32_t> cand;
      std::vector<std::pair<float, uint32_t>> scored;
      // open-addressing term->weight table, sized to power of two >= 4*k_s
      uint32_t tcap = 4;
      while (tcap < 4 * k_s) tcap <<= 1;
      std::vector<uint32_t> tkey(tcap);
      std::vector<float> tval(tcap);
      // dedupe set for generated candidates (power-of-two open addressing)
      for (uint64_t qi = qb; qi < qe; ++qi) {
        const uint32_t* qt = terms + qi * k_s;
        // term weight table
        std::fill(tkey.begin(), tkey.end(), uint32_t(-1));
        for (uint32_t t = 0; t < k_s; ++t) {
          uint32_t s = qt[t];
          if (s >= m_) throw std::invalid_argument("query term out of range");
          uint64_t len = offsets_[s + 1] - offsets_[s];
          float w = 1.0f;
          if (scoring == Scoring::Idf && len > 0)
            w = float(std::log1p(double(n_) / double(len)));
          uint32_t h = (s * 2654435761u) & (tcap - 1);
          while (tkey[h] != uint32_t(-1) && tkey[h] != s) h = (h + 1) & (tcap - 1);
          tkey[h] = s;
          tval[h] = w;
        }
        // choose generating lists and their ranges
        uint32_t R = std::min(gen_r, k_s);
        for (uint32_t t = 0; t < k_s; ++t) order[t] = t;
        if (gen_rank == 0) {  // rare mode: gen_r globally-shortest lists, full
          std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            uint64_t la = offsets_[qt[a] + 1] - offsets_[qt[a]];
            uint64_t lb = offsets_[qt[b] + 1] - offsets_[qt[b]];
            return la != lb ? la < lb : a < b;
          });
        }  // near mode: identity order = query-rank order (inner search output)
        std::vector<std::pair<uint64_t, uint64_t>> ranges(R);
        uint64_t gen_total = 0;
        for (uint32_t t = 0; t < R; ++t) {
          uint32_t s = qt[order[t]];
          uint64_t b = offsets_[s], e = offsets_[s + 1];
          if (gen_rank > 0)  // rank-prefix: lists sorted by (rank, id)
            e = b + (std::upper_bound(ranksp() + b, ranksp() + e,
                                      uint8_t(gen_rank - 1)) -
                     (ranksp() + b));
          ranges[t] = {b, e};
          gen_total += e - b;
        }
        uint32_t ccap = 4;
        while (ccap < 2 * (gen_total + 1)) ccap <<= 1;
        std::vector<uint32_t> cset(ccap, uint32_t(-1));
        cand.clear();
        for (uint32_t t = 0; t < R; ++t) {
          for (uint64_t i = ranges[t].first; i < ranges[t].second; ++i) {
            uint32_t id = idsp()[i];
            uint32_t h = (id * 2654435761u) & (ccap - 1);
            while (cset[h] != uint32_t(-1) && cset[h] != id) h = (h + 1) & (ccap - 1);
            if (cset[h] == uint32_t(-1)) {
              cset[h] = id;
              cand.push_back(id);
            }
          }
        }
        // exact scoring via forward signatures
        scored.clear();
        scored.reserve(cand.size());
        for (uint32_t id : cand) {
          const uint32_t* row = sigs + uint64_t(id) * k_b_;
          float sc = 0.f;
          for (uint32_t r = 0; r < k_b_; ++r) {
            uint32_t s = row[r];
            uint32_t h = (s * 2654435761u) & (tcap - 1);
            while (tkey[h] != uint32_t(-1)) {
              if (tkey[h] == s) { sc += tval[h]; break; }
              h = (h + 1) & (tcap - 1);
            }
          }
          scored.emplace_back(sc, id);
        }
        uint32_t c = std::min<uint64_t>(top_c, scored.size());
        std::partial_sort(scored.begin(), scored.begin() + c, scored.end(),
                          [](const auto& a, const auto& b) {
                            return a.first != b.first ? a.first > b.first
                                                     : a.second < b.second;
                          });
        auto& out = per_q[qi];
        out.reserve(c);
        for (uint32_t i = 0; i < c; ++i) out.push_back(scored[i].second);
      }
    });
    out_off.assign(nq + 1, 0);
    for (uint32_t qi = 0; qi < nq; ++qi)
      out_off[qi + 1] = out_off[qi] + per_q[qi].size();
    out_flat.clear();
    out_flat.reserve(out_off[nq]);
    for (auto& v : per_q) out_flat.insert(out_flat.end(), v.begin(), v.end());
  }

  // Dynamism (DESIGN.md §Dynamism): insert = append k_b postings.
  // Phase 2 scaffolding note: CSR is contiguous, so online insert needs a
  // per-list growable layout; deferred until the static pipeline is validated.

  // First L postings of s's list. Lists are sorted by (rank, id), so this is
  // the high-affinity head — the on-demand adjacency of the implicit graph
  // Two contiguous reads, no distance evaluations.
  std::vector<uint32_t> list_prefix(uint32_t s, uint32_t L) const {
    if (s >= m_) throw std::invalid_argument("term out of range [0, m)");
    uint64_t b = offsets_[s];
    uint64_t len = std::min<uint64_t>(L, offsets_[s + 1] - b);
    return std::vector<uint32_t>(idsp() + b, idsp() + b + len);
  }

  // Persistence: plain binary dump (magic, version, dims, arrays). The
  // structure is position-independent arrays, so save/load is a byte copy.
  void save(const std::string& path) const {
    if (idsv_ && ids_.empty())
      throw std::runtime_error("save() on an mmap-loaded index: the file it "
                               "was loaded from IS the artifact");
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot open for write: " + path);
    const uint64_t magic = 0x4D495349464C4531ull;  // "MISIFLE1"
    uint64_t has_qd = qd_.empty() ? 0 : 1;
    auto W = [&](const void* ptr, size_t sz) {
      if (std::fwrite(ptr, 1, sz, f) != sz) {
        std::fclose(f);
        throw std::runtime_error("short write: " + path);
      }
    };
    W(&magic, 8); W(&n_, 8); W(&k_b_, 4); W(&m_, 4); W(&has_qd, 8);
    W(offsets_.data(), offsets_.size() * 8);
    W(ids_.data(), ids_.size() * 4);
    W(ranks_.data(), ranks_.size());
    if (has_qd) { W(&qlo_, 8); W(&qstep_, 8); W(qd_.data(), qd_.size()); }
    std::fclose(f);
  }

  void load(const std::string& path) {
    reset_map();
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open for read: " + path);
    auto R = [&](void* ptr, size_t sz) {
      if (std::fread(ptr, 1, sz, f) != sz) {
        std::fclose(f);
        throw std::runtime_error("short read: " + path);
      }
    };
    uint64_t magic = 0, has_qd = 0;
    R(&magic, 8);
    if (magic != 0x4D495349464C4531ull) {
      std::fclose(f);
      throw std::runtime_error("bad magic: not a MISI index file");
    }
    R(&n_, 8); R(&k_b_, 4); R(&m_, 4); R(&has_qd, 8);
    offsets_.resize(uint64_t(m_) + 1);
    R(offsets_.data(), offsets_.size() * 8);
    ids_.resize(offsets_[m_]);
    ranks_.resize(offsets_[m_]);
    R(ids_.data(), ids_.size() * 4);
    R(ranks_.data(), ranks_.size());
    qd_.clear();
    if (has_qd) {
      R(&qlo_, 8); R(&qstep_, 8);
      qd_.resize(ids_.size());
      R(qd_.data(), qd_.size());
      for (int b = 0; b < 256; ++b) {
        lo_tab_[b] = b == 0 ? 0.f : float(qlo_ * std::exp(qstep_ * (b - 1)));
        hi_tab_[b] = b == 0 ? 0.f : float(qlo_ * std::exp(qstep_ * b));
      }
      hi_tab_[255] = std::numeric_limits<float>::max();
    }
    std::fclose(f);
  }

  // Disk-resident load: map the artifact read-only and serve postings from
  // the mapping. Resident by construction: the offset table (copied) and
  // whatever posting pages the page cache retains --- which an enclosing
  // cgroup memory limit bounds. Queries must use the O(k_s rho)-transient
  // merges (radix/gen); the dense scoreboard is the caller's to avoid.
  void load_mmap(const std::string& path) {
    reset_map();
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open for read: " + path);
    struct stat st;
    if (::fstat(fd, &st) != 0) { ::close(fd); throw std::runtime_error("fstat: " + path); }
    void* base = ::mmap(nullptr, size_t(st.st_size), PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    if (base == MAP_FAILED) throw std::runtime_error("mmap failed: " + path);
    const uint8_t* p = static_cast<const uint8_t*>(base);
    uint64_t magic = 0, has_qd = 0;
    std::memcpy(&magic, p, 8);
    if (magic != 0x4D495349464C4531ull) {
      ::munmap(base, size_t(st.st_size));
      throw std::runtime_error("bad magic: not a MISI index file");
    }
    std::memcpy(&n_, p + 8, 8);
    std::memcpy(&k_b_, p + 16, 4);
    std::memcpy(&m_, p + 20, 4);
    std::memcpy(&has_qd, p + 24, 8);
    const uint64_t* offs = reinterpret_cast<const uint64_t*>(p + 32);
    offsets_.assign(offs, offs + uint64_t(m_) + 1);      // resident, small
    const uint64_t P = offsets_[m_];
    size_t pos = 32 + (uint64_t(m_) + 1) * 8;
    idsv_ = reinterpret_cast<const uint32_t*>(p + pos);  pos += P * 4;
    ranksv_ = p + pos;                                   pos += P;
    ids_.clear(); ids_.shrink_to_fit();
    ranks_.clear(); ranks_.shrink_to_fit();
    qd_.clear(); qd_.shrink_to_fit();
    qdv_ = nullptr;
    if (has_qd) {
      std::memcpy(&qlo_, p + pos, 8);  pos += 8;
      std::memcpy(&qstep_, p + pos, 8); pos += 8;
      qdv_ = p + pos;                  pos += P;
      for (int b = 0; b < 256; ++b) {
        lo_tab_[b] = b == 0 ? 0.f : float(qlo_ * std::exp(qstep_ * (b - 1)));
        hi_tab_[b] = b == 0 ? 0.f : float(qlo_ * std::exp(qstep_ * b));
      }
      hi_tab_[255] = std::numeric_limits<float>::max();
    }
    if (pos > size_t(st.st_size)) {
      reset_map();
      ::munmap(base, size_t(st.st_size));
      throw std::runtime_error("truncated index file: " + path);
    }
    map_base_ = base; map_len_ = size_t(st.st_size);
  }

  const uint64_t* offsets_data() const { return offsets_.data(); }
  const uint32_t* ids_data() const { return idsp(); }
  uint64_t db_size() const { return n_; }
  uint32_t vocab_size() const { return m_; }
  uint32_t k_build() const { return k_b_; }
  uint64_t postings_size() const { return ids_.size(); }
  // List-length distribution — the posting-skew measurement.
  std::vector<uint64_t> list_lengths() const {
    std::vector<uint64_t> l(m_);
    for (uint32_t j = 0; j < m_; ++j) l[j] = offsets_[j + 1] - offsets_[j];
    return l;
  }

 private:
  const uint32_t* idsp() const { return idsv_ ? idsv_ : ids_.data(); }
  const uint8_t* ranksp() const { return ranksv_ ? ranksv_ : ranks_.data(); }
  const uint8_t* qdp() const { return qdv_ ? qdv_ : qd_.data(); }
  void reset_map() {
    if (map_base_) { ::munmap(map_base_, map_len_); map_base_ = nullptr; }
    map_len_ = 0; idsv_ = nullptr; ranksv_ = nullptr; qdv_ = nullptr;
  }

  uint64_t n_ = 0;
  uint32_t k_b_ = 0, m_ = 0;
  std::vector<uint64_t> offsets_;  // m+1
  std::vector<uint32_t> ids_;      // posting object ids
  std::vector<uint8_t> ranks_;     // posting ranks (k_b <= 256)
  std::vector<uint8_t> qd_;        // quantized d(o,s) per posting (optional)
  // Read views: query paths go through idsp()/ranksp()/qdp(), which point at
  // the vectors above, or at a read-only file mapping after load_mmap() ---
  // the disk-resident serving mode (postings stay on disk; the page cache,
  // bounded by the serving cgroup, is the only RAM they use).
  const uint32_t* idsv_ = nullptr;
  const uint8_t* ranksv_ = nullptr;
  const uint8_t* qdv_ = nullptr;
  void* map_base_ = nullptr;       // mmap owner; munmap in dtor / reset_map
  size_t map_len_ = 0;
  unsigned strat_bits_ = 0;        // stratified counting (optional)
  unsigned strat_shift_ = 0;
  std::vector<uint16_t> fine_q_;   // id-sorted posting REMAINDERS (quotiented)
  std::vector<uint64_t> coarse_off_;
  std::vector<uint32_t> coarse_blk_, coarse_pos_;
  std::vector<uint16_t> coarse_cnt_;
  double qlo_ = 0., qstep_ = 0.;   // log-bin quantizer
  float lo_tab_[256] = {0}, hi_tab_[256] = {0};
};

}  // namespace misifu
