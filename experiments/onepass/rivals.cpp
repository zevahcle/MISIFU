// Rivals for the one-pass test on strings: hnswlib (unchanged) and NN-Descent, both over the same edit-distance
// kernel as misi, with every distance counted. Objects are 4-byte ids into one store: the database, then outside queries.
#include <atomic>
#include <cmath>
#include <mutex>
#include <random>
#include <thread>
#include <optional>
#include "hnswlib/hnswlib.h"
#include "misifu/strings.hpp"
using u32 = uint32_t; using u64 = uint64_t; using namespace misifu;
static std::atomic<u64> total;
#ifdef EMD // images, squared 2-Wasserstein distance (emd.hpp)
#include "emd.hpp"
using SV = float; static const uint8_t* XY; static const int32_t* WT; static const int64_t* OF;
struct Tl { u64 c = 0; emd::Solver s; }; static thread_local Tl tl;
static void flush() { total += tl.c; tl.c = 0; }
static inline float dist(u32 a, u32 b) { ++tl.c; auto I = [](u32 i) { return emd::Img{int(OF[i + 1] - OF[i]), XY + OF[i], WT + OF[i]}; }; return float(tl.s(I(a), I(b))); }
#else
using SV = uint8_t; static StringStore X;
struct Tl { u64 c = 0; u32 id = ~0u, last = ~0u; std::optional<lev::Pattern> p; };
static thread_local Tl tl;
static void flush() { total += tl.c; tl.c = 0; tl.p.reset(); tl.id = tl.last = ~0u; }
// The pattern is kept compiled while either argument repeats, which is how a search or a pruning step calls it.
static inline float dist(u32 a, u32 b) {
  ++tl.c; if (b == tl.id) std::swap(a, b);
  if (a != tl.id) { if (b == tl.last) std::swap(a, b); tl.p.reset(); tl.p.emplace(X[a]); tl.id = a; }
  tl.last = b; return float(tl.p->distance(X[b]));
}
#endif
static float hd(const void* a, const void* b, const void*) { return dist(*(const u32*)a, *(const u32*)b); }
struct Space : hnswlib::SpaceInterface<float> {
  size_t get_data_size() override { return 4; } hnswlib::DISTFUNC<float> get_dist_func() override { return hd; } void* get_dist_func_param() override { return nullptr; }
};
template <class F> static void par(u64 n, int T, u64 grain, F f) {
  std::atomic<u64> next{0}; std::vector<std::thread> w;
  for (int t = 0; t < T; ++t) w.emplace_back([&, t] { for (u64 a; (a = next.fetch_add(grain)) < n;) for (u64 i = a; i < std::min(n, a + grain); ++i) f(i, t); flush(); });
  for (auto& x : w) x.join();
}
extern "C" {
#ifdef EMD
void set_store(const uint8_t* xy, const int32_t* w, const int64_t* o) { XY = xy; WT = w; OF = o; }
#else
void set_store(const uint8_t* b, const int64_t* o) { X = {b, o}; }
#endif
u64 count() { return total.exchange(0); }
void* hnsw_build(u64 n, int M, int efc, int T) {
  auto* sp = new Space; auto* h = new hnswlib::HierarchicalNSW<float>(sp, n, M, efc, 1);
  u32 z = 0; h->addPoint(&z, 0); flush(); par(n - 1, T, 64, [&](u64 i, int) { u32 id = u32(i + 1); h->addPoint(&id, id); }); return h;
}
void hnsw_free(void* h) { delete (hnswlib::HierarchicalNSW<float>*)h; }
// self != 0: ids are database objects and the search starts at the object's own node, skipping the upper layers.
void hnsw_search(void* hh, const u32* q, u64 nq, int k, int ef, int self, int T, float* out) {
  auto* h = (hnswlib::HierarchicalNSW<float>*)hh; h->setEf(ef);
  par(nq, T, 64, [&](u64 i, int) {
    std::vector<float> r; u32 id = q[i];
    if (self) { auto pq = h->searchBaseLayerST<true>(h->label_lookup_.find(id)->second, &q[i], std::max(ef, k)); while (!pq.empty()) { if (h->getExternalLabel(pq.top().second) != id) r.push_back(pq.top().first); pq.pop(); } }
    else { auto pq = h->searchKnn(&q[i], k); while (!pq.empty()) { r.push_back(pq.top().first); pq.pop(); } }
    std::sort(r.begin(), r.end()); for (int j = 0; j < k; ++j) out[i * k + j] = j < (int)r.size() ? r[j] : INFINITY; });
}
// NN-Descent (Dong, Moses, Li 2011): lists of K, sample rho*K new and old, forward and reverse, local join, stop at delta*n*K updates.
int nnd(u64 n, int K, float rho, float delta, int maxit, int k, int T, float* out) {
  struct E { float d; u32 id; bool nw; }; std::vector<E> L(n * K); std::vector<std::mutex> mx(65536); const int S = std::max(1, int(std::lround(rho * K)));
  auto ins = [&](u32 v, u32 u, float d) -> int { E* l = &L[u64(v) * K]; if (d >= l[K - 1].d) return 0; std::lock_guard<std::mutex> g(mx[v & 65535]); if (d >= l[K - 1].d) return 0;
    for (int j = 0; j < K; ++j) if (l[j].id == u) return 0;
    int j = K - 1; for (; j > 0 && l[j - 1].d > d; --j) l[j] = l[j - 1]; l[j] = {d, u, true}; return 1; };
  for (auto& e : L) e = {INFINITY, ~0u, true};
  par(n, T, 256, [&](u64 v, int) { std::mt19937 g(u32(v * 2654435761u + 7)); for (int j = 0; j < K; ++j) { u32 u = g() % n; if (u != v) ins(v, u, dist(v, u)); } });
  int it = 0;
  for (; it < maxit; ++it) {
    std::vector<u32> nf(n * S, ~0u), of(n * S, ~0u), nr(n * S, ~0u), orv(n * S, ~0u); std::vector<u32> cn(n, 0), co(n, 0);
    par(n, T, 256, [&](u64 v, int) { std::mt19937 g(u32(v * 40503u + it * 977)); E* l = &L[v * K]; std::vector<int> a, b;
      for (int j = 0; j < K; ++j) if (l[j].id != ~0u) (l[j].nw ? a : b).push_back(j);
      std::shuffle(a.begin(), a.end(), g); std::shuffle(b.begin(), b.end(), g);
      for (int j = 0; j < S && j < (int)a.size(); ++j) { nf[v * S + j] = l[a[j]].id; l[a[j]].nw = false; }
      for (int j = 0; j < S && j < (int)b.size(); ++j) of[v * S + j] = l[b[j]].id; });
    par(n, T, 256, [&](u64 v, int) { std::mt19937 g(u32(v * 69069u + it * 31));
      auto rev = [&](std::vector<u32>& R, std::vector<u32>& c, u32 u) { std::lock_guard<std::mutex> q(mx[u & 65535]); u32 x = c[u]++; if (x < (u32)S) R[u64(u) * S + x] = v; else { u32 y = g() % (x + 1); if (y < (u32)S) R[u64(u) * S + y] = v; } };
      for (int j = 0; j < S; ++j) { if (nf[v * S + j] != ~0u) rev(nr, cn, nf[v * S + j]); if (of[v * S + j] != ~0u) rev(orv, co, of[v * S + j]); } });
    std::atomic<u64> upd{0};
    par(n, T, 64, [&](u64 v, int) { std::vector<u32> a, b; auto add = [&](std::vector<u32>& o, std::vector<u32>& s) { for (int j = 0; j < S; ++j) if (s[v * S + j] != ~0u) o.push_back(s[v * S + j]); };
      add(a, nf); add(a, nr); add(b, of); add(b, orv); auto uq = [](std::vector<u32>& x) { std::sort(x.begin(), x.end()); x.erase(std::unique(x.begin(), x.end()), x.end()); }; uq(a); uq(b); u64 c = 0;
      for (size_t i = 0; i < a.size(); ++i) { for (size_t j = i + 1; j < a.size(); ++j) { float d = dist(a[i], a[j]); c += ins(a[i], a[j], d) + ins(a[j], a[i], d); }
        for (u32 u : b) if (u != a[i]) { float d = dist(a[i], u); c += ins(a[i], u, d) + ins(u, a[i], d); } }
      upd += c; });
    if (upd < delta * n * K) { ++it; break; }
  }
  for (u64 v = 0; v < n; ++v) for (int j = 0; j < k; ++j) out[v * k + j] = L[v * K + j].d; return it;
}
}
