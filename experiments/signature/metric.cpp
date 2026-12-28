// Distances and hnswlib over one store of objects (ids: database, then queries): 0 edit distance, 1 Jensen-Shannon, 2 squared L2. All searches are counted.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <thread>
#include <optional>
#include "hnswlib/hnswlib.h"
#include "misifu/strings.hpp"
using u32 = uint32_t; using u64 = uint64_t; using namespace misifu;
static int kind; static StringStore X; static const float* V; static int dim; static std::vector<float> H; static std::atomic<u64> total;
static inline float lnf(float x) { u32 i; std::memcpy(&i, &x, 4); int e = int(i >> 23) - 127; i = (i & 0x7fffff) | 0x3f800000; float m; std::memcpy(&m, &i, 4);
  float hi = m > 1.41421356f ? 1.f : 0.f; m = m * (1.f - .5f * hi); float s = (m - 1) / (m + 1), z = s * s; return (e + hi) * .69314718f + 2 * s * (1 + z * (1 / 3.f + z * (.2f + z * (1 / 7.f + z / 9.f)))); }
static float ent(const float* a) { float x = 0; for (int i = 0; i < dim; ++i) x += a[i] * lnf(a[i] + 1e-20f); return x; }
static inline float vec(u32 a, u32 b) { const float *p = V + u64(a) * dim, *q = V + u64(b) * dim; float x = 0;
  if (kind == 2) { for (int i = 0; i < dim; ++i) { float e = p[i] - q[i]; x += e * e; } return x; }
  for (int i = 0; i < dim; ++i) { float m = .5f * (p[i] + q[i]); x += m * lnf(m + 1e-20f); } return std::max(0.f, .5f * (H[a] + H[b]) - x); }
struct Tl { u64 c = 0; u32 id = ~0u, last = ~0u; std::optional<lev::Pattern> p; }; static thread_local Tl tl;
static void flush() { total += tl.c; tl.c = 0; tl.p.reset(); tl.id = tl.last = ~0u; }
static inline float dist(u32 a, u32 b) { ++tl.c; if (kind) return vec(a, b); if (b == tl.id) std::swap(a, b);
  if (a != tl.id) { if (b == tl.last) std::swap(a, b); tl.p.reset(); tl.p.emplace(X[a]); tl.id = a; } tl.last = b; return float(tl.p->distance(X[b])); }
static float hd(const void* a, const void* b, const void*) { return dist(*(const u32*)a, *(const u32*)b); }
struct Space : hnswlib::SpaceInterface<float> { size_t get_data_size() override { return 4; } hnswlib::DISTFUNC<float> get_dist_func() override { return hd; } void* get_dist_func_param() override { return nullptr; } };
template <class F> static void par(u64 n, int T, u64 g, F f) { std::atomic<u64> nx{0}; std::vector<std::thread> w;
  for (int t = 0; t < T; ++t) w.emplace_back([&] { for (u64 a; (a = nx.fetch_add(g)) < n;) for (u64 i = a; i < std::min(n, a + g); ++i) f(i); flush(); }); for (auto& x : w) x.join(); }
extern "C" {
void set_strings(const uint8_t* b, const int64_t* o) { kind = 0; X = {b, o}; }
void set_vectors(int k, const float* v, u64 n, int d, int T) { kind = k; V = v; dim = d; H.resize(n); if (k == 1) par(n, T, 1024, [&](u64 i) { H[i] = ent(V + i * d); }); }
u64 count() { return total.exchange(0); }
void block(const u32* a, u64 na, const u32* b, u64 nb, float* out, int T) { par(na, T, 4, [&](u64 i) { for (u64 j = 0; j < nb; ++j) out[i * nb + j] = dist(a[i], b[j]); }); }
void* hnsw_build(const u32* ids, u64 n, int M, int efc, int T) { auto* h = new hnswlib::HierarchicalNSW<float>(new Space, n, M, efc, 1); h->addPoint(&ids[0], 0); flush(); par(n - 1, T, 64, [&](u64 i) { h->addPoint(&ids[i + 1], i + 1); }); return h; }
void hnsw_free(void* h) { delete (hnswlib::HierarchicalNSW<float>*)h; }
void hnsw_search(void* hh, const u32* q, u64 nq, int k, int ef, int T, float* out) { auto* h = (hnswlib::HierarchicalNSW<float>*)hh; h->setEf(ef);
  par(nq, T, 8, [&](u64 i) { std::vector<float> r; auto pq = h->searchKnn(&q[i], k); while (!pq.empty()) { r.push_back(pq.top().first); pq.pop(); } std::sort(r.begin(), r.end()); for (int j = 0; j < k; ++j) out[i * k + j] = j < (int)r.size() ? r[j] : INFINITY; }); }
}
