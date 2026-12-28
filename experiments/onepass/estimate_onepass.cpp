// One-pass job with the distance estimate: score every object's candidates from stored distances only, then verify.
// Same edit-distance kernel, thread helper and distance counter as the rivals.
#include "rivals.cpp"
static inline SV sv(float x) { return sizeof(SV) == 1 ? SV(std::min(255.f, x)) : SV(x); }
extern "C" {
}
// Records every distance the search computes: (distance, sample position).
static thread_local std::vector<std::pair<float, u32>>* rec = nullptr; static std::vector<u32> pos;
static float hdr(const void* a, const void* b, const void*) { float d = hd(a, b, nullptr); if (rec) rec->push_back({d, pos[*(const u32*)b]}); return d; }
struct RSpace : Space { hnswlib::DISTFUNC<float> get_dist_func() override { return hdr; } };
static inline u64 mixh(u64 x) { x ^= x >> 31; x *= 0x9E3779B97F4A7C15ull; x ^= x >> 29; x *= 0xBF58476D1CE4E5B9ull; return x ^ (x >> 32); }
extern "C" {
// Exact k nearest sample points, ties by position (rnd = 0) or at random per object (rnd = 1). Reference only: not a cost anyone pays.
void exact_sig(const u32* sid, u64 m, const u32* q, u64 nq, int k, int rnd, int T, int32_t* I, float* D) { par(nq, T, 64, [&](u64 i, int) { std::vector<std::pair<std::pair<float, u32>, u32>> r(m); for (u64 j = 0; j < m; ++j) r[j] = {{dist(q[i], sid[j]), rnd ? u32(mixh(q[i] * 1000003ull + j)) : u32(j)}, u32(j)};
  std::nth_element(r.begin(), r.begin() + k, r.end()); std::sort(r.begin(), r.begin() + k); for (int j = 0; j < k; ++j) { I[i * k + j] = r[j].second; D[i * k + j] = r[j].first.first; } }); }
// Search, then keep the k best of ALL sample points whose distance was computed, ties by position: no extra distances. V/VD/nv (stride cv, may be null): the points seen.
void sample_visited(void* hh, const u32* q, u64 nq, int k, int ef, int T, int32_t* I, float* D, uint16_t* V, SV* VD, int32_t* nv, int cv) {
  auto* h = (hnswlib::HierarchicalNSW<float>*)hh; h->setEf(ef); par(nq, T, 64, [&](u64 i, int) { std::vector<std::pair<float, u32>> r; rec = &r; h->searchKnn(&q[i], 1); rec = nullptr;
    std::sort(r.begin(), r.end()); r.erase(std::unique(r.begin(), r.end()), r.end()); while ((int)r.size() < k) r.push_back(r.back()); for (int j = 0; j < k; ++j) { I[i * k + j] = r[j].second; D[i * k + j] = r[j].first; }
    if (V) { int c = nv[i] = std::min<int>(cv, r.size()); for (int j = 0; j < c; ++j) { V[i * cv + j] = r[j].second; VD[i * cv + j] = sv(r[j].first); } } }); }
// hnswlib over the sample as the inner index (labels = positions in sid), and the k nearest sample points of all objects.
void* sample_hnsw(const u32* sid, u64 m, int M, int efc, int T) { pos.assign(sid[m - 1] + 1, 0); for (u64 i = 0; i < m; ++i) pos[sid[i]] = i; auto* h = new hnswlib::HierarchicalNSW<float>(new RSpace, m, M, efc, 1); h->addPoint(&sid[0], 0); flush(); par(m - 1, T, 16, [&](u64 i, int) { h->addPoint(&sid[i + 1], i + 1); }); return h; }
void sample_search(void* hh, const u32* q, u64 nq, int k, int ef, int T, int32_t* I, float* D) { auto* h = (hnswlib::HierarchicalNSW<float>*)hh; h->setEf(ef); par(nq, T, 64, [&](u64 i, int) { auto r = h->searchKnn(&q[i], k); for (int j = (int)r.size() - 1; j >= 0; --j) { I[i * k + j] = (int)r.top().second; D[i * k + j] = r.top().first; r.pop(); } }); }
// All pairs of sample points, each computed once (counted m(m-1)/2). Edit distances of names fit a byte (checked by the caller).
void sample_matrix(const u32* sid, u64 m, SV* S, int T) {
  par(m, T, 16, [&](u64 i, int) { S[i * m + i] = 0; for (u64 j = i + 1; j < m; ++j) S[i * m + j] = sv(dist(sid[i], sid[j])); });
  par(m, T, 16, [&](u64 i, int) { for (u64 j = 0; j < i; ++j) S[i * m + j] = S[j * m + i]; });
}
// q[i]: object ids. Candidates = objects in the lists of the object's first ks sample points (itself excluded).
// score = estimate / D(b-th sample point) - beta * vote / max vote, smallest first. out: nq x C ids, padded with ~0. Returns candidates scored.
u64 score(const u32* q, u64 nq, u64 n, u64 m, int b, const int32_t* fwd, const float* D, const float* W, const float* c0, const SV* S,
          const int64_t* off, const int32_t* ids, const float* idf, int ks, float beta, int C, int T, u32* out, const uint16_t* V, const SV* VD, const int32_t* nv, int cv) {
  struct P2 { float e, v; }; std::vector<std::vector<P2>> tb(T); std::vector<std::vector<uint8_t>> seen(T); std::atomic<u64> tot{0};
  par(nq, T, 16, [&](u64 i, int t) {
    auto& B = tb[t]; auto& z = seen[t]; if (B.empty()) { B.resize(m); z.assign(n, 0); }
    static thread_local std::vector<float> e; static thread_local std::vector<u32> c; static thread_local std::vector<std::pair<float, u32>> r; e.assign(m, c0[q[i]]); c.clear();
    const int32_t* f = fwd + u64(q[i]) * b; const float *w = W + u64(q[i]) * b, *d = D + u64(q[i]) * b; float far = std::max(d[b - 1], 1e-6f);
    for (int j = 0; j < b; ++j) { const SV* s = S + u64(f[j]) * m; float x = w[j]; float* p = e.data(); for (u64 k = 0; k < m; ++k) p[k] += x * float(s[k]); }
    for (u64 k = 0; k < m; ++k) B[k] = {std::max(e[k], far), 0.f};
    if (V) for (int j = 0; j < nv[i]; ++j) B[V[i * cv + j]].e = VD[i * cv + j];
    for (int j = 0; j < b; ++j) B[f[j]] = {d[j], idf[f[j]]};
    z[q[i]] = 1; for (int j = 0; j < ks; ++j) for (int64_t k = off[f[j]]; k < off[f[j] + 1]; ++k) { u32 o = ids[k]; if (!z[o]) { z[o] = 1; c.push_back(o); } }
    z[q[i]] = 0; for (u32 o : c) z[o] = 0; tot += c.size(); r.resize(c.size()); static thread_local std::vector<float> vt; vt.resize(c.size()); float mx = 1e-9f;
    for (size_t k = 0; k < c.size(); ++k) { if (k + 12 < c.size()) { __builtin_prefetch(fwd + u64(c[k + 12]) * b); __builtin_prefetch(W + u64(c[k + 12]) * b); }
      const int32_t* g = fwd + u64(c[k]) * b; const float* a = W + u64(c[k]) * b; float x = c0[c[k]], v = 0; for (int j = 0; j < b; ++j) { const P2& p = B[g[j]]; x += a[j] * p.e; v += p.v; }
      r[k] = {x / far, c[k]}; vt[k] = v; mx = std::max(mx, v); }
    for (size_t k = 0; k < r.size(); ++k) r[k].first -= beta * vt[k] / mx;
    size_t h = std::min<size_t>(C, r.size()); if (h < r.size()) std::nth_element(r.begin(), r.begin() + h, r.end()); std::sort(r.begin(), r.begin() + h);
    for (int j = 0; j < C; ++j) out[i * C + j] = j < (int)h ? r[j].second : ~0u; });
  return tot;
}
// Distances from q[i] to its listed objects (for choosing settings on the evaluation objects).
void listed(const u32* q, u64 nq, const u32* L, int C, int T, float* out) { par(nq, T, 4, [&](u64 i, int) { for (int j = 0; j < C; ++j) out[i * C + j] = L[i * C + j] == ~0u ? INFINITY : dist(q[i], L[i * C + j]); }); }
// All objects: verify the first c of each list of stride C. both = 1: a pair listed from both sides is computed once, and every distance updates both ends.
void verify_all(const u32* L, u64 n, int C, int c, int both, int k, int T, float* out) {
  std::fill(out, out + n * k, INFINITY); std::vector<std::mutex> mx(both ? 65536 : 1);
  auto put = [&](u32 v, float d) { float* h = out + u64(v) * k; if (d >= h[k - 1]) return; int j = k - 1; for (; j > 0 && h[j - 1] > d; --j) h[j] = h[j - 1]; h[j] = d; };
  par(n, T, 64, [&](u64 x, int) { const u32* l = L + x * C; for (int j = 0; j < c && l[j] != ~0u; ++j) { u32 y = l[j];
      if (!both) { put(x, dist(x, y)); continue; }
      if (y < x) { const u32* g = L + u64(y) * C; int hit = 0; for (int i = 0; i < c; ++i) hit |= g[i] == (u32)x; if (hit) continue; }
      float d = dist(x, y); { std::lock_guard<std::mutex> a(mx[x & 65535]); put(x, d); } { std::lock_guard<std::mutex> a(mx[y & 65535]); put(y, d); } } });
}
}
