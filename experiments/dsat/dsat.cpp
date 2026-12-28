// Exact kNN with a Spatial Approximation Tree, black-box metric (experiment).
// order 0 = proximal (Navarro 2002), 1 = random, 2 = distal (Chavez, Luduena,
// Reyes, Roggero 2016): the order in which a node's bag is scanned for
// neighbours. After the scan each element joins its closest neighbour's bag, so
// the hyperplane rule holds against all siblings and ancestors' siblings.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <queue>
#include <random>
#include <vector>
#include "../../include/misifu/levenshtein.hpp"
struct L2 { const float *x; int d;
  float operator()(const float *a, const float *b) const { float s = 0;
#pragma clang loop vectorize(enable) interleave_count(4)
    for (int i = 0; i < d; i++) { float t = a[i] - b[i]; s += t * t; } return std::sqrt(s); }
  const float *obj(int i) const { return x + (int64_t)i * d; } };
struct Lev { const uint8_t *b; const int64_t *o;
  float operator()(lev::Str a, lev::Str c) const { return (float)lev::distance(a, c); }
  lev::Str obj(int i) const { return {b + o[i], (int32_t)(o[i + 1] - o[i])}; } };
struct Base { virtual ~Base() {} virtual void knn(const void *, const int64_t *, int, int, int32_t *, float *, int64_t *, int) = 0; int64_t nd = 0; };
template <class S> struct Tree : Base {
  S s; int n, root; std::vector<int> first, cnt, kids; std::vector<float> R, dp;
  Tree(S s_, int n_, int order, int seed) : s(s_), n(n_), first(n_), cnt(n_), R(n_), dp(n_) {
    std::mt19937 g(seed); root = g() % n; struct E { int v; float d; };
    std::vector<E> bag; for (int i = 0; i < n; i++) if (i != root) bag.push_back({i, D(root, i)});
    std::vector<std::pair<int, std::vector<E>>> st; st.push_back({root, std::move(bag)});
    while (!st.empty()) { auto [a, B] = std::move(st.back()); st.pop_back();
      first[a] = kids.size(); R[a] = 0; for (auto &e : B) R[a] = std::max(R[a], e.d);
      if (order == 1) std::shuffle(B.begin(), B.end(), g);
      else std::sort(B.begin(), B.end(), [&](E x, E y) { return x.d != y.d ? (order ? x.d > y.d : x.d < y.d) : x.v < y.v; });
      struct T { int v; float da, best; int at, seen; }; std::vector<T> rest; std::vector<int> N;
      for (auto &e : B) { T t{e.v, e.d, e.d, -1, 0};
        for (; t.seen < (int)N.size(); t.seen++) { float x = D(N[t.seen], t.v); if (x < t.best) { t.best = x; t.at = t.seen; } }
        if (t.at < 0) { N.push_back(t.v); kids.push_back(t.v); dp[t.v] = t.da; } else rest.push_back(t); }
      cnt[a] = N.size(); std::vector<std::vector<E>> sub(N.size());
      for (auto &t : rest) { for (; t.seen < (int)N.size(); t.seen++) { float x = D(N[t.seen], t.v); if (x < t.best) { t.best = x; t.at = t.seen; } } sub[t.at].push_back({t.v, t.best}); }
      for (size_t i = 0; i < N.size(); i++) st.push_back({N[i], std::move(sub[i])}); } }
  float D(int a, int b) { nd++; return s(s.obj(a), s.obj(b)); }
  template <class Q> int64_t one(Q q, int k, int32_t *id, float *ds) {
    struct P { float lb, d, dm; int v; bool operator<(const P &o) const { return lb > o.lb; } };
    std::priority_queue<P> pq; std::priority_queue<std::pair<float, int>> top; int64_t c = 1;
    auto add = [&](float d, int v) { if ((int)top.size() < k) top.push({d, v}); else if (d < top.top().first) { top.pop(); top.push({d, v}); } };
    auto r = [&] { return (int)top.size() < k ? 1e30f : top.top().first; };
    const float eps = 1e-4f; float d0 = s(q, s.obj(root)); add(d0, root); pq.push({0, d0, d0, root});
    std::vector<std::pair<int, float>> v;
    while (!pq.empty()) { P p = pq.top(); pq.pop(); if (p.lb >= r() + eps) break;
      v.clear(); float dm = p.dm;
      for (int i = first[p.v], e = i + cnt[p.v]; i < e; i++) { int b = kids[i];
        if (std::fabs(p.d - dp[b]) - R[b] >= r() + eps) continue;      // distance to the parent, free
        float d = s(q, s.obj(b)); c++; add(d, b); dm = std::min(dm, d); v.push_back({b, d}); }
      for (auto &[b, d] : v) if (cnt[b]) { float lb = std::max({p.lb, d - R[b], (d - dm) / 2}); if (lb < r() + eps) pq.push({lb, d, dm, b}); } }
    for (int i = (int)top.size() - 1; i >= 0; i--) { ds[i] = top.top().first; id[i] = top.top().second; top.pop(); } return c; }
  template <class Q> int64_t scan(Q q, int k, int32_t *id, float *ds) {
    std::priority_queue<std::pair<float, int>> top;
    for (int i = 0; i < n; i++) { float d = s(q, s.obj(i)); if ((int)top.size() < k) top.push({d, i}); else if (d < top.top().first) { top.pop(); top.push({d, i}); } }
    for (int i = k - 1; i >= 0; i--) { ds[i] = top.top().first; id[i] = top.top().second; top.pop(); } return n; }
  void knn(const void *Q, const int64_t *o, int nq, int k, int32_t *id, float *ds, int64_t *c, int brute) override {
    S t = s; if constexpr (std::is_same_v<S, L2>) t.x = (const float *)Q; else { t.b = (const uint8_t *)Q; t.o = o; }
    for (int i = 0; i < nq; i++) c[i] = brute ? scan(t.obj(i), k, id + (int64_t)i * k, ds + (int64_t)i * k) : one(t.obj(i), k, id + (int64_t)i * k, ds + (int64_t)i * k); }
};
extern "C" {
void *build_l2(const float *x, int n, int d, int order, int seed) { return new Tree<L2>({x, d}, n, order, seed); }
void *build_lev(const uint8_t *b, const int64_t *o, int n, int order, int seed) { return new Tree<Lev>({b, o}, n, order, seed); }
int64_t build_dists(void *t) { return ((Base *)t)->nd; }
void knn(void *t, const void *q, const int64_t *o, int nq, int k, int32_t *id, float *ds, int64_t *c, int brute) { ((Base *)t)->knn(q, o, nq, k, id, ds, c, brute); }
void drop(void *t) { delete (Base *)t; }
}
