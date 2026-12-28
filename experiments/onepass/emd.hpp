// Exact squared 2-Wasserstein distance between small images: transportation simplex on integer masses and costs.
// Masses are rounded to sum to 2^20. A perturbation (each supply * 1024 + 1, last demand + n) makes every basis nondegenerate, so no cycling;
// the value is taken from the dual with the unperturbed masses, hence exact for the rounded images.
#pragma once
#include <cstdint>
#include <climits>
#include <algorithm>
namespace emd {
constexpr int MX = 196, TOT = 1 << 20, K = 1024;
struct Img { int n; const uint8_t* xy; const int32_t* w; }; // xy = 16 * row + col
struct Solver {
  alignas(64) int32_t C[MX][MX + 4], V[MX + 4]; int32_t U[MX]; int par[2 * MX], dep[2 * MX], ch[2 * MX], nx[2 * MX], pv[2 * MX], st[2 * MX]; int64_t fl[2 * MX], ra[MX], rb[MX]; long pivots = 0;
  void cut(int x) { int p = par[x]; if (pv[x] >= 0) nx[pv[x]] = nx[x]; else ch[p] = nx[x]; if (nx[x] >= 0) pv[nx[x]] = pv[x]; }
  void link(int x, int p) { par[x] = p; pv[x] = -1; nx[x] = ch[p]; if (ch[p] >= 0) pv[ch[p]] = x; ch[p] = x; }
  double operator()(const Img& a, const Img& b) {
    const int n = a.n, m = b.n, N = n + m; int32_t bx[MX], by[MX]; for (int j = 0; j < m; ++j) { bx[j] = b.xy[j] >> 4; by[j] = b.xy[j] & 15; }
    for (int i = 0; i < n; ++i) { int x = a.xy[i] >> 4, y = a.xy[i] & 15; int32_t* c = C[i]; for (int j = 0; j < m; ++j) c[j] = (x - bx[j]) * (x - bx[j]) + (y - by[j]) * (y - by[j]); }
    for (int i = 0; i < n; ++i) ra[i] = int64_t(a.w[i]) * K + 1; for (int j = 0; j < m; ++j) rb[j] = int64_t(b.w[j]) * K; rb[m - 1] += n;
    // start: each source ships to its cheapest open sinks; N - 1 positive flows forming a tree
    static thread_local int ei[2 * MX], ej[2 * MX]; static thread_local int64_t ef[2 * MX]; int E = 0; int32_t big[MX]; std::fill(big, big + m, 0);
    for (int i = 0; i < n; ++i) while (ra[i] > 0) { int32_t bst = INT_MAX; const int32_t* c = C[i]; for (int j = 0; j < m; ++j) bst = std::min(bst, c[j] + big[j]); int j = 0; while (c[j] + big[j] != bst) ++j;
      int64_t f = std::min(ra[i], rb[j]); ra[i] -= f; rb[j] -= f; if (!rb[j]) big[j] = 1 << 20; ei[E] = i; ej[E] = n + j; ef[E++] = f; }
    // adjacency, then root the tree at node 0
    static thread_local int hd[2 * MX], nxt[4 * MX]; std::fill(hd, hd + N, -1); for (int e = 0; e < E; ++e) { nxt[2 * e] = hd[ei[e]]; hd[ei[e]] = 2 * e; nxt[2 * e + 1] = hd[ej[e]]; hd[ej[e]] = 2 * e + 1; }
    std::fill(ch, ch + N, -1); par[0] = -1; dep[0] = 0; U[0] = 0; int s = 0; st[s++] = 0;
    while (s) { int x = st[--s]; for (int e = hd[x]; e >= 0; e = nxt[e]) { int y = (e & 1) ? ei[e >> 1] : ej[e >> 1]; if (y == par[x]) continue; link(y, x); dep[y] = dep[x] + 1; fl[y] = ef[e >> 1];
      if (y >= n) V[y - n] = C[x][y - n] - U[x]; else U[y] = C[y][x - n] - V[x - n]; st[s++] = y; } }
    int row = 0, idle = 0;
    while (idle < n) { // price a few rows at a time, enter the most negative
      int32_t best = 0; int bi = -1; for (int r = 0; r < 6 && idle < n; ++r) { const int32_t *c = C[row], u = U[row]; int32_t mn = INT_MAX; for (int j = 0; j < m; ++j) mn = std::min(mn, c[j] - V[j]); mn -= u; if (mn < best) { best = mn; bi = row; } ++idle; if (++row == n) row = 0; }
      if (bi < 0) continue; idle = 0; ++pivots; int bj = 0; while (C[bi][bj] - V[bj] - U[bi] != best) ++bj;
      int p = bi, q = n + bj, lx = -1, side = 0; int64_t d = INT64_MAX; // decreasing edges: sources on i's side, sinks on j's side
      while (p != q) if (dep[p] >= dep[q]) { if (p < n && fl[p] < d) { d = fl[p]; lx = p; side = 0; } p = par[p]; } else { if (q >= n && fl[q] < d) { d = fl[q]; lx = q; side = 1; } q = par[q]; }
      const int top = p; for (int x = bi; x != top; x = par[x]) fl[x] += x < n ? -d : d; for (int x = n + bj; x != top; x = par[x]) fl[x] += x >= n ? -d : d;
      int x = side ? n + bj : bi, np = side ? bi : n + bj; int64_t f = d; const int root = x; for (;;) { int op = par[x]; int64_t of = fl[x]; cut(x); link(x, np); fl[x] = f; if (x == lx) break; np = x; x = op; f = of; }
      const int32_t du = side ? -best : best; s = 0; st[s++] = root; while (s) { int y = st[--s]; dep[y] = dep[par[y]] + 1; if (y < n) U[y] += du; else V[y - n] -= du; for (int z = ch[y]; z >= 0; z = nx[z]) st[s++] = z; }
    }
    int64_t r = 0; for (int i = 0; i < n; ++i) r += int64_t(U[i]) * a.w[i]; for (int j = 0; j < m; ++j) r += int64_t(V[j]) * b.w[j]; return double(r) / TOT;
  }
};
}
