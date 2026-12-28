// Signature selection and vote evaluation for the reverse-neighbour/HSP pilot.
// Distances come in precomputed; everything here uses comparisons only.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>
template <class F> static void par(int64_t n, int T, F f) {
    std::atomic<int64_t> next{0}; std::vector<std::thread> th;
    for (int t = 0; t < T; t++) th.emplace_back([&] { for (int64_t i; (i = next++) < n;) f(i); });
    for (auto& t : th) t.join();
}
struct Cand { float d; int32_t s; };
static bool lt(const Cand& a, const Cand& b) { return a.d < b.d || (a.d == b.d && a.s < b.s); }
// HSP over a pool sorted by distance; SS = m x m table. Picks in order.
static void hsp(std::vector<Cand> a, const float* SS, int64_t m, std::vector<int32_t>& out) {
    out.clear();
    while (!a.empty()) {
        int32_t h = a[0].s; out.push_back(h);
        const float* row = SS + (int64_t)h * m; size_t w = 0;
        for (size_t i = 1; i < a.size(); i++) if (!(row[a[i].s] < a[i].d)) a[w++] = a[i];
        a.resize(w);
    }
}
extern "C" {
// D: nb x m distances. rad: nK x m reverse radii. For each object, writes arms
// consecutively: sig[(i*narm+arm)*cap], len[i*narm+arm]. Arms:
//  0..3 nearest 16/32/64/128; then for each K: hsp, hsp+rev, hsp filled to 32,
//  hsp+rev filled to 32, 16 nearest + 16 most-reverse. stat: |rev| and |rev \ fwd|.
void select_block(const float* D, int64_t nb, int64_t m, const float* SS, const float* rad,
                  const int32_t* Ks, int nK, int cap, uint16_t* sig, uint16_t* len, int32_t* stat, int T) {
    int narm = 4 + 5 * nK, Kmax = std::max(128, *std::max_element(Ks, Ks + nK));
    par(nb, T, [&](int64_t i) {
        const float* d = D + i * m;
        std::vector<Cand> all(m); for (int64_t s = 0; s < m; s++) all[s] = {d[s], (int32_t)s};
        std::nth_element(all.begin(), all.begin() + Kmax, all.end(), lt);
        std::vector<Cand> f(all.begin(), all.begin() + Kmax); std::sort(f.begin(), f.end(), lt);
        auto put = [&](int arm, const std::vector<int32_t>& v) {
            int L = std::min<int>(v.size(), cap); len[i * narm + arm] = L;
            for (int j = 0; j < L; j++) sig[(i * narm + arm) * cap + j] = v[j]; };
        auto fill = [&](std::vector<int32_t> v, size_t b) {
            if (v.size() > b) v.resize(b);
            for (size_t j = 0; v.size() < b; j++) if (std::find(v.begin(), v.end(), f[j].s) == v.end()) v.push_back(f[j].s);
            return v; };
        std::vector<int32_t> v;
        for (int a = 0; a < 4; a++) { v.clear(); for (int j = 0; j < (16 << a); j++) v.push_back(f[j].s); put(a, v); }
        for (int k = 0; k < nK; k++) {
            int K = Ks[k], base = 4 + 5 * k; const float* r = rad + k * m;
            std::vector<Cand> P(f.begin(), f.begin() + K), rv;
            Cand last = P.back(); int extra = 0;
            for (int64_t s = 0; s < m; s++) if (d[s] <= r[s]) {
                rv.push_back({d[s] / std::max(r[s], 1e-12f), (int32_t)s});
                Cand c{d[s], (int32_t)s}; if (lt(last, c)) { P.push_back(c); extra++; } }
            stat[(i * nK + k) * 2] = rv.size(); stat[(i * nK + k) * 2 + 1] = extra;
            std::vector<int32_t> h1, h2;
            hsp(std::vector<Cand>(f.begin(), f.begin() + K), SS, m, h1);
            std::sort(P.begin() + K, P.end(), lt); hsp(P, SS, m, h2);
            put(base, h1); put(base + 1, h2); put(base + 2, fill(h1, 32)); put(base + 3, fill(h2, 32));
            std::sort(rv.begin(), rv.end(), lt); v.clear(); for (int j = 0; j < 16; j++) v.push_back(f[j].s);
            for (auto& c : rv) { if (v.size() >= 32) break; if (std::find(v.begin(), v.end(), c.s) == v.end()) v.push_back(c.s); }
            put(base + 4, fill(v, 32));
        }
    });
}
// Inverted lists (off, ids), query sample order qs[nq x kmax], GT gt[nq x k].
// For every k_s checkpoint: postings read, GT rank under the idf vote (ties by id; n if no vote).
void evaluate(const int64_t* off, const int32_t* ids, int64_t n, const int32_t* qs, int kmax, const int32_t* gt, int k,
              int64_t nq, const int32_t* ks, int nks, int64_t* postings, int32_t* rank, int T) {
    par(T, T, [&](int64_t t) {
        std::vector<float> acc(n);
        for (int64_t q = t; q < nq; q += T) {
            std::fill(acc.begin(), acc.end(), 0.f); int64_t p = 0; int j = 0;
            for (int c = 0; c < nks; c++) {
                for (; j < ks[c]; j++) { int32_t s = qs[q * kmax + j]; int64_t L = off[s + 1] - off[s]; p += L;
                    float w = std::log(1.0 + (double)n / std::max<int64_t>(L, 1));
                    for (int64_t e = off[s]; e < off[s + 1]; e++) acc[ids[e]] += w; }
                postings[q * nks + c] = p;
                for (int g = 0; g < k; g++) { int32_t y = gt[q * k + g]; float v = acc[y]; int64_t r = 0;
                    if (v <= 0) r = n; else { const float* a = acc.data();
                        for (int64_t o = 0; o < n; o++) r += a[o] > v;
                        for (int64_t o = 0; o < y; o++) r += a[o] == v; }
                    rank[(q * nks + c) * k + g] = (int32_t)r; }
            }
        }
    });
}
}
