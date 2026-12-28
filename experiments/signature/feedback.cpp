// Relevance feedback over sample points: no extra lists, no distances (pilot).
//   1. candidates = objects with a vote from the first k_s lists; first score = sum of
//      u0 over all stored sample points (u0: plain vote, or graded rank to depth |base|);
//   2. the R best form the feedback set F; f(s) = # of F posted under s;
//   3. weight of s: kind 0 "roc" idf(s) * f(s)/R  (a member of F does not count itself),
//                   kind 1 "rsj" max(0, log odds of s in F over its odds in the database);
//   orc != NULL (best case): F = the query's R TRUE nearest objects, roc only, leave-one-out: a member of F is
//   scored with the other R-1 (divided by R-1), so no true neighbour votes for itself;
//   4. final weight u0/max(u0) + beta * w/max(w); beta < 0: feedback alone.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <thread>
#include <vector>
extern "C" void feedback(const int64_t* off, const int32_t* ids, const int64_t* foff, const uint16_t* fwd, int64_t n, int64_t m,
        const int32_t* qs, int kmax, const int32_t* gt, int k, int64_t nq, const int32_t* ks, int nks, const int32_t* base, int nb,
        const int32_t* Rs, int nR, const float* beta, int nB, int norm, int64_t* postings, int64_t* cands,
        int32_t* rank /* nq x nks x nb x (1 + nR*nk*nB) x k; nk = 2, or 1 with orc */, int T, const int32_t* orc, int orcw) {
    const int nk = orc ? 1 : 2, nv = 1 + nR * nk * nB; std::vector<std::thread> th; std::atomic<int64_t> nx{0};
    for (int t = 0; t < T; t++) th.emplace_back([&] {
        std::vector<float> idf(m), u0(m), w(m), u(m), f(m), sc, s1, self; std::vector<char> mark(n, 0), inF;
        for (int64_t s = 0; s < m; s++) idf[s] = std::log(1.0 + (double)n / std::max<int64_t>(off[s + 1] - off[s], 1));
        std::vector<int32_t> cand, ord;
        for (int64_t q; (q = nx++) < nq;) for (int a = 0; a < nks; a++) {
            const int32_t* Q = qs + q * kmax; int64_t p = 0; cand.clear();
            for (int j = 0; j < ks[a]; j++) for (int64_t e = off[Q[j]]; e < off[Q[j] + 1]; e++) { p++; int32_t o = ids[e]; if (!mark[o]) { mark[o] = 1; cand.push_back(o); } }
            std::sort(cand.begin(), cand.end()); const int64_t N = cand.size(); postings[q * nks + a] = p; cands[q * nks + a] = N;
            int64_t gi[64]; for (int y = 0; y < k; y++) { auto it = std::lower_bound(cand.begin(), cand.end(), gt[q * k + y]); gi[y] = (it != cand.end() && *it == gt[q * k + y]) ? it - cand.begin() : -1; }
            auto score = [&](const std::vector<float>& v, std::vector<float>& out) {
                out.resize(N); for (int64_t i = 0; i < N; i++) { float x = 0; for (int64_t e = foff[cand[i]]; e < foff[cand[i] + 1]; e++) x += v[fwd[e]]; out[i] = x; } };
            auto len = [&](int64_t i) { return (float)(foff[cand[i] + 1] - foff[cand[i]]); };
            auto emit = [&](const std::vector<float>& s, int b, int v) {
                for (int y = 0; y < k; y++) { int64_t r = n; if (gi[y] >= 0) { r = 0; const float g = s[gi[y]]; for (int64_t i = 0; i < N; i++) r += s[i] > g || (s[i] == g && i < gi[y]); }
                    rank[(((q * nks + a) * nb + b) * nv + v) * k + y] = r; } };
            for (int b = 0; b < nb; b++) {
                const int kk = base[b] ? std::max(ks[a], base[b]) : ks[a]; std::fill(u0.begin(), u0.end(), 0.f); float M = 0;
                for (int j = 0; j < kk; j++) { u0[Q[j]] = idf[Q[j]] * (base[b] ? 1 - std::log(j + 1.f) / std::log(kk + 1.f) : 1.f); M = std::max(M, u0[Q[j]]); }
                score(u0, sc); if (norm) for (int64_t i = 0; i < N; i++) sc[i] /= std::sqrt(len(i));
                emit(sc, b, 0); ord.resize(N); for (int64_t i = 0; i < N; i++) ord[i] = i;
                for (int r = 0; r < nR; r++) {
                    const int64_t R = orc ? Rs[r] : std::min<int64_t>(Rs[r], N); std::fill(f.begin(), f.end(), 0.f); inF.assign(N, 0);
                    if (orc) for (int64_t i = 0; i < R; i++) { const int32_t o = orc[q * orcw + i]; for (int64_t e = foff[o]; e < foff[o + 1]; e++) f[fwd[e]]++;
                        auto it = std::lower_bound(cand.begin(), cand.end(), o); if (it != cand.end() && *it == o) inF[it - cand.begin()] = 1; }
                    else { std::nth_element(ord.begin(), ord.begin() + (R - 1), ord.end(), [&](int32_t x, int32_t y) { return sc[x] != sc[y] ? sc[x] > sc[y] : x < y; });
                    for (int64_t i = 0; i < R; i++) { inF[ord[i]] = 1; for (int64_t e = foff[cand[ord[i]]]; e < foff[cand[ord[i]] + 1]; e++) f[fwd[e]]++; } }
                    for (int kind = 0; kind < nk; kind++) {
                        float W = 0;
                        for (int64_t s = 0; s < m; s++) { const double L = off[s + 1] - off[s];
                            w[s] = f[s] == 0 ? 0 : kind ? std::max(0., std::log((f[s] + .5) / (R - f[s] + .5)) - std::log((L + .5) / (n - L + .5))) : idf[s] * f[s] / R; W = std::max(W, w[s]); }
                        for (int B = 0; B < nB; B++) {
                            const float be = beta[B] < 0 ? 1.f : beta[B], a0 = beta[B] < 0 ? 0.f : 1 / M;
                            for (int64_t s = 0; s < m; s++) u[s] = a0 * u0[s] + be / W * w[s];
                            score(u, s1);
                            for (int64_t i = 0; i < N; i++) {
                                if (!kind && inF[i]) { float x = 0; for (int64_t e = foff[cand[i]]; e < foff[cand[i] + 1]; e++) x += idf[fwd[e]]; 
                                    if (!orc) s1[i] -= be / W * x / R;
                                    else { const float z = sc[i] * (norm ? std::sqrt(len(i)) : 1.f) * a0; s1[i] = z + (s1[i] - z - be / W * x / R) * R / (R - 1); } }
                                if (norm) s1[i] /= std::sqrt(len(i)); }
                            emit(s1, b, 1 + (r * nk + kind) * nB + B);
                        }
                    }
                }
            }
            for (int32_t o : cand) mark[o] = 0;
        }
    });
    for (auto& x : th) x.join();
}
