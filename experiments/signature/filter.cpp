// Rescoring candidates by a per-query weight over the whole sample (pilot).
// Candidates = objects with a vote from the first k_s lists. Score = sum over ALL
// stored sample points s of the object of idf(s)*u(s), optionally / |sig|^0.5.
//   u = 1[s in q's k_s nearest]                         variant 0 (the plain vote)
//   u = 1[s in q's k' nearest], k' > k_s                "deep"
//   u = 1[s in Q] + lam * c(s)/max c, c = # of the k_s query points having s among
//       their g nearest sample points                   "non" (neighbour of neighbour)
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <thread>
#include <vector>
extern "C" void rescore(const int64_t* off, const int32_t* ids, const int64_t* foff, const uint16_t* fwd, int64_t n, int64_t m,
        const int32_t* qs, int kmax, const int32_t* gt, int k, int64_t nq, const int32_t* G, int g, const int32_t* ks, int nks,
        const int32_t* deep, int nd, const float* lam, int nl, int64_t C1, int64_t* postings, int64_t* cands,
        int32_t* rank /* nq x nks x nv x 2 norms x 2 pools (all, top C1 by vote) x k */, int T) {
    int nv = 1 + nd + nl; std::vector<std::thread> th; std::atomic<int64_t> nx{0};
    for (int t = 0; t < T; t++) th.emplace_back([&] {
        std::vector<float> idf(m), u(m), c(m); std::vector<char> mark(n, 0);
        for (int64_t s = 0; s < m; s++) idf[s] = std::log(1.0 + (double)n / std::max<int64_t>(off[s + 1] - off[s], 1));
        std::vector<int32_t> cand; std::vector<float> sc, vote, srt;
        for (int64_t q; (q = nx++) < nq;) for (int a = 0; a < nks; a++) {
            const int32_t* Q = qs + q * kmax; int64_t p = 0; cand.clear();
            for (int j = 0; j < ks[a]; j++) for (int64_t e = off[Q[j]]; e < off[Q[j] + 1]; e++) { p++; int32_t o = ids[e]; if (!mark[o]) { mark[o] = 1; cand.push_back(o); } }
            std::sort(cand.begin(), cand.end()); size_t N = cand.size(); postings[q * nks + a] = p; cands[q * nks + a] = N;
            int64_t gi[64]; for (int y = 0; y < k; y++) { auto it = std::lower_bound(cand.begin(), cand.end(), gt[q * k + y]); gi[y] = (it != cand.end() && *it == gt[q * k + y]) ? it - cand.begin() : -1; }
            std::fill(c.begin(), c.end(), 0.f); float cm = 0;
            for (int j = 0; j < ks[a]; j++) for (int e = 0; e < g; e++) cm = std::max(cm, ++c[G[(int64_t)Q[j] * g + e]]);
            for (int v = 0; v < nv; v++) {
                std::fill(u.begin(), u.end(), 0.f); int kk = (v == 0 || v > nd) ? ks[a] : std::max(ks[a], std::abs(deep[v - 1]));
                bool grad = v > 0 && v <= nd && deep[v - 1] < 0; // graded: 1 at the nearest, falling to 0 at rank k'
                for (int j = 0; j < kk; j++) u[Q[j]] = grad ? 1 - std::log(j + 1.f) / std::log(kk + 1.f) : 1;
                if (v > nd) for (int64_t s = 0; s < m; s++) u[s] += lam[v - 1 - nd] * c[s] / cm;
                for (int64_t s = 0; s < m; s++) u[s] *= idf[s];
                sc.resize(N); for (size_t i = 0; i < N; i++) { float x = 0; for (int64_t e = foff[cand[i]]; e < foff[cand[i] + 1]; e++) x += u[fwd[e]]; sc[i] = x; }
                if (!v) { vote = sc; srt = sc; if ((int64_t)N > C1) std::nth_element(srt.begin(), srt.begin() + C1 - 1, srt.end(), std::greater<float>()); }
                float thr = (int64_t)N > C1 ? srt[C1 - 1] : -1;
                for (int z = 0; z < 2; z++) {
                    if (z) for (size_t i = 0; i < N; i++) sc[i] /= std::sqrt((float)(foff[cand[i] + 1] - foff[cand[i]]));
                    for (int y = 0; y < k; y++) { int64_t r0 = n, r1 = n;
                        if (gi[y] >= 0) { float w = sc[gi[y]]; int64_t i0 = gi[y]; r0 = r1 = 0; bool in = vote[i0] >= thr;
                            for (int64_t i = 0; i < (int64_t)N; i++) { bool b = sc[i] > w || (sc[i] == w && i < i0); r0 += b; r1 += b && vote[i] >= thr; }
                            if (!in) r1 = n; }
                        int32_t* R = rank + ((((q * nks + a) * nv + v) * 2 + z) * 2) * k; R[y] = r0; R[k + y] = r1; } }
            }
            for (int32_t o : cand) mark[o] = 0;
        }
    });
    for (auto& x : th) x.join();
}
