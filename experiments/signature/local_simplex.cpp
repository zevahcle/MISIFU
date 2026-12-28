// The estimate of Vadicamo, Gennaro, Falchi, Chavez, Connor, Amato (Inf. Syst. 2020): per candidate o, a simplex on the sample points
// shared by o's b nearest and the query's kq nearest; q and o are projected on it. No distance is computed here.
// Base: Cholesky of the Gram matrix with the first shared point as origin; a point whose residual is below tol x its G_ii is skipped (degenerate or non-Hilbert).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>
extern "C" void local_simplex(const int32_t* cand, int64_t N, const int32_t* fwd, const float* fd, int b, const int32_t* rk, int kq,
        const float* dq /*m, raw*/, const float* SS /*m x m, raw*/, int64_t m, float p /*D2 = raw^p*/, float tol, float* out /*N x 4: h, |yo-yq|^2, ao^2, aq^2*/, int T) {
    std::vector<std::thread> th; auto pw = [p](float x) { return p == 1 ? (double)x : p == .5f ? std::sqrt((double)x) : std::pow((double)x, (double)p); };
    for (int t = 0; t < T; t++) th.emplace_back([&, t] {
        std::vector<double> L(b * b); std::vector<int> g(b), kept(b); std::vector<double> yo(b), yq(b), d0(b);
        for (int64_t i = N * t / T; i < N * (t + 1) / T; i++) { int64_t o = cand[i]; const int32_t* s = fwd + o * b; int h = 0;
            for (int j = 0; j < b; j++) if (rk[s[j]] < kq) g[h++] = j;
            float* r = out + 4 * i; r[0] = h; if (!h) { r[1] = r[2] = r[3] = INFINITY; continue; }
            const float* S0 = SS + (int64_t)s[g[0]] * m; double o0 = pw(fd[o * b + g[0]]), q0 = pw(dq[s[g[0]]]), no = 0, nq = 0, df = 0; int k = 0;
            for (int a = 1; a < h; a++) { int sa = s[g[a]]; const float* Sa = SS + (int64_t)sa * m; double da = pw(S0[sa]), n2 = 0; double* La = &L[k * b];
                double bo = .5 * (da + o0 - pw(fd[o * b + g[a]])), bq = .5 * (da + q0 - pw(dq[sa]));
                for (int c = 0; c < k; c++) { double x = .5 * (da + d0[c] - pw(Sa[kept[c]])); const double* Lc = &L[c * b]; for (int e = 0; e < c; e++) x -= La[e] * Lc[e]; x /= Lc[c]; La[c] = x; n2 += x * x; bo -= x * yo[c]; bq -= x * yq[c]; }
                double v = da - n2; if (!(v > tol * da) || da <= 0) continue;
                La[k] = std::sqrt(v); yo[k] = bo / La[k]; yq[k] = bq / La[k]; no += yo[k] * yo[k]; nq += yq[k] * yq[k]; df += (yo[k] - yq[k]) * (yo[k] - yq[k]); d0[k] = da; kept[k] = sa; k++; }
            r[1] = df; r[2] = std::max(0., o0 - no); r[3] = std::max(0., q0 - nq); } });
    for (auto& x : th) x.join();
}
