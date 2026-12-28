// Features of candidates from stored distances only: o keeps its b nearest sample points and d(o,s);
// the query (or object) knows d(q,s) for its k' nearest sample points. No distance is computed here.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>
extern "C" void features(const int32_t* cand, int64_t N, const int32_t* fwd, const float* fd, int b,
        const int32_t* rk /*m: rank in the query's order*/, const float* dq /*m*/, const float* idf, int kv, int kp, float rv, float rp,
        float* out /*N x 12*/, int T) {
    std::vector<std::thread> th; float L = std::log(kp + 1.f);
    std::vector<float> g(kp); for (int j = 0; j < kp; j++) g[j] = 1 - std::log(j + 1.f) / L;
    for (int t = 0; t < T; t++) th.emplace_back([&, t] {
        for (int64_t i = N * t / T; i < N * (t + 1) / T; i++) {
            const int32_t* s = fwd + (int64_t)cand[i] * b; const float* d = fd + (int64_t)cand[i] * b; float f[12] = {0};
            for (int j = 0; j < b; j++) { int r = rk[s[j]]; float x = dq[s[j]], e = x - d[j];
                bool P = r < kp, V = r < kv; float xp = P ? x : rp, xv = V ? x : rv;
                if (V) { f[0] += idf[s[j]]; f[7] += e * e; f[8]++; }
                if (P) { f[1] += idf[s[j]] * g[r]; f[5] += e * e; f[6]++; f[9] = std::max(f[9], std::fabs(e)); }
                f[2] += xp * xp; f[3] += xv * xv; f[4] += d[j] * d[j]; if (j < b / 4) { f[10] += xp * xp; f[11] += d[j] * d[j]; } }
            f[2] /= b; f[3] /= b; f[4] /= b; f[10] /= b / 4; f[11] /= b / 4;
            f[5] = f[6] ? f[5] / f[6] : rp * rp; f[7] = f[8] ? f[7] / f[8] : rv * rv;
            std::copy(f, f + 12, out + i * 12); } });
    for (auto& x : th) x.join();
}
extern "C" void affine(const int32_t* cand, int64_t N, const int32_t* fwd, int b, const float* W, int bw, const float* c0, const float* d2q, float* out, int T) {
    std::vector<std::thread> th;
    for (int t = 0; t < T; t++) th.emplace_back([&, t] { for (int64_t i = N * t / T; i < N * (t + 1) / T; i++) { int64_t o = cand[i]; float x = c0[o];
        for (int j = 0; j < bw; j++) x += W[o * bw + j] * d2q[fwd[o * b + j]]; out[i] = -x; } });
    for (auto& x : th) x.join();
}
