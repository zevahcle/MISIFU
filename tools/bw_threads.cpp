// read-bandwidth vs threads: each thread streams its own slice (AVX2 adds)
#include <immintrin.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
int main(int argc, char** argv) {
  size_t gb = argc > 1 ? atoi(argv[1]) : 8;
  size_t n = gb << 30;
  char* buf = (char*)aligned_alloc(64, n);
  // first touch in parallel so pages spread under interleave / per-thread first-touch
  { std::vector<std::thread> th; for (int t = 0; t < 64; ++t) th.emplace_back([&, t] { memset(buf + t * (n / 64), t, n / 64); }); for (auto& x : th) x.join(); }
  for (int T : {1, 2, 4, 8, 16, 32, 64}) {
    std::vector<long long> sums(T);
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> th;
    for (int t = 0; t < T; ++t) th.emplace_back([&, t] {
      const char* p = buf + t * (n / T); size_t m = n / T;
      __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
      for (size_t i = 0; i + 64 <= m; i += 64) {
        a0 = _mm256_add_epi64(a0, _mm256_load_si256((const __m256i*)(p + i)));
        a1 = _mm256_add_epi64(a1, _mm256_load_si256((const __m256i*)(p + i + 32)));
      }
      long long r[4]; _mm256_storeu_si256((__m256i*)r, _mm256_add_epi64(a0, a1)); sums[t] = r[0] + r[1] + r[2] + r[3];
    });
    for (auto& x : th) x.join();
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    long long tot = 0; for (auto v : sums) tot += v;
    printf("threads=%2d  %6.1f GB/s  (%lld)\n", T, n / s / 1e9, tot & 1);
  }
}
