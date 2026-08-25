#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>
#include <algorithm>

namespace misifu {

inline unsigned resolve_threads(unsigned n_threads) {
  if (n_threads > 0) return n_threads;
  unsigned hw = std::thread::hardware_concurrency();
  return hw ? hw : 1;
}

// Persistent worker pool: spawning threads per call costs ~50-100us each,
// which dominates small batches and single-query latency. Workers live for
// the process lifetime; thread_local buffers in the kernels therefore
// amortize across ALL calls (scoreboards are zeroed once, reset via touched
// lists forever after).
class Pool {
 public:
  static Pool& instance() {
    static Pool p(resolve_threads(0));
    return p;
  }

  // f(begin, end) over a static chunk partition — same contract as the old
  // parallel_for, so result determinism is unchanged.
  void run(uint64_t n_items, unsigned want, const std::function<void(uint64_t, uint64_t)>& f) {
    unsigned t = want ? std::min(want, nthreads_) : nthreads_;
    t = (uint64_t)t < n_items ? t : (unsigned)std::max<uint64_t>(1, n_items);
    if (t <= 1 || n_items < 2) { f(0, n_items); return; }
    std::unique_lock<std::mutex> lk(m_);
    job_ = &f;
    chunk_ = (n_items + t - 1) / t;
    items_ = n_items;
    parts_ = t;
    next_ = 0;
    pending_ = nthreads_;   // EVERY woken worker decrements, chunks or not
    ++epoch_;
    cv_.notify_all();
    done_cv_.wait(lk, [&] { return pending_ == 0; });
    job_ = nullptr;
  }

  ~Pool() {
    {
      std::lock_guard<std::mutex> lk(m_);
      stop_ = true;
      ++epoch_;
    }
    cv_.notify_all();
    for (auto& th : ws_) th.join();
  }

 private:
  explicit Pool(unsigned n) : nthreads_(n) {
    ws_.reserve(n);
    for (unsigned i = 0; i < n; ++i)
      ws_.emplace_back([this] { worker(); });
  }

  void worker() {
    uint64_t seen = 0;
    for (;;) {
      const std::function<void(uint64_t, uint64_t)>* job;
      uint64_t chunk, items, parts;
      {
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait(lk, [&] { return stop_ || epoch_ != seen; });
        if (stop_) return;
        seen = epoch_;
        job = job_;
        chunk = chunk_; items = items_; parts = parts_;
      }
      if (!job) continue;
      for (;;) {
        uint64_t i = next_.fetch_add(1, std::memory_order_relaxed);
        if (i >= parts) break;
        uint64_t b = i * chunk, e = std::min(items, b + chunk);
        if (b < e) (*job)(b, e);
      }
      {
        std::lock_guard<std::mutex> lk(m_);
        if (--pending_ == 0) done_cv_.notify_all();
      }
    }
  }

  unsigned nthreads_;
  std::vector<std::thread> ws_;
  std::mutex m_;
  std::condition_variable cv_, done_cv_;
  const std::function<void(uint64_t, uint64_t)>* job_ = nullptr;
  uint64_t chunk_ = 0, items_ = 0, parts_ = 0, epoch_ = 0;
  std::atomic<uint64_t> next_{0};
  unsigned pending_ = 0;
  bool stop_ = false;
};

template <class F>
void parallel_for(uint64_t n_items, unsigned n_threads, F&& f) {
  Pool::instance().run(n_items, n_threads, std::function<void(uint64_t, uint64_t)>(std::forward<F>(f)));
}

}  // namespace misifu
