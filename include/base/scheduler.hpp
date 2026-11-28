/**
 * @file scheduler.hpp
 * @brief backend & task scheduler with nested
 *        parallelism guard, dedicated TBB task_arena concurrency cap, and
 *        cooperative cancellation (namespace sim::base)
 */
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>

#ifdef OLED_SIM_HAS_TBB
#include <tbb/parallel_for.h>
#include <tbb/task_arena.h>
#endif

namespace sim::base {

enum class exec_backend : std::uint8_t {
  cpu_seq    = 0,
  cpu_tbb    = 1,
  cpu_openmp = 2,
  cuda       = 3
};

// Cooperative thread-safe cancellation handle usable from C++, Qt6, and Python.
class cancel_token {
public:
  cancel_token() : flag_(std::make_shared<std::atomic<bool>>(false)) {}

  void request_cancel() noexcept {
    if (flag_) {
      flag_->store(true, std::memory_order_release);
    }
  }

  void reset() noexcept {
    if (flag_) {
      flag_->store(false, std::memory_order_release);
    }
  }

  [[nodiscard]] bool is_cancelled() const noexcept {
    return flag_ && flag_->load(std::memory_order_acquire);
  }

  [[nodiscard]] std::atomic<bool> *raw_flag() noexcept { return flag_.get(); }

  [[nodiscard]] std::shared_ptr<std::atomic<bool>>
  shared_flag() const noexcept {
    return flag_;
  }

private:
  std::shared_ptr<std::atomic<bool>> flag_;
};

// RAII guard tracking thread-local parallel nesting depth so outer parallel
// loops (e.g. batch sweeps or multi-start inversion) never trigger N^2
// TBB+OpenMP thread oversubscription in inner loops (e.g. optical TMM).
class parallel_region_guard {
public:
  parallel_region_guard() noexcept;
  ~parallel_region_guard() noexcept;

  parallel_region_guard(const parallel_region_guard &)            = delete;
  parallel_region_guard &operator=(const parallel_region_guard &) = delete;
};

class task_scheduler {
public:
  static task_scheduler &instance() noexcept;

  void configure(exec_backend preferred_backend,
                 std::size_t max_threads = 0) noexcept;

  [[nodiscard]] exec_backend active_backend() const noexcept;
  [[nodiscard]] std::size_t max_threads() const noexcept;
  [[nodiscard]] static bool in_parallel_region() noexcept;
  [[nodiscard]] static int nesting_depth() noexcept;

  // Exception-safe parallel_for with atomic config snapshot, TBB task_arena
  // concurrency cap + work-stealing isolation, and nesting guard.
  template <typename fn_t>
  void parallel_for(std::size_t begin, std::size_t end, fn_t &&fn) const {
    if (end <= begin) {
      return;
    }
    const auto snap         = load_snapshot();
    const std::size_t count = end - begin;
    if (count == 1 || in_parallel_region() ||
        snap.backend == exec_backend::cpu_seq || snap.max_threads <= 1) {
      for (std::size_t i = begin; i < end; ++i) {
        fn(i);
      }
      return;
    }

    std::exception_ptr first_exc = nullptr;
    std::mutex exc_mtx;
    auto safe_body = [&](std::size_t i) {
      parallel_region_guard guard;
      try {
        fn(i);
      } catch (...) {
        const std::scoped_lock lock(exc_mtx);
        if (!first_exc) {
          first_exc = std::current_exception();
        }
      }
    };

#ifdef OLED_SIM_HAS_TBB
    if (snap.backend == exec_backend::cpu_tbb ||
        snap.backend == exec_backend::cuda) {
      auto arena = acquire_tbb_arena(snap.max_threads);
      if (arena) {
        arena->execute([&] {
          tbb::this_task_arena::isolate(
              [&] { tbb::parallel_for(begin, end, safe_body); });
        });
      } else {
        tbb::this_task_arena::isolate(
            [&] { tbb::parallel_for(begin, end, safe_body); });
      }
      if (first_exc) {
        std::rethrow_exception(first_exc);
      }
      return;
    }
#endif

#if defined(_OPENMP)
    if (snap.backend == exec_backend::cpu_openmp) {
      const int n_threads = static_cast<int>(snap.max_threads);
#pragma omp parallel for schedule(dynamic) num_threads(n_threads)
      for (std::size_t i = begin; i < end; ++i) {
        safe_body(i);
      }
      if (first_exc) {
        std::rethrow_exception(first_exc);
      }
      return;
    }
#endif

    for (std::size_t i = begin; i < end; ++i) {
      fn(i);
    }
  }

  task_scheduler(const task_scheduler &)            = delete;
  task_scheduler &operator=(const task_scheduler &) = delete;

private:
  struct config_snapshot {
    exec_backend backend    = exec_backend::cpu_seq;
    std::size_t max_threads = 1U;
  };

  task_scheduler();
  ~task_scheduler();

  [[nodiscard]] config_snapshot load_snapshot() const noexcept;
#ifdef OLED_SIM_HAS_TBB
  [[nodiscard]] std::shared_ptr<tbb::task_arena>
  acquire_tbb_arena(std::size_t threads) const;
#endif

  // Packed atomic config (upper 8 bits: exec_backend, lower 56 bits:
  // max_threads) eliminating torn reads across concurrent
  // configure/parallel_for.
  std::atomic<std::uint64_t> packed_cfg_;
#ifdef OLED_SIM_HAS_TBB
  mutable std::mutex arena_mutex_;
  mutable std::size_t arena_threads_ = 0U;
  mutable std::shared_ptr<tbb::task_arena> arena_;
#endif
};

} // namespace sim::base
