#include "base/scheduler.hpp"

#include <algorithm>
#include <thread>

#include "base/memory.hpp"

namespace sim::base {
namespace {

thread_local int g_nesting_depth = 0;

exec_backend detect_default_backend() noexcept {
#ifdef OLED_SIM_HAS_TBB
  return exec_backend::cpu_tbb;
#elif defined(_OPENMP)
  return exec_backend::cpu_openmp;
#else
  return exec_backend::cpu_seq;
#endif
}

} // namespace

parallel_region_guard::parallel_region_guard() noexcept { ++g_nesting_depth; }

parallel_region_guard::~parallel_region_guard() noexcept {
  if (g_nesting_depth > 0) {
    --g_nesting_depth;
  }
}

task_scheduler &task_scheduler::instance() noexcept {
  static task_scheduler sched;
  return sched;
}

task_scheduler::task_scheduler()
    : backend_(detect_default_backend()),
      max_threads_(
          std::max<std::size_t>(1U, std::thread::hardware_concurrency())) {}

void task_scheduler::configure(exec_backend preferred_backend,
                               std::size_t max_threads) noexcept {
  exec_backend resolved = preferred_backend;
  if (resolved == exec_backend::cuda &&
      !memory_manager::instance().has_device_backend()) {
    resolved = detect_default_backend();
  }
#ifndef OLED_SIM_HAS_TBB
  if (resolved == exec_backend::cpu_tbb) {
    resolved = detect_default_backend();
  }
#endif
#ifndef _OPENMP
  if (resolved == exec_backend::cpu_openmp) {
    resolved = detect_default_backend();
  }
#endif
  backend_.store(resolved, std::memory_order_relaxed);
  if (max_threads > 0) {
    max_threads_.store(max_threads, std::memory_order_relaxed);
  } else {
    max_threads_.store(
        std::max<std::size_t>(1U, std::thread::hardware_concurrency()),
        std::memory_order_relaxed);
  }
}

exec_backend task_scheduler::active_backend() const noexcept {
  return backend_.load(std::memory_order_relaxed);
}

std::size_t task_scheduler::max_threads() const noexcept {
  return max_threads_.load(std::memory_order_relaxed);
}

bool task_scheduler::in_parallel_region() noexcept {
  return g_nesting_depth > 0;
}

int task_scheduler::nesting_depth() noexcept { return g_nesting_depth; }

} // namespace sim::base
