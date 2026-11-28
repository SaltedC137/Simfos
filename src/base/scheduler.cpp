#include "base/scheduler.hpp"

#include <algorithm>
#include <thread>

#include "base/memory.hpp"

namespace sim::base {
namespace {

thread_local int g_nesting_depth = 0;

constexpr std::uint64_t k_thread_mask = (1ULL << 56U) - 1ULL;

std::uint64_t pack_config(exec_backend backend,
                          std::size_t max_threads) noexcept {
  const std::uint64_t b = static_cast<std::uint64_t>(backend) & 0xFFULL;
  const std::uint64_t t =
      static_cast<std::uint64_t>(std::max<std::size_t>(1U, max_threads)) &
      k_thread_mask;
  return (b << 56U) | t;
}

exec_backend detect_default_backend() noexcept {
#ifdef OLED_SIM_HAS_TBB
  return exec_backend::cpu_tbb;
#elif defined(_OPENMP)
  return exec_backend::cpu_openmp;
#else
  return exec_backend::cpu_seq;
#endif
}

std::size_t default_thread_count() noexcept {
  return std::max<std::size_t>(1U, std::thread::hardware_concurrency());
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
    : packed_cfg_(pack_config(detect_default_backend(),
                              default_thread_count())) {}

task_scheduler::~task_scheduler() = default;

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
  const std::size_t resolved_threads =
      (max_threads > 0U) ? max_threads : default_thread_count();
  packed_cfg_.store(pack_config(resolved, resolved_threads),
                    std::memory_order_release);
}

task_scheduler::config_snapshot task_scheduler::load_snapshot() const noexcept {
  const std::uint64_t packed = packed_cfg_.load(std::memory_order_acquire);
  config_snapshot snap{};
  snap.backend = static_cast<exec_backend>((packed >> 56U) & 0xFFULL);
  snap.max_threads =
      std::max<std::size_t>(1U, static_cast<std::size_t>(packed & k_thread_mask));
  return snap;
}

exec_backend task_scheduler::active_backend() const noexcept {
  return load_snapshot().backend;
}

std::size_t task_scheduler::max_threads() const noexcept {
  return load_snapshot().max_threads;
}

bool task_scheduler::in_parallel_region() noexcept {
  return g_nesting_depth > 0;
}

int task_scheduler::nesting_depth() noexcept { return g_nesting_depth; }

#ifdef OLED_SIM_HAS_TBB
std::shared_ptr<tbb::task_arena>
task_scheduler::acquire_tbb_arena(std::size_t threads) const {
  const std::size_t clamped = std::max<std::size_t>(1U, threads);
  const std::scoped_lock lock(arena_mutex_);
  if (!arena_ || arena_threads_ != clamped) {
    arena_ = std::make_shared<tbb::task_arena>(static_cast<int>(clamped));
    arena_threads_ = clamped;
  }
  return arena_;
}
#endif

} // namespace sim::base
