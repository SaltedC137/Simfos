/**
 * @file bench.hpp
 * @author Aska Lyn
 * @brief Portable high-resolution micro-benchmark harness (namespace
 * sim::utils)
 */
#pragma once

#include <chrono>
#include <cstdint>

#if defined(__x86_64__) || defined(_M_X64)
#include <x86intrin.h>
#endif

namespace sim::utils {

inline std::uint64_t ticks() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
  unsigned int aux = 0;
  return __rdtscp(&aux);
#elif defined(__aarch64__)
  std::uint64_t v = 0;
  asm volatile("mrs %0, cntvct_el0" : "=r"(v));
  return v;
#else
  return static_cast<std::uint64_t>(
      std::chrono::steady_clock::now().time_since_epoch().count());
#endif
}

inline double tsc_ghz() noexcept {
  static const double ghz = []() noexcept {
    const auto t0 = std::chrono::steady_clock::now();
    const auto c0 = ticks();
    // Short 10 ms calibration spin.
    while (std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0)
               .count() < 10.0) {
    }
    const auto c1   = ticks();
    const auto t1   = std::chrono::steady_clock::now();
    const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
    if (c1 > c0 && ns > 0.0) {
      return static_cast<double>(c1 - c0) / ns;
    }
    return 1.0;
  }();
  return ghz;
}

inline double ticks_to_ns(std::uint64_t dt) noexcept {
  return static_cast<double>(dt) / tsc_ghz();
}

struct bench_entry {
  const char *name;
  void (*fn)();
  double avg_ns;
  double min_ns;
  int iters;
};

void register_bench(const char *name, void (*fn)());
void run_all_benchmarks(int warmup = 5, int iters = 50);

template <typename t> inline void do_not_optimize(const t &value) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  asm volatile("" : : "g"(value) : "memory");
#else
  volatile auto sink = value;
  (void)sink;
#endif
}

} // namespace sim::utils

#define SIM_BENCH_DO_NOT_OPTIMIZE(x) ::sim::utils::do_not_optimize(x)

#define SIM_BENCHMARK(name)                                                    \
  static void sim_bench_##name();                                              \
  namespace {                                                                  \
  struct sim_bench_reg_##name {                                                \
    sim_bench_reg_##name() {                                                   \
      ::sim::utils::register_bench(#name, sim_bench_##name);                   \
    }                                                                          \
  } sim_bench_reg_instance_##name;                                             \
  }                                                                            \
  static void sim_bench_##name()
