#pragma once

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <thread>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>
#endif

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) ||             \
    defined(_M_IX86)
#if !defined(_MSC_VER)
#include <x86intrin.h>
#endif
#endif

namespace sim::utils {

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) ||             \
    defined(_M_IX86)

// Detects TSC frequency in MHz, cached after first call.
inline double tsc_freq_mhz() {
  static const double mhz = []() -> double {
#if defined(__GNUC__) || defined(__clang__)
    unsigned int eax = 0;
    unsigned int ebx = 0;
    unsigned int ecx = 0;
    unsigned int edx = 0;

    if (__get_cpuid(0x15, &eax, &ebx, &ecx, &edx) && eax != 0 && ebx != 0 &&
        ecx != 0) {
      return (static_cast<double>(ecx) * static_cast<double>(ebx) /
              static_cast<double>(eax)) *
             1.0e-6;
    }

    if (__get_cpuid(0x80000007, &eax, &ebx, &ecx, &edx)) {
      const unsigned int khz = ebx & 0x7FFFFFFFU;
      if (khz > 100000U && khz < 10000000U) {
        return static_cast<double>(khz) * 1.0e-3;
      }
    }
#endif

#if defined(__linux__)
    if (std::FILE *f = std::fopen(
            "/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq", "r")) {
      unsigned int khz = 0;
      const int ok     = std::fscanf(f, "%u", &khz);
      std::fclose(f);
      if (ok == 1 && khz > 0U) {
        return static_cast<double>(khz) * 1.0e-3;
      }
    }
#endif

    constexpr int cal_ms = 20;
    constexpr int n_runs = 5;
    double sum           = 0.0;
    for (int i = 0; i < n_runs; ++i) {
      _mm_lfence();
      const std::uint64_t tsc0 = __rdtsc();
      const auto t0            = std::chrono::high_resolution_clock::now();
      std::this_thread::sleep_for(std::chrono::milliseconds(cal_ms));
      const auto t1 = std::chrono::high_resolution_clock::now();
      _mm_lfence();
      const std::uint64_t tsc1 = __rdtsc();

      const auto ns            = static_cast<double>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0)
              .count());
      sum += static_cast<double>(tsc1 - tsc0) / ns;
    }
    return (sum / static_cast<double>(n_runs)) * 1000.0;
  }();
  return mhz;
}

inline std::uint64_t ticks() noexcept { return __rdtsc(); }

inline double ticks_to_ns(std::uint64_t dt) {
  return static_cast<double>(dt) * 1000.0 / tsc_freq_mhz();
}

#else

inline double tsc_freq_mhz() noexcept { return 0.0; }

inline std::uint64_t ticks() noexcept {
  return static_cast<std::uint64_t>(
      std::chrono::high_resolution_clock::now().time_since_epoch().count());
}

inline double ticks_to_ns(std::uint64_t ns) noexcept {
  return static_cast<double>(ns);
}

#endif

struct bench_entry {
  const char *name = nullptr;
  void (*fn)()     = nullptr;
  double avg_ns    = 0.0;
  double min_ns    = 0.0;
  int iters        = 0;
};

void register_bench(const char *name, void (*fn)());
void run_all_benchmarks(int warmup = 5, int iters = 1000);

} // namespace sim::utils

#if defined(_MSC_VER)
#define SIM_BENCH_DO_NOT_OPTIMIZE(x) _ReadWriteBarrier()
#else
#define SIM_BENCH_DO_NOT_OPTIMIZE(x)                                           \
  __asm__ __volatile__("" ::"r"(x) : "memory")
#endif

#define SIM_BENCHMARK(func)                                                    \
  void func();                                                                 \
  static int sim_reg_##func = (::sim::utils::register_bench(#func, func), 0);  \
  void func()
