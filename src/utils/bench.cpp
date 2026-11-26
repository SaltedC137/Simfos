#include "utils/bench.hpp"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <vector>

namespace sim::utils {
namespace {

std::vector<bench_entry> &registry() {
  static std::vector<bench_entry> entries;
  return entries;
}

} // namespace

void register_bench(const char *name, void (*fn)()) {
  registry().push_back({name, fn, 0.0, 0.0, 0});
}

void run_all_benchmarks(int warmup, int iters) {
  for (auto &b : registry()) {
    for (int i = 0; i < warmup; ++i) {
      b.fn();
      SIM_BENCH_DO_NOT_OPTIMIZE(0);
    }

    double sum_ns = 0.0;
    double min_ns = std::numeric_limits<double>::infinity();
    for (int i = 0; i < iters; ++i) {
      const std::uint64_t t0 = ticks();
      b.fn();
      SIM_BENCH_DO_NOT_OPTIMIZE(0);
      const std::uint64_t t1 = ticks();
      const double ns        = ticks_to_ns(t1 - t0);
      sum_ns += ns;
      min_ns = std::min(ns, min_ns);
    }
    b.avg_ns = sum_ns / static_cast<double>(iters);
    b.min_ns = min_ns;
    b.iters  = iters;
  }

  std::printf("%-40s %12s %12s %8s\n", "name", "avg(ns)", "min(ns)", "iters");
  std::printf(
      "------------------------------------------------------------------------"
      "----\n");
  for (const auto &b : registry()) {
    std::printf("%-40s %12.1f %12.1f %8d\n", b.name, b.avg_ns, b.min_ns,
                b.iters);
  }
}

} // namespace sim::utils
