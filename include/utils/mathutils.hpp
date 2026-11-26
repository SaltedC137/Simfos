#pragma once

#include <chrono>
#include <cmath>
#include <vector>

namespace sim::utils {

// Overflow-free Bernoulli function B(x) = x / (exp(x) - 1) using expm1.
[[nodiscard]] inline double bernoulli(double x) noexcept {
  if (std::abs(x) < 1.0e-4) {
    const double x2 = x * x;
    return 1.0 - 0.5 * x + (x2 / 12.0) - (x2 * x2 / 720.0);
  }
  if (x > 700.0) {
    return 0.0;
  }
  if (x < -700.0) {
    return -x;
  }
  if (x < 0.0) {
    const double emx = std::exp(x);
    return x / (emx - 1.0);
  }
  return x / std::expm1(x);
}

// Derivative dB(x)/dx = (exp(x)*(1 - x) - 1) / (exp(x) - 1)^2.
// Expanded Taylor window |x| < 5e-2 eliminates catastrophic cancellation.
[[nodiscard]] inline double bernoulli_deriv(double x) noexcept {
  if (std::abs(x) < 5.0e-2) {
    const double x2 = x * x;
    return -0.5 + (x / 6.0) - (x * x2 / 180.0) + (x * x2 * x2 / 5040.0) -
           (x * x2 * x2 * x2 / 151200.0);
  }
  if (x > 700.0) {
    return 0.0;
  }
  if (x < -700.0) {
    return -1.0;
  }
  if (x > 0.0) {
    const double e   = std::exp(-x);
    const double den = 1.0 - e;
    return (e * (1.0 - x - e)) / (den * den);
  }
  const double ex  = std::exp(x);
  const double den = ex - 1.0;
  return (ex * (1.0 - x) - 1.0) / (den * den);
}

// Computes the log-linear interpolated turn-on voltage where y crosses
// target_y.
[[nodiscard]] double log_linear_crossing(const std::vector<double> &x,
                                         const std::vector<double> &y,
                                         double target_y) noexcept;

// High-resolution monotonic wall-clock timer.
class scoped_timer {
public:
  scoped_timer() noexcept : start_(std::chrono::steady_clock::now()) {}

  [[nodiscard]] double elapsed_ms() const noexcept {
    const auto now = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(now - start_).count();
  }

private:
  std::chrono::steady_clock::time_point start_;
};

} // namespace sim::utils
