#pragma once

#include <chrono>
#include <cmath>
#include <vector>

namespace sim::utils {

// Numerically stable Bernoulli function B(x) = x / (exp(x) - 1).
// Overflow-safe across the entire IEEE-754 double range (-inf, +inf).
[[nodiscard]] inline double bernoulli(double x) noexcept {
  if (std::abs(x) < 1.0e-4) {
    const double x2 = x * x;
    return 1.0 - 0.5 * x + (x2 / 12.0) - (x2 * x2 / 720.0) +
           (x2 * x2 * x2 / 30240.0);
  }
  if (x > 700.0) {
    return 0.0;
  }
  if (x < -700.0) {
    return -x;
  }
  if (x > 0.0) {
    const double exp_neg = std::exp(-x);
    return (x * exp_neg) / (1.0 - exp_neg);
  }
  return x / std::expm1(x);
}

// Analytical derivative dB(x)/dx, overflow-free for all real x.
[[nodiscard]] inline double bernoulli_deriv(double x) noexcept {
  if (std::abs(x) < 1.0e-4) {
    const double x2 = x * x;
    return -0.5 + (x / 6.0) - (x * x2 / 180.0) + (x * x2 * x2 / 5040.0);
  }
  if (x > 700.0) {
    return 0.0;
  }
  if (x < -700.0) {
    return -1.0;
  }
  if (x > 0.0) {
    const double y     = std::exp(-x);
    const double denom = 1.0 - y;
    return (y * (denom - x)) / (denom * denom);
  }
  const double ex    = std::exp(x);
  const double denom = -std::expm1(x);
  return (ex * (1.0 - x) - 1.0) / (denom * denom);
}

[[nodiscard]] double log_linear_crossing(const std::vector<double> &x_vals,
                                         const std::vector<double> &y_vals,
                                         double y_target) noexcept;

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
