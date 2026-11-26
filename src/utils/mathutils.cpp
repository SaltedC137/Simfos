#include "utils/mathutils.hpp"

#include <algorithm>
#include <cmath>

namespace sim::utils {

double log_linear_crossing(const std::vector<double> &x_vals,
                           const std::vector<double> &y_vals,
                           double y_target) noexcept {
  if (x_vals.size() != y_vals.size() || x_vals.size() < 2 || y_target <= 0.0) {
    return 0.0;
  }
  for (std::size_t i = 1; i < x_vals.size(); ++i) {
    const double y_prev = y_vals[i - 1];
    const double y_curr = y_vals[i];
    if (y_curr >= y_target && y_prev < y_target) {
      const double log_t = std::log(y_target);
      const double log_a = std::log(std::max(y_prev, 1.0e-12));
      const double log_b = std::log(std::max(y_curr, 1.0e-12));
      const double frac =
          (log_b > log_a) ? ((log_t - log_a) / (log_b - log_a)) : 0.5;
      return x_vals[i - 1] +
             std::clamp(frac, 0.0, 1.0) * (x_vals[i] - x_vals[i - 1]);
    }
  }
  return 0.0;
}

} // namespace sim::utils
