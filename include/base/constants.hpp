#pragma once

#include <algorithm>
#include <numbers>

#include "utils/mathutils.hpp"

namespace sim {
namespace constants {

inline constexpr double elementary_charge   = 1.602176634e-19;  // [C]
inline constexpr double boltzmann_constant  = 1.380649e-23;     // [J/K]
inline constexpr double vacuum_permittivity = 8.8541878128e-12; // [F/m]
inline constexpr double planck_constant     = 6.62607015e-34;   // [J*s]
inline constexpr double speed_of_light      = 2.99792458e8;     // [m/s]
inline constexpr double pi                  = std::numbers::pi;
inline constexpr double cm2_to_m2           = 1.0e-4; // cm^2 -> m^2
inline constexpr double nm_to_m             = 1.0e-9; // nm -> m
inline constexpr double a_m2_to_ma_cm2      = 0.1;    // A/m^2 -> mA/cm^2
inline constexpr double hc_over_q_nm_ev =
    (planck_constant * speed_of_light) / (elementary_charge * nm_to_m);
inline constexpr double default_temperature = 300.0;  // [K]
inline constexpr double log_theta_min       = -220.0;
inline constexpr double log_theta_max       = -1.0e-7;
inline constexpr double plqy_min            = 0.005;
inline constexpr double plqy_max            = 1.0;

[[nodiscard]] inline double thermal_voltage(double temperature_k) noexcept {
  return (boltzmann_constant * temperature_k) / elementary_charge;
}

using utils::bernoulli;
using utils::bernoulli_deriv;

} // namespace constants

// Dimensionless scaling factors keeping the coupled Jacobian O(1).
struct scaling_context {
  double length_scale_m       = 1.0e-7;
  double voltage_scale_v      = 0.02585199;
  double density_scale_m3     = 1.0e27;
  double mobility_scale_m2_vs = 1.0e-6;
  double current_scale_a_m2   = 1.0;
  double recomb_scale_m3_s    = 1.0;
  double poisson_lambda_sq    = 1.0;

  static scaling_context create(double total_length_m, double temperature_k,
                                double max_density_m3,
                                double max_mobility_m2_vs) noexcept {
    scaling_context ctx{};
    ctx.length_scale_m       = std::max(total_length_m, 1.0e-9);
    ctx.voltage_scale_v      = constants::thermal_voltage(temperature_k);
    ctx.density_scale_m3     = std::max(max_density_m3, 1.0e24);
    ctx.mobility_scale_m2_vs = std::max(max_mobility_m2_vs, 1.0e-12);
    ctx.current_scale_a_m2   = constants::elementary_charge *
                             ctx.mobility_scale_m2_vs * ctx.density_scale_m3 *
                             ctx.voltage_scale_v / ctx.length_scale_m;
    ctx.recomb_scale_m3_s = ctx.mobility_scale_m2_vs * ctx.density_scale_m3 *
                            ctx.voltage_scale_v /
                            (ctx.length_scale_m * ctx.length_scale_m);
    ctx.poisson_lambda_sq =
        (constants::vacuum_permittivity * ctx.voltage_scale_v) /
        (constants::elementary_charge * ctx.density_scale_m3 *
         ctx.length_scale_m * ctx.length_scale_m);
    return ctx;
  }
};

} // namespace sim
