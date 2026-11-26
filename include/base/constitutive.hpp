#pragma once

#include "base/types.hpp"

namespace sim {

[[nodiscard]] double
compute_mobility(const material_params &mat, bool is_electron,
                 double electric_field_v_m, double carrier_density_m3,
                 double temperature_k, mobility_model mode) noexcept;

// High-accuracy Gauss-Fermi forward map: given reduced chemical potential eta
// and dimensionless Gaussian DOS width sigma_hat = sigma / (k_B T), computes
// log_theta = ln(theta) and d(log_theta)/d(eta) = 1 / g(theta, sigma_hat).
void gauss_fermi_log_theta_and_deriv(double eta, double sigma_hat,
                                     double &log_theta_out,
                                     double &dlog_theta_deta_out) noexcept;

[[nodiscard]] double gauss_fermi_eta(double theta, double sigma_hat) noexcept;

[[nodiscard]] double excess_chem_potential(double log_theta, double sigma_hat,
                                           statistics_model mode) noexcept;

// Exact derivative d(gamma)/d(log_theta) = g(theta, sigma_hat) - 1.
[[nodiscard]] double excess_chem_potential_deriv(double log_theta,
                                                 double sigma_hat,
                                                 statistics_model mode) noexcept;

[[nodiscard]] double invert_eta_to_log_theta(double target_eta,
                                             double sigma_hat,
                                             statistics_model mode) noexcept;

[[nodiscard]] double diffusion_enhancement_local(double theta,
                                                 double sigma_hat) noexcept;

[[nodiscard]] double diffusion_enhancement_edge(double theta_l, double sigma_l,
                                                double theta_r, double sigma_r,
                                                statistics_model mode) noexcept;

// Thermodynamically consistent Reduced Langevin recombination:
//   R = gamma_L * [n*p - N0^2 * exp(-E_g/V_T - gamma_n - gamma_p)]
// Guarantees R == 0 identically at thermal equilibrium (E_Fn == E_Fp) for both
// Boltzmann (gamma_n = gamma_p = 0) and arbitrary Gauss-Fermi statistics.
[[nodiscard]] double reduced_langevin_rate(const material_params &mat,
                                           double mu_n_m2_vs, double mu_p_m2_vs,
                                           double n_m3, double p_m3,
                                           double temperature_k,
                                           double gamma_n = 0.0,
                                           double gamma_p = 0.0) noexcept;

[[nodiscard]] double
schottky_barrier_lowering_ev(double electric_field_v_m,
                             double relative_permittivity) noexcept;

} // namespace sim
