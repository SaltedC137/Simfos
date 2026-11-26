#pragma once

#include "base/types.hpp"

namespace sim {

[[nodiscard]] double
compute_mobility(const material_params &mat, bool is_electron,
                 double electric_field_v_m, double carrier_density_m3,
                 double temperature_k, mobility_model mode) noexcept;

[[nodiscard]] double gauss_fermi_eta(double theta, double sigma_hat) noexcept;

[[nodiscard]] double excess_chem_potential(double log_theta, double sigma_hat,
                                           statistics_model mode) noexcept;

[[nodiscard]] double invert_eta_to_log_theta(double target_eta,
                                             double sigma_hat,
                                             statistics_model mode) noexcept;

[[nodiscard]] double diffusion_enhancement_local(double theta,
                                                 double sigma_hat) noexcept;

[[nodiscard]] double diffusion_enhancement_edge(double theta_l, double sigma_l,
                                                double theta_r, double sigma_r,
                                                statistics_model mode) noexcept;

[[nodiscard]] double reduced_langevin_rate(const material_params &mat,
                                           double mu_n_m2_vs, double mu_p_m2_vs,
                                           double n_m3, double p_m3,
                                           double temperature_k) noexcept;

[[nodiscard]] double
schottky_barrier_lowering_ev(double electric_field_v_m,
                             double relative_permittivity) noexcept;

} // namespace sim
