#include "base/constitutive.hpp"

#include <algorithm>
#include <cmath>

#include "base/constants.hpp"

namespace sim {

double compute_mobility(const material_params &mat, bool is_electron,
                        double electric_field_v_m, double carrier_density_m3,
                        double temperature_k, mobility_model mode) noexcept {
  const double mu0 =
      std::max(is_electron ? mat.mu_e_m2_vs : mat.mu_h_m2_vs, 1.0e-16);
  if (mode == mobility_model::constant) {
    return mu0;
  }

  const double abs_e = std::min(std::abs(electric_field_v_m), 5.0e8);

  if (mode == mobility_model::poole_frenkel) {
    const double beta = is_electron ? mat.pf_beta_e : mat.pf_beta_h;
    if (beta <= 0.0) {
      return mu0;
    }
    const double exponent = std::min(beta * std::sqrt(abs_e), 9.21);
    return mu0 * std::exp(exponent);
  }

  // Pasveer et al. (PRL 94, 206601, 2005) Extended Gaussian Disorder Model
  // (EGDM).
  const double vt        = constants::thermal_voltage(temperature_k);
  const double sigma_hat = mat.dos_sigma_ev / vt;
  if (sigma_hat <= 1.55) {
    const double beta     = is_electron ? mat.pf_beta_e : mat.pf_beta_h;
    const double exponent = std::min(beta * std::sqrt(abs_e), 9.21);
    return mu0 * std::exp(exponent);
  }

  const double n0         = std::max(mat.dos_sites_m3, 1.0e24);
  const double theta      = std::clamp(carrier_density_m3 / n0, 1.0e-18, 0.5);

  const double s2_minus_s = sigma_hat * sigma_hat - sigma_hat;
  const double delta = 2.0 * (std::log(s2_minus_s) - std::log(std::log(4.0))) /
                       (sigma_hat * sigma_hat);
  const double g1_exp =
      std::clamp(0.5 * s2_minus_s * std::pow(2.0 * theta, delta), 0.0, 9.21);
  const double g1        = std::exp(g1_exp);

  const double a_lattice = std::cbrt(1.0 / n0);
  const double sigma_j   = mat.dos_sigma_ev * constants::elementary_charge;
  const double e_dimless = (constants::elementary_charge * abs_e * a_lattice) /
                           std::max(sigma_j, 1.0e-22);
  const double s_pow = std::pow(sigma_hat, 1.5) - 2.2;
  const double g2_exp =
      (s_pow > 0.0)
          ? std::clamp(0.44 * s_pow *
                           (std::sqrt(1.0 + 0.8 * e_dimless * e_dimless) - 1.0),
                       0.0, 9.21)
          : 0.0;
  const double g2 = std::exp(g2_exp);

  return mu0 * g1 * g2;
}

double gauss_fermi_eta(double theta, double sigma_hat) noexcept {
  const double t = std::clamp(theta, 1.0e-120, 1.0 - 1.0e-8);
  return std::log(t / (1.0 - t)) +
         0.5 * sigma_hat * sigma_hat * (2.0 * t - 1.0);
}

double excess_chem_potential(double log_theta, double sigma_hat,
                             statistics_model mode) noexcept {
  if (mode == statistics_model::boltzmann) {
    return 0.0;
  }
  if (log_theta < -40.0) {
    // Deep Boltzmann tail: -ln(1-t) -> 0, sigma^2*t -> 0, exact constant shift.
    return -0.5 * sigma_hat * sigma_hat;
  }
  const double t = std::clamp(std::exp(log_theta), 1.0e-31, 1.0 - 1.0e-8);
  return -std::log(1.0 - t) + sigma_hat * sigma_hat * t -
         0.5 * sigma_hat * sigma_hat;
}

double invert_eta_to_log_theta(double target_eta, double sigma_hat,
                               statistics_model mode) noexcept {
  if (mode == statistics_model::boltzmann) {
    return std::clamp(target_eta, constants::log_theta_min, 6.0);
  }
  const double low_density = target_eta + 0.5 * sigma_hat * sigma_hat;
  if (low_density < -40.0) {
    return std::clamp(low_density, constants::log_theta_min, -40.0);
  }
  double s = std::clamp(low_density, constants::log_theta_min, -0.05);
  for (int iter = 0; iter < 20; ++iter) {
    const double t = std::clamp(std::exp(s), 1.0e-31, 1.0 - 1.0e-8);
    const double f = s - std::log(1.0 - t) +
                     0.5 * sigma_hat * sigma_hat * (2.0 * t - 1.0) - target_eta;
    const double df = 1.0 + (t / (1.0 - t)) + sigma_hat * sigma_hat * t;
    const double ds = std::clamp(-f / std::max(df, 1.0e-12), -5.0, 5.0);
    s               = std::clamp(s + ds, constants::log_theta_min, -1.0e-7);
    if (std::abs(ds) < 1.0e-12) {
      break;
    }
  }
  return s;
}

double diffusion_enhancement_local(double theta, double sigma_hat) noexcept {
  const double t = std::clamp(theta, 1.0e-30, 1.0 - 1.0e-6);
  return (1.0 / (1.0 - t)) + sigma_hat * sigma_hat * t;
}

double diffusion_enhancement_edge(double theta_l, double sigma_l,
                                  double theta_r, double sigma_r,
                                  statistics_model mode) noexcept {
  if (mode == statistics_model::boltzmann) {
    return 1.0;
  }
  const double tl   = std::clamp(theta_l, 1.0e-30, 1.0 - 1.0e-6);
  const double tr   = std::clamp(theta_r, 1.0e-30, 1.0 - 1.0e-6);
  const double d_ln = std::log(tr) - std::log(tl);
  if (std::abs(d_ln) < 1.0e-5) {
    return diffusion_enhancement_local(0.5 * (tl + tr),
                                       0.5 * (sigma_l + sigma_r));
  }
  const double g =
      (gauss_fermi_eta(tr, sigma_r) - gauss_fermi_eta(tl, sigma_l)) / d_ln;
  return std::clamp(g, 1.0, 20.0);
}

double reduced_langevin_rate(const material_params &mat, double mu_n_m2_vs,
                             double mu_p_m2_vs, double n_m3, double p_m3,
                             double temperature_k) noexcept {
  const double eps =
      std::max(mat.relative_permittivity, 1.0) * constants::vacuum_permittivity;
  const double eta_pre = std::clamp(mat.langevin_prefactor, 0.0, 1.0);
  const double gamma_l = eta_pre * (constants::elementary_charge / eps) *
                         (mu_n_m2_vs + mu_p_m2_vs);

  const double eg_ev = std::max(mat.lumo_ev - mat.homo_ev, 0.1);
  const double vt    = constants::thermal_voltage(temperature_k);
  const double n0    = std::max(mat.dos_sites_m3, 1.0e24);
  const double ni_sq =
      (eg_ev / vt < 650.0) ? (n0 * n0 * std::exp(-eg_ev / vt)) : 0.0;
  return gamma_l * (n_m3 * p_m3 - ni_sq);
}

double schottky_barrier_lowering_ev(double electric_field_v_m,
                                    double relative_permittivity) noexcept {
  if (electric_field_v_m <= 0.0) {
    return 0.0;
  }
  const double eps =
      std::max(relative_permittivity, 1.0) * constants::vacuum_permittivity;
  const double q = constants::elementary_charge;
  const double delta_ev =
      std::sqrt((q * electric_field_v_m) / (4.0 * constants::pi * eps));
  return std::min(delta_ev, 0.5);
}

} // namespace sim
