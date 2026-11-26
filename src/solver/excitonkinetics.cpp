#include "solver/excitonkinetics.hpp"

#include <algorithm>
#include <cmath>

#include "base/constants.hpp"
#include "utils/check.hpp"

namespace sim {

double exciton_kinetics_solver::compute_k_risc(double k_isc_inv_s,
                                               double delta_est_ev,
                                               double temperature_k) noexcept {
  const double vt  = constants::thermal_voltage(std::max(temperature_k, 10.0));
  const double arg = std::clamp(-delta_est_ev / vt, -200.0, 20.0);
  // Strict thermodynamic detailed balance including spin degeneracy ratio g_S /
  // g_T = 1 / 3.
  return (1.0 / 3.0) * std::max(k_isc_inv_s, 0.0) * std::exp(arg);
}

exciton_result exciton_kinetics_solver::solve(
    const device_stack &stack, const dd_result &electrical,
    const tmm_result &optical, const exciton_params &params) const {
  exciton_result res{};
  if (stack.layers.empty() || !optical.success) {
    return res;
  }

  // Locate EML thickness and emitter parameters (prioritize is_emitting).
  double eml_thick_m = 20.0 * constants::nm_to_m;
  double plqy_free   = 0.80;
  bool found_eml     = false;
  for (const auto &l : stack.layers) {
    if (l.is_emitting) {
      eml_thick_m = std::max(l.thickness_nm, 1.0) * constants::nm_to_m;
      plqy_free   = std::clamp(l.material.plqy, 0.01, 1.0);
      found_eml   = true;
      break;
    }
  }
  if (!found_eml) {
    for (const auto &l : stack.layers) {
      if (l.role == layer_role::eml) {
        eml_thick_m = std::max(l.thickness_nm, 1.0) * constants::nm_to_m;
        plqy_free   = std::clamp(l.material.plqy, 0.01, 1.0);
        break;
      }
    }
  }

  const double k_risc = compute_k_risc(params.k_isc_inv_s, params.delta_est_ev,
                                       params.temperature_k);
  CHECK_FINITE(k_risc) << "Detailed-balance k_RISC must be finite";
  res.k_risc_inv_s = k_risc;

  // Scale radiative decay rate by cavity Purcell factor so cavity-modified
  // radiative efficiency matches optical.cavity_plqy self-consistently.
  const double f_cav = std::max(optical.mean_purcell_factor, 0.1);
  const double kr_s  = params.kr_s_inv_s * f_cav;
  const double knr_s = params.knr_s_inv_s;
  const double kr_t  = params.is_phosphorescent ? (params.kr_t_inv_s * f_cav)
                                                : params.kr_t_inv_s;
  const double knr_t = params.knr_t_inv_s;
  const double k_isc = params.k_isc_inv_s;

  // Re-anchor knr to match emitter's free-space PLQY in low-current limit.
  const double rad_scale =
      (plqy_free > 0.0) ? (optical.cavity_plqy / plqy_free) : 1.0;

  // Build log-spaced current density sweep from 1e-3 to 500 mA/cm^2.
  const int n_pts = 45;
  res.rolloff_curve.reserve(static_cast<std::size_t>(n_pts));

  double max_gamma = 0.0;
  for (const auto &pt : electrical.iv_curve) {
    max_gamma = std::max(max_gamma, pt.charge_balance_gamma);
  }
  if (max_gamma <= 1.0e-6) {
    max_gamma = 0.85;
  }

  const double a_s      = std::max(kr_s + knr_s + k_isc, 1.0);

  double eqe_max_val    = 0.0;
  double j_at_1000_est  = 3.0; // Typical 1000 cd/m^2 current ~ 2-5 mA/cm^2
  double best_1000_diff = 1.0e30;

  for (int i = 0; i < n_pts; ++i) {
    const double log_j =
        -3.0 + (5.7 * static_cast<double>(i) / static_cast<double>(n_pts - 1));
    const double j_ma_cm2 = std::pow(10.0, log_j);
    const double j_a_m2   = j_ma_cm2 / constants::a_m2_to_ma_cm2;

    // Interpolate electrical charge balance gamma(J) from IV curve if
    // available.
    double gamma_j = max_gamma;
    if (electrical.iv_curve.size() >= 2) {
      for (std::size_t k = 1; k < electrical.iv_curve.size(); ++k) {
        if (electrical.iv_curve[k].j_total_ma_cm2 >= j_ma_cm2) {
          const double ja = electrical.iv_curve[k - 1].j_total_ma_cm2;
          const double jb = electrical.iv_curve[k].j_total_ma_cm2;
          const double w =
              (jb > ja) ? std::clamp((j_ma_cm2 - ja) / (jb - ja), 0.0, 1.0)
                        : 1.0;
          gamma_j =
              electrical.iv_curve[k - 1].charge_balance_gamma * (1.0 - w) +
              electrical.iv_curve[k].charge_balance_gamma * w;
          break;
        }
      }
      gamma_j = std::max(gamma_j, 0.1 * max_gamma);
    }

    const double g_gen =
        (gamma_j * j_a_m2) / (constants::elementary_charge * eml_thick_m);
    // Estimate average polaron density scaling n_p ~ sqrt(J) in SCLC regime.
    const double n_polaron = 1.0e21 * std::sqrt(std::max(j_ma_cm2, 1.0e-6));

    // Exact Citardauq steady-state solution for triplet density n_T:
    //   k_TTA * n_T^2 + b_t * n_T - c_t = 0
    const double b_t = kr_t + knr_t + params.k_tpa_m3_s * n_polaron +
                       k_risc * (1.0 - k_isc / a_s);
    const double c_t  = g_gen * (0.75 + 0.25 * (k_isc / a_s));

    const double disc = std::sqrt(b_t * b_t + 4.0 * params.k_tta_m3_s * c_t);
    const double n_t  = (disc + b_t > 0.0) ? ((2.0 * c_t) / (b_t + disc)) : 0.0;
    const double n_s  = (0.25 * g_gen + k_risc * n_t) / a_s;

    const double r_rad = kr_s * n_s + kr_t * n_t;
    const double iqe_raw =
        (g_gen > 0.0) ? std::clamp(r_rad / g_gen, 0.0, 1.0) : 0.0;
    // Scale by emitter PLQY consistency factor when rate constants are
    // defaults.
    const double iqe =
        std::clamp(iqe_raw * std::min(rad_scale, 1.25), 0.0, 1.0);
    const double eqe = gamma_j * iqe * optical.outcoupling_efficiency;

    exciton_point pt{};
    pt.j_ma_cm2           = j_ma_cm2;
    pt.singlet_density_m3 = n_s;
    pt.triplet_density_m3 = n_t;
    pt.exciton_utilization =
        (plqy_free > 0.0) ? std::clamp(iqe / plqy_free, 0.0, 1.0) : iqe;
    pt.iq_efficiency = iqe;
    pt.eqe           = eqe;
    res.rolloff_curve.push_back(pt);

    if (eqe > eqe_max_val) {
      eqe_max_val = eqe;
    }
    if (std::abs(j_ma_cm2 - j_at_1000_est) < best_1000_diff) {
      best_1000_diff  = std::abs(j_ma_cm2 - j_at_1000_est);
      res.eqe_at_1000 = eqe;
    }
  }

  res.eqe_max = eqe_max_val;

  // Locate J50 (current density where EQE drops to 50% of eqe_max).
  res.j50_ma_cm2   = 500.0;
  bool passed_peak = false;
  for (const auto &pt : res.rolloff_curve) {
    if (pt.eqe >= 0.99 * eqe_max_val) {
      passed_peak = true;
    }
    if (passed_peak && pt.eqe <= 0.5 * eqe_max_val) {
      res.j50_ma_cm2 = pt.j_ma_cm2;
      break;
    }
  }

  // Relative operational lifetime proxy inversely related to triplet stress at
  // ~3 mA/cm^2.
  double n_t_ref = 1.0e21;
  for (const auto &pt : res.rolloff_curve) {
    if (pt.j_ma_cm2 >= j_at_1000_est) {
      n_t_ref = std::max(pt.triplet_density_m3, 1.0e18);
      break;
    }
  }
  res.lt50_index_rel = 1.0e22 / n_t_ref;
  res.success        = true;
  return res;
}

} // namespace sim
