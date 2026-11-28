#include "solver/excitonkinetics.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "base/constants.hpp"

namespace sim {
namespace {

// Solves the exact coupled 2x2 steady-state exciton rate equations:
//   0 = 0.25*G + k_risc*nT + 0.5*alpha_S*k_tta*nT^2
//       - (kr_s + knr_s + k_isc + k_sta*nT + k_spa*n_pol)*nS
//   0 = 0.75*G + (k_isc + k_sta*nT)*nS
//       - (kr_t + knr_t + k_risc + k_tpa*n_pol)*nT
//       - 0.5*(1 + alpha_S)*k_tta*nT^2
// Reduces to a strictly monotone scalar equation F(nT) = 0 on nT >= 0.
void solve_coupled_ns_nt(double g_gen, double kr_s, double knr_s, double k_isc,
                         double kr_t, double knr_t, double k_risc, double k_tta,
                         double k_tpa, double k_sta, double k_spa,
                         double alpha_s, double n_pol, double &ns_out,
                         double &nt_out) noexcept {
  if (g_gen <= 0.0) {
    ns_out = 0.0;
    nt_out = 0.0;
    return;
  }

  const double a_s0  = kr_s + knr_s + k_isc + k_spa * n_pol;
  const double a_t0  = kr_t + knr_t + k_risc + k_tpa * n_pol;
  const double c_tta = 0.5 * (1.0 + alpha_s) * k_tta;

  auto ns_of_nt      = [&](double nt) noexcept -> double {
    const double den = std::max(a_s0 + k_sta * nt, 1.0e-30);
    const double num =
        0.25 * g_gen + k_risc * nt + 0.5 * alpha_s * k_tta * nt * nt;
    return num / den;
  };

  // Pure fluorescence shortcut (no ISC, no TTA, no RISC).
  if (k_isc == 0.0 && k_risc == 0.0 && k_tta == 0.0 && k_sta == 0.0) {
    const double nt = (a_t0 > 0.0) ? (0.75 * g_gen / a_t0) : 0.0;
    nt_out          = nt;
    ns_out          = ns_of_nt(nt);
    return;
  }

  auto f_eval = [&](double nt, double &df_out) noexcept -> double {
    const double den = std::max(a_s0 + k_sta * nt, 1.0e-30);
    const double num =
        0.25 * g_gen + k_risc * nt + 0.5 * alpha_s * k_tta * nt * nt;
    const double ns      = num / den;
    const double dnum    = k_risc + alpha_s * k_tta * nt;
    const double dns     = (dnum * den - num * k_sta) / (den * den);

    const double loss_t  = a_t0 * nt + c_tta * nt * nt;
    const double gain_t  = 0.75 * g_gen + (k_isc + k_sta * nt) * ns;
    const double f       = loss_t - gain_t;

    const double dloss_t = a_t0 + 2.0 * c_tta * nt;
    const double dgain_t = k_sta * ns + (k_isc + k_sta * nt) * dns;
    df_out               = dloss_t - dgain_t;
    return f;
  };

  // Upper bound on nT: total generation G balanced by minimum triplet loss.
  double hi = 1.0;
  if (c_tta > 0.0) {
    hi = std::sqrt(g_gen / c_tta);
  } else if (a_t0 > 0.0) {
    hi = g_gen / a_t0;
  }
  if (a_t0 > 0.0) {
    hi = std::min(hi, g_gen / std::max(kr_t + knr_t + k_tpa * n_pol, 1.0e-3));
  }
  hi            = std::max(hi, 1.0);
  double df_tmp = 0.0;
  while (f_eval(hi, df_tmp) < 0.0 && hi < 1.0e32) {
    hi *= 4.0;
  }

  double lo = 0.0;
  double nt = 0.5 * hi;
  // Safeguarded Newton-bisection to 1e-13 relative precision.
  for (int iter = 0; iter < 60; ++iter) {
    double df      = 0.0;
    const double f = f_eval(nt, df);
    if (f < 0.0) {
      lo = nt;
    } else {
      hi = nt;
    }
    if (std::abs(f) <= 1.0e-13 * g_gen ||
        (hi - lo) <= 1.0e-13 * std::max(nt, 1.0)) {
      break;
    }
    double nt_next = (df > 1.0e-30) ? (nt - f / df) : (0.5 * (lo + hi));
    if (!std::isfinite(nt_next) || nt_next <= lo || nt_next >= hi) {
      nt_next = 0.5 * (lo + hi);
    }
    nt = nt_next;
  }

  nt_out = std::max(0.0, nt);
  ns_out = std::max(0.0, ns_of_nt(nt_out));
}

} // namespace

double exciton_kinetics_solver::compute_k_risc(double k_isc_inv_s,
                                               double delta_est_ev,
                                               double temperature_k) noexcept {
  const double vt  = constants::thermal_voltage(std::max(temperature_k, 10.0));
  const double arg = std::clamp(-delta_est_ev / vt, -200.0, 20.0);
  // Strict thermodynamic detailed balance including spin degeneracy g_S / g_T =
  // 1/3.
  return (1.0 / 3.0) * std::max(k_isc_inv_s, 0.0) * std::exp(arg);
}

exciton_result exciton_kinetics_solver::solve(
    const device_stack &stack, const dd_result &electrical,
    const tmm_result &optical, const exciton_params &params) const {
  exciton_result res{};
  if (params.is_cancelled() || stack.layers.empty() || !optical.success) {
    return res;
  }

  // Validate non-negative physical rate constants (P0-4).
  if (params.kr_s_inv_s < 0.0 || params.knr_s_inv_s < 0.0 ||
      params.k_isc_inv_s < 0.0 || params.kr_t_inv_s < 0.0 ||
      params.knr_t_inv_s < 0.0 || params.k_tta_m3_s < 0.0 ||
      params.k_tpa_m3_s < 0.0 || params.k_sta_m3_s < 0.0 ||
      params.k_spa_m3_s < 0.0 || params.tta_singlet_fraction < 0.0 ||
      params.tta_singlet_fraction > 0.5 || params.temperature_k <= 0.0) {
    return res;
  }

  // Locate EML thickness, free-space PLQY, and emitter mechanism.
  double eml_thick_m    = 20.0 * constants::nm_to_m;
  double plqy_free      = 0.80;
  emitter_type eml_kind = emitter_type::tadf;
  bool found_eml        = false;
  for (const auto &l : stack.layers) {
    if (l.is_emitting) {
      eml_thick_m = std::max(l.thickness_nm, 1.0) * constants::nm_to_m;
      plqy_free   = std::clamp(l.material.plqy, constants::plqy_min,
                               constants::plqy_max);
      eml_kind    = (l.material.emitter_kind == emitter_type::auto_detect)
                        ? emitter_type::tadf
                        : l.material.emitter_kind;
      found_eml   = true;
      break;
    }
  }
  if (!found_eml) {
    for (const auto &l : stack.layers) {
      if (l.role == layer_role::eml) {
        eml_thick_m = std::max(l.thickness_nm, 1.0) * constants::nm_to_m;
        plqy_free   = std::clamp(l.material.plqy, constants::plqy_min,
                                 constants::plqy_max);
        eml_kind    = (l.material.emitter_kind == emitter_type::auto_detect)
                          ? emitter_type::tadf
                          : l.material.emitter_kind;
        break;
      }
    }
  }
  // Honor explicit caller override on params (including explicit tadf).
  const emitter_type kind =
      params.is_phosphorescent
          ? emitter_type::phosphorescence
          : (params.emitter_kind != emitter_type::auto_detect
                 ? params.emitter_kind
                 : eml_kind);

  // Apply cavity Purcell factor ONCE strictly to the emitting state radiative
  // rate, after anchoring free-space non-radiative rate to plqy_free (P0-1).
  const double f_cav = std::max(optical.mean_purcell_factor, 1.0e-3);
  double kr_s        = 0.0;
  double knr_s       = 0.0;
  double k_isc       = 0.0;
  double kr_t        = 0.0;
  double knr_t       = 0.0;
  double k_risc      = 0.0;

  if (kind == emitter_type::phosphorescence) {
    // Heavy-metal phosphorescent emitter: fast ISC to T1, radiative T1 -> S0.
    kr_s               = 0.0;
    knr_s              = 0.0;
    k_isc              = std::max(params.k_isc_inv_s, 1.0e11);
    k_risc             = 0.0;
    const double kr_t0 = std::max(params.kr_t_inv_s, 1.0e3);
    kr_t               = kr_t0 * f_cav;
    knr_t              = params.anchor_rates_to_plqy
                             ? (kr_t0 * ((1.0 - plqy_free) / plqy_free))
                             : params.knr_t_inv_s;
  } else if (kind == emitter_type::fluorescence) {
    // Conventional fluorescent emitter: radiative S1 -> S0, negligible RISC.
    const double kr_s0 = std::max(params.kr_s_inv_s, 1.0e5);
    kr_s               = kr_s0 * f_cav;
    knr_s              = params.anchor_rates_to_plqy
                             ? (kr_s0 * ((1.0 - plqy_free) / plqy_free))
                             : params.knr_s_inv_s;
    k_isc              = 0.0;
    k_risc             = 0.0;
    kr_t               = 0.0;
    knr_t              = std::max(params.knr_t_inv_s, 1.0e2);
  } else {
    // TADF / exciplex emitter: thermally activated RISC T1 -> S1, radiative S1
    // -> S0.
    const double kr_s0 = std::max(params.kr_s_inv_s, 1.0e5);
    kr_s               = kr_s0 * f_cav;
    knr_s              = params.anchor_rates_to_plqy
                             ? (kr_s0 * ((1.0 - plqy_free) / plqy_free))
                             : params.knr_s_inv_s;
    k_isc              = params.k_isc_inv_s;
    k_risc = compute_k_risc(k_isc, params.delta_est_ev, params.temperature_k);
    kr_t   = 0.0;
    knr_t  = params.knr_t_inv_s;
  }

  if (!std::isfinite(k_risc)) {
    return res;
  }
  res.k_risc_inv_s = k_risc;

  // Extract valid forward-bias positive-current DD curve points (filtering
  // reverse/sub-threshold noisy points) sorted by current density for smooth
  // interpolation of gamma(J), w_eff(J), and n_pol(J) (P1-7).
  bool has_forward_iv = false;
  double v_noise_cut  = 0.0;
  for (const auto &pt : electrical.iv_curve) {
    if (pt.voltage_v > 0.0) {
      has_forward_iv = true;
      if (!std::isfinite(pt.j_total_ma_cm2) || pt.j_total_ma_cm2 <= 0.0) {
        v_noise_cut = std::max(v_noise_cut, pt.voltage_v);
      }
    }
  }
  std::vector<const dd_iv_point *> pos_iv;
  pos_iv.reserve(electrical.iv_curve.size());
  for (const auto &pt : electrical.iv_curve) {
    if (pt.voltage_v > v_noise_cut && pt.voltage_v > 0.0 &&
        std::isfinite(pt.j_total_ma_cm2) && pt.j_total_ma_cm2 > 1.0e-6 &&
        std::isfinite(pt.charge_balance_gamma) &&
        pt.charge_balance_gamma >= 0.0) {
      pos_iv.push_back(&pt);
    }
  }
  if (pos_iv.empty() && has_forward_iv) {
    for (const auto &pt : electrical.iv_curve) {
      if (pt.voltage_v > v_noise_cut && pt.voltage_v > 0.0 &&
          std::isfinite(pt.j_total_ma_cm2) && pt.j_total_ma_cm2 > 1.0e-12 &&
          std::isfinite(pt.charge_balance_gamma) &&
          pt.charge_balance_gamma >= 0.0) {
        pos_iv.push_back(&pt);
      }
    }
  }
  std::sort(pos_iv.begin(), pos_iv.end(),
            [](const dd_iv_point *a, const dd_iv_point *b) {
              return a->j_total_ma_cm2 < b->j_total_ma_cm2;
            });

  const double ler_lm_w        = (optical.luminous_efficacy_lm_w > 1.0)
                                     ? optical.luminous_efficacy_lm_w
                                     : 450.0;
  const double e_ph_ev         = (optical.mean_photon_energy_ev > 0.5)
                                     ? optical.mean_photon_energy_ev
                                     : 2.38;
  const double cavity_plqy_ref = std::max(optical.cavity_plqy, 1.0e-6);

  // Build log-spaced current density sweep from 1e-3 to 500 mA/cm^2.
  const int n_pts = 55;
  res.rolloff_curve.reserve(static_cast<std::size_t>(n_pts));

  double eqe_max_val = 0.0;
  for (int i = 0; i < n_pts; ++i) {
    if (params.is_cancelled()) {
      res.success = false;
      return res;
    }
    const double log_j =
        -3.0 + (5.7 * static_cast<double>(i) / static_cast<double>(n_pts - 1));
    const double j_ma_cm2 = std::pow(10.0, log_j);
    const double j_a_m2   = j_ma_cm2 / constants::a_m2_to_ma_cm2;

    double gamma_j        = (pos_iv.empty() && has_forward_iv) ? 0.0 : 1.0;
    double w_eff_m        = eml_thick_m;
    double n_polaron      = 1.0e21 * std::sqrt(std::max(j_ma_cm2, 1.0e-6));

    if (!pos_iv.empty()) {
      if (j_ma_cm2 <= pos_iv.front()->j_total_ma_cm2) {
        const auto *p0 = pos_iv.front();
        gamma_j        = p0->charge_balance_gamma;
        if (p0->eml_recomb_width_m > 0.0) {
          w_eff_m = p0->eml_recomb_width_m;
        }
        if (p0->eml_polaron_density_m3 > 0.0) {
          n_polaron =
              p0->eml_polaron_density_m3 *
              std::sqrt(j_ma_cm2 / std::max(p0->j_total_ma_cm2, 1.0e-9));
        }
      } else if (j_ma_cm2 >= pos_iv.back()->j_total_ma_cm2) {
        // Endpoint clamping (never jumps back to max_gamma; fixes P1-7!).
        const auto *pn = pos_iv.back();
        gamma_j        = pn->charge_balance_gamma;
        if (pn->eml_recomb_width_m > 0.0) {
          w_eff_m = pn->eml_recomb_width_m;
        }
        if (pn->eml_polaron_density_m3 > 0.0) {
          n_polaron =
              pn->eml_polaron_density_m3 *
              std::sqrt(j_ma_cm2 / std::max(pn->j_total_ma_cm2, 1.0e-9));
        }
      } else {
        for (std::size_t k = 1U; k < pos_iv.size(); ++k) {
          if (pos_iv[k]->j_total_ma_cm2 >= j_ma_cm2) {
            const auto *pa  = pos_iv[k - 1U];
            const auto *pb  = pos_iv[k];
            const double la = std::log10(pa->j_total_ma_cm2);
            const double lb = std::log10(pb->j_total_ma_cm2);
            const double w =
                (lb > la + 1.0e-12)
                    ? std::clamp((log_j - la) / (lb - la), 0.0, 1.0)
                    : 1.0;
            gamma_j = pa->charge_balance_gamma * (1.0 - w) +
                      pb->charge_balance_gamma * w;
            if (pa->eml_recomb_width_m > 0.0 && pb->eml_recomb_width_m > 0.0) {
              w_eff_m = pa->eml_recomb_width_m * (1.0 - w) +
                        pb->eml_recomb_width_m * w;
            }
            if (pa->eml_polaron_density_m3 > 0.0 &&
                pb->eml_polaron_density_m3 > 0.0) {
              n_polaron = std::pow(
                  10.0, std::log10(pa->eml_polaron_density_m3) * (1.0 - w) +
                            std::log10(pb->eml_polaron_density_m3) * w);
            }
            break;
          }
        }
      }
      gamma_j = std::clamp(gamma_j, 0.0, 1.0);
    }

    const double g_gen =
        (gamma_j * j_a_m2) / (constants::elementary_charge *
                              std::max(w_eff_m, 0.5 * constants::nm_to_m));

    double n_s = 0.0;
    double n_t = 0.0;
    solve_coupled_ns_nt(g_gen, kr_s, knr_s, k_isc, kr_t, knr_t, k_risc,
                        params.k_tta_m3_s, params.k_tpa_m3_s, params.k_sta_m3_s,
                        params.k_spa_m3_s, params.tta_singlet_fraction,
                        n_polaron, n_s, n_t);

    const double r_rad = kr_s * n_s + kr_t * n_t;
    const double iqe =
        (g_gen > 0.0) ? std::clamp(r_rad / g_gen, 0.0, 1.0) : 0.0;
    const double eqe = gamma_j * iqe * optical.outcoupling_efficiency;

    // Exact photometric luminance from radiometric photon flux & TMM LER
    // (P0-3):
    //   L = J [A/m^2] * EQE * E_ph [eV] * LER [lm/W] / pi   [cd/m^2]
    const double lum_cd_m2 =
        (j_a_m2 * eqe * e_ph_ev * ler_lm_w) / constants::pi;

    exciton_point pt{};
    pt.j_ma_cm2            = j_ma_cm2;
    pt.luminance_cd_m2     = lum_cd_m2;
    pt.singlet_density_m3  = n_s;
    pt.triplet_density_m3  = n_t;
    pt.exciton_utilization = std::clamp(iqe / cavity_plqy_ref, 0.0, 1.0);
    pt.iq_efficiency       = iqe;
    pt.eqe                 = eqe;
    res.rolloff_curve.push_back(pt);

    if (eqe > eqe_max_val) {
      eqe_max_val = eqe;
    }
  }

  res.eqe_max = eqe_max_val;

  // Interpolate exact EQE at luminance L = 1000 cd/m^2 (fixes P0-3 hardcoded
  // 3 mA/cm^2).
  constexpr double k_target_lum = 1000.0;
  res.eqe_at_1000               = 0.0;
  bool found_1000               = false;
  double n_t_at_1000            = 1.0e21;
  for (std::size_t i = 1U; i < res.rolloff_curve.size(); ++i) {
    const auto &p0 = res.rolloff_curve[i - 1U];
    const auto &p1 = res.rolloff_curve[i];
    if (p0.luminance_cd_m2 <= k_target_lum &&
        p1.luminance_cd_m2 >= k_target_lum && p1.luminance_cd_m2 > 0.0) {
      const double l0 = std::log10(std::max(p0.luminance_cd_m2, 1.0e-12));
      const double l1 = std::log10(std::max(p1.luminance_cd_m2, 1.0e-12));
      const double lt = std::log10(k_target_lum);
      const double w  = (l1 > l0 + 1.0e-12)
                            ? std::clamp((lt - l0) / (l1 - l0), 0.0, 1.0)
                            : 1.0;
      res.eqe_at_1000 = p0.eqe * (1.0 - w) + p1.eqe * w;
      n_t_at_1000     = std::max(p0.triplet_density_m3 * (1.0 - w) +
                                     p1.triplet_density_m3 * w,
                                 1.0e18);
      found_1000      = true;
      break;
    }
  }
  res.reached_1000_cd_m2 = found_1000;
  if (!found_1000 && !res.rolloff_curve.empty()) {
    // Device luminance never reached 1000 cd/m^2 -> report endpoint value.
    res.eqe_at_1000 = res.rolloff_curve.back().eqe;
    n_t_at_1000 = std::max(res.rolloff_curve.back().triplet_density_m3, 1.0e18);
  }

  // Locate J50 via log-linear interpolation where EQE drops to 50% of eqe_max.
  res.j50_ma_cm2   = 500.0;
  bool passed_peak = false;
  for (std::size_t i = 0; i < res.rolloff_curve.size(); ++i) {
    const auto &pt = res.rolloff_curve[i];
    if (pt.eqe >= 0.99 * eqe_max_val) {
      passed_peak = true;
    }
    if (passed_peak && pt.eqe <= 0.5 * eqe_max_val) {
      if (i > 0U && res.rolloff_curve[i - 1U].eqe > 0.5 * eqe_max_val) {
        const auto &prev = res.rolloff_curve[i - 1U];
        const double w   = (prev.eqe - 0.5 * eqe_max_val) /
                         std::max(prev.eqe - pt.eqe, 1.0e-15);
        res.j50_ma_cm2 = std::pow(10.0, std::log10(prev.j_ma_cm2) * (1.0 - w) +
                                            std::log10(pt.j_ma_cm2) * w);
      } else {
        res.j50_ma_cm2 = pt.j_ma_cm2;
      }
      break;
    }
  }

  res.lt50_index_rel = 1.0e22 / n_t_at_1000;
  res.success        = true;
  return res;
}

} // namespace sim
