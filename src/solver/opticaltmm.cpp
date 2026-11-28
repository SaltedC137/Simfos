#include "solver/opticaltmm.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <numbers>
#include <vector>

#include "base/constants.hpp"
#include "base/scheduler.hpp"
#include "solver/simulator.hpp"
#include "utils/log.hpp"

namespace sim {
namespace {

using cplx = std::complex<double>;

struct optical_layer {
  cplx n_cplx         = {1.75, 0.0};
  double thickness_nm = 20.0;
};

struct dipole_sample {
  double z_minus_nm = 10.0;
  double z_plus_nm  = 10.0;
  double weight     = 1.0;
};

// Branch-safe complex square root with Im(kz) >= 0 (and Re(kz) >= 0 if Im == 0)
// avoiding catastrophic cancellation in evanescent waves.
inline cplx safe_kz_norm(cplx n_val, double u) noexcept {
  const cplx arg  = n_val * n_val - cplx(u * u, 0.0);
  const double re = arg.real();
  const double im = arg.imag();
  const double r  = std::hypot(re, im);
  double xr       = 0.0;
  double xi       = 0.0;
  if (re >= 0.0) {
    xr = std::sqrt(0.5 * (r + re));
    xi = (xr > 0.0) ? (0.5 * im / xr) : 0.0;
  } else {
    xi = std::sqrt(0.5 * (r - re));
    xr = (xi > 0.0) ? (0.5 * std::abs(im) / xi) : 0.0;
    if (im < 0.0) {
      xi = -xi;
    }
  }
  if (xi < 0.0 || (xi == 0.0 && xr < 0.0)) {
    xr = -xr;
    xi = -xi;
  }
  return {xr, xi};
}

inline void fresnel_rt(cplx n_a, cplx kz_a, cplx n_b, cplx kz_b, bool is_tm,
                       cplx &r_ab, cplx &t_ab) noexcept {
  if (!is_tm) {
    const cplx denom = kz_a + kz_b;
    r_ab             = (kz_a - kz_b) / denom;
    t_ab             = (2.0 * kz_a) / denom;
  } else {
    const cplx na2   = n_a * n_a;
    const cplx nb2   = n_b * n_b;
    const cplx denom = nb2 * kz_a + na2 * kz_b;
    r_ab             = (nb2 * kz_a - na2 * kz_b) / denom;
    t_ab             = (2.0 * n_a * n_b * kz_a) / denom;
  }
}

// Overflow-proof recursive Airy reflection/transmission starting from
// `start_idx` outward in direction `step` (-1 toward substrate index 0,
// +1 toward air index N-1).
void compute_half_stack_rt(const std::vector<optical_layer> &layers,
                           int start_idx, int step, double lambda_nm, double u,
                           bool is_tm, cplx &r_cum, cplx &t_cum) noexcept {
  const double k0 = 2.0 * constants::pi / lambda_nm;
  const int end   = (step < 0) ? 0 : static_cast<int>(layers.size()) - 1;

  r_cum           = cplx(0.0, 0.0);
  t_cum           = cplx(1.0, 0.0);
  if (start_idx == end) {
    return;
  }

  int curr = end - step;
  while (curr != start_idx - step) {
    const int next    = curr + step;
    const cplx n_curr = layers[static_cast<std::size_t>(curr)].n_cplx;
    const cplx n_next = layers[static_cast<std::size_t>(next)].n_cplx;
    const cplx kz_c   = safe_kz_norm(n_curr, u);
    const cplx kz_n   = safe_kz_norm(n_next, u);

    cplx r_if{};
    cplx t_if{};
    fresnel_rt(n_curr, kz_c, n_next, kz_n, is_tm, r_if, t_if);

    cplx phase_one(1.0, 0.0);
    if (next != end) {
      const double d_next = layers[static_cast<std::size_t>(next)].thickness_nm;
      phase_one           = std::exp(cplx(0.0, 1.0) * (k0 * kz_n * d_next));
    }
    const cplx phase_two = phase_one * phase_one;
    const cplx denom     = cplx(1.0, 0.0) + r_if * r_cum * phase_two;

    r_cum                = (r_if + r_cum * phase_two) / denom;
    t_cum                = (t_if * t_cum * phase_one) / denom;

    if (curr == start_idx) {
      break;
    }
    curr -= step;
  }
}

// Evaluates singularity-free CPS integrands for propagating angles
// (u_e = sin(theta), du_e = cos(theta) dtheta) integrated over multi-z dipole
// profile, reusing the half-stack reflection/transmission coefficients once.
void evaluate_cps_propagating(const std::vector<optical_layer> &layers,
                              int emit_idx,
                              const std::vector<dipole_sample> &dipoles,
                              double horiz_ratio, double lambda_nm,
                              double theta, double n_sub, double &kt_dtheta,
                              double &ks_s_dtheta,
                              double &ks_p_dtheta) noexcept {
  const double k0  = 2.0 * constants::pi / lambda_nm;
  const cplx n_e   = layers[static_cast<std::size_t>(emit_idx)].n_cplx;
  const double ne  = std::max(n_e.real(), 1.0);
  const double ue  = std::sin(theta);
  const double ce  = std::cos(theta);
  const double u   = ne * ue;
  const cplx kz_e  = safe_kz_norm(n_e, u);
  const double kzr = std::max(kz_e.real(), 1.0e-12);

  cplx rm_s{};
  cplx tm_s{};
  cplx rp_s{};
  cplx tp_s{};
  cplx rm_p{};
  cplx tm_p{};
  cplx rp_p{};
  cplx tp_p{};
  compute_half_stack_rt(layers, emit_idx, -1, lambda_nm, u, false, rm_s, tm_s);
  compute_half_stack_rt(layers, emit_idx, +1, lambda_nm, u, false, rp_s, tp_s);
  compute_half_stack_rt(layers, emit_idx, -1, lambda_nm, u, true, rm_p, tm_p);
  compute_half_stack_rt(layers, emit_idx, +1, lambda_nm, u, true, rp_p, tp_p);

  const bool into_sub = (u < n_sub - 1.0e-9);
  const double kz_sub =
      into_sub ? std::sqrt(std::max(0.0, n_sub * n_sub - u * u)) : 0.0;
  const double poynting_pref = into_sub ? (kz_sub / kzr) : 0.0;

  double acc_tot             = 0.0;
  double acc_ss              = 0.0;
  double acc_sp              = 0.0;

  for (const auto &dip : dipoles) {
    const cplx ph_m   = std::exp(cplx(0.0, 1.0) * (k0 * kz_e * dip.z_minus_nm));
    const cplx ph_p   = std::exp(cplx(0.0, 1.0) * (k0 * kz_e * dip.z_plus_nm));

    const cplx am_s   = rm_s * ph_m * ph_m;
    const cplx ap_s   = rp_s * ph_p * ph_p;
    const cplx am_p   = rm_p * ph_m * ph_m;
    const cplx ap_p   = rp_p * ph_p * ph_p;
    const cplx den_s  = cplx(1.0, 0.0) - am_s * ap_s;
    const cplx den_p  = cplx(1.0, 0.0) - am_p * ap_p;

    const cplx g_perp = ((1.0 + am_p) * (1.0 + ap_p)) / den_p;
    const cplx g_par_s = ((1.0 + am_s) * (1.0 + ap_s)) / den_s;
    const cplx g_par_p = ((1.0 - am_p) * (1.0 - ap_p)) / den_p;

    // Exact cancellation of 1/cos(theta) against du_e = cos(theta) dtheta:
    const double k_perp = 1.5 * ue * ue * ue * std::real(g_perp);
    const double k_par  = 0.75 * ue * std::real(g_par_s + ce * ce * g_par_p);
    const double kt_i =
        std::max(0.0, horiz_ratio * k_par + (1.0 - horiz_ratio) * k_perp);
    acc_tot += dip.weight * kt_i;

    if (into_sub) {
      const cplx e_out_s   = tm_s * ph_m * (cplx(1.0, 0.0) + ap_s) / den_s;
      const cplx e_out_p_h = tm_p * ph_m * (cplx(1.0, 0.0) - ap_p) / den_p;
      const cplx e_out_p_v = tm_p * ph_m * (cplx(1.0, 0.0) + ap_p) / den_p;

      const double ks_s_i =
          horiz_ratio * 0.375 * ue * poynting_pref * std::norm(e_out_s);
      const double ks_p_i =
          (horiz_ratio * 0.375 * ue * ce * ce * std::norm(e_out_p_h) +
           (1.0 - horiz_ratio) * 0.75 * ue * ue * ue * std::norm(e_out_p_v)) *
          poynting_pref;

      // Guard numerical rounding so emitted substrate power never exceeds
      // total.
      const double s_sum = ks_s_i + ks_p_i;
      if (s_sum > kt_i && s_sum > 0.0) {
        const double sc = kt_i / s_sum;
        acc_ss += dip.weight * ks_s_i * sc;
        acc_sp += dip.weight * ks_p_i * sc;
      } else {
        acc_ss += dip.weight * std::max(0.0, ks_s_i);
        acc_sp += dip.weight * std::max(0.0, ks_p_i);
      }
    }
  }

  kt_dtheta   = acc_tot;
  ks_s_dtheta = acc_ss;
  ks_p_dtheta = acc_sp;
}

// Singularity-free evanescent-wave CPS integrand via u_e = cosh(s),
// du_e = sinh(s) ds, h_e = i*sinh(s) => u_e*du_e/h_e = -i*cosh(s) ds.
double evaluate_cps_evanescent(const std::vector<optical_layer> &layers,
                               int emit_idx,
                               const std::vector<dipole_sample> &dipoles,
                               double horiz_ratio, double lambda_nm,
                               double s_var) noexcept {
  const double k0 = 2.0 * constants::pi / lambda_nm;
  const cplx n_e  = layers[static_cast<std::size_t>(emit_idx)].n_cplx;
  const double ne = std::max(n_e.real(), 1.0);
  const double ch = std::cosh(s_var);
  const double sh = std::sinh(s_var);
  const double u  = ne * ch;
  const cplx kz_e = safe_kz_norm(n_e, u);

  cplx rm_s{};
  cplx tm_s{};
  cplx rp_s{};
  cplx tp_s{};
  cplx rm_p{};
  cplx tm_p{};
  cplx rp_p{};
  cplx tp_p{};
  compute_half_stack_rt(layers, emit_idx, -1, lambda_nm, u, false, rm_s, tm_s);
  compute_half_stack_rt(layers, emit_idx, +1, lambda_nm, u, false, rp_s, tp_s);
  compute_half_stack_rt(layers, emit_idx, -1, lambda_nm, u, true, rm_p, tm_p);
  compute_half_stack_rt(layers, emit_idx, +1, lambda_nm, u, true, rp_p, tp_p);

  double acc_tot = 0.0;
  for (const auto &dip : dipoles) {
    const cplx ph_m   = std::exp(cplx(0.0, 1.0) * (k0 * kz_e * dip.z_minus_nm));
    const cplx ph_p   = std::exp(cplx(0.0, 1.0) * (k0 * kz_e * dip.z_plus_nm));
    const cplx am_s   = rm_s * ph_m * ph_m;
    const cplx ap_s   = rp_s * ph_p * ph_p;
    const cplx am_p   = rm_p * ph_m * ph_m;
    const cplx ap_p   = rp_p * ph_p * ph_p;
    const cplx den_s  = cplx(1.0, 0.0) - am_s * ap_s;
    const cplx den_p  = cplx(1.0, 0.0) - am_p * ap_p;

    const cplx g_perp = ((1.0 + am_p) * (1.0 + ap_p)) / den_p;
    const cplx g_par_s = ((1.0 + am_s) * (1.0 + ap_s)) / den_s;
    const cplx g_par_p = ((1.0 - am_p) * (1.0 - ap_p)) / den_p;

    // Re[(-i) * g] = +Im(g), and h_e^2 = -sinh^2(s).
    const double k_perp = 1.5 * ch * ch * ch * std::imag(g_perp);
    const double k_par  = 0.75 * ch * std::imag(g_par_s - sh * sh * g_par_p);
    acc_tot += dip.weight * std::max(0.0, horiz_ratio * k_par +
                                              (1.0 - horiz_ratio) * k_perp);
  }
  return acc_tot;
}

// Polarized glass-air Fresnel reflection/transmission with thick-substrate
// incoherent Fabry-Perot multiple bounce factor:
//   T_eff^{s,p} = T_ga^{s,p} / (1 - R_ga^{s,p} * R_stack_from_sub^{s,p}).
void glass_air_effective_trans(const std::vector<optical_layer> &layers,
                               double lambda_nm, double u, double n_sub,
                               double &t_eff_s, double &t_eff_p) noexcept {
  if (u >= 1.0 - 1.0e-9) {
    t_eff_s = 0.0;
    t_eff_p = 0.0;
    return;
  }
  const double cos_air = std::sqrt(std::max(0.0, 1.0 - u * u));
  const double cos_sub =
      std::sqrt(std::max(0.0, 1.0 - (u / n_sub) * (u / n_sub)));
  const double rs_ga =
      (n_sub * cos_sub - cos_air) / (n_sub * cos_sub + cos_air);
  const double rp_ga =
      (cos_sub - n_sub * cos_air) / (cos_sub + n_sub * cos_air);
  const double r_ga_s = rs_ga * rs_ga;
  const double r_ga_p = rp_ga * rp_ga;
  const double t_ga_s = 1.0 - r_ga_s;
  const double t_ga_p = 1.0 - r_ga_p;

  cplx r_sub_s{};
  cplx t_sub_s{};
  cplx r_sub_p{};
  cplx t_sub_p{};
  compute_half_stack_rt(layers, 0, +1, lambda_nm, u, false, r_sub_s, t_sub_s);
  compute_half_stack_rt(layers, 0, +1, lambda_nm, u, true, r_sub_p, t_sub_p);

  const double r_stack_s = std::clamp(std::norm(r_sub_s), 0.0, 0.999999);
  const double r_stack_p = std::clamp(std::norm(r_sub_p), 0.0, 0.999999);

  t_eff_s                = t_ga_s / std::max(1.0 - r_ga_s * r_stack_s, 1.0e-9);
  t_eff_p                = t_ga_p / std::max(1.0 - r_ga_p * r_stack_p, 1.0e-9);
}

// Exact normal-incidence (theta = 0 deg, u = 0) air-side spectral radiance
// density dP_air / dOmega_air |_{u=0} (up to 1/(2*pi) constant) including
// Snell etendue factor 1 / n_e(lambda)^2 and thick-substrate multiple bounces.
double evaluate_cps_normal_air(const std::vector<optical_layer> &layers,
                               int emit_idx,
                               const std::vector<dipole_sample> &dipoles,
                               double horiz_ratio, double lambda_nm,
                               double n_sub) noexcept {
  if (horiz_ratio <= 0.0) {
    return 0.0;
  }
  const double k0  = 2.0 * constants::pi / lambda_nm;
  const cplx n_e   = layers[static_cast<std::size_t>(emit_idx)].n_cplx;
  const double ne  = std::max(n_e.real(), 1.0);
  const cplx kz_e  = safe_kz_norm(n_e, 0.0);
  const double kzr = std::max(kz_e.real(), 1.0e-12);

  cplx rm_s{};
  cplx tm_s{};
  cplx rp_s{};
  cplx tp_s{};
  compute_half_stack_rt(layers, emit_idx, -1, lambda_nm, 0.0, false, rm_s,
                        tm_s);
  compute_half_stack_rt(layers, emit_idx, +1, lambda_nm, 0.0, false, rp_s,
                        tp_s);

  double t_eff_s = 0.0;
  double t_eff_p = 0.0;
  glass_air_effective_trans(layers, lambda_nm, 0.0, n_sub, t_eff_s, t_eff_p);

  double acc_norm = 0.0;
  for (const auto &dip : dipoles) {
    const cplx ph_m    = std::exp(cplx(0.0, 1.0) * (k0 * kz_e * dip.z_minus_nm));
    const cplx ph_p    = std::exp(cplx(0.0, 1.0) * (k0 * kz_e * dip.z_plus_nm));
    const cplx am_s    = rm_s * ph_m * ph_m;
    const cplx ap_s    = rp_s * ph_p * ph_p;
    const cplx den_s   = cplx(1.0, 0.0) - am_s * ap_s;
    const cplx e_out_s = tm_s * ph_m * (cplx(1.0, 0.0) + ap_s) / den_s;
    acc_norm += dip.weight * std::norm(e_out_s);
  }

  const double poynting_pref = n_sub / kzr;
  return std::max(0.0, (horiz_ratio * 0.75 * poynting_pref * t_eff_s *
                        acc_norm) /
                           (ne * ne));
}

// Builds binned multi-z dipole quadrature samples inside the EML from the
// electrical recombination profile. Contract: recomb_weights must already be
// cell-integrated weights (R(z_i) * dz_i, as supplied by simulator.cpp), so
// weights are accumulated directly per bin without re-multiplying by dz_i and
// normalized across EML bins.
std::vector<dipole_sample>
build_dipole_samples(double eml_z_start_nm, double eml_thick_nm,
                     const std::vector<double> &recomb_z_nm,
                     const std::vector<double> &recomb_weights, int max_z_pts) {
  std::vector<dipole_sample> samples;
  const int n_bins = std::clamp(max_z_pts, 1, 15);

  if (recomb_z_nm.empty() || recomb_z_nm.size() != recomb_weights.size()) {
    samples.push_back({0.5 * eml_thick_nm, 0.5 * eml_thick_nm, 1.0});
    return samples;
  }

  std::vector<double> bin_w(static_cast<std::size_t>(n_bins), 0.0);
  std::vector<double> bin_z(static_cast<std::size_t>(n_bins), 0.0);
  double total_w = 0.0;

  for (std::size_t i = 0; i < recomb_z_nm.size(); ++i) {
    const double z_local = recomb_z_nm[i] - eml_z_start_nm;
    const double w       = recomb_weights[i];
    if (z_local < 0.0 || z_local > eml_thick_nm || !std::isfinite(w) ||
        w <= 0.0) {
      continue;
    }
    const int b = std::clamp(
        static_cast<int>((z_local / std::max(eml_thick_nm, 1.0e-6)) * n_bins),
        0, n_bins - 1);
    bin_w[static_cast<std::size_t>(b)] += w;
    bin_z[static_cast<std::size_t>(b)] += w * z_local;
    total_w += w;
  }

  if (total_w <= 0.0) {
    samples.push_back({0.5 * eml_thick_nm, 0.5 * eml_thick_nm, 1.0});
    return samples;
  }

  for (int b = 0; b < n_bins; ++b) {
    const double wb = bin_w[static_cast<std::size_t>(b)];
    if (wb <= 1.0e-6 * total_w) {
      continue;
    }
    const double z_loc = std::clamp(bin_z[static_cast<std::size_t>(b)] / wb,
                                    0.02 * eml_thick_nm, 0.98 * eml_thick_nm);
    samples.push_back({z_loc, eml_thick_nm - z_loc, wb / total_w});
  }
  if (samples.empty()) {
    samples.push_back({0.5 * eml_thick_nm, 0.5 * eml_thick_nm, 1.0});
  } else {
    double w_renorm = 0.0;
    for (const auto &s : samples) {
      w_renorm += s.weight;
    }
    for (auto &s : samples) {
      s.weight /= w_renorm;
    }
  }
  return samples;
}

} // namespace

void optical_tmm_solver::cie1931_xyz_bar(double lambda_nm, double &x_bar,
                                         double &y_bar,
                                         double &z_bar) noexcept {
  // Wyman, Sloan & Shirley, Journal of Computer Graphics Techniques 2(2), 2013.
  const double t1 =
      (lambda_nm - 442.0) * ((lambda_nm < 442.0) ? 0.0624 : 0.0374);
  const double t2 =
      (lambda_nm - 599.8) * ((lambda_nm < 599.8) ? 0.0264 : 0.0323);
  const double t3 =
      (lambda_nm - 501.1) * ((lambda_nm < 501.1) ? 0.0490 : 0.0382);
  x_bar = 0.362 * std::exp(-0.5 * t1 * t1) + 1.056 * std::exp(-0.5 * t2 * t2) -
          0.065 * std::exp(-0.5 * t3 * t3);

  const double u1 =
      (lambda_nm - 568.8) * ((lambda_nm < 568.8) ? 0.0213 : 0.0247);
  const double u2 =
      (lambda_nm - 530.9) * ((lambda_nm < 530.9) ? 0.0613 : 0.0322);
  y_bar = 0.821 * std::exp(-0.5 * u1 * u1) + 0.286 * std::exp(-0.5 * u2 * u2);

  const double v1 =
      (lambda_nm - 437.0) * ((lambda_nm < 437.0) ? 0.0845 : 0.0278);
  const double v2 =
      (lambda_nm - 459.0) * ((lambda_nm < 459.0) ? 0.0385 : 0.0725);
  z_bar = 1.217 * std::exp(-0.5 * v1 * v1) + 0.681 * std::exp(-0.5 * v2 * v2);
}

tmm_result
optical_tmm_solver::solve(const device_stack &stack, const tmm_config &cfg,
                          const std::vector<double> &recomb_z_nm,
                          const std::vector<double> &recomb_weights) const {
  const auto t_start = std::chrono::steady_clock::now();
  tmm_result res{};

  if (cfg.is_cancelled()) {
    res.success = false;
    res.message = "Simulation cancelled";
    return res;
  }

  if (stack.layers.empty() || cfg.num_wavelengths < 2 || cfg.num_u_air <= 0 ||
      cfg.num_u_substrate <= 0 || cfg.num_u_waveguide <= 0 ||
      cfg.num_u_spp <= 0 || cfg.lambda_max_nm <= cfg.lambda_min_nm) {
    res.success = false;
    res.message =
        "Invalid optical stack, wavelength grid, or quadrature config";
    return res;
  }

  // Locate emitting layer: strictly prioritize explicit is_emitting flag first.
  int eml_stack_idx = -1;
  for (int i = 0; i < static_cast<int>(stack.layers.size()); ++i) {
    if (stack.layers[static_cast<std::size_t>(i)].is_emitting) {
      eml_stack_idx = i;
      break;
    }
  }
  if (eml_stack_idx < 0) {
    for (int i = 0; i < static_cast<int>(stack.layers.size()); ++i) {
      if (stack.layers[static_cast<std::size_t>(i)].role == layer_role::eml) {
        eml_stack_idx = i;
        break;
      }
    }
  }
  if (eml_stack_idx < 0) {
    eml_stack_idx = static_cast<int>(stack.layers.size()) / 2;
  }

  const auto &eml_layer = stack.layers[static_cast<std::size_t>(eml_stack_idx)];
  const double plqy_free = std::clamp(eml_layer.material.plqy,
                                      constants::plqy_min, constants::plqy_max);
  const double lambda_peak = eml_layer.material.lambda_em_nm;
  const double fwhm        = std::max(eml_layer.material.fwhm_nm, 15.0);
  const double horiz_ratio =
      std::clamp(eml_layer.material.dipole_horizontal_ratio, 0.0, 1.0);

  // Build full optical stack specification (including optical_only layers such
  // as 10 nm HAT-CN!): [Substrate, Anode, Layers..., Cathode, Air].
  struct optical_layer_spec {
    double n_scalar     = 1.75;
    double k_scalar     = 0.0;
    double thickness_nm = 20.0;
    const nk_dispersion_table *dispersion = nullptr;
  };
  std::vector<optical_layer_spec> layer_specs;
  layer_specs.reserve(stack.layers.size() + 4U);
  layer_specs.push_back(
      {std::max(stack.substrate_n, 1.0), 0.0, 0.0,
       stack.substrate_dispersion_nk.empty() ? nullptr
                                             : &stack.substrate_dispersion_nk});
  layer_specs.push_back(
      {stack.anode_n, stack.anode_k, stack.anode_thickness_nm,
       stack.anode_dispersion_nk.empty() ? nullptr
                                         : &stack.anode_dispersion_nk});

  // Electrical z=0 starts at the first non-optical_only layer.
  double elec_eml_z_start_nm = 0.0;
  for (int i = 0; i < static_cast<int>(stack.layers.size()); ++i) {
    const auto &l = stack.layers[static_cast<std::size_t>(i)];
    if (i < eml_stack_idx && !l.optical_only) {
      elec_eml_z_start_nm += l.thickness_nm;
    }
    layer_specs.push_back(
        {l.material.refractive_index_n, l.material.extinction_coeff_k,
         l.thickness_nm,
         l.material.dispersion_nk.empty() ? nullptr
                                          : &l.material.dispersion_nk});
  }
  layer_specs.push_back(
      {stack.cathode_n, stack.cathode_k, stack.cathode_thickness_nm,
       stack.cathode_dispersion_nk.empty() ? nullptr
                                           : &stack.cathode_dispersion_nk});
  layer_specs.push_back({1.0, 0.0, 0.0, nullptr});

  const std::size_t n_opt_layers = layer_specs.size();
  const int emit_opt_idx         = 2 + eml_stack_idx;
  const double eml_thick_nm      = std::max(eml_layer.thickness_nm, 1.0);
  const std::vector<dipole_sample> dipoles =
      build_dipole_samples(elec_eml_z_start_nm, eml_thick_nm, recomb_z_nm,
                           recomb_weights, cfg.max_dipole_z_pts);

  // Prepare wavelength grid and normalized photon-number PL spectrum s0(lam)
  // using composite trapezoidal wavelength quadrature.
  const int n_lam = cfg.num_wavelengths;
  res.wavelengths_nm.resize(static_cast<std::size_t>(n_lam));
  res.pl_spectrum_norm.resize(static_cast<std::size_t>(n_lam));
  res.el_spectrum_norm.resize(static_cast<std::size_t>(n_lam));
  res.el_spectrum_normal_norm.resize(static_cast<std::size_t>(n_lam));
  res.purcell_factor.resize(static_cast<std::size_t>(n_lam));
  res.eta_out_lambda.resize(static_cast<std::size_t>(n_lam));

  const double d_lam =
      (cfg.lambda_max_nm - cfg.lambda_min_nm) / static_cast<double>(n_lam - 1);
  auto trap_weight = [&](int i) noexcept -> double {
    return (i == 0 || i + 1 == n_lam) ? (0.5 * d_lam) : d_lam;
  };

  double pl_area = 0.0;
  for (int i = 0; i < n_lam; ++i) {
    const double lam = cfg.lambda_min_nm + static_cast<double>(i) * d_lam;
    res.wavelengths_nm[static_cast<std::size_t>(i)] = lam;
    const double diff = (lam - lambda_peak) / fwhm;
    const double val  = std::exp(-4.0 * std::numbers::ln2 * diff * diff);
    res.pl_spectrum_norm[static_cast<std::size_t>(i)] = val;
    pl_area += val * trap_weight(i);
  }
  if (pl_area > 0.0) {
    for (double &v : res.pl_spectrum_norm) {
      v /= pl_area;
    }
  }

  // Evaluate per-wavelength complex refractive indices n(lam), k(lam) via
  // MFEM TableCoefficient-style linear interpolation (exact scalar fallback
  // when dispersion_nk is empty).
  std::vector<double> n_real_wl(static_cast<std::size_t>(n_lam) * n_opt_layers);
  std::vector<double> k_imag_wl(static_cast<std::size_t>(n_lam) * n_opt_layers);
  std::vector<double> layer_max_k(n_opt_layers, 0.0);
  double max_ne = 1.0;

  for (int i = 0; i < n_lam; ++i) {
    const double lam        = res.wavelengths_nm[static_cast<std::size_t>(i)];
    const std::size_t row_o = static_cast<std::size_t>(i) * n_opt_layers;
    for (std::size_t l = 0; l < n_opt_layers; ++l) {
      const auto &sp = layer_specs[l];
      double nr      = sp.n_scalar;
      double ki      = sp.k_scalar;
      if (sp.dispersion != nullptr) {
        sp.dispersion->evaluate(lam, sp.n_scalar, sp.k_scalar, nr, ki);
      }
      nr = std::max(nr, 1.0e-4);
      ki = std::max(ki, 0.0);
      if (l == 0U) {
        nr = std::max(nr, 1.0);
        ki = 0.0; // Semi-infinite transparent substrate half-space
      } else if (l + 1U == n_opt_layers) {
        nr = 1.0;
        ki = 0.0; // Semi-infinite air half-space
      }
      n_real_wl[row_o + l] = nr;
      k_imag_wl[row_o + l] = ki;
      layer_max_k[l]       = std::max(layer_max_k[l], ki);
    }
    max_ne = std::max(
        max_ne, n_real_wl[row_o + static_cast<std::size_t>(emit_opt_idx)]);
  }

  std::vector<double> air_power_arr(static_cast<std::size_t>(n_lam), 0.0);
  std::vector<double> air_normal_arr(static_cast<std::size_t>(n_lam), 0.0);
  std::vector<double> sub_power_arr(static_cast<std::size_t>(n_lam), 0.0);
  std::vector<double> wg_power_arr(static_cast<std::size_t>(n_lam), 0.0);
  std::vector<double> spp_power_arr(static_cast<std::size_t>(n_lam), 0.0);
  std::vector<double> abs_power_arr(static_cast<std::size_t>(n_lam), 0.0);

  // Dynamically extend u_max when emitter is close to any lossy/metallic layer
  // (max_lam k(lam) > 0.5) on either the anode side (e.g. Ag/Au top-emitting
  // anodes) or the cathode side so high-k near-field quenching is not
  // truncated (P1-6).
  bool has_lossy_neighbor = false;
  double d_abs_min        = 1.0e9;
  {
    double dist_nm = 0.0;
    for (int idx = emit_opt_idx - 1; idx >= 1; --idx) {
      const auto u_idx = static_cast<std::size_t>(idx);
      if (layer_max_k[u_idx] > 0.5 && layer_specs[u_idx].thickness_nm > 0.0) {
        d_abs_min          = std::min(d_abs_min, dist_nm + 0.1 * eml_thick_nm);
        has_lossy_neighbor = true;
      }
      dist_nm += std::max(layer_specs[u_idx].thickness_nm, 0.0);
    }
    dist_nm = 0.0;
    for (int idx = emit_opt_idx + 1;
         idx + 1 < static_cast<int>(n_opt_layers); ++idx) {
      const auto u_idx = static_cast<std::size_t>(idx);
      if (layer_max_k[u_idx] > 0.5 && layer_specs[u_idx].thickness_nm > 0.0) {
        d_abs_min          = std::min(d_abs_min, dist_nm + 0.1 * eml_thick_nm);
        has_lossy_neighbor = true;
      }
      dist_nm += std::max(layer_specs[u_idx].thickness_nm, 0.0);
    }
  }
  const double u_nearfield =
      has_lossy_neighbor
          ? std::min(12.0, (lambda_peak / (2.0 * constants::pi *
                                           std::max(d_abs_min, 5.0))) *
                               3.5)
          : 0.0;
  const double u_max = std::max({cfg.u_max, max_ne + 1.0, u_nearfield});

  bool used_gpu = false;
  if (cfg.is_cancelled()) {
    res.success = false;
    res.message = "Simulation cancelled";
    return res;
  }
  if (cfg.use_gpu_if_avail && oled_sim_cuda_tmm_available() != 0) {
    std::vector<double> th_arr(n_opt_layers);
    for (std::size_t idx = 0; idx < n_opt_layers; ++idx) {
      th_arr[idx] = layer_specs[idx].thickness_nm;
    }
    std::vector<double> z_fracs(dipoles.size());
    std::vector<double> z_wgts(dipoles.size());
    for (std::size_t d = 0; d < dipoles.size(); ++d) {
      z_fracs[d] = dipoles[d].z_minus_nm / eml_thick_nm;
      z_wgts[d]  = dipoles[d].weight;
    }

    const int rc = oled_sim_cuda_tmm_spectrum_dispersive(
        static_cast<int>(n_opt_layers), th_arr.data(), n_real_wl.data(),
        k_imag_wl.data(), emit_opt_idx, static_cast<int>(dipoles.size()),
        z_fracs.data(), z_wgts.data(), horiz_ratio, u_max, n_lam,
        res.wavelengths_nm.data(), cfg.num_u_air, cfg.num_u_substrate,
        cfg.num_u_waveguide, cfg.num_u_spp, res.purcell_factor.data(),
        air_power_arr.data(), sub_power_arr.data(), wg_power_arr.data(),
        spp_power_arr.data(), abs_power_arr.data(), air_normal_arr.data());
    if (rc == 0) {
      used_gpu = true;
      for (int i = 0; i < n_lam; ++i) {
        const auto idx          = static_cast<std::size_t>(i);
        res.eta_out_lambda[idx] = std::clamp(
            air_power_arr[idx] / std::max(res.purcell_factor[idx], 1.0e-12),
            0.0, 1.0);
      }
      LOG(INFO) << "Optical TMM executed on CUDA GPU (" << n_lam
                << " wavelengths, " << dipoles.size() << " z-points)";
    } else {
      LOG(WARNING) << "CUDA Optical TMM failed (rc=" << rc
                   << ", layers=" << n_opt_layers
                   << ", z_pts=" << dipoles.size()
                   << "); falling back to CPU TMM solver";
    }
  }

  if (!used_gpu) {
    auto &sched = base::task_scheduler::instance();
    std::atomic<bool> cancelled_hit{false};
    sched.parallel_for(
        0, static_cast<std::size_t>(n_lam), [&](std::size_t idx) {
          if (cfg.is_cancelled()) {
            cancelled_hit.store(true, std::memory_order_relaxed);
            return;
          }
          const double lam        = res.wavelengths_nm[idx];
          const std::size_t row_o = idx * n_opt_layers;

          std::vector<optical_layer> opt_layers_wl(n_opt_layers);
          for (std::size_t l = 0; l < n_opt_layers; ++l) {
            opt_layers_wl[l] = {cplx(n_real_wl[row_o + l], k_imag_wl[row_o + l]),
                                layer_specs[l].thickness_nm};
          }

          const double n_sub = std::max(n_real_wl[row_o + 0U], 1.0);
          const double n_e   = std::max(
              n_real_wl[row_o + static_cast<std::size_t>(emit_opt_idx)], 1.0);

          // Singularity-free angle boundaries in emitting layer at this lambda:
          //   theta_air = asin(min(1.0, n_e) / n_e)
          //   theta_sub = asin(min(n_sub, n_e) / n_e)
          //   theta_max = pi / 2 (u = n_e)
          const double theta_air = std::asin(std::clamp(1.0 / n_e, 0.0, 1.0));
          const double theta_sub = std::asin(std::clamp(n_sub / n_e, 0.0, 1.0));
          const double theta_end = 0.5 * constants::pi;
          const double s_end     = std::acosh(std::max(u_max / n_e, 1.0001));

          double p_tot_r1 = 0.0;
          double p_air    = 0.0;
          double p_tot_r2 = 0.0;
          double p_sub    = 0.0;
          double p_wg     = 0.0;
          double p_spp    = 0.0;

          // Region 1: Air outcoupling cone theta in [0, theta_air] (0 <= u <
          // 1).
          if (theta_air > 1.0e-9) {
            const double dth = theta_air / static_cast<double>(cfg.num_u_air);
            for (int k = 0; k < cfg.num_u_air; ++k) {
              const double th = (static_cast<double>(k) + 0.5) * dth;
              const double u  = n_e * std::sin(th);
              double kt       = 0.0;
              double ks_s     = 0.0;
              double ks_p     = 0.0;
              evaluate_cps_propagating(opt_layers_wl, emit_opt_idx, dipoles,
                                       horiz_ratio, lam, th, n_sub, kt, ks_s,
                                       ks_p);
              double t_eff_s = 0.0;
              double t_eff_p = 0.0;
              glass_air_effective_trans(opt_layers_wl, lam, u, n_sub, t_eff_s,
                                        t_eff_p);
              const double air_k =
                  std::min(kt, ks_s * t_eff_s + ks_p * t_eff_p);
              p_tot_r1 += kt * dth;
              p_air += air_k * dth;
            }
          }

          // Region 2: Substrate trapped mode theta in [theta_air, theta_sub]
          // (1 <= u < n_sub). Only power transmitted into substrate enters
          // p_sub; the remainder (kt - ks) is electrode/stack absorption!
          if (theta_sub > theta_air + 1.0e-9) {
            const double dth = (theta_sub - theta_air) /
                               static_cast<double>(cfg.num_u_substrate);
            for (int k = 0; k < cfg.num_u_substrate; ++k) {
              const double th =
                  theta_air + (static_cast<double>(k) + 0.5) * dth;
              double kt   = 0.0;
              double ks_s = 0.0;
              double ks_p = 0.0;
              evaluate_cps_propagating(opt_layers_wl, emit_opt_idx, dipoles,
                                       horiz_ratio, lam, th, n_sub, kt, ks_s,
                                       ks_p);
              p_tot_r2 += kt * dth;
              p_sub += std::min(kt, ks_s + ks_p) * dth;
            }
          }

          // Region 3: Organic waveguide mode theta in [theta_sub, pi/2]
          // (n_sub <= u < n_e).
          if (theta_end > theta_sub + 1.0e-9) {
            const double dth = (theta_end - theta_sub) /
                               static_cast<double>(cfg.num_u_waveguide);
            for (int k = 0; k < cfg.num_u_waveguide; ++k) {
              const double th =
                  theta_sub + (static_cast<double>(k) + 0.5) * dth;
              double kt   = 0.0;
              double ks_s = 0.0;
              double ks_p = 0.0;
              evaluate_cps_propagating(opt_layers_wl, emit_opt_idx, dipoles,
                                       horiz_ratio, lam, th, n_sub, kt, ks_s,
                                       ks_p);
              p_wg += kt * dth;
            }
          }

          // Region 4: Evanescent SPP + metal near-field quenching s in [0,
          // s_end] (u = n_e * cosh(s) in [n_e, u_max]).
          {
            const double ds = s_end / static_cast<double>(cfg.num_u_spp);
            for (int k = 0; k < cfg.num_u_spp; ++k) {
              const double sv = (static_cast<double>(k) + 0.5) * ds;
              p_spp += evaluate_cps_evanescent(opt_layers_wl, emit_opt_idx,
                                               dipoles, horiz_ratio, lam, sv) *
                       ds;
            }
          }

          // Exact non-overlapping energy conservation (NO double counting!):
          //   F_cav = p_tot_r1 + p_tot_r2 + p_wg + p_spp
          //         = p_air + p_sub + p_wg + p_spp + p_abs
          const double p_abs =
              std::max(0.0, (p_tot_r1 - p_air) + (p_tot_r2 - p_sub));
          const double f_cav =
              std::max(p_tot_r1 + p_tot_r2 + p_wg + p_spp, 1.0e-9);

          res.purcell_factor[idx] = f_cav;
          res.eta_out_lambda[idx] = std::clamp(p_air / f_cav, 0.0, 1.0);
          air_power_arr[idx]      = p_air;
          air_normal_arr[idx]     = evaluate_cps_normal_air(
              opt_layers_wl, emit_opt_idx, dipoles, horiz_ratio, lam, n_sub);
          sub_power_arr[idx] = p_sub;
          wg_power_arr[idx]  = p_wg;
          spp_power_arr[idx] = p_spp;
          abs_power_arr[idx] = p_abs;
        });
    if (cancelled_hit.load(std::memory_order_relaxed) || cfg.is_cancelled()) {
      res.success = false;
      res.message = "Simulation cancelled";
      return res;
    }
  }

  for (double fv : res.purcell_factor) {
    if (!std::isfinite(fv)) {
      res.success = false;
      res.message = "Optical TMM produced non-finite Purcell factor";
      return res;
    }
  }

  // Broadband Furno (PRB 85, 115205, 2012) two-pass spectral integration
  // using composite trapezoidal wavelength quadrature and SI CODATA hc/q:
  //   F_eff        = int s0(lam) * F(lam) dlam
  //   Phi_PL^cav   = F_eff * q0 / (1 - q0 + F_eff * q0)
  //   eta_out      = (int s0(lam) * P_air(lam) dlam) / F_eff
  //   EL_photon(l) ~ s0(lam) * P_air(lam)
  //   EL_power(l)  ~ (hc / lam) * EL_photon(lam)
  double f_eff           = 0.0;
  double p_air_eff       = 0.0;
  double p_sub_eff       = 0.0;
  double p_wg_eff        = 0.0;
  double p_spp_eff       = 0.0;
  double p_abs_eff       = 0.0;
  double el_max          = 0.0;
  double el_normal_max   = 0.0;

  double cie_x_hemi_sum  = 0.0;
  double cie_y_hemi_sum  = 0.0;
  double cie_z_hemi_sum  = 0.0;
  double cie_x_norm_sum  = 0.0;
  double cie_y_norm_sum  = 0.0;
  double cie_z_norm_sum  = 0.0;
  double el_power_sum    = 0.0;
  double el_photon_sum   = 0.0;
  double el_energy_num   = 0.0;

  for (int i = 0; i < n_lam; ++i) {
    const auto idx     = static_cast<std::size_t>(i);
    const double lam   = res.wavelengths_nm[idx];
    const double w_lam = trap_weight(i);
    const double w_pl  = res.pl_spectrum_norm[idx] * w_lam;

    f_eff += w_pl * res.purcell_factor[idx];
    p_air_eff += w_pl * air_power_arr[idx];
    p_sub_eff += w_pl * sub_power_arr[idx];
    p_wg_eff += w_pl * wg_power_arr[idx];
    p_spp_eff += w_pl * spp_power_arr[idx];
    p_abs_eff += w_pl * abs_power_arr[idx];

    const double e_ph_ev         = constants::hc_over_q_nm_ev / std::max(lam, 1.0);
    const double el_photon       = res.pl_spectrum_norm[idx] * air_power_arr[idx];
    const double el_power        = el_photon * e_ph_ev;
    const double el_norm_photon  = res.pl_spectrum_norm[idx] * air_normal_arr[idx];
    const double el_norm_power   = el_norm_photon * e_ph_ev;

    res.el_spectrum_norm[idx]        = el_photon;
    res.el_spectrum_normal_norm[idx] = el_norm_photon;
    el_max                           = std::max(el_max, el_photon);
    el_normal_max                    = std::max(el_normal_max, el_norm_photon);

    double xb = 0.0;
    double yb = 0.0;
    double zb = 0.0;
    cie1931_xyz_bar(lam, xb, yb, zb);
    cie_x_hemi_sum += el_power * xb * w_lam;
    cie_y_hemi_sum += el_power * yb * w_lam;
    cie_z_hemi_sum += el_power * zb * w_lam;
    cie_x_norm_sum += el_norm_power * xb * w_lam;
    cie_y_norm_sum += el_norm_power * yb * w_lam;
    cie_z_norm_sum += el_norm_power * zb * w_lam;
    el_power_sum += el_power * w_lam;
    el_photon_sum += el_photon * w_lam;
    el_energy_num += el_photon * e_ph_ev * w_lam;
  }

  if (el_max > 0.0) {
    for (double &v : res.el_spectrum_norm) {
      v /= el_max;
    }
  }
  if (el_normal_max > 0.0) {
    for (double &v : res.el_spectrum_normal_norm) {
      v /= el_normal_max;
    }
  }

  const double xyz_hemi = cie_x_hemi_sum + cie_y_hemi_sum + cie_z_hemi_sum;
  if (xyz_hemi > 0.0) {
    res.cie_x_hemi = cie_x_hemi_sum / xyz_hemi;
    res.cie_y_hemi = cie_y_hemi_sum / xyz_hemi;
  }
  const double xyz_norm = cie_x_norm_sum + cie_y_norm_sum + cie_z_norm_sum;
  if (xyz_norm > 0.0) {
    res.cie_x_normal = cie_x_norm_sum / xyz_norm;
    res.cie_y_normal = cie_y_norm_sum / xyz_norm;
  } else {
    // Purely vertical dipoles emit zero radiance at exact 0 deg; fall back to
    // hemispherical chromaticity cleanly.
    res.cie_x_normal = res.cie_x_hemi;
    res.cie_y_normal = res.cie_y_hemi;
  }
  res.cie_x = res.cie_x_normal;
  res.cie_y = res.cie_y_normal;

  // Exact Luminous Efficacy of Radiation (LER) [lm/W] from hemispherical EL
  // power spectrum and CIE photopic V(lambda) == y_bar(lambda), K_m = 683.002.
  res.luminous_efficacy_lm_w =
      (el_power_sum > 0.0) ? (683.002 * cie_y_hemi_sum / el_power_sum) : 0.0;
  res.mean_photon_energy_ev =
      (el_photon_sum > 0.0)
          ? (el_energy_num / el_photon_sum)
          : (constants::hc_over_q_nm_ev / std::max(lambda_peak, 1.0));

  const double inv_f_eff    = (f_eff > 0.0) ? (1.0 / f_eff) : 0.0;
  res.mean_purcell_factor   = f_eff;
  res.cavity_plqy           = (f_eff * plqy_free) /
                    std::max(1.0 - plqy_free + f_eff * plqy_free, 1.0e-12);
  res.outcoupling_efficiency = std::clamp(p_air_eff * inv_f_eff, 0.0, 1.0);
  res.air_mode_fraction      = res.outcoupling_efficiency;
  res.substrate_fraction     = std::clamp(p_sub_eff * inv_f_eff, 0.0, 1.0);
  res.waveguide_fraction     = std::clamp(p_wg_eff * inv_f_eff, 0.0, 1.0);
  res.spp_fraction           = std::clamp(p_spp_eff * inv_f_eff, 0.0, 1.0);
  res.absorption_fraction    = std::clamp(p_abs_eff * inv_f_eff, 0.0, 1.0);
  res.success                = true;
  res.message                = "Optical TMM converged";

  const auto t_end           = std::chrono::steady_clock::now();
  res.elapsed_ms =
      std::chrono::duration<double, std::milli>(t_end - t_start).count();
  return res;
}

} // namespace sim
