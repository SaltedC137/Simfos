#include "solver/opticaltmm.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <vector>

#include "base/constants.hpp"
#include "solver/simulator.hpp"
#include "utils/check.hpp"

namespace sim {
namespace {

using cplx = std::complex<double>;

struct optical_layer {
  cplx n_cplx         = {1.75, 0.0};
  double thickness_nm = 20.0;
};

// Ensures physical decay branch Im(kz) >= 0 (and Re(kz) >= 0 when Im == 0).
inline cplx safe_kz_norm(cplx n_val, double u) noexcept {
  const cplx arg = n_val * n_val - cplx(u * u, 0.0);
  cplx kz        = std::sqrt(arg);
  if (kz.imag() < 0.0 || (kz.imag() == 0.0 && kz.real() < 0.0)) {
    kz = -kz;
  }
  return kz;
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

// Overflow-proof recursive Airy reflection/transmission from emitting layer
// outward in direction step (-1 toward substrate, +1 toward cathode).
void compute_half_stack_rt(const std::vector<optical_layer> &layers,
                           int emit_idx, int step, double lambda_nm, double u,
                           bool is_tm, cplx &r_cum, cplx &t_cum) noexcept {
  const double k0 = 2.0 * constants::pi / lambda_nm; // [nm^-1]
  const int end   = (step < 0) ? 0 : static_cast<int>(layers.size()) - 1;

  r_cum           = cplx(0.0, 0.0);
  t_cum           = cplx(1.0, 0.0);

  // Start at outermost semi-infinite medium (index `end`) and recurse inward.
  int curr = end - step;
  while (curr != emit_idx - step) {
    const int next    = curr + step;
    const cplx n_curr = layers[static_cast<std::size_t>(curr)].n_cplx;
    const cplx n_next = layers[static_cast<std::size_t>(next)].n_cplx;
    const cplx kz_c   = safe_kz_norm(n_curr, u);
    const cplx kz_n   = safe_kz_norm(n_next, u);

    cplx r_if{}, t_if{};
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

    if (curr == emit_idx) {
      break;
    }
    curr -= step;
  }
}

// Evaluates CPS power dissipation integrand K_tot and substrate-emitted flux
// K_sub at normalized vacuum wavevector u = k_x / k_0.
void evaluate_cps_integrand(const std::vector<optical_layer> &layers,
                            int emit_idx, double z_minus_nm, double z_plus_nm,
                            double horiz_ratio, double lambda_nm, double u,
                            double n_sub, double &k_tot_out,
                            double &k_sub_out) noexcept {
  const double k0 = 2.0 * constants::pi / lambda_nm;
  const cplx n_e  = layers[static_cast<std::size_t>(emit_idx)].n_cplx;
  const double ne = std::max(n_e.real(), 1.0);
  const double ue = u / ne;

  const cplx kz_e = safe_kz_norm(n_e, u);
  const cplx he   = kz_e / n_e;
  if (std::abs(he) < 1.0e-7) {
    k_tot_out = 0.0;
    k_sub_out = 0.0;
    return;
  }

  cplx rm_s{}, tm_s{}, rp_s{}, tp_s{};
  cplx rm_p{}, tm_p{}, rp_p{}, tp_p{};
  compute_half_stack_rt(layers, emit_idx, -1, lambda_nm, u, false, rm_s, tm_s);
  compute_half_stack_rt(layers, emit_idx, +1, lambda_nm, u, false, rp_s, tp_s);
  compute_half_stack_rt(layers, emit_idx, -1, lambda_nm, u, true, rm_p, tm_p);
  compute_half_stack_rt(layers, emit_idx, +1, lambda_nm, u, true, rp_p, tp_p);

  const cplx ph_m  = std::exp(cplx(0.0, 1.0) * (k0 * kz_e * z_minus_nm));
  const cplx ph_p  = std::exp(cplx(0.0, 1.0) * (k0 * kz_e * z_plus_nm));

  const cplx am_s  = rm_s * ph_m * ph_m;
  const cplx ap_s  = rp_s * ph_p * ph_p;
  const cplx am_p  = rm_p * ph_m * ph_m;
  const cplx ap_p  = rp_p * ph_p * ph_p;

  const cplx den_s = cplx(1.0, 0.0) - am_s * ap_s;
  const cplx den_p = cplx(1.0, 0.0) - am_p * ap_p;

  // CPS power dissipation per unit u_e, converted to per unit u via du_e/du =
  // 1/n_e.
  const double inv_ne = 1.0 / ne;
  const cplx g_perp   = ((1.0 + am_p) * (1.0 + ap_p)) / den_p;
  const cplx g_par_s  = ((1.0 + am_s) * (1.0 + ap_s)) / den_s;
  const cplx g_par_p  = ((1.0 - am_p) * (1.0 - ap_p)) / den_p;

  const double k_perp = 1.5 * inv_ne * std::real((ue * ue * ue / he) * g_perp);
  const double k_par =
      0.75 * inv_ne * std::real((ue / he) * (g_par_s + he * he * g_par_p));

  k_tot_out = std::max(0.0, horiz_ratio * k_par + (1.0 - horiz_ratio) * k_perp);

  // Upward/outward Poynting power into the glass substrate (0 <= u < n_sub).
  k_sub_out = 0.0;
  if (u < n_sub - 1.0e-6) {
    const double kz_sub       = std::sqrt(std::max(0.0, n_sub * n_sub - u * u));
    const double kz_er        = std::max(kz_e.real(), 1.0e-9);

    const cplx e_out_s        = tm_s * ph_m * (cplx(1.0, 0.0) + ap_s) / den_s;
    const cplx e_out_p_h      = tm_p * ph_m * (cplx(1.0, 0.0) - ap_p) / den_p;
    const cplx e_out_p_v      = tm_p * ph_m * (cplx(1.0, 0.0) + ap_p) / den_p;

    const double poynting_s   = (kz_sub / kz_er) * std::norm(e_out_s);
    const double poynting_p_h = (kz_sub / kz_er) * std::norm(e_out_p_h);
    const double poynting_p_v = (kz_sub / kz_er) * std::norm(e_out_p_v);

    const double factor_perp =
        0.75 * inv_ne * (ue * ue * ue / std::max(std::norm(he), 1.0e-12)) *
        (kz_er / ne);
    const double factor_par_s =
        0.375 * inv_ne * (ue / std::max(std::norm(he), 1.0e-12)) * (kz_er / ne);
    const double factor_par_p = 0.375 * inv_ne * ue * (kz_er / ne);

    const double ks_perp      = factor_perp * poynting_p_v;
    const double ks_par =
        factor_par_s * poynting_s + factor_par_p * poynting_p_h;
    k_sub_out =
        std::max(0.0, horiz_ratio * ks_par + (1.0 - horiz_ratio) * ks_perp);
    k_sub_out = std::min(k_sub_out, k_tot_out);
  }
}

// Integrates a region [a, b] using composite midpoint rule.
template <typename fn_t>
double integrate_midpoint(double a, double b, int num_pts, fn_t &&fn) {
  if (b <= a || num_pts <= 0) {
    return 0.0;
  }
  const double du = (b - a) / static_cast<double>(num_pts);
  double sum      = 0.0;
  for (int i = 0; i < num_pts; ++i) {
    const double u = a + (static_cast<double>(i) + 0.5) * du;
    sum += fn(u);
  }
  return sum * du;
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

  if (stack.layers.empty() || cfg.num_wavelengths < 2) {
    res.success = false;
    res.message = "Invalid optical stack or wavelength grid";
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
  const double plqy_free   = std::clamp(eml_layer.material.plqy, 0.01, 1.0);
  const double lambda_peak = eml_layer.material.lambda_em_nm;
  const double fwhm        = std::max(eml_layer.material.fwhm_nm, 15.0);
  const double horiz_ratio =
      std::clamp(eml_layer.material.dipole_horizontal_ratio, 0.0, 1.0);

  // Build full optical stack: [Substrate, Anode, Active layers..., Cathode,
  // Air].
  std::vector<optical_layer> opt_layers;
  opt_layers.reserve(stack.layers.size() + 4);
  opt_layers.push_back(
      {cplx(stack.substrate_n, 0.0), 0.0}); // Semi-infinite glass
  opt_layers.push_back(
      {cplx(stack.anode_n, stack.anode_k), stack.anode_thickness_nm});

  double eml_z_start_nm = 0.0;
  for (int i = 0; i < static_cast<int>(stack.layers.size()); ++i) {
    if (i < eml_stack_idx) {
      eml_z_start_nm += stack.layers[static_cast<std::size_t>(i)].thickness_nm;
    }
    const auto &l = stack.layers[static_cast<std::size_t>(i)];
    opt_layers.push_back(
        {cplx(l.material.refractive_index_n, l.material.extinction_coeff_k),
         l.thickness_nm});
  }
  opt_layers.push_back(
      {cplx(stack.cathode_n, stack.cathode_k), stack.cathode_thickness_nm});
  opt_layers.push_back(
      {cplx(1.0, 0.0), 0.0}); // Semi-infinite air behind cathode

  const int emit_opt_idx    = 2 + eml_stack_idx;
  const double eml_thick_nm = eml_layer.thickness_nm;

  // Determine effective dipole z-position inside EML from recombination
  // profile.
  double dipole_frac = 0.5;
  if (!recomb_z_nm.empty() && recomb_z_nm.size() == recomb_weights.size()) {
    double w_sum = 0.0;
    double z_sum = 0.0;
    for (std::size_t i = 0; i < recomb_z_nm.size(); ++i) {
      const double z_local = recomb_z_nm[i] - eml_z_start_nm;
      if (z_local >= 0.0 && z_local <= eml_thick_nm &&
          recomb_weights[i] > 0.0) {
        w_sum += recomb_weights[i];
        z_sum += recomb_weights[i] * z_local;
      }
    }
    if (w_sum > 0.0) {
      dipole_frac = std::clamp((z_sum / w_sum) / eml_thick_nm, 0.05, 0.95);
    }
  }
  const double z_minus_nm = dipole_frac * eml_thick_nm;
  const double z_plus_nm  = (1.0 - dipole_frac) * eml_thick_nm;

  // Prepare wavelength grid and normalized Gaussian PL spectrum.
  const int n_lam = cfg.num_wavelengths;
  res.wavelengths_nm.resize(static_cast<std::size_t>(n_lam));
  res.pl_spectrum_norm.resize(static_cast<std::size_t>(n_lam));
  res.el_spectrum_norm.resize(static_cast<std::size_t>(n_lam));
  res.purcell_factor.resize(static_cast<std::size_t>(n_lam));
  res.eta_out_lambda.resize(static_cast<std::size_t>(n_lam));

  const double d_lam =
      (cfg.lambda_max_nm - cfg.lambda_min_nm) / static_cast<double>(n_lam - 1);
  double pl_area = 0.0;
  for (int i = 0; i < n_lam; ++i) {
    const double lam = cfg.lambda_min_nm + static_cast<double>(i) * d_lam;
    res.wavelengths_nm[static_cast<std::size_t>(i)] = lam;
    const double diff = (lam - lambda_peak) / fwhm;
    const double val  = std::exp(-4.0 * std::log(2.0) * diff * diff);
    res.pl_spectrum_norm[static_cast<std::size_t>(i)] = val;
    pl_area += val * d_lam;
  }
  if (pl_area > 0.0) {
    for (double &v : res.pl_spectrum_norm) {
      v /= pl_area;
    }
  }

  // Optional CUDA fast path when enabled & compiled with CUDA backend.
  std::vector<double> air_power_arr(static_cast<std::size_t>(n_lam), 0.0);
  std::vector<double> sub_power_arr(static_cast<std::size_t>(n_lam), 0.0);
  std::vector<double> wg_power_arr(static_cast<std::size_t>(n_lam), 0.0);
  std::vector<double> spp_power_arr(static_cast<std::size_t>(n_lam), 0.0);

  const double n_sub = stack.substrate_n;
  const double n_org =
      std::max(eml_layer.material.refractive_index_n, n_sub + 0.05);
  const double u_max = std::max(cfg.u_max, n_org + 0.6);

  bool used_gpu      = false;
  if (cfg.use_gpu_if_avail && oled_sim_cuda_tmm_available() != 0) {
    std::vector<double> th_arr(opt_layers.size());
    std::vector<double> nr_arr(opt_layers.size());
    std::vector<double> ki_arr(opt_layers.size());
    for (std::size_t idx = 0; idx < opt_layers.size(); ++idx) {
      th_arr[idx] = opt_layers[idx].thickness_nm;
      nr_arr[idx] = opt_layers[idx].n_cplx.real();
      ki_arr[idx] = opt_layers[idx].n_cplx.imag();
    }
    const int rc = oled_sim_cuda_tmm_spectrum(
        static_cast<int>(opt_layers.size()), th_arr.data(), nr_arr.data(),
        ki_arr.data(), emit_opt_idx, dipole_frac, horiz_ratio, n_sub, n_org,
        u_max, n_lam, res.wavelengths_nm.data(), cfg.num_u_air,
        cfg.num_u_substrate, cfg.num_u_waveguide, cfg.num_u_spp,
        res.purcell_factor.data(), air_power_arr.data(), sub_power_arr.data(),
        wg_power_arr.data(), spp_power_arr.data());
    if (rc == 0) {
      used_gpu = true;
      for (int i = 0; i < n_lam; ++i) {
        const auto idx = static_cast<std::size_t>(i);
        res.eta_out_lambda[idx] =
            std::clamp(air_power_arr[idx] / res.purcell_factor[idx], 0.0, 1.0);
      }
      LOG(INFO) << "Optical TMM executed on CUDA GPU (" << n_lam
                << " wavelengths)";
    }
  }

  // Glass-air Fresnel transmission factor T_glass_air(u) for 0 <= u < 1.
  auto glass_air_trans = [&](double u) -> double {
    if (u >= 1.0 - 1.0e-7) {
      return 0.0;
    }
    const double cos_air = std::sqrt(1.0 - u * u);
    const double cos_sub = std::sqrt(1.0 - (u / n_sub) * (u / n_sub));
    const double rs = (n_sub * cos_sub - cos_air) / (n_sub * cos_sub + cos_air);
    const double rp = (cos_sub - n_sub * cos_air) / (cos_sub + n_sub * cos_air);
    return 1.0 - 0.5 * (rs * rs + rp * rp);
  };

  if (!used_gpu) {
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n_lam; ++i) {
      const double lam        = res.wavelengths_nm[static_cast<std::size_t>(i)];

      double p_air            = 0.0;
      double p_sub            = 0.0;
      double p_wg             = 0.0;
      double p_spp            = 0.0;
      double p_tot_air_region = 0.0;

      // Region 1: Air outcoupling cone [0, 1).
      {
        const double du = 0.999 / static_cast<double>(cfg.num_u_air);
        for (int k = 0; k < cfg.num_u_air; ++k) {
          const double u = (static_cast<double>(k) + 0.5) * du;
          double kt      = 0.0;
          double ks      = 0.0;
          evaluate_cps_integrand(opt_layers, emit_opt_idx, z_minus_nm,
                                 z_plus_nm, horiz_ratio, lam, u, n_sub, kt, ks);
          const double t_ga = glass_air_trans(u);
          p_tot_air_region += kt * du;
          p_air += ks * t_ga * du;
          p_sub += ks * (1.0 - t_ga) * du;
        }
      }

      // Region 2: Substrate trapped mode [1, n_sub).
      p_sub += integrate_midpoint(
          1.001, n_sub - 0.001, cfg.num_u_substrate, [&](double u) {
            double kt = 0.0;
            double ks = 0.0;
            evaluate_cps_integrand(opt_layers, emit_opt_idx, z_minus_nm,
                                   z_plus_nm, horiz_ratio, lam, u, n_sub, kt,
                                   ks);
            return kt;
          });

      // Region 3: Organic waveguide mode [n_sub, n_org).
      p_wg = integrate_midpoint(
          n_sub + 0.002, n_org - 0.002, cfg.num_u_waveguide, [&](double u) {
            double kt = 0.0;
            double ks = 0.0;
            evaluate_cps_integrand(opt_layers, emit_opt_idx, z_minus_nm,
                                   z_plus_nm, horiz_ratio, lam, u, n_sub, kt,
                                   ks);
            return kt;
          });

      // Region 4: SPP + near-field absorption [n_org, u_max].
      p_spp = integrate_midpoint(
          n_org + 0.002, u_max, cfg.num_u_spp, [&](double u) {
            double kt = 0.0;
            double ks = 0.0;
            evaluate_cps_integrand(opt_layers, emit_opt_idx, z_minus_nm,
                                   z_plus_nm, horiz_ratio, lam, u, n_sub, kt,
                                   ks);
            return kt;
          });

      const double f_cav =
          std::max(p_tot_air_region + p_sub + p_wg + p_spp, 1.0e-6);
      res.purcell_factor[static_cast<std::size_t>(i)] = f_cav;
      res.eta_out_lambda[static_cast<std::size_t>(i)] =
          std::clamp(p_air / f_cav, 0.0, 1.0);
      air_power_arr[static_cast<std::size_t>(i)] = p_air;
      sub_power_arr[static_cast<std::size_t>(i)] = std::max(0.0, p_sub);
      wg_power_arr[static_cast<std::size_t>(i)]  = p_wg;
      spp_power_arr[static_cast<std::size_t>(i)] = p_spp;
    }
  }
  CHECK_FINITE(res.purcell_factor[0])
      << "Optical TMM Purcell factor must be finite";

  // Spectrally integrate Purcell-renormalized PLQY, outcoupling, EL, and CIE
  // 1931.
  double weighted_purcell  = 0.0;
  double weighted_plqy_cav = 0.0;
  double weighted_air_num  = 0.0;
  double weighted_sub_frac = 0.0;
  double weighted_wg_frac  = 0.0;
  double weighted_spp_frac = 0.0;
  double el_max            = 0.0;
  double cie_x_sum         = 0.0;
  double cie_y_sum         = 0.0;
  double cie_z_sum         = 0.0;

  for (int i = 0; i < n_lam; ++i) {
    const std::size_t idx = static_cast<std::size_t>(i);
    const double w_pl     = res.pl_spectrum_norm[idx] * d_lam;
    const double fcav     = res.purcell_factor[idx];
    const double plqy_cav =
        (fcav * plqy_free) / (1.0 + (fcav - 1.0) * plqy_free);
    const double eta_lam      = res.eta_out_lambda[idx];
    const double el_val       = res.pl_spectrum_norm[idx] * plqy_cav * eta_lam;

    res.el_spectrum_norm[idx] = el_val;
    el_max                    = std::max(el_max, el_val);

    weighted_purcell += w_pl * fcav;
    weighted_plqy_cav += w_pl * plqy_cav;
    weighted_air_num += w_pl * plqy_cav * eta_lam;
    weighted_sub_frac += w_pl * (sub_power_arr[idx] / fcav);
    weighted_wg_frac += w_pl * (wg_power_arr[idx] / fcav);
    weighted_spp_frac += w_pl * (spp_power_arr[idx] / fcav);

    double xb = 0.0, yb = 0.0, zb = 0.0;
    cie1931_xyz_bar(res.wavelengths_nm[idx], xb, yb, zb);
    cie_x_sum += el_val * xb * d_lam;
    cie_y_sum += el_val * yb * d_lam;
    cie_z_sum += el_val * zb * d_lam;
  }

  if (el_max > 0.0) {
    for (double &v : res.el_spectrum_norm) {
      v /= el_max;
    }
  }

  const double xyz_tot = cie_x_sum + cie_y_sum + cie_z_sum;
  if (xyz_tot > 0.0) {
    res.cie_x = cie_x_sum / xyz_tot;
    res.cie_y = cie_y_sum / xyz_tot;
  }

  res.mean_purcell_factor = weighted_purcell;
  res.cavity_plqy         = weighted_plqy_cav;
  res.outcoupling_efficiency =
      (weighted_plqy_cav > 0.0) ? (weighted_air_num / weighted_plqy_cav) : 0.0;
  res.air_mode_fraction  = res.outcoupling_efficiency;
  res.substrate_fraction = weighted_sub_frac;
  res.waveguide_fraction = weighted_wg_frac;
  res.spp_fraction       = weighted_spp_frac;
  res.success            = true;
  res.message            = "Optical TMM converged";

  const auto t_end       = std::chrono::steady_clock::now();
  res.elapsed_ms =
      std::chrono::duration<double, std::milli>(t_end - t_start).count();
  return res;
}

} // namespace sim
