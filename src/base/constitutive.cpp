#include "base/constitutive.hpp"

#include <algorithm>
#include <array>
#include <cmath>

#include "base/constants.hpp"

namespace sim {
namespace {

// 16-point Gauss-Legendre positive 8 nodes and weights on [-1, 1] (symmetric).
constexpr std::array<double, 8> k_gl16_x = {
    9.50125098376374405e-02, 2.81603550779258915e-01, 4.58016777657227370e-01,
    6.17876244402643771e-01, 7.55404408355002999e-01, 8.65631202387831755e-01,
    9.44575023073232600e-01, 9.89400934991649939e-01};

constexpr std::array<double, 8> k_gl16_w = {
    1.89450610455068641e-01, 1.82603415044923639e-01, 1.69156519395002647e-01,
    1.49595988816576708e-01, 1.24628971255534071e-01, 9.51585116824926053e-02,
    6.22535239386474565e-02, 2.71524594117541762e-02};

inline double log1p_exp_safe(double x) noexcept {
  if (x > 40.0) {
    return x;
  }
  if (x < -40.0) {
    return std::exp(x);
  }
  return (x >= 0.0) ? (x + std::log1p(std::exp(-x))) : std::log1p(std::exp(x));
}

inline double sigmoid_safe(double x) noexcept {
  if (x >= 0.0) {
    const double emx = (x > 500.0) ? 0.0 : std::exp(-x);
    return 1.0 / (1.0 + emx);
  }
  const double ex = (x < -500.0) ? 0.0 : std::exp(x);
  return ex / (1.0 + ex);
}

// Smooth C^inf regularization of sqrt(|E|) -> (E^2 + E0^2)^(1/4) eliminating
// derivative singularity at flat-band E = 0.
inline double smooth_sqrt_field(double electric_field_v_m) noexcept {
  constexpr double k_e0 = 1.0e4; // 100 V/cm smoothing floor
  const double e_clamped = std::min(std::abs(electric_field_v_m), 5.0e8);
  return std::sqrt(std::hypot(e_clamped, k_e0));
}

// Core panel-split Gauss-Legendre evaluation for eta <= 0.
void gf_log_theta_nonpos_eta(double eta, double sigma_hat,
                             double &log_theta_out,
                             double &dlog_theta_deta_out) noexcept {
  // Deep Boltzmann tail: second-order cumulant correction < 1e-13.
  if (eta + 1.5 * sigma_hat * sigma_hat < -32.0) {
    log_theta_out        = eta + 0.5 * sigma_hat * sigma_hat;
    dlog_theta_deta_out  = 1.0;
    return;
  }

  const double s2  = std::numbers::sqrt2 * sigma_hat;
  const double t_f = eta / s2;

  // Locate saddle point t* of g(t) = -t^2 - ln(1 + exp(s2*t - eta)) in [-s2/2, 0].
  double t_star = std::clamp(t_f, -0.5 * s2, 0.0);
  for (int iter = 0; iter < 6; ++iter) {
    const double x   = s2 * t_star - eta;
    const double p   = sigmoid_safe(x);
    const double gp  = -2.0 * t_star - s2 * p;
    const double gpp = -2.0 - s2 * s2 * p * (1.0 - p);
    const double dt  = -gp / gpp;
    t_star           = std::clamp(t_star + dt, -0.5 * s2, 0.0);
    if (std::abs(dt) < 1.0e-12) {
      break;
    }
  }

  const double a   = t_star - 7.0;
  const double b   = t_star + 7.0;
  const double w_f = 2.5 / s2;

  std::array<double, 6> pts{};
  int n_pts       = 0;
  pts[n_pts++]    = a;
  pts[n_pts++]    = t_star;
  const double cands[3] = {t_f - w_f, t_f, t_f + w_f};
  for (double c : cands) {
    if (c > a + 1.0e-9 && c < b - 1.0e-9) {
      pts[n_pts++] = c;
    }
  }
  pts[n_pts++] = b;
  std::sort(pts.begin(), pts.begin() + n_pts);

  // Deduplicate nearly coincident panel knots.
  int m_pts = 1;
  for (int i = 1; i < n_pts; ++i) {
    if (pts[static_cast<std::size_t>(i)] -
            pts[static_cast<std::size_t>(m_pts - 1)] >
        1.0e-9) {
      pts[static_cast<std::size_t>(m_pts++)] =
          pts[static_cast<std::size_t>(i)];
    }
  }

  // Two-pass log-sum-exp over at most 5 panels x 16 GL points = 80 nodes max.
  std::array<double, 80> g_vals{};
  std::array<double, 80> w_vals{};
  std::array<double, 80> sig_vals{};
  int count   = 0;
  double gmax = -1.0e300;

  for (int p = 0; p + 1 < m_pts; ++p) {
    const double p0  = pts[static_cast<std::size_t>(p)];
    const double p1  = pts[static_cast<std::size_t>(p + 1)];
    const double mid = 0.5 * (p0 + p1);
    const double hlf = 0.5 * (p1 - p0);
    for (int k = 0; k < 8; ++k) {
      const double dx = hlf * k_gl16_x[static_cast<std::size_t>(k)];
      const double wk = hlf * k_gl16_w[static_cast<std::size_t>(k)];
      const double t_pair[2] = {mid - dx, mid + dx};
      for (double t : t_pair) {
        const double x    = s2 * t - eta;
        const double g    = -(t * t) - log1p_exp_safe(x);
        const double sig  = sigmoid_safe(x);
        g_vals[static_cast<std::size_t>(count)]   = g;
        w_vals[static_cast<std::size_t>(count)]   = wk;
        sig_vals[static_cast<std::size_t>(count)] = sig;
        if (g > gmax) {
          gmax = g;
        }
        ++count;
      }
    }
  }

  double s0 = 0.0;
  double s1 = 0.0;
  for (int i = 0; i < count; ++i) {
    const double ew = w_vals[static_cast<std::size_t>(i)] *
                      std::exp(g_vals[static_cast<std::size_t>(i)] - gmax);
    s0 += ew;
    s1 += ew * sig_vals[static_cast<std::size_t>(i)];
  }
  constexpr double k_inv_sqrt_pi = 1.0 / 1.7724538509055160272981674833411;
  log_theta_out        = gmax + std::log(std::max(s0 * k_inv_sqrt_pi, 1.0e-300));
  dlog_theta_deta_out  = (s0 > 0.0) ? std::clamp(s1 / s0, 1.0e-12, 1.0) : 1.0;
}

// Compute eta and exact g(theta, sigma_hat) = d(eta)/d(log_theta) from log_theta.
void gf_eta_and_g_from_log_theta(double log_theta, double sigma_hat,
                                 double &eta_out, double &g_out) noexcept {
  if (sigma_hat <= 1.0e-9) {
    // Exact Fermi-Dirac: eta = log(theta / (1 - theta)) = s - log(-expm1(s))
    const double s = std::clamp(log_theta, constants::log_theta_min, -1.0e-12);
    if (s < -35.0) {
      eta_out = s;
      g_out   = 1.0;
      return;
    }
    const double one_minus_t = std::max(-std::expm1(s), 1.0e-15);
    eta_out                  = s - std::log(one_minus_t);
    g_out                    = 1.0 / one_minus_t;
    return;
  }

  const double s = std::clamp(log_theta, constants::log_theta_min, -1.0e-10);
  // Deep low-density asymptotic regime: exact to < 1e-12.
  if (s + sigma_hat * sigma_hat < -32.0) {
    eta_out = s - 0.5 * sigma_hat * sigma_hat;
    g_out   = 1.0;
    return;
  }

  // Exact symmetry at theta = 0.5 -> s = -ln(2): eta == 0.
  constexpr double k_neg_ln2 = -0.693147180559945309417232121458;
  if (std::abs(s - k_neg_ln2) < 1.0e-14) {
    double lt = 0.0;
    double dl = 1.0;
    gauss_fermi_log_theta_and_deriv(0.0, sigma_hat, lt, dl);
    eta_out = 0.0;
    g_out   = 1.0 / std::max(dl, 1.0e-12);
    return;
  }

  // Safeguarded bracketed Newton inversion of log_theta(eta, sigma) = s.
  // Initial guess from Paasch-like scaling.
  double eta = (s < k_neg_ln2)
                   ? (s - 0.5 * sigma_hat * sigma_hat)
                   : (-std::log(std::max(-std::expm1(s), 1.0e-15)) +
                      0.5 * sigma_hat * sigma_hat);
  double lo = s - 0.6 * sigma_hat * sigma_hat - 20.0;
  double hi = -std::log(std::max(-std::expm1(s), 1.0e-15)) +
              0.6 * sigma_hat * sigma_hat + 20.0;
  eta = std::clamp(eta, lo, hi);

  double dl = 1.0;
  for (int iter = 0; iter < 25; ++iter) {
    double lt = 0.0;
    gauss_fermi_log_theta_and_deriv(eta, sigma_hat, lt, dl);
    const double f = lt - s;
    if (f < 0.0) {
      lo = std::max(lo, eta);
    } else {
      hi = std::min(hi, eta);
    }
    if (std::abs(f) < 1.0e-12) {
      break;
    }
    double eta_new = eta - f / std::max(dl, 1.0e-12);
    if (eta_new <= lo || eta_new >= hi || !std::isfinite(eta_new)) {
      eta_new = 0.5 * (lo + hi);
    }
    eta = eta_new;
  }
  eta_out = eta;
  g_out   = 1.0 / std::max(dl, 1.0e-12);
}

} // namespace

void gauss_fermi_log_theta_and_deriv(double eta, double sigma_hat,
                                     double &log_theta_out,
                                     double &dlog_theta_deta_out) noexcept {
  const double sh = std::max(sigma_hat, 0.0);
  if (sh <= 1.0e-9) {
    if (eta > 35.0) {
      const double em = std::exp(-eta);
      log_theta_out       = -em;
      dlog_theta_deta_out = em;
    } else if (eta < -35.0) {
      log_theta_out       = eta;
      dlog_theta_deta_out = 1.0;
    } else {
      const double em     = std::exp(-eta);
      log_theta_out       = -std::log1p(em);
      dlog_theta_deta_out = em / (1.0 + em);
    }
    return;
  }

  // Exact particle-hole symmetry: theta(eta) = 1 - theta(-eta) for eta > 0.
  if (eta > 0.0) {
    double lt_m = 0.0;
    double dl_m = 1.0;
    gf_log_theta_nonpos_eta(-eta, sh, lt_m, dl_m);
    const double tm = std::exp(lt_m);
    const double t  = std::max(1.0 - tm, 1.0e-300);
    log_theta_out       = std::log1p(-std::min(tm, 1.0 - 1.0e-16));
    dlog_theta_deta_out = std::clamp((tm * dl_m) / t, 1.0e-14, 1.0);
    return;
  }

  gf_log_theta_nonpos_eta(eta, sh, log_theta_out, dlog_theta_deta_out);
}

double compute_mobility(const material_params &mat, bool is_electron,
                        double electric_field_v_m, double carrier_density_m3,
                        double temperature_k, mobility_model mode) noexcept {
  const double mu0 =
      std::max(is_electron ? mat.mu_e_m2_vs : mat.mu_h_m2_vs, 1.0e-16);
  if (mode == mobility_model::constant) {
    return mu0;
  }

  const double abs_e    = std::min(std::abs(electric_field_v_m), 5.0e8);
  const double sqrt_e   = smooth_sqrt_field(electric_field_v_m);
  const double pf_beta  = is_electron ? mat.pf_beta_e : mat.pf_beta_h;
  auto eval_pf          = [&]() noexcept -> double {
    if (pf_beta <= 0.0) {
      return mu0;
    }
    const double exponent = std::min(pf_beta * sqrt_e, 9.21);
    return mu0 * std::exp(exponent);
  };

  if (mode == mobility_model::poole_frenkel) {
    return eval_pf();
  }

  // Pasveer et al. (PRL 94, 206601, 2005) Extended Gaussian Disorder Model.
  // Valid strictly for sigma_hat >= 2.0 where delta > 0 (avoids the
  // sigma_hat_crit = 1.77918 sign-flip divergence). Smoothly blend with
  // Poole-Frenkel over [1.85, 2.15].
  const double vt        = constants::thermal_voltage(std::max(temperature_k, 10.0));
  const double sigma_hat = std::max(mat.dos_sigma_ev / vt, 0.0);
  if (sigma_hat <= 1.85) {
    return eval_pf();
  }

  const double sh_eff = std::max(sigma_hat, 2.0);
  const double n0     = std::max(mat.dos_sites_m3, 1.0e24);
  const double theta  = std::clamp(carrier_density_m3 / n0, 1.0e-18, 0.5);

  const double s2_minus_s = sh_eff * sh_eff - sh_eff;
  const double delta = 2.0 * (std::log(s2_minus_s) - std::log(std::log(4.0))) /
                       (sh_eff * sh_eff);
  const double g1_exp =
      (delta > 0.0)
          ? std::clamp(0.5 * s2_minus_s * std::pow(2.0 * theta, delta), 0.0,
                       9.21)
          : 0.0;
  const double g1 = std::exp(g1_exp);

  const double a_lattice = std::cbrt(1.0 / n0);
  const double sigma_j   = sh_eff * vt * constants::elementary_charge;
  const double e_dimless = (constants::elementary_charge * abs_e * a_lattice) /
                           std::max(sigma_j, 1.0e-22);
  const double s_pow = std::pow(sh_eff, 1.5) - 2.2;
  const double g2_exp =
      (s_pow > 0.0)
          ? std::clamp(0.44 * s_pow *
                           (std::sqrt(1.0 + 0.8 * e_dimless * e_dimless) - 1.0),
                       0.0, 9.21)
          : 0.0;
  const double g2     = std::exp(g2_exp);
  const double mu_egdm = mu0 * g1 * g2;

  if (sigma_hat < 2.15) {
    const double t = (sigma_hat - 1.85) / 0.30;
    const double w = t * t * (3.0 - 2.0 * t); // C^1 smoothstep
    return (1.0 - w) * eval_pf() + w * mu_egdm;
  }
  return mu_egdm;
}

double gauss_fermi_eta(double theta, double sigma_hat) noexcept {
  const double t = std::clamp(theta, 1.0e-120, 1.0 - 1.0e-10);
  double eta     = 0.0;
  double g       = 1.0;
  gf_eta_and_g_from_log_theta(std::log(t), std::max(sigma_hat, 0.0), eta, g);
  return eta;
}

double excess_chem_potential(double log_theta, double sigma_hat,
                             statistics_model mode) noexcept {
  if (mode == statistics_model::boltzmann) {
    return 0.0;
  }
  const double sh = std::max(sigma_hat, 0.0);
  const double s  = std::clamp(log_theta, constants::log_theta_min, -1.0e-10);
  if (s + sh * sh < -32.0) {
    return -0.5 * sh * sh;
  }
  double eta = 0.0;
  double g   = 1.0;
  gf_eta_and_g_from_log_theta(s, sh, eta, g);
  return eta - s;
}

double excess_chem_potential_deriv(double log_theta, double sigma_hat,
                                   statistics_model mode) noexcept {
  if (mode == statistics_model::boltzmann) {
    return 0.0;
  }
  const double sh = std::max(sigma_hat, 0.0);
  const double s  = std::clamp(log_theta, constants::log_theta_min, -1.0e-10);
  if (s + sh * sh < -32.0) {
    return 0.0;
  }
  double eta = 0.0;
  double g   = 1.0;
  gf_eta_and_g_from_log_theta(s, sh, eta, g);
  return std::max(0.0, g - 1.0);
}

double invert_eta_to_log_theta(double target_eta, double sigma_hat,
                               statistics_model mode) noexcept {
  if (mode == statistics_model::boltzmann) {
    return std::clamp(target_eta, constants::log_theta_min, 6.0);
  }
  double lt = 0.0;
  double dl = 1.0;
  gauss_fermi_log_theta_and_deriv(target_eta, std::max(sigma_hat, 0.0), lt, dl);
  return std::clamp(lt, constants::log_theta_min, constants::log_theta_max);
}

double diffusion_enhancement_local(double theta, double sigma_hat) noexcept {
  const double t = std::clamp(theta, 1.0e-120, 1.0 - 1.0e-10);
  double eta     = 0.0;
  double g       = 1.0;
  gf_eta_and_g_from_log_theta(std::log(t), std::max(sigma_hat, 0.0), eta, g);
  return std::max(g, 1.0);
}

double diffusion_enhancement_edge(double theta_l, double sigma_l,
                                  double theta_r, double sigma_r,
                                  statistics_model mode) noexcept {
  if (mode == statistics_model::boltzmann) {
    return 1.0;
  }
  const double tl   = std::clamp(theta_l, 1.0e-30, 1.0 - 1.0e-8);
  const double tr   = std::clamp(theta_r, 1.0e-30, 1.0 - 1.0e-8);
  const double d_ln = std::log(tr) - std::log(tl);
  if (std::abs(d_ln) < 1.0e-5) {
    return diffusion_enhancement_local(0.5 * (tl + tr),
                                       0.5 * (sigma_l + sigma_r));
  }
  const double g =
      (gauss_fermi_eta(tr, sigma_r) - gauss_fermi_eta(tl, sigma_l)) / d_ln;
  return std::clamp(g, 1.0, 40.0);
}

double reduced_langevin_rate(const material_params &mat, double mu_n_m2_vs,
                             double mu_p_m2_vs, double n_m3, double p_m3,
                             double temperature_k, double gamma_n,
                             double gamma_p) noexcept {
  const double eps =
      std::max(mat.relative_permittivity, 1.0) * constants::vacuum_permittivity;
  const double eta_pre = std::clamp(mat.langevin_prefactor, 0.0, 1.0);
  const double gamma_l = eta_pre * (constants::elementary_charge / eps) *
                         (mu_n_m2_vs + mu_p_m2_vs);

  const double eg_ev = std::max(mat.lumo_ev - mat.homo_ev, 0.1);
  const double vt    = constants::thermal_voltage(std::max(temperature_k, 10.0));
  const double n0    = std::max(mat.dos_sites_m3, 1.0e24);
  const double arg   = -(eg_ev / vt) - gamma_n - gamma_p;
  const double ni_sq = (arg > -650.0) ? (n0 * n0 * std::exp(std::min(arg, 50.0)))
                                      : 0.0;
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
  // C^inf regularized near E = 0+: sqrt(sqrt(E^2 + E0^2) - E0) vanishes
  // smoothly as E -> 0+ with zero kink and matches sqrt(E) for E >> E0.
  constexpr double k_e0 = 1.0e4;
  const double e_smooth = std::hypot(electric_field_v_m, k_e0) - k_e0;
  const double delta_ev =
      std::sqrt((q * std::max(e_smooth, 0.0)) / (4.0 * constants::pi * eps));
  return std::min(delta_ev, 0.5);
}

} // namespace sim
