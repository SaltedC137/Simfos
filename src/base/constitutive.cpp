#include "base/constitutive.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>

#include "base/constants.hpp"

namespace sim {
namespace {

// 6x6 C^inf odd-symmetric analytical Gauss-Fermi coefficients fitted against
// 5001-point reference quadrature over sigma_hat in [0, 6], u in [-60, 60]:
//   u = ln(theta / (1 - theta))
//   L(sigma) = 2.0 + 0.35 * sigma + 0.15 * sigma^2
//   xi = tanh(u / L(sigma))
//   S(u, sigma) = xi * (1 + (1 - xi^2) * Q(xi^2, sigma / 6))
//   eta(u, sigma) = u + 0.5 * sigma^2 * S(u, sigma)
// Exact by construction:
//   - eta(0.5, sigma) == 0 and eta(1 - theta, sigma) == -eta(theta, sigma)
//   - low-density Boltzmann limit: eta - ln(theta) -> -0.5 * sigma^2
//   - strict monotonicity d(eta)/du >= 1.0 everywhere
//   - exact linear high-filling asymptotic g(0.5, sigma) ~ sqrt(pi/2)*sigma
constexpr std::array<std::array<double, 6>, 6> k_gf_coef = {{
    {+9.69106363969544e-02, -5.47260356484990e-01, +1.66569937113908e+00,
     -7.43855336043436e-01, -3.45913924358121e-03, +6.83822269641316e-02},
    {+6.28016473928156e-03, +6.82726989350293e-01, -2.06241057733456e+00,
     +3.45570114544588e+00, -6.49600200405402e+00, +2.55629747463404e+00},
    {+7.17705508844066e-01, -9.73808963793718e+00, +2.72358977462423e+01,
     -4.99213423497627e+01, +5.16217051033224e+01, -1.55576338874127e+01},
    {-2.64142944552995e+00, +3.66295148636896e+01, -9.53395243006711e+01,
     +1.43947518599398e+02, -1.18510320536869e+02, +2.97447175125495e+01},
    {+3.71820410986155e+00, -5.07661652618021e+01, +1.16694391929495e+02,
     -1.46091788384685e+02, +9.95799490971190e+01, -1.92070145385174e+01},
    {-1.99048983372987e+00, +2.76509482443462e+01, -6.10833102581580e+01,
     +6.69447186247712e+01, -3.75345147593445e+01, +5.22847866041728e+00},
}};

// Smooth C^inf regularization of sqrt(|E|) -> (E^2 + E0^2)^(1/4) eliminating
// derivative singularity at flat-band E = 0.
inline double smooth_sqrt_field(double electric_field_v_m) noexcept {
  constexpr double k_e0  = 1.0e4; // 100 V/cm smoothing floor
  const double e_clamped = std::min(std::abs(electric_field_v_m), 5.0e8);
  return std::sqrt(std::hypot(e_clamped, k_e0));
}

// Positive half of 16-point Gauss-Legendre nodes and weights on [-1, 1]
// (symmetric pairs +-x_i share weight w_i).
constexpr std::array<double, 8> k_gl16_x = {
    9.50125098376374405e-02, 2.81603550779258915e-01, 4.58016777657227370e-01,
    6.17876244402643771e-01, 7.55404408355002999e-01, 8.65631202387831755e-01,
    9.44575023073232600e-01, 9.89400934991649939e-01,
};

constexpr std::array<double, 8> k_gl16_w = {
    1.89450610455068641e-01, 1.82603415044923639e-01, 1.69156519395002647e-01,
    1.49595988816576708e-01, 1.24628971255534071e-01, 9.51585116824926053e-02,
    6.22535239386474565e-02, 2.71524594117541762e-02,
};

constexpr double k_log_2pi      = 1.83787706640934548356;
constexpr double k_half_log_2pi = 0.91893853320467274178;

// Overflow/cancellation-free ln(1 + exp(-x)).
inline double softplus_neg(double x) noexcept {
  if (x >= 0.0) {
    return (x > 40.0) ? std::exp(-x) : std::log1p(std::exp(-x));
  }
  return (x < -40.0) ? -x : (-x + std::log1p(std::exp(x)));
}

// Overflow/underflow-safe 1 - f(x) = 1 / (1 + exp(x)).
inline double one_minus_fermi(double x) noexcept {
  if (x >= 0.0) {
    if (x > 700.0) {
      return 0.0;
    }
    const double e = std::exp(-x);
    return e / (1.0 + e);
  }
  if (x < -700.0) {
    return 1.0;
  }
  return 1.0 / (1.0 + std::exp(x));
}

// Exact saddle-point shifted composite 16-pt Gauss-Legendre evaluation of the
// Gauss-Fermi integral for eta <= 0 and arbitrary sigma_hat > 0:
//   theta(eta, sh) = (1/sqrt(2*pi)) * int exp(-z^2/2) / (1 + exp(-(eta+sh*z))) dz
// Since phi(z) = -z^2/2 - ln(1 + exp(-(eta + sh*z))) satisfies phi''(z) <= -1
// everywhere, exp(phi(z) - phi(z*)) <= exp(-(z - z*)^2/2) globally, avoiding
// underflow even at log_theta = -220 and achieving ~1e-14 accuracy for all sh.
void gf_quad_neg_eta(double eta, double sh, double &log_theta_out,
                     double &ds_deta_out) noexcept {
  // Exact Boltzmann asymptotic when second-order Fermi-Dirac correction
  // exp(eta + 1.5*sh^2) < exp(-45) ~ 2.9e-20 (below IEEE-754 machine epsilon).
  if (eta + 1.5 * sh * sh < -45.0) {
    log_theta_out = eta + 0.5 * sh * sh;
    ds_deta_out   = 1.0;
    return;
  }

  const double z_f = -eta / sh;
  double lo        = 0.0;
  double hi        = sh;
  double z         = std::clamp(z_f, lo, hi);
  for (int iter = 0; iter < 30; ++iter) {
    const double x   = eta + sh * z;
    const double omf = one_minus_fermi(x);
    const double fv  = z - sh * omf;
    if (fv < 0.0) {
      lo = z;
    } else {
      hi = z;
    }
    const double tol = 1.0e-15 * std::max(1.0, sh);
    if (std::abs(fv) <= tol || (hi - lo) <= tol) {
      break;
    }
    const double fp = 1.0 + sh * sh * omf * (1.0 - omf);
    double zn       = z - fv / fp;
    if (!std::isfinite(zn) || zn <= lo || zn >= hi) {
      zn = 0.5 * (lo + hi);
    }
    z = zn;
  }

  const double z_star = z;
  const double phi_star =
      -0.5 * z_star * z_star - softplus_neg(eta + sh * z_star);
  const double a_lo = z_star - 10.0;
  const double a_hi = z_star + 10.0;
  const double w_tr = std::clamp(2.0 / std::max(sh, 1.0), 1.0e-4, 0.5);

  std::array<double, 64> pts{};
  std::size_t n_pts = 0U;
  auto add_pt       = [&](double p) noexcept {
    if (n_pts < pts.size()) {
      pts[n_pts++] = p;
    }
  };
  add_pt(a_lo);
  add_pt(a_hi);
  add_pt(z_star);
  for (double sgn : {-1.0, 1.0}) {
    double d = w_tr;
    while (d < 10.0) {
      add_pt(z_star + sgn * d);
      d *= 2.5;
    }
  }
  if (z_f > a_lo && z_f < a_hi && std::abs(z_f - z_star) > 0.5 * w_tr) {
    add_pt(z_f);
    for (double sgn : {-1.0, 1.0}) {
      for (double mult : {1.0, 3.0}) {
        const double p = z_f + sgn * mult * w_tr;
        if (p > a_lo && p < a_hi) {
          add_pt(p);
        }
      }
    }
  }
  std::sort(pts.begin(), pts.begin() + static_cast<std::ptrdiff_t>(n_pts));

  double i_den  = 0.0;
  double i_num  = 0.0;
  double p_prev = pts[0];
  for (std::size_t k = 1U; k < n_pts; ++k) {
    const double p_curr = pts[k];
    if (p_curr - p_prev <= 1.0e-9) {
      continue;
    }
    const double mid  = 0.5 * (p_prev + p_curr);
    const double half = 0.5 * (p_curr - p_prev);
    for (std::size_t q = 0U; q < k_gl16_x.size(); ++q) {
      const double dx = half * k_gl16_x[q];
      const double wq = half * k_gl16_w[q];
      for (double zv : {mid - dx, mid + dx}) {
        const double xv   = eta + sh * zv;
        const double dphi = (-0.5 * zv * zv - softplus_neg(xv)) - phi_star;
        if (dphi > -700.0) {
          const double wt = wq * std::exp(dphi);
          i_den += wt;
          i_num += wt * one_minus_fermi(xv);
        }
      }
    }
    p_prev = p_curr;
  }

  log_theta_out =
      phi_star - k_half_log_2pi + std::log(std::max(i_den, 1.0e-300));
  ds_deta_out = std::clamp(i_num / std::max(i_den, 1.0e-300), 0.0, 1.0);
}

void gf_quad_log_theta_and_deriv(double eta, double sh, double &log_theta_out,
                                 double &dlog_theta_deta_out) noexcept {
  if (eta == 0.0) {
    double s_tmp = 0.0;
    double ds    = 0.5;
    gf_quad_neg_eta(0.0, sh, s_tmp, ds);
    log_theta_out       = -std::numbers::ln2;
    dlog_theta_deta_out = ds;
    return;
  }
  if (eta < 0.0) {
    gf_quad_neg_eta(eta, sh, log_theta_out, dlog_theta_deta_out);
    return;
  }
  // Exact particle-hole symmetry: theta(eta, sh) = 1 - theta(-eta, sh).
  double log_q = 0.0;
  double rq    = 0.0;
  gf_quad_neg_eta(-eta, sh, log_q, rq);
  if (log_q < -700.0) {
    log_theta_out       = 0.0;
    dlog_theta_deta_out = 0.0;
    return;
  }
  const double q      = std::exp(log_q);
  log_theta_out       = std::log1p(-q);
  dlog_theta_deta_out = (q * rq) / std::max(1.0 - q, 1.0e-300);
}

// Fast O(1) C^inf polynomial evaluation strictly on its fitted domain
// sigma_hat in [0, 6].
void gf_eta_and_g_poly(double s, double sh, double &eta_out,
                       double &g_out) noexcept {
  // Compute u = ln(theta / (1 - theta)) = s - ln(-expm1(s)) and
  // du/ds = 1 / (1 - theta) = -1 / expm1(s) cleanly without cancellation.
  double u     = s;
  double du_ds = 1.0;
  if (s > -36.0) {
    const double one_minus_t = std::max(-std::expm1(s), 1.0e-15);
    u                        = s - std::log(one_minus_t);
    du_ds                    = 1.0 / one_minus_t;
  }

  if (sh <= 1.0e-9) {
    eta_out = u;
    g_out   = du_ds;
    return;
  }

  const double l_sc = 2.0 + 0.35 * sh + 0.15 * sh * sh;
  const double w    = u / l_sc;
  const double xi   = std::tanh(w);
  const double x2   = xi * xi;
  const double omx2 = 1.0 - x2; // sech^2(w), exact to machine precision

  // Deep tail shortcut where sech^2(w) underflows to 0:
  if (omx2 < 1.0e-30) {
    const double sgn = (u < 0.0) ? -1.0 : 1.0;
    eta_out          = u + 0.5 * sh * sh * sgn;
    g_out            = du_ds;
    return;
  }

  const double z = sh / 6.0;
  std::array<double, 6> r_poly{};
  for (std::size_t i = 0; i < 6U; ++i) {
    const auto &row = k_gf_coef[i];
    double acc      = row[5];
    acc             = acc * z + row[4];
    acc             = acc * z + row[3];
    acc             = acc * z + row[2];
    acc             = acc * z + row[1];
    acc             = acc * z + row[0];
    r_poly[i]       = acc;
  }

  // Horner evaluation of Q(x2) and dQ/d(x2).
  double q_val = r_poly[5];
  double dq    = 5.0 * r_poly[5];
  for (int i = 4; i >= 0; --i) {
    q_val = q_val * x2 + r_poly[static_cast<std::size_t>(i)];
    if (i > 0) {
      dq = dq * x2 +
           static_cast<double>(i) * r_poly[static_cast<std::size_t>(i)];
    }
  }

  const double s_val   = xi * (1.0 + omx2 * q_val);
  const double ds_dxi  = (1.0 + omx2 * q_val) + 2.0 * x2 * (omx2 * dq - q_val);
  const double dxi_du  = omx2 / l_sc;
  const double deta_du = std::max(1.0, 1.0 + 0.5 * sh * sh * ds_dxi * dxi_du);

  eta_out              = u + 0.5 * sh * sh * s_val;
  g_out                = deta_du * du_ds;
}

// Exact inversion of gf_quad_log_theta_and_deriv(eta, sh) == s_target for
// large disorder / low temperature (sigma_hat >= 5.5), yielding exact
// self-consistent eta(s, sh) and g(s, sh) = d(eta)/ds.
void gf_eta_and_g_quad(double s_target, double sh, double &eta_out,
                       double &g_out) noexcept {
  if (std::abs(s_target + std::numbers::ln2) < 1.0e-15) {
    double s_tmp = 0.0;
    double ds    = 0.5;
    gf_quad_neg_eta(0.0, sh, s_tmp, ds);
    eta_out = 0.0;
    g_out   = std::max(1.0 / std::max(ds, 1.0e-30), 1.0);
    return;
  }

  if (s_target > -std::numbers::ln2) {
    const double q   = std::max(-std::expm1(s_target), 1.0e-300);
    const double s_q = std::log(q);
    double eta_neg   = 0.0;
    double g_neg     = 1.0;
    gf_eta_and_g_quad(s_q, sh, eta_neg, g_neg);
    eta_out = -eta_neg;
    g_out   = std::max((std::exp(s_target) / q) * g_neg, 1.0);
    return;
  }

  // Deep Boltzmann tail where exp(s + sh^2) < exp(-45) ~ 2.9e-20.
  if (s_target + sh * sh < -45.0) {
    eta_out = s_target - 0.5 * sh * sh;
    g_out   = 1.0;
    return;
  }

  // Exact global bracket for s_target < -ln(2): since 1/(1+e^-x) < e^x,
  // log_theta(eta, sh) < eta + 0.5*sh^2 strictly => eta > s_target - 0.5*sh^2.
  double lo            = s_target - 0.5 * sh * sh;
  double hi            = 0.0;
  const double two_s   = -2.0 * s_target - k_log_2pi;
  const double eta_deg = (two_s > 0.0) ? (-sh * std::sqrt(two_s)) : 0.0;
  const double eps_lo  = 1.0e-12 * std::max(1.0, std::abs(lo));
  double eta = std::clamp(std::max(lo, eta_deg), lo + eps_lo, hi - 1.0e-12);
  if (eta <= lo || eta >= hi) {
    eta = 0.5 * (lo + hi);
  }

  double ds = 1.0;
  for (int iter = 0; iter < 40; ++iter) {
    double sv = 0.0;
    gf_quad_neg_eta(eta, sh, sv, ds);
    const double f = sv - s_target;
    if (f < 0.0) {
      lo = std::max(lo, eta);
    } else {
      hi = std::min(hi, eta);
    }
    if (std::abs(f) <= 1.0e-14 * std::max(1.0, std::abs(s_target)) ||
        (hi - lo) <= 1.0e-14 * std::max(1.0, std::abs(eta))) {
      break;
    }
    double eta_next = eta - f / std::max(ds, 1.0e-30);
    if (!std::isfinite(eta_next) || eta_next <= lo || eta_next >= hi) {
      eta_next = 0.5 * (lo + hi);
    }
    eta = eta_next;
  }

  eta_out = eta;
  g_out   = std::max(1.0 / std::max(ds, 1.0e-30), 1.0);
}

// Direct C^1 evaluation of eta(s, sigma_hat) and exact analytical
// g(s, sigma_hat) = d(eta)/ds from s = ln(theta):
//   - sigma_hat <= 5.5: fast O(1) 6x6 fitted polynomial
//   - sigma_hat >= 6.0: exact saddle-point shifted Gauss-Legendre quadrature
//   - 5.5 < sigma_hat < 6.0: C^1 smoothstep blend preserving exact d(eta)/ds
void gf_eta_and_g_direct(double log_theta, double sigma_hat, double &eta_out,
                         double &g_out) noexcept {
  const double sh = std::max(sigma_hat, 0.0);
  const double s =
      std::clamp(log_theta, constants::log_theta_min, constants::log_theta_max);

  if (sh <= 5.5) {
    gf_eta_and_g_poly(s, sh, eta_out, g_out);
    return;
  }
  if (sh >= 6.0) {
    gf_eta_and_g_quad(s, sh, eta_out, g_out);
    return;
  }

  double eta_p = 0.0;
  double g_p   = 1.0;
  double eta_q = 0.0;
  double g_q   = 1.0;
  gf_eta_and_g_poly(s, sh, eta_p, g_p);
  gf_eta_and_g_quad(s, sh, eta_q, g_q);

  const double t = (sh - 5.5) / 0.5;
  const double w = t * t * (3.0 - 2.0 * t); // C^1 smoothstep
  eta_out        = (1.0 - w) * eta_p + w * eta_q;
  g_out          = (1.0 - w) * g_p + w * g_q;
}

} // namespace

void gauss_fermi_log_theta_and_deriv(double eta, double sigma_hat,
                                     double &log_theta_out,
                                     double &dlog_theta_deta_out) noexcept {
  const double sh = std::max(sigma_hat, 0.0);
  if (sh <= 1.0e-9) {
    if (eta > 35.0) {
      const double em     = std::exp(-eta);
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

  // Exact direct quadrature for strong disorder / low temperature (sh >= 6.0),
  // strictly consistent with gf_eta_and_g_quad inversion to ~1e-14.
  if (sh >= 6.0) {
    double lt = 0.0;
    double dl = 1.0;
    gf_quad_log_theta_and_deriv(eta, sh, lt, dl);
    log_theta_out =
        std::clamp(lt, constants::log_theta_min, constants::log_theta_max);
    dlog_theta_deta_out = dl;
    return;
  }

  // Exact symmetry at eta == 0 => s == -ln(2).
  if (std::abs(eta) < 1.0e-15) {
    double eta_tmp = 0.0;
    double g_tmp   = 2.0;
    gf_eta_and_g_direct(-std::numbers::ln2, sh, eta_tmp, g_tmp);
    log_theta_out       = -std::numbers::ln2;
    dlog_theta_deta_out = 1.0 / std::max(g_tmp, 1.0);
    return;
  }

  // Safeguarded bracketed Newton inversion of eta(s, sh) == target_eta to
  // full 1e-15 IEEE-754 machine precision (strictly consistent with
  // excess_chem_potential with zero low_s discontinuity).
  double lo = constants::log_theta_min;
  double hi = constants::log_theta_max;
  double s  = -std::numbers::ln2;
  if (eta < 0.0) {
    hi = -std::numbers::ln2;
    lo = std::clamp(eta - 2.0, constants::log_theta_min, hi);
    s  = std::clamp(eta + 0.5 * sh * sh, lo, hi);
  } else {
    lo              = -std::numbers::ln2;
    hi              = constants::log_theta_max;
    const double s0 = (eta > 35.0) ? -std::exp(-eta)
                                   : -std::log1p(std::exp(-eta));
    s               = std::clamp(s0, lo, hi);
  }

  double g = 1.0;
  for (int iter = 0; iter < 40; ++iter) {
    double e_val = 0.0;
    gf_eta_and_g_direct(s, sh, e_val, g);
    const double f = e_val - eta;
    if (f < 0.0) {
      lo = std::max(lo, s);
    } else {
      hi = std::min(hi, s);
    }
    if (std::abs(f) <= 1.0e-15 * std::max(1.0, std::abs(eta)) ||
        (hi - lo) <= 1.0e-15 * std::max(1.0, std::abs(s))) {
      break;
    }
    double s_next = s - f / std::max(g, 1.0);
    if (!std::isfinite(s_next) || s_next <= lo || s_next >= hi) {
      s_next = 0.5 * (lo + hi);
    }
    s = s_next;
  }

  log_theta_out       = s;
  dlog_theta_deta_out = 1.0 / std::max(g, 1.0);
}

double compute_mobility(const material_params &mat, bool is_electron,
                        double electric_field_v_m, double carrier_density_m3,
                        double temperature_k, mobility_model mode) noexcept {
  const double mu0 =
      std::max(is_electron ? mat.mu_e_m2_vs : mat.mu_h_m2_vs, 1.0e-16);
  if (mode == mobility_model::constant) {
    return mu0;
  }

  const double abs_e   = std::min(std::abs(electric_field_v_m), 5.0e8);
  const double sqrt_e  = smooth_sqrt_field(electric_field_v_m);
  const double pf_beta = is_electron ? mat.pf_beta_e : mat.pf_beta_h;
  auto eval_pf         = [&]() noexcept -> double {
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
  const double vt = constants::thermal_voltage(std::max(temperature_k, 10.0));
  const double sigma_hat = std::max(mat.dos_sigma_ev / vt, 0.0);
  if (sigma_hat <= 1.85) {
    return eval_pf();
  }

  const double sh_eff     = std::max(sigma_hat, 2.0);
  const double n0         = std::max(mat.dos_sites_m3, 1.0e24);
  const double theta      = std::clamp(carrier_density_m3 / n0, 1.0e-18, 0.5);

  const double s2_minus_s = sh_eff * sh_eff - sh_eff;
  const double delta = 2.0 * (std::log(s2_minus_s) - std::log(std::log(4.0))) /
                       (sh_eff * sh_eff);
  const double g1_exp =
      (delta > 0.0)
          ? std::clamp(0.5 * s2_minus_s * std::pow(2.0 * theta, delta), 0.0,
                       9.21)
          : 0.0;
  const double g1        = std::exp(g1_exp);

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
  const double g2      = std::exp(g2_exp);
  const double mu_egdm = mu0 * g1 * g2;

  if (sigma_hat < 2.15) {
    const double t = (sigma_hat - 1.85) / 0.30;
    const double w = t * t * (3.0 - 2.0 * t); // C^1 smoothstep
    return (1.0 - w) * eval_pf() + w * mu_egdm;
  }
  return mu_egdm;
}

double gauss_fermi_eta(double theta, double sigma_hat) noexcept {
  const double t = std::clamp(theta, 1.0e-120, 1.0);
  double eta     = 0.0;
  double g       = 1.0;
  gf_eta_and_g_direct(std::log(t), std::max(sigma_hat, 0.0), eta, g);
  return eta;
}

double excess_chem_potential(double log_theta, double sigma_hat,
                             statistics_model mode) noexcept {
  if (mode == statistics_model::boltzmann) {
    return 0.0;
  }
  const double s =
      std::clamp(log_theta, constants::log_theta_min, constants::log_theta_max);
  double eta = 0.0;
  double g   = 1.0;
  gf_eta_and_g_direct(s, std::max(sigma_hat, 0.0), eta, g);
  return eta - s;
}

double excess_chem_potential_deriv(double log_theta, double sigma_hat,
                                   statistics_model mode) noexcept {
  if (mode == statistics_model::boltzmann) {
    return 0.0;
  }
  const double s =
      std::clamp(log_theta, constants::log_theta_min, constants::log_theta_max);
  double eta = 0.0;
  double g   = 1.0;
  gf_eta_and_g_direct(s, std::max(sigma_hat, 0.0), eta, g);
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
  const double t = std::clamp(theta, 1.0e-120, 1.0);
  double eta     = 0.0;
  double g       = 1.0;
  gf_eta_and_g_direct(std::log(t), std::max(sigma_hat, 0.0), eta, g);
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
  const double vt  = constants::thermal_voltage(std::max(temperature_k, 10.0));
  const double n0  = std::max(mat.dos_sites_m3, 1.0e24);
  const double arg = -(eg_ev / vt) - gamma_n - gamma_p;
  const double ni_sq =
      (arg > -650.0) ? (n0 * n0 * std::exp(std::min(arg, 50.0))) : 0.0;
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
