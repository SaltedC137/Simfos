#include "fem/sgdiscretization.hpp"

#include <algorithm>
#include <cmath>

#include "base/constitutive.hpp"
#include "utils/check.hpp"
#include "utils/mathutils.hpp"

namespace sim::fem {

double face_dielectric_conductance(double dz_l_hat, double eps_l,
                                   double dz_r_hat, double eps_r,
                                   double lambda_sq) noexcept {
  const double denom = (0.5 * dz_l_hat / std::max(eps_l, 1.0)) +
                       (0.5 * dz_r_hat / std::max(eps_r, 1.0));
  return lambda_sq / std::max(denom, 1.0e-30);
}

contact_boundary compute_contact_boundary(
    const mesh::mesh_1d &m, const scaling_context &scale,
    const std::vector<cell_properties> &cells, const device_stack &stack,
    const dd_config &cfg, double v_bi_v, double voltage_v,
    const std::vector<linalg::vec3> &state, double e_anode_eq_v_m,
    double e_cathode_eq_v_m) noexcept {
  contact_boundary bc{};
  const double vt     = scale.voltage_scale_v;
  const std::size_t n = m.num_cells();
  DCHECK_GT(n, 0U) << "Mesh must contain at least one cell";
  DCHECK_EQ(cells.size(), n) << "Cell properties count mismatch";
  DCHECK_EQ(state.size(), n) << "State vector count mismatch";

  // Electrostatic gauge: cathode at 0 V, anode at (V_app - V_bi).
  bc.psi_anode_hat   = (voltage_v - v_bi_v) / vt;
  bc.psi_cathode_hat = 0.0;

  const auto &c0     = cells[0];
  const auto &cn     = cells[n - 1U];

  const double bh_a0 = std::max(0.0, stack.anode_work_func_ev - c0.homo_ev);
  const double be_c0 = std::max(0.0, cn.lumo_ev - stack.cathode_work_func_ev);

  double delta_phi_a_ev = 0.0;
  double delta_phi_c_ev = 0.0;
  double dphi_a_dpsi0   = 0.0;
  double dphi_c_dpsin1  = 0.0;

  // Apply Schottky image-force barrier lowering strictly on the excess
  // forward-injecting field above thermal equilibrium:
  //   E_excess = E(V) - E_eq(0)
  // At V = 0, E_excess == 0 identically -> exact thermodynamic equilibrium
  // J(0) == 0 without violating mass action or introducing a jump at V = 0.
  if (cfg.enable_schottky_lowering) {
    const double dz0_half = 0.5 * m.dz_m[0];
    const double dzn_half = 0.5 * m.dz_m[n - 1U];
    const double e_anode  = (bc.psi_anode_hat - state[0](0)) * vt / dz0_half;
    const double e_cathode =
        (state[n - 1U](0) - bc.psi_cathode_hat) * vt / dzn_half;

    const double e_a_excess = e_anode - e_anode_eq_v_m;
    const double e_c_excess = e_cathode - e_cathode_eq_v_m;

    const double raw_a = schottky_barrier_lowering_ev(e_a_excess, c0.eps_r);
    const double raw_c = schottky_barrier_lowering_ev(e_c_excess, cn.eps_r);
    delta_phi_a_ev     = std::min(bh_a0, raw_a);
    delta_phi_c_ev     = std::min(be_c0, raw_c);

    if (e_a_excess > 0.0 && raw_a < bh_a0 && raw_a < 0.5) {
      const double de = std::max(1.0e2, 1.0e-5 * std::abs(e_a_excess));
      const double dphi_de =
          (schottky_barrier_lowering_ev(e_a_excess + de, c0.eps_r) - raw_a) /
          de;
      // d(e_anode)/d(psi_0_hat) = -vt / dz0_half
      dphi_a_dpsi0 = dphi_de * (-vt / dz0_half);
    }
    if (e_c_excess > 0.0 && raw_c < be_c0 && raw_c < 0.5) {
      const double de = std::max(1.0e2, 1.0e-5 * std::abs(e_c_excess));
      const double dphi_de =
          (schottky_barrier_lowering_ev(e_c_excess + de, cn.eps_r) - raw_c) /
          de;
      // d(e_cathode)/d(psi_{n-1}_hat) = +vt / dzn_half
      dphi_c_dpsin1 = dphi_de * (vt / dzn_half);
    }
  }

  const double eta_p_anode =
      (c0.homo_ev - stack.anode_work_func_ev + delta_phi_a_ev) / vt;
  const double eta_n_anode = (stack.anode_work_func_ev - c0.lumo_ev) / vt;

  const double eta_n_cathode =
      (stack.cathode_work_func_ev - cn.lumo_ev + delta_phi_c_ev) / vt;
  const double eta_p_cathode = (cn.homo_ev - stack.cathode_work_func_ev) / vt;

  bc.sp_anode =
      invert_eta_to_log_theta(eta_p_anode, c0.sigma_hat, cfg.stats_mode);
  bc.sn_anode =
      cfg.enable_bipolar
          ? invert_eta_to_log_theta(eta_n_anode, c0.sigma_hat, cfg.stats_mode)
          : constants::log_theta_min;
  bc.sn_cathode =
      cfg.enable_bipolar
          ? invert_eta_to_log_theta(eta_n_cathode, cn.sigma_hat, cfg.stats_mode)
          : constants::log_theta_min;
  bc.sp_cathode =
      invert_eta_to_log_theta(eta_p_cathode, cn.sigma_hat, cfg.stats_mode);

  if (dphi_a_dpsi0 != 0.0) {
    const double g_pa = 1.0 + excess_chem_potential_deriv(
                                  bc.sp_anode, c0.sigma_hat, cfg.stats_mode);
    bc.dsp_anode_dpsi0 = (dphi_a_dpsi0 / vt) / std::max(g_pa, 1.0);
  }
  if (cfg.enable_bipolar && dphi_c_dpsin1 != 0.0) {
    const double g_nc = 1.0 + excess_chem_potential_deriv(
                                  bc.sn_cathode, cn.sigma_hat, cfg.stats_mode);
    bc.dsn_cathode_dpsin1 = (dphi_c_dpsin1 / vt) / std::max(g_nc, 1.0);
  }
  return bc;
}

void compute_gsg_face_flux(double psi_l, double sn_l, double sp_l,
                           const cell_properties &cl, double dz_l_m,
                           double psi_r, double sn_r, double sp_r,
                           const cell_properties &cr, double dz_r_m,
                           const device_stack &stack, const dd_config &cfg,
                           const scaling_context &scale, double &jn_hat_out,
                           double &jp_hat_out,
                           gsg_face_flux_derivs *derivs_out) noexcept {
  const double vt     = scale.voltage_scale_v;
  const double l0     = scale.length_scale_m;
  const double hl_m   = 0.5 * dz_l_m;
  const double hr_m   = 0.5 * dz_r_m;
  const double hl_hat = hl_m / l0;
  const double hr_hat = hr_m / l0;

  // Electric displacement continuity across dielectric interfaces:
  //   D_face = (psi_L - psi_R)*V_T / (h_L/eps_L + h_R/eps_R)
  //   E_L = D_face / eps_L,  E_R = D_face / eps_R
  const double inv_eps_l = 1.0 / std::max(cl.eps_r, 1.0);
  const double inv_eps_r = 1.0 / std::max(cr.eps_r, 1.0);
  const double d_denom   = hl_m * inv_eps_l + hr_m * inv_eps_r;
  const double d_face    = (psi_l - psi_r) * vt / std::max(d_denom, 1.0e-30);
  const double e_l       = d_face * inv_eps_l;
  const double e_r       = d_face * inv_eps_r;

  const double theta_pl  = std::exp(sp_l);
  const double theta_pr  = std::exp(sp_r);

  const auto &mat_l =
      stack.layers[static_cast<std::size_t>(cl.layer_idx)].material;
  const auto &mat_r =
      stack.layers[static_cast<std::size_t>(cr.layer_idx)].material;

  auto series_conductance = [&](double mu_l_si, double mu_r_si) noexcept {
    const double cl_hat = (mu_l_si / scale.mobility_scale_m2_vs) * cl.n0_hat;
    const double cr_hat = (mu_r_si / scale.mobility_scale_m2_vs) * cr.n0_hat;
    const double resist = (hl_hat / std::max(cl_hat, 1.0e-30)) +
                          (hr_hat / std::max(cr_hat, 1.0e-30));
    return 1.0 / std::max(resist, 1.0e-30);
  };

  // ---- Electron GSG flux (skipped cleanly in unipolar hole-only mode) ----
  jn_hat_out = 0.0;
  if (derivs_out != nullptr) {
    *derivs_out = gsg_face_flux_derivs{};
  }

  if (cfg.enable_bipolar) {
    const double theta_nl = std::exp(sn_l);
    const double theta_nr = std::exp(sn_r);
    const double mu_nl =
        compute_mobility(mat_l, true, e_l, theta_nl * mat_l.dos_sites_m3,
                         stack.temperature_k, cfg.mobility_mode);
    const double mu_nr =
        compute_mobility(mat_r, true, e_r, theta_nr * mat_r.dos_sites_m3,
                         stack.temperature_k, cfg.mobility_mode);
    const double cond_n = series_conductance(mu_nl, mu_nr);

    const double gam_nl =
        excess_chem_potential(sn_l, cl.sigma_hat, cfg.stats_mode);
    const double gam_nr =
        excess_chem_potential(sn_r, cr.sigma_hat, cfg.stats_mode);
    const double dphi_n =
        (psi_r - psi_l) - ((cr.lumo_ev - cl.lumo_ev) / vt) - (gam_nr - gam_nl);
    const double b_pos_n = utils::bernoulli(dphi_n);
    const double b_neg_n = utils::bernoulli(-dphi_n);
    const double core_n  = b_pos_n * theta_nr - b_neg_n * theta_nl;
    jn_hat_out           = cond_n * core_n;

    if (derivs_out != nullptr) {
      const double a_n = utils::bernoulli_deriv(dphi_n) * theta_nr +
                         utils::bernoulli_deriv(-dphi_n) * theta_nl;
      const double dgam_nl =
          excess_chem_potential_deriv(sn_l, cl.sigma_hat, cfg.stats_mode);
      const double dgam_nr =
          excess_chem_potential_deriv(sn_r, cr.sigma_hat, cfg.stats_mode);

      double dcond_dpsi_l = 0.0;
      double dcond_dsnl   = 0.0;
      double dcond_dsnr   = 0.0;
      if (cfg.mobility_mode != mobility_model::constant) {
        constexpr double h_psi = 1.0e-5;
        const double d_p =
            ((psi_l + h_psi) - psi_r) * vt / std::max(d_denom, 1.0e-30);
        const double mu_nl_p = compute_mobility(
            mat_l, true, d_p * inv_eps_l, theta_nl * mat_l.dos_sites_m3,
            stack.temperature_k, cfg.mobility_mode);
        const double mu_nr_p = compute_mobility(
            mat_r, true, d_p * inv_eps_r, theta_nr * mat_r.dos_sites_m3,
            stack.temperature_k, cfg.mobility_mode);
        dcond_dpsi_l = (series_conductance(mu_nl_p, mu_nr_p) - cond_n) / h_psi;

        if (cfg.mobility_mode == mobility_model::pasveer_egdm) {
          constexpr double h_s = 1.0e-5;
          const double mu_nl_s = compute_mobility(
              mat_l, true, e_l, std::exp(sn_l + h_s) * mat_l.dos_sites_m3,
              stack.temperature_k, cfg.mobility_mode);
          const double mu_nr_s = compute_mobility(
              mat_r, true, e_r, std::exp(sn_r + h_s) * mat_r.dos_sites_m3,
              stack.temperature_k, cfg.mobility_mode);
          dcond_dsnl = (series_conductance(mu_nl_s, mu_nr) - cond_n) / h_s;
          dcond_dsnr = (series_conductance(mu_nl, mu_nr_s) - cond_n) / h_s;
        }
      }

      derivs_out->jn_hat    = jn_hat_out;
      derivs_out->djn_dpsil = -cond_n * a_n + dcond_dpsi_l * core_n;
      derivs_out->djn_dpsir = +cond_n * a_n - dcond_dpsi_l * core_n;
      derivs_out->djn_dsnl =
          cond_n * (a_n * dgam_nl - b_neg_n * theta_nl) + dcond_dsnl * core_n;
      derivs_out->djn_dsnr =
          cond_n * (-a_n * dgam_nr + b_pos_n * theta_nr) + dcond_dsnr * core_n;
    }
  }

  // ---- Hole GSG flux ----
  const double mu_pl =
      compute_mobility(mat_l, false, e_l, theta_pl * mat_l.dos_sites_m3,
                       stack.temperature_k, cfg.mobility_mode);
  const double mu_pr =
      compute_mobility(mat_r, false, e_r, theta_pr * mat_r.dos_sites_m3,
                       stack.temperature_k, cfg.mobility_mode);
  const double cond_p = series_conductance(mu_pl, mu_pr);

  const double gam_pl =
      excess_chem_potential(sp_l, cl.sigma_hat, cfg.stats_mode);
  const double gam_pr =
      excess_chem_potential(sp_r, cr.sigma_hat, cfg.stats_mode);
  const double dphi_p =
      (psi_r - psi_l) - ((cr.homo_ev - cl.homo_ev) / vt) + (gam_pr - gam_pl);
  const double b_pos_p = utils::bernoulli(dphi_p);
  const double b_neg_p = utils::bernoulli(-dphi_p);
  const double core_p  = b_pos_p * theta_pl - b_neg_p * theta_pr;
  jp_hat_out           = cond_p * core_p;

  if (derivs_out != nullptr) {
    const double a_p = utils::bernoulli_deriv(dphi_p) * theta_pl +
                       utils::bernoulli_deriv(-dphi_p) * theta_pr;
    const double dgam_pl =
        excess_chem_potential_deriv(sp_l, cl.sigma_hat, cfg.stats_mode);
    const double dgam_pr =
        excess_chem_potential_deriv(sp_r, cr.sigma_hat, cfg.stats_mode);

    double dcond_dpsi_l = 0.0;
    double dcond_dspl   = 0.0;
    double dcond_dspr   = 0.0;
    if (cfg.mobility_mode != mobility_model::constant) {
      constexpr double h_psi = 1.0e-5;
      const double d_p =
          ((psi_l + h_psi) - psi_r) * vt / std::max(d_denom, 1.0e-30);
      const double mu_pl_p = compute_mobility(
          mat_l, false, d_p * inv_eps_l, theta_pl * mat_l.dos_sites_m3,
          stack.temperature_k, cfg.mobility_mode);
      const double mu_pr_p = compute_mobility(
          mat_r, false, d_p * inv_eps_r, theta_pr * mat_r.dos_sites_m3,
          stack.temperature_k, cfg.mobility_mode);
      dcond_dpsi_l = (series_conductance(mu_pl_p, mu_pr_p) - cond_p) / h_psi;

      if (cfg.mobility_mode == mobility_model::pasveer_egdm) {
        constexpr double h_s = 1.0e-5;
        const double mu_pl_s = compute_mobility(
            mat_l, false, e_l, std::exp(sp_l + h_s) * mat_l.dos_sites_m3,
            stack.temperature_k, cfg.mobility_mode);
        const double mu_pr_s = compute_mobility(
            mat_r, false, e_r, std::exp(sp_r + h_s) * mat_r.dos_sites_m3,
            stack.temperature_k, cfg.mobility_mode);
        dcond_dspl = (series_conductance(mu_pl_s, mu_pr) - cond_p) / h_s;
        dcond_dspr = (series_conductance(mu_pl, mu_pr_s) - cond_p) / h_s;
      }
    }

    derivs_out->jp_hat    = jp_hat_out;
    derivs_out->djp_dpsil = -cond_p * a_p + dcond_dpsi_l * core_p;
    derivs_out->djp_dpsir = +cond_p * a_p - dcond_dpsi_l * core_p;
    derivs_out->djp_dspl =
        cond_p * (-a_p * dgam_pl + b_pos_p * theta_pl) + dcond_dspl * core_p;
    derivs_out->djp_dspr =
        cond_p * (a_p * dgam_pr - b_neg_p * theta_pr) + dcond_dspr * core_p;
  }
}

} // namespace sim::fem
