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

contact_boundary
compute_contact_boundary(const mesh::mesh_1d &m, const scaling_context &scale,
                         const std::vector<cell_properties> &cells,
                         const device_stack &stack, const dd_config &cfg,
                         double v_bi_v, double voltage_v,
                         const std::vector<linalg::vec3> &state) noexcept {
  contact_boundary bc{};
  const double vt     = scale.voltage_scale_v;
  const std::size_t n = m.num_cells();
  CHECK_GT(n, 0U) << "Mesh must contain at least one cell";
  CHECK_EQ(cells.size(), n) << "Cell properties count mismatch";
  CHECK_EQ(state.size(), n) << "State vector count mismatch";

  // Electrostatic gauge: cathode at 0 V, anode at (V_app - V_bi).
  bc.psi_anode_hat   = (voltage_v - v_bi_v) / vt;
  bc.psi_cathode_hat = 0.0;

  const auto &c0     = cells[0];
  const auto &cn     = cells[n - 1];

  const double bh_a0 = std::max(0.0, stack.anode_work_func_ev - c0.homo_ev);
  const double be_c0 = std::max(0.0, cn.lumo_ev - stack.cathode_work_func_ev);

  double delta_phi_a_ev = 0.0;
  double delta_phi_c_ev = 0.0;
  if (cfg.enable_schottky_lowering) {
    const double e_anode =
        (bc.psi_anode_hat - state[0](0)) * vt / (0.5 * m.dz_m[0]);
    const double e_cathode =
        (state[n - 1](0) - bc.psi_cathode_hat) * vt / (0.5 * m.dz_m[n - 1]);
    delta_phi_a_ev =
        std::min(bh_a0, schottky_barrier_lowering_ev(e_anode, c0.eps_r));
    delta_phi_c_ev =
        std::min(be_c0, schottky_barrier_lowering_ev(e_cathode, cn.eps_r));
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
      invert_eta_to_log_theta(eta_n_anode, c0.sigma_hat, cfg.stats_mode);
  bc.sn_cathode =
      invert_eta_to_log_theta(eta_n_cathode, cn.sigma_hat, cfg.stats_mode);
  bc.sp_cathode =
      invert_eta_to_log_theta(eta_p_cathode, cn.sigma_hat, cfg.stats_mode);
  return bc;
}

void compute_gsg_face_flux(double psi_l, double sn_l, double sp_l,
                           const cell_properties &cl, double psi_r, double sn_r,
                           double sp_r, const cell_properties &cr,
                           double dist_m, const device_stack &stack,
                           const dd_config &cfg, const scaling_context &scale,
                           double &jn_hat_out, double &jp_hat_out) noexcept {
  const double vt       = scale.voltage_scale_v;
  const double h_hat    = dist_m / scale.length_scale_m;
  const double e_field  = (psi_l - psi_r) * vt / dist_m;

  const double theta_nl = std::exp(sn_l);
  const double theta_nr = std::exp(sn_r);
  const double theta_pl = std::exp(sp_l);
  const double theta_pr = std::exp(sp_r);

  const auto &mat_l =
      stack.layers[static_cast<std::size_t>(cl.layer_idx)].material;
  const auto &mat_r =
      stack.layers[static_cast<std::size_t>(cr.layer_idx)].material;

  const double mu_nl =
      compute_mobility(mat_l, true, e_field, theta_nl * mat_l.dos_sites_m3,
                       stack.temperature_k, cfg.mobility_mode);
  const double mu_nr =
      compute_mobility(mat_r, true, e_field, theta_nr * mat_r.dos_sites_m3,
                       stack.temperature_k, cfg.mobility_mode);
  const double mu_pl =
      compute_mobility(mat_l, false, e_field, theta_pl * mat_l.dos_sites_m3,
                       stack.temperature_k, cfg.mobility_mode);
  const double mu_pr =
      compute_mobility(mat_r, false, e_field, theta_pr * mat_r.dos_sites_m3,
                       stack.temperature_k, cfg.mobility_mode);

  const double mu_n_hat =
      (2.0 * mu_nl * mu_nr / std::max(mu_nl + mu_nr, 1.0e-30)) /
      scale.mobility_scale_m2_vs;
  const double mu_p_hat =
      (2.0 * mu_pl * mu_pr / std::max(mu_pl + mu_pr, 1.0e-30)) /
      scale.mobility_scale_m2_vs;

  const double n0_face_hat = std::sqrt(cl.n0_hat * cr.n0_hat);

  // Koprucki-Gartner modified-electric-field GSG fluxes:
  const double dphi_n =
      (psi_r - psi_l) - ((cr.lumo_ev - cl.lumo_ev) / vt) -
      (excess_chem_potential(sn_r, cr.sigma_hat, cfg.stats_mode) -
       excess_chem_potential(sn_l, cl.sigma_hat, cfg.stats_mode));
  jn_hat_out =
      (mu_n_hat * n0_face_hat / h_hat) * (utils::bernoulli(dphi_n) * theta_nr -
                                          utils::bernoulli(-dphi_n) * theta_nl);

  const double dphi_p =
      (psi_r - psi_l) - ((cr.homo_ev - cl.homo_ev) / vt) +
      (excess_chem_potential(sp_r, cr.sigma_hat, cfg.stats_mode) -
       excess_chem_potential(sp_l, cl.sigma_hat, cfg.stats_mode));
  jp_hat_out =
      (mu_p_hat * n0_face_hat / h_hat) * (utils::bernoulli(dphi_p) * theta_pl -
                                          utils::bernoulli(-dphi_p) * theta_pr);
}

} // namespace sim::fem
