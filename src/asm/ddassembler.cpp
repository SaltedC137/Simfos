#include "asm/ddassembler.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "base/constitutive.hpp"

namespace sim::assembly {

namespace {

// Cell-centered electric field reconstructed using electric displacement
// continuity at both left and right faces of cell i.
double cell_electric_field_v_m(const dd_system_workspace &ws,
                               const fem::contact_boundary &bc,
                               const std::vector<linalg::vec3> &state,
                               std::size_t i) noexcept {
  const std::size_t n = ws.grid.num_cells();
  const double vt     = ws.scale.voltage_scale_v;
  const auto &ci      = ws.cells[i];
  const double inv_ei = 1.0 / std::max(ci.eps_r, 1.0);

  double e_left       = 0.0;
  if (i == 0U) {
    e_left = (bc.psi_anode_hat - state[0](0)) * vt / (0.5 * ws.grid.dz_m[0]);
  } else {
    const double hl     = 0.5 * ws.grid.dz_m[i - 1U];
    const double hr     = 0.5 * ws.grid.dz_m[i];
    const double inv_el = 1.0 / std::max(ws.cells[i - 1U].eps_r, 1.0);
    const double d_face =
        (state[i - 1U](0) - state[i](0)) * vt / (hl * inv_el + hr * inv_ei);
    e_left = d_face * inv_ei;
  }

  double e_right = 0.0;
  if (i + 1U == n) {
    e_right = (state[n - 1U](0) - bc.psi_cathode_hat) * vt /
              (0.5 * ws.grid.dz_m[n - 1U]);
  } else {
    const double hl     = 0.5 * ws.grid.dz_m[i];
    const double hr     = 0.5 * ws.grid.dz_m[i + 1U];
    const double inv_er = 1.0 / std::max(ws.cells[i + 1U].eps_r, 1.0);
    const double d_face =
        (state[i](0) - state[i + 1U](0)) * vt / (hl * inv_ei + hr * inv_er);
    e_right = d_face * inv_ei;
  }

  return 0.5 * (e_left + e_right);
}

} // namespace

dd_system_workspace dd_assembler::create_workspace(const device_stack &stack,
                                                   const dd_config &cfg) {
  if (stack.layers.empty()) {
    throw std::invalid_argument("device_stack must not be empty");
  }
  dd_system_workspace ws{};
  ws.grid       = mesh::build_heterojunction_mesh(stack, cfg);

  double max_n0 = 1.0e26;
  double max_mu = 1.0e-10;
  for (const auto &layer : stack.layers) {
    if (layer.optical_only) {
      continue;
    }
    max_n0 = std::max(max_n0, layer.material.dos_sites_m3);
    max_mu = std::max(
        {max_mu, layer.material.mu_h_m2_vs, layer.material.mu_e_m2_vs});
  }

  ws.scale            = scaling_context::create(ws.grid.total_length_m,
                                                stack.temperature_k, max_n0, max_mu);
  ws.v_bi_v           = stack.cathode_work_func_ev - stack.anode_work_func_ev;

  const std::size_t n = ws.grid.num_cells();
  ws.cells.resize(n);
  for (std::size_t i = 0; i < n; ++i) {
    const int l_idx         = ws.grid.layer_of_cell[i];
    const auto &lay         = stack.layers[static_cast<std::size_t>(l_idx)];
    const auto &mat         = lay.material;
    ws.cells[i].eps_r       = std::max(mat.relative_permittivity, 1.0);
    ws.cells[i].homo_ev     = mat.homo_ev;
    ws.cells[i].lumo_ev     = mat.lumo_ev;
    ws.cells[i].n0_hat      = mat.dos_sites_m3 / ws.scale.density_scale_m3;
    ws.cells[i].sigma_hat   = mat.dos_sigma_ev / ws.scale.voltage_scale_v;
    ws.cells[i].dop_hat     = mat.doping_net_m3 / ws.scale.density_scale_m3;
    ws.cells[i].layer_idx   = l_idx;
    ws.cells[i].is_emitting = lay.is_emitting;
  }

  ws.face_eps_cond_hat.resize(n > 1U ? n - 1U : 0U);
  for (std::size_t i = 0; i + 1U < n; ++i) {
    ws.face_eps_cond_hat[i] = fem::face_dielectric_conductance(
        ws.grid.dz_m[i] / ws.scale.length_scale_m, ws.cells[i].eps_r,
        ws.grid.dz_m[i + 1U] / ws.scale.length_scale_m, ws.cells[i + 1U].eps_r,
        ws.scale.poisson_lambda_sq);
  }
  {
    const double dz0_hat = ws.grid.dz_m[0] / ws.scale.length_scale_m;
    ws.anode_eps_cond_hat =
        ws.scale.poisson_lambda_sq / (0.5 * dz0_hat / ws.cells[0].eps_r);
    const double dzn_hat = ws.grid.dz_m[n - 1U] / ws.scale.length_scale_m;
    ws.cathode_eps_cond_hat =
        ws.scale.poisson_lambda_sq / (0.5 * dzn_hat / ws.cells[n - 1U].eps_r);
  }

  ws.state.assign(n, linalg::vec3::Zero());
  ws.residual.assign(n, linalg::vec3::Zero());
  ws.perturbed_state.assign(n, linalg::vec3::Zero());
  ws.perturbed_res.assign(n, linalg::vec3::Zero());
  ws.delta.assign(n, linalg::vec3::Zero());
  ws.trial_state.assign(n, linalg::vec3::Zero());
  ws.eq_dpsi.assign(n, 0.0);
  ws.jn_face_buf.assign(n + 1U, 0.0);
  ws.jp_face_buf.assign(n + 1U, 0.0);
  ws.fd_step_buf.assign(n, 0.0);
  ws.eq_linear_solver.resize(n);
  ws.coupled_linear_solver.resize(n);
  return ws;
}

void dd_assembler::update_equilibrium_carriers(
    const dd_system_workspace &ws, const device_stack &stack,
    const dd_config &cfg, std::vector<linalg::vec3> &state) noexcept {
  const std::size_t n = ws.grid.num_cells();
  const double vt     = ws.scale.voltage_scale_v;
  for (std::size_t i = 0; i < n; ++i) {
    const auto &ci = ws.cells[i];
    const double eta_n =
        (stack.cathode_work_func_ev - ci.lumo_ev) / vt + state[i](0);
    const double eta_p =
        (ci.homo_ev - stack.cathode_work_func_ev) / vt - state[i](0);
    state[i](1) =
        cfg.enable_bipolar
            ? invert_eta_to_log_theta(eta_n, ci.sigma_hat, cfg.stats_mode)
            : constants::log_theta_min;
    state[i](2) = invert_eta_to_log_theta(eta_p, ci.sigma_hat, cfg.stats_mode);
  }
}

void dd_assembler::record_equilibrium_contact_fields(
    dd_system_workspace &ws) noexcept {
  const std::size_t n = ws.grid.num_cells();
  if (n == 0U) {
    return;
  }
  const double vt    = ws.scale.voltage_scale_v;
  const double psi_a = -ws.v_bi_v / vt;
  const double psi_c = 0.0;
  ws.e_anode_eq_v_m  = (psi_a - ws.state[0](0)) * vt / (0.5 * ws.grid.dz_m[0]);
  ws.e_cathode_eq_v_m =
      (ws.state[n - 1U](0) - psi_c) * vt / (0.5 * ws.grid.dz_m[n - 1U]);
}

double
dd_assembler::assemble_equilibrium_poisson(dd_system_workspace &ws,
                                           const dd_config &cfg) noexcept {
  const std::size_t n = ws.grid.num_cells();
  const double vt     = ws.scale.voltage_scale_v;
  const double l0     = ws.scale.length_scale_m;
  const double psi_a  = -ws.v_bi_v / vt;
  const double psi_c  = 0.0;

  ws.eq_linear_solver.clear();
  double norm_sq = 0.0;

  for (std::size_t i = 0; i < n; ++i) {
    const auto &ci      = ws.cells[i];
    const double dz_hat = ws.grid.dz_m[i] / l0;
    const double psi_l  = (i == 0U) ? psi_a : ws.state[i - 1U](0);
    const double psi_r  = (i + 1U == n) ? psi_c : ws.state[i + 1U](0);
    const double g_l =
        (i == 0U) ? ws.anode_eps_cond_hat : ws.face_eps_cond_hat[i - 1U];
    const double g_r =
        (i + 1U == n) ? ws.cathode_eps_cond_hat : ws.face_eps_cond_hat[i];

    const double theta_n = std::exp(ws.state[i](1));
    const double theta_p = std::exp(ws.state[i](2));
    const double n_hat   = cfg.enable_bipolar ? (ci.n0_hat * theta_n) : 0.0;
    const double p_hat   = ci.n0_hat * theta_p;

    const double f_i     = -g_r * (psi_r - ws.state[i](0)) +
                       g_l * (ws.state[i](0) - psi_l) -
                       (p_hat - n_hat + ci.dop_hat) * dz_hat;
    norm_sq += f_i * f_i;

    const double gp = 1.0 + excess_chem_potential_deriv(
                                ws.state[i](2), ci.sigma_hat, cfg.stats_mode);
    const double gn =
        cfg.enable_bipolar
            ? (1.0 + excess_chem_potential_deriv(ws.state[i](1), ci.sigma_hat,
                                                 cfg.stats_mode))
            : 1.0;

    ws.eq_linear_solver.lower(i) = (i == 0U) ? 0.0 : -g_l;
    ws.eq_linear_solver.upper(i) = (i + 1U == n) ? 0.0 : -g_r;
    ws.eq_linear_solver.diag(i) =
        g_l + g_r + ((p_hat / gp) + (n_hat / gn)) * dz_hat;
    ws.eq_linear_solver.rhs(i) = -f_i;
  }

  return std::sqrt(norm_sq);
}

void dd_assembler::evaluate_residuals(const dd_system_workspace &ws,
                                      const device_stack &stack,
                                      const dd_config &cfg, double voltage_v,
                                      const std::vector<linalg::vec3> &state,
                                      std::vector<linalg::vec3> &res,
                                      std::vector<double> *jn_faces_out,
                                      std::vector<double> *jp_faces_out,
                                      std::vector<double> *recomb_out) {
  const std::size_t n            = ws.grid.num_cells();
  const double l0                = ws.scale.length_scale_m;

  const fem::contact_boundary bc = fem::compute_contact_boundary(
      ws.grid, ws.scale, ws.cells, stack, cfg, ws.v_bi_v, voltage_v, state,
      ws.e_anode_eq_v_m, ws.e_cathode_eq_v_m);

  auto &jn_face = ws.jn_face_buf;
  auto &jp_face = ws.jp_face_buf;
  if (jn_face.size() != n + 1U) {
    jn_face.assign(n + 1U, 0.0);
    jp_face.assign(n + 1U, 0.0);
  } else {
    std::fill(jn_face.begin(), jn_face.end(), 0.0);
    std::fill(jp_face.begin(), jp_face.end(), 0.0);
  }

  // Anode face (z = 0, distance 0.5*dz_0 -> split as 0.25*dz_0 + 0.25*dz_0)
  fem::compute_gsg_face_flux(
      bc.psi_anode_hat, bc.sn_anode, bc.sp_anode, ws.cells[0],
      0.5 * ws.grid.dz_m[0], state[0](0), state[0](1), state[0](2), ws.cells[0],
      0.5 * ws.grid.dz_m[0], stack, cfg, ws.scale, jn_face[0], jp_face[0]);

  // Internal faces i + 1/2
  for (std::size_t i = 0; i + 1U < n; ++i) {
    fem::compute_gsg_face_flux(state[i](0), state[i](1), state[i](2),
                               ws.cells[i], ws.grid.dz_m[i], state[i + 1U](0),
                               state[i + 1U](1), state[i + 1U](2),
                               ws.cells[i + 1U], ws.grid.dz_m[i + 1U], stack,
                               cfg, ws.scale, jn_face[i + 1U], jp_face[i + 1U]);
  }

  // Cathode face (z = L)
  fem::compute_gsg_face_flux(
      state[n - 1U](0), state[n - 1U](1), state[n - 1U](2), ws.cells[n - 1U],
      0.5 * ws.grid.dz_m[n - 1U], bc.psi_cathode_hat, bc.sn_cathode,
      bc.sp_cathode, ws.cells[n - 1U], 0.5 * ws.grid.dz_m[n - 1U], stack, cfg,
      ws.scale, jn_face[n], jp_face[n]);

  if (!cfg.enable_bipolar) {
    std::fill(jn_face.begin(), jn_face.end(), 0.0);
  }

  if (recomb_out != nullptr) {
    recomb_out->resize(n);
  }

  for (std::size_t i = 0; i < n; ++i) {
    const auto &ci      = ws.cells[i];
    const double dz_hat = ws.grid.dz_m[i] / l0;
    const double n_hat =
        cfg.enable_bipolar ? (ci.n0_hat * std::exp(state[i](1))) : 0.0;
    const double p_hat = ci.n0_hat * std::exp(state[i](2));

    const double psi_l = (i == 0U) ? bc.psi_anode_hat : state[i - 1U](0);
    const double psi_r = (i + 1U == n) ? bc.psi_cathode_hat : state[i + 1U](0);
    const double g_l =
        (i == 0U) ? ws.anode_eps_cond_hat : ws.face_eps_cond_hat[i - 1U];
    const double g_r =
        (i + 1U == n) ? ws.cathode_eps_cond_hat : ws.face_eps_cond_hat[i];

    const double charge_hat = cfg.enable_bipolar ? (p_hat - n_hat + ci.dop_hat)
                                                 : (p_hat + ci.dop_hat);
    res[i](0) = -g_r * (psi_r - state[i](0)) + g_l * (state[i](0) - psi_l) -
                charge_hat * dz_hat;

    double r_hat = 0.0;
    if (cfg.enable_bipolar && cfg.enable_recomb) {
      const double e_cell = cell_electric_field_v_m(ws, bc, state, i);
      const auto &mat =
          stack.layers[static_cast<std::size_t>(ci.layer_idx)].material;
      const double n_m3 = n_hat * ws.scale.density_scale_m3;
      const double p_m3 = p_hat * ws.scale.density_scale_m3;
      const double mu_n = compute_mobility(
          mat, true, e_cell, n_m3, stack.temperature_k, cfg.mobility_mode);
      const double mu_p = compute_mobility(
          mat, false, e_cell, p_m3, stack.temperature_k, cfg.mobility_mode);
      const double gam_n =
          excess_chem_potential(state[i](1), ci.sigma_hat, cfg.stats_mode);
      const double gam_p =
          excess_chem_potential(state[i](2), ci.sigma_hat, cfg.stats_mode);
      const double r_si = reduced_langevin_rate(
          mat, mu_n, mu_p, n_m3, p_m3, stack.temperature_k, gam_n, gam_p);
      r_hat = r_si / ws.scale.recomb_scale_m3_s;
    }
    if (recomb_out != nullptr) {
      (*recomb_out)[i] = r_hat * ws.scale.recomb_scale_m3_s;
    }

    if (cfg.enable_bipolar) {
      res[i](1) = (jn_face[i + 1U] - jn_face[i]) - r_hat * dz_hat;
    } else {
      res[i](1) = state[i](1) - constants::log_theta_min;
    }
    res[i](2) = (jp_face[i + 1U] - jp_face[i]) + r_hat * dz_hat;
  }

  if (jn_faces_out != nullptr) {
    *jn_faces_out = jn_face;
  }
  if (jp_faces_out != nullptr) {
    *jp_faces_out = jp_face;
  }
}

void dd_assembler::assemble_jacobian_analytic(dd_system_workspace &ws,
                                              const device_stack &stack,
                                              const dd_config &cfg,
                                              double voltage_v) {
  const std::size_t n = ws.grid.num_cells();
  const double l0     = ws.scale.length_scale_m;
  const double vt     = ws.scale.voltage_scale_v;

  ws.coupled_linear_solver.clear_matrices();
  for (std::size_t i = 0; i < n; ++i) {
    ws.coupled_linear_solver.rhs(i) = -ws.residual[i];
  }

  const fem::contact_boundary bc = fem::compute_contact_boundary(
      ws.grid, ws.scale, ws.cells, stack, cfg, ws.v_bi_v, voltage_v, ws.state,
      ws.e_anode_eq_v_m, ws.e_cathode_eq_v_m);

  // 1. Anode boundary face (affects cell 0 with -jn[0], -jp[0]).
  {
    double jn = 0.0;
    double jp = 0.0;
    fem::gsg_face_flux_derivs d{};
    fem::compute_gsg_face_flux(
        bc.psi_anode_hat, bc.sn_anode, bc.sp_anode, ws.cells[0],
        0.5 * ws.grid.dz_m[0], ws.state[0](0), ws.state[0](1), ws.state[0](2),
        ws.cells[0], 0.5 * ws.grid.dz_m[0], stack, cfg, ws.scale, jn, jp, &d);

    auto &d0 = ws.coupled_linear_solver.diag(0);
    if (cfg.enable_bipolar) {
      d0(1, 0) -= d.djn_dpsir;
      d0(1, 1) -= d.djn_dsnr;
    }
    d0(2, 0) -= (d.djp_dpsir + d.djp_dspl * bc.dsp_anode_dpsi0);
    d0(2, 2) -= d.djp_dspr;
  }

  // 2. Internal faces i + 1/2 (between cell i and cell i+1).
  //    Cell i has +j[i+1], cell i+1 has -j[i+1].
  for (std::size_t i = 0; i + 1U < n; ++i) {
    double jn = 0.0;
    double jp = 0.0;
    fem::gsg_face_flux_derivs d{};
    fem::compute_gsg_face_flux(
        ws.state[i](0), ws.state[i](1), ws.state[i](2), ws.cells[i],
        ws.grid.dz_m[i], ws.state[i + 1U](0), ws.state[i + 1U](1),
        ws.state[i + 1U](2), ws.cells[i + 1U], ws.grid.dz_m[i + 1U], stack, cfg,
        ws.scale, jn, jp, &d);

    auto &di  = ws.coupled_linear_solver.diag(i);
    auto &ui  = ws.coupled_linear_solver.upper(i);
    auto &li1 = ws.coupled_linear_solver.lower(i + 1U);
    auto &di1 = ws.coupled_linear_solver.diag(i + 1U);

    if (cfg.enable_bipolar) {
      di(1, 0) += d.djn_dpsil;
      di(1, 1) += d.djn_dsnl;
      ui(1, 0) += d.djn_dpsir;
      ui(1, 1) += d.djn_dsnr;

      li1(1, 0) -= d.djn_dpsil;
      li1(1, 1) -= d.djn_dsnl;
      di1(1, 0) -= d.djn_dpsir;
      di1(1, 1) -= d.djn_dsnr;
    }

    di(2, 0) += d.djp_dpsil;
    di(2, 2) += d.djp_dspl;
    ui(2, 0) += d.djp_dpsir;
    ui(2, 2) += d.djp_dspr;

    li1(2, 0) -= d.djp_dpsil;
    li1(2, 2) -= d.djp_dspl;
    di1(2, 0) -= d.djp_dpsir;
    di1(2, 2) -= d.djp_dspr;
  }

  // 3. Cathode boundary face (affects cell n-1 with +jn[n], +jp[n]).
  {
    const std::size_t last = n - 1U;
    double jn              = 0.0;
    double jp              = 0.0;
    fem::gsg_face_flux_derivs d{};
    fem::compute_gsg_face_flux(
        ws.state[last](0), ws.state[last](1), ws.state[last](2), ws.cells[last],
        0.5 * ws.grid.dz_m[last], bc.psi_cathode_hat, bc.sn_cathode,
        bc.sp_cathode, ws.cells[last], 0.5 * ws.grid.dz_m[last], stack, cfg,
        ws.scale, jn, jp, &d);

    auto &dn = ws.coupled_linear_solver.diag(last);
    if (cfg.enable_bipolar) {
      dn(1, 0) += (d.djn_dpsil + d.djn_dsnr * bc.dsn_cathode_dpsin1);
      dn(1, 1) += d.djn_dsnl;
    }
    dn(2, 0) += d.djp_dpsil;
    dn(2, 2) += d.djp_dspl;
  }

  // 4. Cell-local Poisson & Langevin recombination contributions.
  for (std::size_t i = 0; i < n; ++i) {
    const auto &ci      = ws.cells[i];
    const double dz_hat = ws.grid.dz_m[i] / l0;
    const double g_l =
        (i == 0U) ? ws.anode_eps_cond_hat : ws.face_eps_cond_hat[i - 1U];
    const double g_r =
        (i + 1U == n) ? ws.cathode_eps_cond_hat : ws.face_eps_cond_hat[i];

    const double n_hat =
        cfg.enable_bipolar ? (ci.n0_hat * std::exp(ws.state[i](1))) : 0.0;
    const double p_hat = ci.n0_hat * std::exp(ws.state[i](2));

    auto &di           = ws.coupled_linear_solver.diag(i);
    di(0, 0) += g_l + g_r;
    if (cfg.enable_bipolar) {
      di(0, 1) += n_hat * dz_hat;
    }
    di(0, 2) -= p_hat * dz_hat;
    if (i > 0U) {
      ws.coupled_linear_solver.lower(i)(0, 0) -= g_l;
    }
    if (i + 1U < n) {
      ws.coupled_linear_solver.upper(i)(0, 0) -= g_r;
    }

    if (!cfg.enable_bipolar) {
      di(1, 1) = 1.0;
      continue;
    }

    if (cfg.enable_recomb) {
      const double e_cell = cell_electric_field_v_m(ws, bc, ws.state, i);
      const auto &mat =
          stack.layers[static_cast<std::size_t>(ci.layer_idx)].material;
      const double n_m3 = n_hat * ws.scale.density_scale_m3;
      const double p_m3 = p_hat * ws.scale.density_scale_m3;
      const double mu_n = compute_mobility(
          mat, true, e_cell, n_m3, stack.temperature_k, cfg.mobility_mode);
      const double mu_p = compute_mobility(
          mat, false, e_cell, p_m3, stack.temperature_k, cfg.mobility_mode);
      const double gam_n =
          excess_chem_potential(ws.state[i](1), ci.sigma_hat, cfg.stats_mode);
      const double gam_p =
          excess_chem_potential(ws.state[i](2), ci.sigma_hat, cfg.stats_mode);
      const double dgam_n = excess_chem_potential_deriv(
          ws.state[i](1), ci.sigma_hat, cfg.stats_mode);
      const double dgam_p = excess_chem_potential_deriv(
          ws.state[i](2), ci.sigma_hat, cfg.stats_mode);

      const double eps = std::max(mat.relative_permittivity, 1.0) *
                         constants::vacuum_permittivity;
      const double eta_pre = std::clamp(mat.langevin_prefactor, 0.0, 1.0);
      const double gamma_l =
          eta_pre * (constants::elementary_charge / eps) * (mu_n + mu_p);

      const double eg_ev = std::max(mat.lumo_ev - mat.homo_ev, 0.1);
      const double n0    = std::max(mat.dos_sites_m3, 1.0e24);
      const double arg   = -(eg_ev / vt) - gam_n - gam_p;
      const double ni_sq =
          (arg > -650.0) ? (n0 * n0 * std::exp(std::min(arg, 50.0))) : 0.0;

      // Exact non-cancelling derivatives:
      //   d(n*p - ni_eff^2)/ds_n = n*p + dgam_n * ni_eff^2
      //   d(n*p - ni_eff^2)/ds_p = n*p + dgam_p * ni_eff^2
      const double inv_rs = 1.0 / ws.scale.recomb_scale_m3_s;
      double dr_dsn       = gamma_l * (n_m3 * p_m3 + dgam_n * ni_sq) * inv_rs;
      double dr_dsp       = gamma_l * (n_m3 * p_m3 + dgam_p * ni_sq) * inv_rs;

      if (cfg.mobility_mode == mobility_model::pasveer_egdm) {
        constexpr double h_s = 1.0e-5;
        const double mu_n_s =
            compute_mobility(mat, true, e_cell, n_m3 * std::exp(h_s),
                             stack.temperature_k, cfg.mobility_mode);
        const double mu_p_s =
            compute_mobility(mat, false, e_cell, p_m3 * std::exp(h_s),
                             stack.temperature_k, cfg.mobility_mode);
        const double pref = eta_pre * (constants::elementary_charge / eps) *
                            (n_m3 * p_m3 - ni_sq) * inv_rs;
        dr_dsn += pref * ((mu_n_s - mu_n) / h_s);
        dr_dsp += pref * ((mu_p_s - mu_p) / h_s);
      }

      di(1, 1) -= dr_dsn * dz_hat;
      di(1, 2) -= dr_dsp * dz_hat;
      di(2, 1) += dr_dsn * dz_hat;
      di(2, 2) += dr_dsp * dz_hat;

      // Field sensitivity of Langevin mobility (psi_{i-1}, psi_i, psi_{i+1}).
      if (cfg.mobility_mode != mobility_model::constant &&
          std::abs(n_m3 * p_m3 - ni_sq) > 0.0) {
        const double de_step = std::max(1.0e3, 1.0e-5 * std::abs(e_cell));
        const double mu_n_e =
            compute_mobility(mat, true, e_cell + de_step, n_m3,
                             stack.temperature_k, cfg.mobility_mode);
        const double mu_p_e =
            compute_mobility(mat, false, e_cell + de_step, p_m3,
                             stack.temperature_k, cfg.mobility_mode);
        const double dr_de = eta_pre * (constants::elementary_charge / eps) *
                             (((mu_n_e - mu_n) + (mu_p_e - mu_p)) / de_step) *
                             (n_m3 * p_m3 - ni_sq) * inv_rs * dz_hat;

        const double inv_ei = 1.0 / std::max(ci.eps_r, 1.0);
        double de_dpsi_l    = 0.0;
        double de_dpsi_i    = 0.0;
        double de_dpsi_r    = 0.0;

        if (i == 0U) {
          de_dpsi_i -= 0.5 * vt / (0.5 * ws.grid.dz_m[0]);
        } else {
          const double hl     = 0.5 * ws.grid.dz_m[i - 1U];
          const double hr     = 0.5 * ws.grid.dz_m[i];
          const double inv_el = 1.0 / std::max(ws.cells[i - 1U].eps_r, 1.0);
          const double c      = 0.5 * vt * inv_ei / (hl * inv_el + hr * inv_ei);
          de_dpsi_l += c;
          de_dpsi_i -= c;
        }
        if (i + 1U == n) {
          de_dpsi_i += 0.5 * vt / (0.5 * ws.grid.dz_m[n - 1U]);
        } else {
          const double hl     = 0.5 * ws.grid.dz_m[i];
          const double hr     = 0.5 * ws.grid.dz_m[i + 1U];
          const double inv_er = 1.0 / std::max(ws.cells[i + 1U].eps_r, 1.0);
          const double c      = 0.5 * vt * inv_ei / (hl * inv_ei + hr * inv_er);
          de_dpsi_i += c;
          de_dpsi_r -= c;
        }

        di(1, 0) -= dr_de * de_dpsi_i;
        di(2, 0) += dr_de * de_dpsi_i;
        if (i > 0U) {
          ws.coupled_linear_solver.lower(i)(1, 0) -= dr_de * de_dpsi_l;
          ws.coupled_linear_solver.lower(i)(2, 0) += dr_de * de_dpsi_l;
        }
        if (i + 1U < n) {
          ws.coupled_linear_solver.upper(i)(1, 0) -= dr_de * de_dpsi_r;
          ws.coupled_linear_solver.upper(i)(2, 0) += dr_de * de_dpsi_r;
        }
      }
    }
  }
}

void dd_assembler::assemble_jacobian_3color(dd_system_workspace &ws,
                                            const device_stack &stack,
                                            const dd_config &cfg,
                                            double voltage_v) {
  const std::size_t n = ws.grid.num_cells();
  ws.coupled_linear_solver.clear_matrices();

  for (std::size_t i = 0; i < n; ++i) {
    ws.coupled_linear_solver.rhs(i) = -ws.residual[i];
  }

  constexpr double k_eps_base = 1.0e-7;
  if (ws.fd_step_buf.size() != n) {
    ws.fd_step_buf.assign(n, 0.0);
  }

  for (std::size_t color = 0; color < 3U; ++color) {
    for (int var = 0; var < 3; ++var) {
      ws.perturbed_state = ws.state;
      for (std::size_t i = color; i < n; i += 3U) {
        const double val           = ws.state[i](var);
        const double h             = k_eps_base * std::max(1.0, std::abs(val));
        ws.perturbed_state[i](var) = val + h;
        ws.fd_step_buf[i]          = h;
      }

      evaluate_residuals(ws, stack, cfg, voltage_v, ws.perturbed_state,
                         ws.perturbed_res);

      for (std::size_t i = color; i < n; i += 3U) {
        const double inv_h = 1.0 / ws.fd_step_buf[i];
        ws.coupled_linear_solver.diag(i).col(var) =
            (ws.perturbed_res[i] - ws.residual[i]) * inv_h;
        if (i + 1U < n) {
          ws.coupled_linear_solver.lower(i + 1U).col(var) =
              (ws.perturbed_res[i + 1U] - ws.residual[i + 1U]) * inv_h;
        }
        if (i > 0U) {
          ws.coupled_linear_solver.upper(i - 1U).col(var) =
              (ws.perturbed_res[i - 1U] - ws.residual[i - 1U]) * inv_h;
        }
      }
    }
  }
}

double dd_assembler::compute_residual_norm(
    const std::vector<linalg::vec3> &res) noexcept {
  double sum_sq = 0.0;
  for (const auto &r : res) {
    sum_sq += r.squaredNorm();
  }
  return std::sqrt(sum_sq);
}

double dd_assembler::compute_weighted_residual_norm(
    const dd_system_workspace &ws, const std::vector<linalg::vec3> &state,
    const std::vector<linalg::vec3> &res, const dd_config &cfg) noexcept {
  const std::size_t n = ws.grid.num_cells();
  if (n == 0U || res.size() != n || state.size() != n) {
    return 0.0;
  }
  // Use characteristic carrier density/flux scale including one-way thermal
  // exchange flux scale so IEEE-754 cancellation floor at equilibrium (where
  // net J_f == 0 but one-way drift/diffusion fluxes are O(1)) does not produce
  // spurious O(1) weighted residuals while still enforcing tight conservation
  // on high-barrier / low-current devices.
  double j_device_max = 0.0;
  double j_tot_min    = std::numeric_limits<double>::infinity();
  double j_tot_max    = -std::numeric_limits<double>::infinity();
  double j_tot_sum    = 0.0;
  for (std::size_t f = 0; f <= n; ++f) {
    const double jn = ws.jn_face_buf[f];
    const double jp = ws.jp_face_buf[f];
    j_device_max    = std::max(j_device_max, std::abs(jn) + std::abs(jp));
    const double jt = jn + jp;
    j_tot_min       = std::min(j_tot_min, jt);
    j_tot_max       = std::max(j_tot_max, jt);
    j_tot_sum += jt;
  }
  const double j_tot_avg = j_tot_sum / static_cast<double>(n + 1U);
  const double j_floor   = std::max(1.0e-5 * j_device_max, 1.0e-18);

  double max_scaled = 0.0;
  double max_exch   = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double s0 =
        std::max({1.0, ws.anode_eps_cond_hat, ws.cathode_eps_cond_hat});
    max_scaled = std::max(max_scaled, std::abs(res[i](0)) / s0);

    const double theta_n = std::exp(state[i](1));
    const double theta_p = std::exp(state[i](2));
    const double exch_n  = ws.cells[i].n0_hat * theta_n * 1.0e-4;
    const double exch_p  = ws.cells[i].n0_hat * theta_p * 1.0e-4;
    max_exch             = std::max({max_exch, exch_n, exch_p});

    if (cfg.enable_bipolar) {
      const double jn_scale =
          std::max({std::abs(ws.jn_face_buf[i]),
                    std::abs(ws.jn_face_buf[i + 1U]), exch_n, j_floor});
      max_scaled = std::max(max_scaled, std::abs(res[i](1)) / jn_scale);
    }
    const double jp_scale =
        std::max({std::abs(ws.jp_face_buf[i]), std::abs(ws.jp_face_buf[i + 1U]),
                  exch_p, j_floor});
    max_scaled = std::max(max_scaled, std::abs(res[i](2)) / jp_scale);
  }

  // Enforce global face-to-face total-current conservation so O(N) sums of
  // small per-cell continuity residuals cannot accumulate into multi-percent
  // conservation errors on high-barrier devices.
  const double j_cons_scale =
      std::max({std::abs(j_tot_avg), 1.0e-2 * j_device_max, max_exch, j_floor});
  const double j_cons_rel = (j_tot_max - j_tot_min) / j_cons_scale;
  max_scaled              = std::max(max_scaled, j_cons_rel);
  return max_scaled;
}

} // namespace sim::assembly
