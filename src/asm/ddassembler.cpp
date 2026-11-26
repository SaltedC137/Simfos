#include "asm/ddassembler.hpp"

#include <algorithm>
#include <cmath>

#include "base/constitutive.hpp"
#include "utils/check.hpp"

namespace sim::assembly {

dd_system_workspace dd_assembler::create_workspace(const device_stack &stack,
                                                   const dd_config &cfg) {
  CHECK(!stack.layers.empty()) << "device_stack must not be empty";
  dd_system_workspace ws{};
  ws.grid       = mesh::build_heterojunction_mesh(stack, cfg);

  double max_n0 = 1.0e26;
  double max_mu = 1.0e-10;
  for (const auto &layer : stack.layers) {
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
    const int l_idx = ws.grid.layer_of_cell[i];
    const material_params &mat =
        stack.layers[static_cast<std::size_t>(l_idx)].material;
    ws.cells[i].eps_r     = std::max(mat.relative_permittivity, 1.0);
    ws.cells[i].homo_ev   = mat.homo_ev;
    ws.cells[i].lumo_ev   = mat.lumo_ev;
    ws.cells[i].n0_hat    = mat.dos_sites_m3 / ws.scale.density_scale_m3;
    ws.cells[i].sigma_hat = mat.dos_sigma_ev / ws.scale.voltage_scale_v;
    ws.cells[i].dop_hat   = mat.doping_net_m3 / ws.scale.density_scale_m3;
    ws.cells[i].layer_idx = l_idx;
  }

  ws.face_eps_cond_hat.resize(n > 1 ? n - 1 : 0);
  for (std::size_t i = 0; i + 1 < n; ++i) {
    ws.face_eps_cond_hat[i] = fem::face_dielectric_conductance(
        ws.grid.dz_m[i] / ws.scale.length_scale_m, ws.cells[i].eps_r,
        ws.grid.dz_m[i + 1] / ws.scale.length_scale_m, ws.cells[i + 1].eps_r,
        ws.scale.poisson_lambda_sq);
  }
  {
    const double dz0_hat = ws.grid.dz_m[0] / ws.scale.length_scale_m;
    ws.anode_eps_cond_hat =
        ws.scale.poisson_lambda_sq / (0.5 * dz0_hat / ws.cells[0].eps_r);
    const double dzn_hat = ws.grid.dz_m[n - 1] / ws.scale.length_scale_m;
    ws.cathode_eps_cond_hat =
        ws.scale.poisson_lambda_sq / (0.5 * dzn_hat / ws.cells[n - 1].eps_r);
  }

  ws.state.assign(n, linalg::vec3::Zero());
  ws.residual.assign(n, linalg::vec3::Zero());
  ws.perturbed_state.assign(n, linalg::vec3::Zero());
  ws.perturbed_res.assign(n, linalg::vec3::Zero());
  ws.delta.assign(n, linalg::vec3::Zero());
  ws.trial_state.assign(n, linalg::vec3::Zero());
  ws.eq_dpsi.assign(n, 0.0);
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
    const double psi_l  = (i == 0) ? psi_a : ws.state[i - 1](0);
    const double psi_r  = (i + 1 == n) ? psi_c : ws.state[i + 1](0);
    const double g_l =
        (i == 0) ? ws.anode_eps_cond_hat : ws.face_eps_cond_hat[i - 1];
    const double g_r =
        (i + 1 == n) ? ws.cathode_eps_cond_hat : ws.face_eps_cond_hat[i];

    const double theta_n = std::exp(ws.state[i](1));
    const double theta_p = std::exp(ws.state[i](2));
    const double n_hat   = cfg.enable_bipolar ? (ci.n0_hat * theta_n) : 0.0;
    const double p_hat   = ci.n0_hat * theta_p;

    const double f_i     = -g_r * (psi_r - ws.state[i](0)) +
                       g_l * (ws.state[i](0) - psi_l) -
                       (p_hat - n_hat + ci.dop_hat) * dz_hat;
    norm_sq += f_i * f_i;

    const double gp = (cfg.stats_mode == statistics_model::gauss_fermi)
                          ? diffusion_enhancement_local(theta_p, ci.sigma_hat)
                          : 1.0;
    const double gn = (cfg.stats_mode == statistics_model::gauss_fermi)
                          ? diffusion_enhancement_local(theta_n, ci.sigma_hat)
                          : 1.0;

    ws.eq_linear_solver.lower(i) = (i == 0) ? 0.0 : -g_l;
    ws.eq_linear_solver.upper(i) = (i + 1 == n) ? 0.0 : -g_r;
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
  const double vt                = ws.scale.voltage_scale_v;
  const double l0                = ws.scale.length_scale_m;

  const fem::contact_boundary bc = fem::compute_contact_boundary(
      ws.grid, ws.scale, ws.cells, stack, cfg, ws.v_bi_v, voltage_v, state);

  std::vector<double> jn_face(n + 1, 0.0);
  std::vector<double> jp_face(n + 1, 0.0);

  // Anode face (z = 0)
  fem::compute_gsg_face_flux(bc.psi_anode_hat, bc.sn_anode, bc.sp_anode,
                             ws.cells[0], state[0](0), state[0](1), state[0](2),
                             ws.cells[0], 0.5 * ws.grid.dz_m[0], stack, cfg,
                             ws.scale, jn_face[0], jp_face[0]);

  // Internal faces i + 1/2
  for (std::size_t i = 0; i + 1 < n; ++i) {
    fem::compute_gsg_face_flux(state[i](0), state[i](1), state[i](2),
                               ws.cells[i], state[i + 1](0), state[i + 1](1),
                               state[i + 1](2), ws.cells[i + 1],
                               ws.grid.edge_dist_m[i], stack, cfg, ws.scale,
                               jn_face[i + 1], jp_face[i + 1]);
  }

  // Cathode face (z = L)
  fem::compute_gsg_face_flux(
      state[n - 1](0), state[n - 1](1), state[n - 1](2), ws.cells[n - 1],
      bc.psi_cathode_hat, bc.sn_cathode, bc.sp_cathode, ws.cells[n - 1],
      0.5 * ws.grid.dz_m[n - 1], stack, cfg, ws.scale, jn_face[n], jp_face[n]);

  if (recomb_out != nullptr) {
    recomb_out->resize(n);
  }

  for (std::size_t i = 0; i < n; ++i) {
    const auto &ci      = ws.cells[i];
    const double dz_hat = ws.grid.dz_m[i] / l0;
    const double n_hat  = ci.n0_hat * std::exp(state[i](1));
    const double p_hat  = ci.n0_hat * std::exp(state[i](2));

    const double psi_l  = (i == 0) ? bc.psi_anode_hat : state[i - 1](0);
    const double psi_r  = (i + 1 == n) ? bc.psi_cathode_hat : state[i + 1](0);
    const double g_l =
        (i == 0) ? ws.anode_eps_cond_hat : ws.face_eps_cond_hat[i - 1];
    const double g_r =
        (i + 1 == n) ? ws.cathode_eps_cond_hat : ws.face_eps_cond_hat[i];

    const double charge_hat = cfg.enable_bipolar ? (p_hat - n_hat + ci.dop_hat)
                                                 : (p_hat + ci.dop_hat);
    res[i](0) = -g_r * (psi_r - state[i](0)) + g_l * (state[i](0) - psi_l) -
                charge_hat * dz_hat;

    const double e_left =
        (psi_l - state[i](0)) * vt /
        ((i == 0) ? (0.5 * ws.grid.dz_m[0]) : ws.grid.edge_dist_m[i - 1]);
    const double e_right =
        (state[i](0) - psi_r) * vt /
        ((i + 1 == n) ? (0.5 * ws.grid.dz_m[n - 1]) : ws.grid.edge_dist_m[i]);
    const double e_cell = 0.5 * (e_left + e_right);

    double r_hat        = 0.0;
    if (cfg.enable_bipolar && cfg.enable_recomb) {
      const auto &mat =
          stack.layers[static_cast<std::size_t>(ci.layer_idx)].material;
      const double n_m3 = n_hat * ws.scale.density_scale_m3;
      const double p_m3 = p_hat * ws.scale.density_scale_m3;
      const double mu_n = compute_mobility(
          mat, true, e_cell, n_m3, stack.temperature_k, cfg.mobility_mode);
      const double mu_p = compute_mobility(
          mat, false, e_cell, p_m3, stack.temperature_k, cfg.mobility_mode);
      const double r_si = reduced_langevin_rate(mat, mu_n, mu_p, n_m3, p_m3,
                                                stack.temperature_k);
      r_hat             = r_si / ws.scale.recomb_scale_m3_s;
    }
    if (recomb_out != nullptr) {
      (*recomb_out)[i] = r_hat * ws.scale.recomb_scale_m3_s;
    }

    if (cfg.enable_bipolar) {
      res[i](1) = (jn_face[i + 1] - jn_face[i]) - r_hat * dz_hat;
    } else {
      res[i](1) = state[i](1) - constants::log_theta_min;
    }
    res[i](2) = (jp_face[i + 1] - jp_face[i]) + r_hat * dz_hat;
  }

  if (jn_faces_out != nullptr) {
    *jn_faces_out = std::move(jn_face);
  }
  if (jp_faces_out != nullptr) {
    *jp_faces_out = std::move(jp_face);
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
  std::vector<double> step_size(n, 0.0);

  for (std::size_t color = 0; color < 3; ++color) {
    for (int var = 0; var < 3; ++var) {
      ws.perturbed_state = ws.state;
      for (std::size_t i = color; i < n; i += 3) {
        const double val           = ws.state[i](var);
        const double h             = k_eps_base * std::max(1.0, std::abs(val));
        ws.perturbed_state[i](var) = val + h;
        step_size[i]               = h;
      }

      evaluate_residuals(ws, stack, cfg, voltage_v, ws.perturbed_state,
                         ws.perturbed_res);

      for (std::size_t i = color; i < n; i += 3) {
        const double inv_h = 1.0 / step_size[i];
        ws.coupled_linear_solver.diag(i).col(var) =
            (ws.perturbed_res[i] - ws.residual[i]) * inv_h;
        if (i + 1 < n) {
          ws.coupled_linear_solver.lower(i + 1).col(var) =
              (ws.perturbed_res[i + 1] - ws.residual[i + 1]) * inv_h;
        }
        if (i > 0) {
          ws.coupled_linear_solver.upper(i - 1).col(var) =
              (ws.perturbed_res[i - 1] - ws.residual[i - 1]) * inv_h;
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

} // namespace sim::assembly
