#include "solver/driftdiffusion.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

#ifdef OLED_SIM_HAS_TBB
#include <tbb/parallel_for.h>
#endif

#include "asm/ddassembler.hpp"
#include "base/constants.hpp"
#include "fem/sgdiscretization.hpp"
#include "utils/check.hpp"
#include "utils/mathutils.hpp"

namespace sim {
namespace {

solver_status solve_equilibrium_inplace(assembly::dd_system_workspace &ws,
                                        const device_stack &stack,
                                        const dd_config &cfg, int &iters_out,
                                        double &res_out) {
  const std::size_t n = ws.grid.num_cells();
  const double vt     = ws.scale.voltage_scale_v;
  const double psi_a  = -ws.v_bi_v / vt;

  CHECK_GT(ws.grid.num_cells(), 0U) << "Empty mesh in equilibrium solver";
  for (std::size_t i = 0; i < n; ++i) {
    const double frac = ws.grid.z_m[i] / ws.grid.total_length_m;
    ws.state[i](0)    = psi_a * (1.0 - frac);
  }

  iters_out = 0;
  res_out   = std::numeric_limits<double>::infinity();

  for (int iter = 0; iter < cfg.max_newton_iters; ++iter) {
    if (cfg.cancel_flag != nullptr &&
        cfg.cancel_flag->load(std::memory_order_relaxed)) {
      return solver_status::cancelled;
    }

    assembly::dd_assembler::update_equilibrium_carriers(ws, stack, cfg,
                                                        ws.state);
    res_out   = assembly::dd_assembler::assemble_equilibrium_poisson(ws, cfg);
    iters_out = iter;
    if (res_out < cfg.newton_abs_tol) {
      return solver_status::converged;
    }

    if (!ws.eq_linear_solver.solve(ws.eq_dpsi)) {
      return solver_status::diverged;
    }

    double max_step = 0.0;
    for (double d : ws.eq_dpsi) {
      max_step = std::max(max_step, std::abs(d));
    }
    const double damp =
        (max_step > cfg.max_dpsi_vt) ? (cfg.max_dpsi_vt / max_step) : 1.0;
    for (std::size_t i = 0; i < n; ++i) {
      ws.state[i](0) += damp * ws.eq_dpsi[i];
    }
    if (max_step < 1.0e-10) {
      assembly::dd_assembler::update_equilibrium_carriers(ws, stack, cfg,
                                                          ws.state);
      return solver_status::converged;
    }
  }

  assembly::dd_assembler::update_equilibrium_carriers(ws, stack, cfg, ws.state);
  return solver_status::max_iterations;
}

solver_status solve_bias_point_inplace(assembly::dd_system_workspace &ws,
                                       const device_stack &stack,
                                       const dd_config &cfg, double voltage_v,
                                       int &iters_out, double &res_out) {
  const std::size_t n = ws.grid.num_cells();
  assembly::dd_assembler::evaluate_residuals(ws, stack, cfg, voltage_v,
                                             ws.state, ws.residual);
  const double res0 =
      assembly::dd_assembler::compute_residual_norm(ws.residual);
  double res = res0;

  iters_out  = 0;
  res_out    = res;

  for (int iter = 0; iter < cfg.max_newton_iters; ++iter) {
    if (cfg.cancel_flag != nullptr &&
        cfg.cancel_flag->load(std::memory_order_relaxed)) {
      return solver_status::cancelled;
    }
    if (res < cfg.newton_abs_tol) {
      iters_out = iter;
      res_out   = res;
      return solver_status::converged;
    }

    assembly::dd_assembler::assemble_jacobian_3color(ws, stack, cfg, voltage_v);

    if (!ws.coupled_linear_solver.solve(ws.delta)) {
      for (std::size_t i = 0; i < n; ++i) {
        ws.coupled_linear_solver.diag(i) += 1.0e-12 * linalg::mat3::Identity();
      }
      if (!ws.coupled_linear_solver.solve(ws.delta)) {
        iters_out = iter;
        res_out   = res;
        return solver_status::diverged;
      }
    }

    double max_dpsi = 0.0;
    double max_dlog = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      max_dpsi = std::max(max_dpsi, std::abs(ws.delta[i](0)));
      max_dlog = std::max(max_dlog, std::abs(ws.delta[i](1)));
      max_dlog = std::max(max_dlog, std::abs(ws.delta[i](2)));
    }

    double alpha = 1.0;
    if (max_dpsi > cfg.max_dpsi_vt) {
      alpha = std::min(alpha, cfg.max_dpsi_vt / max_dpsi);
    }
    if (max_dlog > cfg.max_dlog_carrier) {
      alpha = std::min(alpha, cfg.max_dlog_carrier / max_dlog);
    }

    bool accepted    = false;
    double trial_res = res;
    const double s_max =
        (cfg.stats_mode == statistics_model::boltzmann) ? 6.0 : -1.0e-7;
    for (int ls = 0; ls < 12; ++ls) {
      for (std::size_t i = 0; i < n; ++i) {
        ws.trial_state[i](0) = ws.state[i](0) + alpha * ws.delta[i](0);
        ws.trial_state[i](1) =
            std::clamp(ws.state[i](1) + alpha * ws.delta[i](1),
                       constants::log_theta_min, s_max);
        ws.trial_state[i](2) =
            std::clamp(ws.state[i](2) + alpha * ws.delta[i](2),
                       constants::log_theta_min, s_max);
      }
      assembly::dd_assembler::evaluate_residuals(
          ws, stack, cfg, voltage_v, ws.trial_state, ws.perturbed_res);
      trial_res =
          assembly::dd_assembler::compute_residual_norm(ws.perturbed_res);
      if (std::isfinite(trial_res) &&
          (trial_res < res * (1.0 - 1.0e-4 * alpha) ||
           trial_res < cfg.newton_abs_tol)) {
        accepted = true;
        break;
      }
      alpha *= 0.5;
    }

    if (!accepted && (!std::isfinite(trial_res) || trial_res > res * 2.0)) {
      iters_out = iter;
      res_out   = res;
      return solver_status::diverged;
    }

    ws.state.swap(ws.trial_state);
    ws.residual.swap(ws.perturbed_res);
    res                   = trial_res;
    iters_out             = iter + 1;
    res_out               = res;

    const double step_inf = std::max(max_dpsi, max_dlog) * alpha;
    if ((step_inf < 1.0e-7 &&
         res < std::max(cfg.newton_abs_tol,
                        cfg.newton_rel_tol * std::max(1.0, res0))) ||
        res < cfg.newton_abs_tol) {
      return solver_status::converged;
    }
  }
  return solver_status::max_iterations;
}

dd_state_1d export_state(const assembly::dd_system_workspace &ws,
                         const device_stack &stack, const dd_config &cfg,
                         double voltage_v, int iters, double residual,
                         solver_status st) {
  const std::size_t n = ws.grid.num_cells();
  const double vt     = ws.scale.voltage_scale_v;

  std::vector<linalg::vec3> dummy_res(n);
  std::vector<double> jn_hat, jp_hat, recomb_si;
  assembly::dd_assembler::evaluate_residuals(ws, stack, cfg, voltage_v,
                                             ws.state, dummy_res, &jn_hat,
                                             &jp_hat, &recomb_si);

  const fem::contact_boundary bc = fem::compute_contact_boundary(
      ws.grid, ws.scale, ws.cells, stack, cfg, ws.v_bi_v, voltage_v, ws.state);

  dd_state_1d out{};
  out.voltage_v      = voltage_v;
  out.newton_iters   = iters;
  out.final_residual = residual;
  out.status         = st;

  out.z_nm.resize(n);
  out.dz_nm.resize(n);
  out.layer_indices.resize(n);
  out.potential_v.resize(n);
  out.electric_field_v_m.resize(n);
  out.electron_density_m3.resize(n);
  out.hole_density_m3.resize(n);
  out.recomb_rate_m3_s = recomb_si;
  out.recomb_profile_norm.resize(n, 0.0);
  out.homo_band_ev.resize(n);
  out.lumo_band_ev.resize(n);

  double r_integral = 0.0;
  double r_z_moment = 0.0;

  for (std::size_t i = 0; i < n; ++i) {
    const auto &ci     = ws.cells[i];
    const double psi_v = ws.state[i](0) * vt;
    const double psi_l = (i == 0 ? bc.psi_anode_hat : ws.state[i - 1](0)) * vt;
    const double psi_r =
        (i + 1 == n ? bc.psi_cathode_hat : ws.state[i + 1](0)) * vt;
    const double dl =
        (i == 0) ? (0.5 * ws.grid.dz_m[0]) : ws.grid.edge_dist_m[i - 1];
    const double dr =
        (i + 1 == n) ? (0.5 * ws.grid.dz_m[n - 1]) : ws.grid.edge_dist_m[i];

    out.z_nm[i]          = ws.grid.z_m[i] / constants::nm_to_m;
    out.dz_nm[i]         = ws.grid.dz_m[i] / constants::nm_to_m;
    out.layer_indices[i] = ci.layer_idx;
    out.potential_v[i]   = psi_v;
    out.electric_field_v_m[i] =
        0.5 * ((psi_l - psi_v) / dl + (psi_v - psi_r) / dr);
    out.electron_density_m3[i] =
        cfg.enable_bipolar
            ? (ci.n0_hat * ws.scale.density_scale_m3 * std::exp(ws.state[i](1)))
            : 0.0;
    out.hole_density_m3[i] =
        ci.n0_hat * ws.scale.density_scale_m3 * std::exp(ws.state[i](2));
    out.homo_band_ev[i] = ci.homo_ev - psi_v;
    out.lumo_band_ev[i] = ci.lumo_ev - psi_v;

    const double r_pos  = std::max(0.0, recomb_si[i]);
    r_integral += r_pos * ws.grid.dz_m[i];
    r_z_moment += r_pos * ws.grid.z_m[i] * ws.grid.dz_m[i];
  }

  double j_sum = 0.0;
  double j_min = std::numeric_limits<double>::infinity();
  double j_max = -std::numeric_limits<double>::infinity();
  for (std::size_t f = 0; f <= n; ++f) {
    const double jf = (jn_hat[f] + jp_hat[f]) * ws.scale.current_scale_a_m2;
    j_sum += jf;
    j_min = std::min(j_min, jf);
    j_max = std::max(j_max, jf);
  }
  out.j_total_a_m2       = j_sum / static_cast<double>(n + 1);
  out.j_electron_a_m2    = jn_hat[n] * ws.scale.current_scale_a_m2;
  out.j_hole_a_m2        = jp_hat[0] * ws.scale.current_scale_a_m2;
  out.j_conservation_err = (std::abs(out.j_total_a_m2) > 1.0e-12)
                               ? ((j_max - j_min) / std::abs(out.j_total_a_m2))
                               : (j_max - j_min);

  const double j_recomb  = constants::elementary_charge * r_integral;
  if (r_integral > 0.0) {
    for (std::size_t i = 0; i < n; ++i) {
      out.recomb_profile_norm[i] = std::max(0.0, recomb_si[i]) / r_integral;
    }
    out.recomb_center_nm = (r_z_moment / r_integral) / constants::nm_to_m;
  }
  out.charge_balance_gamma =
      (std::abs(out.j_total_a_m2) > 1.0e-12)
          ? std::clamp(j_recomb / std::abs(out.j_total_a_m2), 0.0, 1.0)
          : 0.0;

  return out;
}

} // namespace

dd_state_1d
drift_diffusion_solver::solve_equilibrium(const device_stack &stack,
                                          const dd_config &cfg) const {
  auto ws          = assembly::dd_assembler::create_workspace(stack, cfg);
  int iters        = 0;
  double res       = 0.0;
  solver_status st = solve_equilibrium_inplace(ws, stack, cfg, iters, res);
  return export_state(ws, stack, cfg, 0.0, iters, res, st);
}

dd_result drift_diffusion_solver::solve_jv_curve(const device_stack &stack,
                                                 const dd_config &cfg) const {
  utils::scoped_timer timer;
  dd_result result{};

  if (stack.layers.empty() || stack.temperature_k <= 0.0) {
    result.status  = solver_status::invalid_input;
    result.message = "Invalid device stack or temperature";
    return result;
  }

  auto ws = assembly::dd_assembler::create_workspace(stack, cfg);
  result.built_in_voltage_v = ws.v_bi_v;

  int eq_iters              = 0;
  double eq_res             = 0.0;
  solver_status eq_st =
      solve_equilibrium_inplace(ws, stack, cfg, eq_iters, eq_res);
  result.equilibrium_state =
      export_state(ws, stack, cfg, 0.0, eq_iters, eq_res, eq_st);
  if (eq_st != solver_status::converged) {
    result.status  = eq_st;
    result.message = "Equilibrium Poisson solver failed to converge";
    return result;
  }

  auto append_point = [&](const dd_state_1d &st) {
    dd_iv_point pt{};
    pt.voltage_v      = st.voltage_v;
    pt.j_total_a_m2   = st.j_total_a_m2;
    pt.j_total_ma_cm2 = st.j_total_a_m2 * constants::a_m2_to_ma_cm2;
    pt.j_recomb_a_m2  = std::abs(st.j_total_a_m2) * st.charge_balance_gamma;
    pt.charge_balance_gamma = st.charge_balance_gamma;
    pt.recomb_center_nm     = st.recomb_center_nm;
    const double power_rad =
        pt.j_recomb_a_m2 * std::max(1.5, st.voltage_v) * 0.20;
    pt.luminance_cd_m2 =
        (power_rad * cfg.luminous_efficacy_lm_w) / constants::pi;
    pt.newton_iters = st.newton_iters;
    pt.residual     = st.final_residual;
    result.iv_curve.push_back(pt);
  };

  if (cfg.v_start_v <= 1.0e-9) {
    append_point(result.equilibrium_state);
  }

  double v_curr         = 0.0;
  double dv             = std::max(cfg.v_step_v, cfg.min_v_step_v);
  const double v_target = cfg.v_end_v;
  const double dir      = (v_target >= 0.0) ? 1.0 : -1.0;
  std::vector<linalg::vec3> prev_state = ws.state;
  double prev_v                        = 0.0;
  bool has_prev2                       = false;
  std::vector<linalg::vec3> prev2_state;
  double prev2_v = 0.0;

  while (dir * (v_target - v_curr) > 1.0e-9) {
    if (cfg.cancel_flag != nullptr &&
        cfg.cancel_flag->load(std::memory_order_relaxed)) {
      result.status  = solver_status::cancelled;
      result.message = "Simulation cancelled by user";
      break;
    }

    double v_next = v_curr + dir * dv;
    if (dir * (v_next - v_target) > 0.0) {
      v_next = v_target;
    }

    if (has_prev2 && std::abs(prev_v - prev2_v) > 1.0e-9) {
      const double safe_r =
          std::clamp((v_next - prev_v) / (prev_v - prev2_v), 0.0, 1.5);
      const double s_max =
          (cfg.stats_mode == statistics_model::boltzmann) ? 6.0 : -1.0e-8;
      for (std::size_t i = 0; i < ws.state.size(); ++i) {
        ws.state[i](0) =
            prev_state[i](0) + safe_r * (prev_state[i](0) - prev2_state[i](0));
        ws.state[i](1) = std::clamp(
            prev_state[i](1) + safe_r * (prev_state[i](1) - prev2_state[i](1)),
            constants::log_theta_min, s_max);
        ws.state[i](2) = std::clamp(
            prev_state[i](2) + safe_r * (prev_state[i](2) - prev2_state[i](2)),
            constants::log_theta_min, s_max);
      }
    } else {
      ws.state = prev_state;
    }

    int iters  = 0;
    double res = 0.0;
    solver_status st =
        solve_bias_point_inplace(ws, stack, cfg, v_next, iters, res);

    if (st == solver_status::converged) {
      prev2_state = prev_state;
      prev2_v     = prev_v;
      has_prev2   = true;
      prev_state  = ws.state;
      prev_v      = v_next;
      v_curr      = v_next;

      dd_state_1d pt_state =
          export_state(ws, stack, cfg, v_curr, iters, res, st);
      if (dir * (v_curr - cfg.v_start_v) >= -1.0e-9) {
        append_point(pt_state);
      }
      result.final_state = std::move(pt_state);

      if (iters <= 8 && dv < cfg.v_step_v) {
        dv = std::min(cfg.v_step_v, dv * 1.5);
      }
    } else if (st == solver_status::cancelled) {
      result.status  = solver_status::cancelled;
      result.message = "Simulation cancelled";
      break;
    } else {
      ws.state = prev_state;
      dv *= 0.5;
      has_prev2 = false;
      if (dv < cfg.min_v_step_v) {
        result.status  = st;
        result.message = "Voltage continuation failed to converge at V=" +
                         std::to_string(v_next);
        break;
      }
    }
  }

  std::vector<double> v_arr, lum_arr;
  v_arr.reserve(result.iv_curve.size());
  lum_arr.reserve(result.iv_curve.size());
  for (const auto &pt : result.iv_curve) {
    v_arr.push_back(pt.voltage_v);
    lum_arr.push_back(pt.luminance_cd_m2);
  }
  result.von_v =
      utils::log_linear_crossing(v_arr, lum_arr, cfg.von_luminance_cd_m2);

  if (result.status == solver_status::converged && result.message.empty()) {
    result.message = "Converged";
  }
  result.elapsed_ms = timer.elapsed_ms();
  return result;
}

std::vector<dd_result>
drift_diffusion_solver::solve_batch(const std::vector<device_stack> &stacks,
                                    const dd_config &cfg) const {
  std::vector<dd_result> results(stacks.size());
#ifdef OLED_SIM_HAS_TBB
  tbb::parallel_for(std::size_t{0}, stacks.size(), [&](std::size_t i) {
    results[i] = solve_jv_curve(stacks[i], cfg);
  });
#else
#pragma omp parallel for schedule(dynamic)
  for (std::size_t i = 0; i < stacks.size(); ++i) {
    results[i] = solve_jv_curve(stacks[i], cfg);
  }
#endif
  return results;
}

} // namespace sim
