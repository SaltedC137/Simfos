#include "solver/driftdiffusion.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <optional>
#include <string>

#include "asm/ddassembler.hpp"
#include "base/constants.hpp"
#include "base/scheduler.hpp"
#include "fem/sgdiscretization.hpp"
#include "utils/mathutils.hpp"

namespace sim {
namespace {

inline double carrier_s_max(statistics_model mode) noexcept {
  return (mode == statistics_model::boltzmann) ? 6.0 : constants::log_theta_max;
}

solver_status solve_equilibrium_inplace(assembly::dd_system_workspace &ws,
                                        const device_stack &stack,
                                        const dd_config &cfg, int &iters_out,
                                        double &res_out) {
  const std::size_t n = ws.grid.num_cells();
  const double vt     = ws.scale.voltage_scale_v;
  const double psi_a  = -ws.v_bi_v / vt;

  if (n == 0U) {
    return solver_status::invalid_input;
  }
  for (std::size_t i = 0; i < n; ++i) {
    const double frac = ws.grid.z_m[i] / ws.grid.total_length_m;
    ws.state[i](0)    = psi_a * (1.0 - frac);
  }

  iters_out = 0;
  res_out   = std::numeric_limits<double>::infinity();

  if (cfg.is_cancelled()) {
    return solver_status::cancelled;
  }

  for (int iter = 0; iter < cfg.max_newton_iters; ++iter) {
    if (cfg.is_cancelled()) {
      return solver_status::cancelled;
    }

    assembly::dd_assembler::update_equilibrium_carriers(ws, stack, cfg,
                                                        ws.state);
    res_out   = assembly::dd_assembler::assemble_equilibrium_poisson(ws, cfg);
    iters_out = iter;
    if (res_out < std::min(cfg.newton_abs_tol, 1.0e-13)) {
      assembly::dd_assembler::record_equilibrium_contact_fields(ws);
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
      assembly::dd_assembler::record_equilibrium_contact_fields(ws);
      return solver_status::converged;
    }
  }

  assembly::dd_assembler::update_equilibrium_carriers(ws, stack, cfg, ws.state);
  assembly::dd_assembler::record_equilibrium_contact_fields(ws);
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
  double res   = res0;
  double w_res = assembly::dd_assembler::compute_weighted_residual_norm(
      ws, ws.state, ws.residual, cfg);

  iters_out          = 0;
  res_out            = res;
  const double s_max = carrier_s_max(cfg.stats_mode);

  if (cfg.is_cancelled()) {
    return solver_status::cancelled;
  }

  for (int iter = 0; iter < cfg.max_newton_iters; ++iter) {
    if (cfg.is_cancelled()) {
      return solver_status::cancelled;
    }
    if (res < cfg.newton_abs_tol && w_res < 1.0e-3) {
      iters_out = iter;
      res_out   = res;
      return solver_status::converged;
    }

    if (cfg.use_analytic_jacobian) {
      assembly::dd_assembler::assemble_jacobian_analytic(ws, stack, cfg,
                                                         voltage_v);
    } else {
      assembly::dd_assembler::assemble_jacobian_3color(ws, stack, cfg,
                                                       voltage_v);
    }

    if (!ws.coupled_linear_solver.solve(ws.delta)) {
      // Non-destructive equilibration preserves original Jacobian blocks, so
      // Levenberg-Marquardt diagonal regularization is exact.
      bool ok = false;
      for (double reg : {1.0e-12, 1.0e-9, 1.0e-6}) {
        for (std::size_t i = 0; i < n; ++i) {
          ws.coupled_linear_solver.diag(i) += reg * linalg::mat3::Identity();
        }
        if (ws.coupled_linear_solver.solve(ws.delta)) {
          ok = true;
          break;
        }
      }
      if (!ok) {
        iters_out = iter;
        res_out   = res;
        return solver_status::diverged;
      }
    }

    // Compute active-variable step norms: ignore clamped minority cells pinned
    // at log_theta_min moving further below floor so they don't stall global
    // Bank-Rose logarithmic soft-damping for depleted minority carrier cells:
    // prevents giant negative Newton steps (e.g. -1e10 in a depleted blocking
    // layer where s < -30) from throttling the global alpha to 1e-10 and
    // freezing the entire device, while preserving exact Newton direction for
    // all active cells and small steps (quadratic convergence intact).
    auto bank_rose_damp = [](double ds, double s_cur) noexcept -> double {
      const double ads = std::abs(ds);
      if (ads <= 1.0) {
        return ds;
      }
      // For depleted cells (theta < 1e-13) or huge negative steps pushing
      // density toward zero, apply smooth logarithmic compression.
      if (s_cur < -30.0 || ds < -6.0) {
        const double comp = 3.0 * std::log1p(ads / 3.0);
        return (ds >= 0.0) ? comp : -comp;
      }
      return ds;
    };

    // Preserve un-compressed exact Newton direction in ws.perturbed_state so
    // that if non-uniform Bank-Rose compression degrades descent on any step,
    // line search can fall back cleanly to a uniformly damped exact Newton step.
    bool applied_br_damp = false;
    ws.perturbed_state   = ws.delta;

    double max_dpsi        = 0.0;
    double max_dlog_active = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      max_dpsi = std::max(max_dpsi, std::abs(ws.delta[i](0)));
      if (cfg.enable_bipolar) {
        const double orig_dn = ws.delta[i](1);
        ws.delta[i](1)       = bank_rose_damp(orig_dn, ws.state[i](1));
        if (ws.delta[i](1) != orig_dn) {
          applied_br_damp = true;
        }
        const bool pinned_n =
            (ws.state[i](1) <= constants::log_theta_min + 1.0e-6 &&
             ws.delta[i](1) < 0.0);
        if (!pinned_n && (ws.state[i](1) > -35.0 || ws.delta[i](1) > 0.0)) {
          max_dlog_active = std::max(max_dlog_active, std::abs(ws.delta[i](1)));
        }
      }
      const double orig_dp = ws.delta[i](2);
      ws.delta[i](2)       = bank_rose_damp(orig_dp, ws.state[i](2));
      if (ws.delta[i](2) != orig_dp) {
        applied_br_damp = true;
      }
      const bool pinned_p =
          (ws.state[i](2) <= constants::log_theta_min + 1.0e-6 &&
           ws.delta[i](2) < 0.0);
      if (!pinned_p && (ws.state[i](2) > -35.0 || ws.delta[i](2) > 0.0)) {
        max_dlog_active = std::max(max_dlog_active, std::abs(ws.delta[i](2)));
      }
    }

    auto run_line_search = [&](const std::vector<linalg::vec3> &dir_vec,
                               double dpsi_norm, double dlog_norm,
                               double &alpha_out, double &t_res_out,
                               double &t_w_out) -> bool {
      double alpha = 1.0;
      if (dpsi_norm > cfg.max_dpsi_vt) {
        alpha = std::min(alpha, cfg.max_dpsi_vt / dpsi_norm);
      }
      if (dlog_norm > cfg.max_dlog_carrier) {
        alpha = std::min(alpha, cfg.max_dlog_carrier / dlog_norm);
      }

      for (int ls = 0; ls < 12; ++ls) {
        for (std::size_t i = 0; i < n; ++i) {
          ws.trial_state[i](0) = ws.state[i](0) + alpha * dir_vec[i](0);
          ws.trial_state[i](1) =
              cfg.enable_bipolar
                  ? std::clamp(ws.state[i](1) + alpha * dir_vec[i](1),
                               constants::log_theta_min, s_max)
                  : constants::log_theta_min;
          ws.trial_state[i](2) =
              std::clamp(ws.state[i](2) + alpha * dir_vec[i](2),
                         constants::log_theta_min, s_max);
        }
        assembly::dd_assembler::evaluate_residuals(
            ws, stack, cfg, voltage_v, ws.trial_state, ws.perturbed_res);
        const double tr =
            assembly::dd_assembler::compute_residual_norm(ws.perturbed_res);
        const double tw = assembly::dd_assembler::compute_weighted_residual_norm(
            ws, ws.trial_state, ws.perturbed_res, cfg);

        // Strict monotone residual guard: never allow trial_res to rise above
        // current res (or newton_abs_tol floor) even when weighted residual
        // improves, eliminating non-monotone 25% residual climbs.
        const bool strict_decrease =
            std::isfinite(tr) && std::isfinite(tw) &&
            (tr < res * (1.0 - 1.0e-4 * alpha) ||
             (tr <= cfg.newton_abs_tol && tw < 1.0e-3) ||
             (tw < w_res * (1.0 - 1.0e-4 * alpha) &&
              tr <= std::max(res, cfg.newton_abs_tol)));
        if (strict_decrease) {
          alpha_out = alpha;
          t_res_out = tr;
          t_w_out   = tw;
          return true;
        }
        if (ls + 1 < 12) {
          alpha *= 0.5;
        }
      }
      return false;
    };

    double alpha_acc = 1.0;
    double trial_res = res;
    double trial_w   = w_res;
    bool accepted    = run_line_search(ws.delta, max_dpsi, max_dlog_active,
                                       alpha_acc, trial_res, trial_w);

    // If Bank-Rose componentwise compression broke Newton descent, retry once
    // with the exact uniformly-damped Newton direction (ws.perturbed_state).
    if (!accepted && applied_br_damp) {
      double raw_dlog = 0.0;
      for (std::size_t i = 0; i < n; ++i) {
        if (cfg.enable_bipolar) {
          const bool pinned_n =
              (ws.state[i](1) <= constants::log_theta_min + 1.0e-6 &&
               ws.perturbed_state[i](1) < 0.0);
          if (!pinned_n) {
            raw_dlog = std::max(raw_dlog, std::abs(ws.perturbed_state[i](1)));
          }
        }
        const bool pinned_p =
            (ws.state[i](2) <= constants::log_theta_min + 1.0e-6 &&
             ws.perturbed_state[i](2) < 0.0);
        if (!pinned_p) {
          raw_dlog = std::max(raw_dlog, std::abs(ws.perturbed_state[i](2)));
        }
      }
      accepted = run_line_search(ws.perturbed_state, max_dpsi, raw_dlog,
                                 alpha_acc, trial_res, trial_w);
      if (accepted) {
        max_dlog_active = raw_dlog;
      }
    }

    if (!accepted) {
      // Only treat a failed line search as converged when Newton has reached
      // the IEEE-754 roundoff fixed point (step < 1e-9 with tight weighted
      // residual and relative/scaled residual floor — no loose weak escape).
      const double full_step_inf = std::max(max_dpsi, max_dlog_active);
      const double roundoff_res_cap =
          std::max(cfg.newton_abs_tol * 20.0,
                   cfg.newton_rel_tol * std::max(1.0, res0));
      if ((res <= cfg.newton_abs_tol && w_res < 1.0e-3) ||
          (full_step_inf < 1.0e-9 && res <= roundoff_res_cap &&
           w_res < 1.0e-3)) {
        iters_out = iter;
        res_out   = res;
        return solver_status::converged;
      }
      iters_out = iter;
      res_out   = res;
      return solver_status::diverged;
    }

    ws.state.swap(ws.trial_state);
    ws.residual.swap(ws.perturbed_res);
    res                      = trial_res;
    w_res                    = trial_w;
    iters_out                = iter + 1;
    res_out                  = res;

    const double step_inf    = std::max(max_dpsi, max_dlog_active) * alpha_acc;
    const bool converged_abs = (res < cfg.newton_abs_tol && w_res < 1.0e-3);
    const bool converged_step =
        (step_inf < 1.0e-7 && w_res < 1.0e-3 &&
         (res < std::max(cfg.newton_abs_tol * 10.0,
                         cfg.newton_rel_tol * std::max(1.0, res0)) ||
          w_res < 1.0e-5));
    if (converged_abs || converged_step) {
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

  // Reuse workspace scratch buffers to avoid 4 heap allocations per voltage
  // point during J-V continuation.
  ws.export_res_buf.resize(n);
  auto &jn_hat    = ws.export_jn_buf;
  auto &jp_hat    = ws.export_jp_buf;
  auto &recomb_si = ws.export_recomb_buf;
  assembly::dd_assembler::evaluate_residuals(ws, stack, cfg, voltage_v,
                                             ws.state, ws.export_res_buf,
                                             &jn_hat, &jp_hat, &recomb_si);

  const fem::contact_boundary bc = fem::compute_contact_boundary(
      ws.grid, ws.scale, ws.cells, stack, cfg, ws.v_bi_v, voltage_v, ws.state,
      ws.e_anode_eq_v_m, ws.e_cathode_eq_v_m);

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

  bool has_explicit_eml = false;
  for (const auto &ci : ws.cells) {
    if (ci.is_emitting) {
      has_explicit_eml = true;
      break;
    }
  }

  double r_eml_int     = 0.0;
  double r_eml_sq_int  = 0.0;
  double r_eml_z_mom   = 0.0;
  double r_eml_pol_mom = 0.0;
  double eml_thick_sum = 0.0;

  for (std::size_t i = 0; i < n; ++i) {
    const auto &ci     = ws.cells[i];
    const double psi_v = ws.state[i](0) * vt;
    const double inv_e = 1.0 / std::max(ci.eps_r, 1.0);

    double e_l         = 0.0;
    if (i == 0U) {
      e_l = (bc.psi_anode_hat - ws.state[0](0)) * vt / (0.5 * ws.grid.dz_m[0]);
    } else {
      const double hl     = 0.5 * ws.grid.dz_m[i - 1U];
      const double hr     = 0.5 * ws.grid.dz_m[i];
      const double inv_el = 1.0 / std::max(ws.cells[i - 1U].eps_r, 1.0);
      e_l                 = ((ws.state[i - 1U](0) - ws.state[i](0)) * vt /
             (hl * inv_el + hr * inv_e)) *
            inv_e;
    }
    double e_r = 0.0;
    if (i + 1U == n) {
      e_r = (ws.state[n - 1U](0) - bc.psi_cathode_hat) * vt /
            (0.5 * ws.grid.dz_m[n - 1U]);
    } else {
      const double hl     = 0.5 * ws.grid.dz_m[i];
      const double hr     = 0.5 * ws.grid.dz_m[i + 1U];
      const double inv_er = 1.0 / std::max(ws.cells[i + 1U].eps_r, 1.0);
      e_r                 = ((ws.state[i](0) - ws.state[i + 1U](0)) * vt /
             (hl * inv_e + hr * inv_er)) *
            inv_e;
    }

    const double n_m3 =
        cfg.enable_bipolar
            ? (ci.n0_hat * ws.scale.density_scale_m3 * std::exp(ws.state[i](1)))
            : 0.0;
    const double p_m3 =
        ci.n0_hat * ws.scale.density_scale_m3 * std::exp(ws.state[i](2));

    out.z_nm[i]                = ws.grid.z_m[i] / constants::nm_to_m;
    out.dz_nm[i]               = ws.grid.dz_m[i] / constants::nm_to_m;
    out.layer_indices[i]       = ci.layer_idx;
    out.potential_v[i]         = psi_v;
    out.electric_field_v_m[i]  = 0.5 * (e_l + e_r);
    out.electron_density_m3[i] = n_m3;
    out.hole_density_m3[i]     = p_m3;
    out.homo_band_ev[i]        = ci.homo_ev - psi_v;
    out.lumo_band_ev[i]        = ci.lumo_ev - psi_v;

    const double r_pos         = std::max(0.0, recomb_si[i]);
    const double dz_i          = ws.grid.dz_m[i];

    const bool in_eml          = has_explicit_eml ? ci.is_emitting : true;
    if (in_eml) {
      eml_thick_sum += dz_i;
      r_eml_int += r_pos * dz_i;
      r_eml_sq_int += r_pos * r_pos * dz_i;
      r_eml_z_mom += r_pos * ws.grid.z_m[i] * dz_i;
      r_eml_pol_mom += r_pos * (n_m3 + p_m3) * dz_i;
    }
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
  out.j_total_a_m2       = j_sum / static_cast<double>(n + 1U);
  out.j_electron_a_m2    = jn_hat[n] * ws.scale.current_scale_a_m2;
  out.j_hole_a_m2        = jp_hat[0] * ws.scale.current_scale_a_m2;
  out.j_conservation_err = (std::abs(out.j_total_a_m2) > 1.0e-12)
                               ? ((j_max - j_min) / std::abs(out.j_total_a_m2))
                               : (j_max - j_min);

  // Strictly count EML recombination for charge balance gamma and emission
  // centroid (P0-3) and compute effective recombination width & polaron
  // density (P1-7).
  const double j_recomb_eml = constants::elementary_charge * r_eml_int;
  out.j_recomb_eml_a_m2     = j_recomb_eml;
  if (r_eml_int > 0.0) {
    for (std::size_t i = 0; i < n; ++i) {
      const bool in_eml = has_explicit_eml ? ws.cells[i].is_emitting : true;
      out.recomb_profile_norm[i] =
          in_eml ? (std::max(0.0, recomb_si[i]) / r_eml_int) : 0.0;
    }
    out.recomb_center_nm = (r_eml_z_mom / r_eml_int) / constants::nm_to_m;
    out.eml_recomb_width_m =
        (r_eml_sq_int > 0.0)
            ? std::clamp((r_eml_int * r_eml_int) / r_eml_sq_int,
                         0.5 * constants::nm_to_m,
                         std::max(eml_thick_sum, 1.0 * constants::nm_to_m))
            : std::max(eml_thick_sum, 1.0 * constants::nm_to_m);
    out.eml_polaron_density_m3 = r_eml_pol_mom / r_eml_int;
  } else {
    out.eml_recomb_width_m = std::max(eml_thick_sum, 1.0 * constants::nm_to_m);
  }

  out.charge_balance_gamma =
      (std::abs(out.j_total_a_m2) > 1.0e-12)
          ? std::clamp(j_recomb_eml / std::abs(out.j_total_a_m2), 0.0, 1.0)
          : 0.0;

  return out;
}

double find_eml_photon_energy_ev(const device_stack &stack) noexcept {
  double lam_nm = 520.0;
  for (const auto &l : stack.layers) {
    if (l.is_emitting && l.material.lambda_em_nm > 200.0) {
      lam_nm = l.material.lambda_em_nm;
      break;
    }
  }
  return constants::hc_over_q_nm_ev / std::clamp(lam_nm, 300.0, 1200.0);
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

  if (stack.layers.empty() || !std::isfinite(stack.temperature_k) ||
      stack.temperature_k <= 0.0 || !std::isfinite(cfg.v_start_v) ||
      !std::isfinite(cfg.v_end_v) || !std::isfinite(cfg.v_step_v) ||
      cfg.v_step_v <= 0.0 || !std::isfinite(cfg.min_v_step_v) ||
      cfg.min_v_step_v <= 0.0) {
    result.status = solver_status::invalid_input;
    result.message =
        "Invalid device stack, temperature, or voltage sweep config";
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
    result.status = eq_st;
    result.message =
        (eq_st == solver_status::cancelled)
            ? "Simulation cancelled"
            : "Equilibrium Poisson solver failed to converge";
    result.elapsed_ms = timer.elapsed_ms();
    return result;
  }

  const std::vector<linalg::vec3> eq_state_vec = ws.state;
  const double e_ph_ev = find_eml_photon_energy_ev(stack);
  const double v_lo    = std::min(cfg.v_start_v, cfg.v_end_v);
  const double v_hi    = std::max(cfg.v_start_v, cfg.v_end_v);
  const double s_max   = carrier_s_max(cfg.stats_mode);

  auto make_iv_point   = [&](const dd_state_1d &st) -> dd_iv_point {
    dd_iv_point pt{};
    pt.voltage_v              = st.voltage_v;
    pt.j_total_a_m2           = st.j_total_a_m2;
    pt.j_total_ma_cm2         = st.j_total_a_m2 * constants::a_m2_to_ma_cm2;
    pt.j_recomb_a_m2          = st.j_recomb_eml_a_m2;
    pt.charge_balance_gamma   = st.charge_balance_gamma;
    pt.recomb_center_nm       = st.recomb_center_nm;
    pt.eml_recomb_width_m     = st.eml_recomb_width_m;
    pt.eml_polaron_density_m3 = st.eml_polaron_density_m3;
    // Standalone electrical estimate uses physical photon energy hc/(q*lambda)
    // (NOT applied voltage V!). Overwritten by coupled TMM+Exciton luminance in
    // oled_simulator::run_full_simulation.
    constexpr double k_est_eqe_opt = 0.20;
    const double rad_power_w_m2    = pt.j_recomb_a_m2 * e_ph_ev * k_est_eqe_opt;
    pt.luminance_cd_m2 =
        (rad_power_w_m2 * cfg.luminous_efficacy_lm_w) / constants::pi;
    pt.current_efficiency_cd_a =
        (std::abs(pt.j_total_a_m2) > 1.0e-12)
              ? (pt.luminance_cd_m2 / std::abs(pt.j_total_a_m2))
              : 0.0;
    pt.newton_iters = st.newton_iters;
    pt.residual     = st.final_residual;
    return pt;
  };

  // Bidirectional voltage continuation starting from V = 0 V.
  auto march_branch =
      [&](double v_target, std::optional<double> v_pin,
          std::vector<dd_iv_point> &branch_pts, dd_state_1d &end_state,
          std::optional<dd_state_1d> &pinned_state) -> solver_status {
    ws.state         = eq_state_vec;
    double v_cur     = 0.0;
    double dv        = std::max(cfg.v_step_v, cfg.min_v_step_v);
    const double dir = (v_target >= 0.0) ? 1.0 : -1.0;

    std::vector<linalg::vec3> prev_state = eq_state_vec;
    double prev_v                        = 0.0;
    bool has_prev2                       = false;
    std::vector<linalg::vec3> prev2_state;
    double prev2_v = 0.0;

    while (dir * (v_target - v_cur) > 1.0e-9) {
      if (cfg.is_cancelled()) {
        result.message = "Simulation cancelled";
        return solver_status::cancelled;
      }

      double v_next = v_cur + dir * dv;
      if (v_pin.has_value() && dir * (*v_pin - v_cur) > 1.0e-9 &&
          dir * (v_next - *v_pin) > 0.0) {
        v_next = *v_pin;
      }
      if (dir * (v_next - v_target) > 0.0) {
        v_next = v_target;
      }

      if (has_prev2 && std::abs(prev_v - prev2_v) > 1.0e-9) {
        const double safe_r =
            std::clamp((v_next - prev_v) / (prev_v - prev2_v), 0.0, 1.5);
        for (std::size_t i = 0; i < ws.state.size(); ++i) {
          ws.state[i](0) = prev_state[i](0) +
                           safe_r * (prev_state[i](0) - prev2_state[i](0));
          ws.state[i](1) =
              cfg.enable_bipolar
                  ? std::clamp(prev_state[i](1) + safe_r * (prev_state[i](1) -
                                                            prev2_state[i](1)),
                               constants::log_theta_min, s_max)
                  : constants::log_theta_min;
          ws.state[i](2) =
              std::clamp(prev_state[i](2) +
                             safe_r * (prev_state[i](2) - prev2_state[i](2)),
                         constants::log_theta_min, s_max);
        }
      } else {
        // First step: overlay linear electrostatic potential ramp to prevent
        // artificial contact field spike (P2-1).
        ws.state             = prev_state;
        const double dpsi_vt = (v_next - prev_v) / ws.scale.voltage_scale_v;
        for (std::size_t i = 0; i < ws.state.size(); ++i) {
          const double frac = ws.grid.z_m[i] / ws.grid.total_length_m;
          ws.state[i](0) += dpsi_vt * (1.0 - frac);
        }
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
        v_cur       = v_next;

        dd_state_1d pt_state =
            export_state(ws, stack, cfg, v_cur, iters, res, st);
        if (v_cur >= v_lo - 1.0e-9 && v_cur <= v_hi + 1.0e-9) {
          branch_pts.push_back(make_iv_point(pt_state));
        }
        if (v_pin.has_value() && std::abs(v_cur - *v_pin) <= 1.0e-9) {
          pinned_state = pt_state;
        }
        end_state = std::move(pt_state);

        if (iters <= 8 && dv < cfg.v_step_v) {
          dv = std::min(cfg.v_step_v, dv * 1.5);
        }
      } else if (st == solver_status::cancelled) {
        result.message = "Simulation cancelled";
        return solver_status::cancelled;
      } else {
        ws.state = prev_state;
        dv *= 0.5;
        has_prev2 = false;
        if (dv < cfg.min_v_step_v) {
          result.message = "Voltage continuation failed to converge at V=" +
                           std::to_string(v_next);
          return st;
        }
      }
    }
    return solver_status::converged;
  };

  std::vector<dd_iv_point> neg_pts;
  std::vector<dd_iv_point> pos_pts;
  dd_state_1d neg_end = result.equilibrium_state;
  dd_state_1d pos_end = result.equilibrium_state;
  std::optional<dd_state_1d> neg_pinned;
  std::optional<dd_state_1d> pos_pinned;

  const std::optional<double> neg_pin =
      (cfg.v_end_v < -1.0e-9 && cfg.v_end_v > v_lo + 1.0e-9)
          ? std::optional<double>(cfg.v_end_v)
          : std::nullopt;
  const std::optional<double> pos_pin =
      (cfg.v_end_v > 1.0e-9 && cfg.v_end_v < v_hi - 1.0e-9)
          ? std::optional<double>(cfg.v_end_v)
          : std::nullopt;

  if (v_lo < -1.0e-9) {
    const solver_status st_neg =
        march_branch(v_lo, neg_pin, neg_pts, neg_end, neg_pinned);
    if (st_neg != solver_status::converged) {
      result.status = st_neg;
    }
  }
  if (result.status == solver_status::converged && v_hi > 1.0e-9) {
    const solver_status st_pos =
        march_branch(v_hi, pos_pin, pos_pts, pos_end, pos_pinned);
    if (st_pos != solver_status::converged) {
      result.status = st_pos;
    }
  }

  // Merge in ascending voltage order: [neg reversed] + [0 V if in range] +
  // [pos].
  for (auto it = neg_pts.rbegin(); it != neg_pts.rend(); ++it) {
    result.iv_curve.push_back(*it);
  }
  if (v_lo <= 1.0e-9 && v_hi >= -1.0e-9) {
    result.iv_curve.push_back(make_iv_point(result.equilibrium_state));
  }
  for (const auto &pt : pos_pts) {
    result.iv_curve.push_back(pt);
  }

  if (std::abs(cfg.v_end_v) <= 1.0e-9) {
    result.final_state = result.equilibrium_state;
  } else if (cfg.v_end_v > 0.0) {
    result.final_state =
        pos_pinned.has_value() ? std::move(*pos_pinned) : std::move(pos_end);
  } else {
    result.final_state =
        neg_pinned.has_value() ? std::move(*neg_pinned) : std::move(neg_end);
  }

  std::vector<double> v_arr;
  std::vector<double> metric_arr;
  v_arr.reserve(result.iv_curve.size());
  metric_arr.reserve(result.iv_curve.size());
  for (const auto &pt : result.iv_curve) {
    v_arr.push_back(pt.voltage_v);
    metric_arr.push_back(cfg.von_mode == von_criterion::current_ma_cm2
                             ? pt.j_total_ma_cm2
                             : pt.luminance_cd_m2);
  }
  const double von_thresh = (cfg.von_mode == von_criterion::current_ma_cm2)
                                ? cfg.von_current_ma_cm2
                                : cfg.von_luminance_cd_m2;
  result.von_v = utils::log_linear_crossing(v_arr, metric_arr, von_thresh);

  if (result.status == solver_status::converged && result.message.empty()) {
    result.message = "Converged";
  } else if (result.status == solver_status::cancelled &&
             result.message.empty()) {
    result.message = "Simulation cancelled";
  }
  result.elapsed_ms = timer.elapsed_ms();
  return result;
}

std::vector<dd_result>
drift_diffusion_solver::solve_batch(const std::vector<device_stack> &stacks,
                                    const dd_config &cfg) const {
  std::vector<dd_result> results(stacks.size());
  auto &sched = base::task_scheduler::instance();
  sched.parallel_for(0, stacks.size(), [&](std::size_t i) {
    if (cfg.is_cancelled()) {
      results[i].status  = solver_status::cancelled;
      results[i].message = "Simulation cancelled";
      return;
    }
    try {
      results[i] = solve_jv_curve(stacks[i], cfg);
    } catch (const std::exception &exc) {
      results[i].status  = solver_status::invalid_input;
      results[i].message = std::string("Exception in DD solve: ") + exc.what();
    }
  });
  return results;
}

} // namespace sim
