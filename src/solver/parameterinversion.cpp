#include "solver/parameterinversion.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <vector>

#include "base/scheduler.hpp"
#include "solver/simulator.hpp"

namespace sim {
namespace {

constexpr int k_dim = 5;
using param_vec     = std::array<double, k_dim>;

int find_eml_index(const device_stack &stack) {
  for (int i = 0; i < static_cast<int>(stack.layers.size()); ++i) {
    if (stack.layers[static_cast<std::size_t>(i)].is_emitting) {
      return i;
    }
  }
  for (int i = 0; i < static_cast<int>(stack.layers.size()); ++i) {
    if (stack.layers[static_cast<std::size_t>(i)].role == layer_role::eml) {
      return i;
    }
  }
  return stack.layers.empty() ? -1 : static_cast<int>(stack.layers.size()) / 2;
}

// Bijective logit transform between box-constrained physical parameters x in
// (lo, hi) and unconstrained optimization coordinates u in (-inf, +inf).
// Eliminates boundary clipping and simplex dimension collapse (P0-13).
param_vec to_logit(const param_vec &x, const param_vec &lo,
                   const param_vec &hi) noexcept {
  param_vec u{};
  for (int d = 0; d < k_dim; ++d) {
    const auto du   = static_cast<std::size_t>(d);
    const double sp = std::max(hi[du] - lo[du], 1.0e-9);
    const double t  = std::clamp((x[du] - lo[du]) / sp, 1.0e-4, 1.0 - 1.0e-4);
    u[du]           = std::log(t / (1.0 - t));
  }
  return u;
}

param_vec from_logit(const param_vec &u, const param_vec &lo,
                     const param_vec &hi) noexcept {
  param_vec x{};
  for (int d = 0; d < k_dim; ++d) {
    const auto du  = static_cast<std::size_t>(d);
    const double z = std::clamp(u[du], -12.0, 12.0);
    const double t = 1.0 / (1.0 + std::exp(-z));
    x[du]          = lo[du] + (hi[du] - lo[du]) * t;
  }
  return x;
}

double halton(int index, int base) noexcept {
  double f = 1.0;
  double r = 0.0;
  int i    = index;
  while (i > 0) {
    f /= static_cast<double>(base);
    r += f * static_cast<double>(i % base);
    i /= base;
  }
  return r;
}

void apply_params(const param_vec &p, int eml_idx, device_stack &stack,
                  exciton_params &exc) {
  auto &eml_mat      = stack.layers[static_cast<std::size_t>(eml_idx)].material;
  eml_mat.mu_h_m2_vs = std::pow(10.0, p[0]);
  eml_mat.mu_e_m2_vs = std::pow(10.0, p[1]);
  eml_mat.langevin_prefactor = std::pow(10.0, p[2]);
  eml_mat.plqy               = p[4];
  exc.k_tta_m3_s             = std::pow(10.0, p[3]);
  exc.delta_est_ev           = eml_mat.delta_est_ev;
  exc.anchor_rates_to_plqy   = true;
}

// Loss with FIXED denominator wsum determined strictly by configured targets,
// smooth non-turn-on Von penalty, log10(J) interpolation, and weak Gaussian MAP
// prior regularization (P0-13, P1-10, P2-1).
double compute_loss(const simulation_result &sim_res,
                    const experimental_target &target, const dd_config &dd_cfg,
                    const param_vec &p, const param_vec &p0,
                    const param_vec &lo, const param_vec &hi,
                    double map_prior_reg) {
  if (!sim_res.success) {
    return 1.0e6;
  }
  double loss = 0.0;
  double wsum = 0.0;

  if (target.von_exp_v > 0.0) {
    wsum += target.von_weight;
    double von_eff = sim_res.von_v;
    if (von_eff <= 0.0) {
      // Smooth large penalty when device failed to turn on within [0, v_end]
      // instead of silently dropping Von from the loss (P0-13).
      double metric_max = 0.0;
      const bool by_curr = (dd_cfg.von_mode == von_criterion::current_ma_cm2);
      for (const auto &pt : sim_res.electrical.iv_curve) {
        metric_max = std::max(
            metric_max, by_curr ? pt.j_total_ma_cm2 : pt.luminance_cd_m2);
      }
      const double thresh =
          by_curr ? dd_cfg.von_current_ma_cm2 : dd_cfg.von_luminance_cd_m2;
      const double shortfall =
          std::max(0.0, std::log10(std::max(thresh, 1.0e-6) /
                                   std::max(metric_max, 1.0e-12)));
      von_eff = std::max(dd_cfg.v_end_v, target.von_exp_v) + 1.0 + shortfall;
    }
    const double rel = (von_eff - target.von_exp_v) / target.von_exp_v;
    loss += target.von_weight * rel * rel;
  }

  if (target.eqe_max_exp_pct > 0.0) {
    wsum += target.eqe_max_weight;
    const double rel = (sim_res.eqe_max_percent - target.eqe_max_exp_pct) /
                       target.eqe_max_exp_pct;
    loss += target.eqe_max_weight * rel * rel;
  }

  if (target.eqe_1000_exp_pct > 0.0) {
    wsum += target.eqe_1000_weight;
    const double eqe_1000_pct =
        sim_res.exciton.success ? (sim_res.exciton.eqe_at_1000 * 100.0) : 0.0;
    const double rel =
        (eqe_1000_pct - target.eqe_1000_exp_pct) / target.eqe_1000_exp_pct;
    loss += target.eqe_1000_weight * rel * rel;
  }

  if (target.cie_x_exp >= 0.0 && target.cie_y_exp >= 0.0) {
    wsum += target.cie_weight;
    const double dx = sim_res.cie_x - target.cie_x_exp;
    const double dy = sim_res.cie_y - target.cie_y_exp;
    loss += target.cie_weight * (dx * dx + dy * dy);
  }

  if (!target.jv_exp_v_ma_cm2.empty()) {
    wsum += 1.0;
    double jv_err     = 0.0;
    int cnt           = 0;
    const auto &curve = sim_res.electrical.iv_curve;
    for (const auto &[v_exp, j_exp] : target.jv_exp_v_ma_cm2) {
      if (j_exp <= 0.0) {
        continue;
      }
      double log_j_sim = -9.0;
      bool matched     = false;
      for (std::size_t i = 1U; i < curve.size(); ++i) {
        const double va = curve[i - 1U].voltage_v;
        const double vb = curve[i].voltage_v;
        if ((va <= v_exp && vb >= v_exp) || (va >= v_exp && vb <= v_exp)) {
          const double span = vb - va;
          const double w    = (std::abs(span) > 1.0e-9)
                                  ? std::clamp((v_exp - va) / span, 0.0, 1.0)
                                  : 0.0;
          // Interpolate in log10(J) space (exponential diode behavior, P2-1).
          const double la =
              std::log10(std::max(curve[i - 1U].j_total_ma_cm2, 1.0e-9));
          const double lb =
              std::log10(std::max(curve[i].j_total_ma_cm2, 1.0e-9));
          log_j_sim = la * (1.0 - w) + lb * w;
          matched   = true;
          break;
        }
      }
      if (!matched && !curve.empty()) {
        // Clamp out-of-range experimental voltage to the nearest sweep
        // endpoint (curve.front() for v_exp < v_min, curve.back() for v_exp >
        // v_max).
        const auto &endpoint = (std::abs(v_exp - curve.front().voltage_v) <=
                                std::abs(v_exp - curve.back().voltage_v))
                                   ? curve.front()
                                   : curve.back();
        log_j_sim = std::log10(std::max(endpoint.j_total_ma_cm2, 1.0e-9));
      }
      const double dl = log_j_sim - std::log10(j_exp);
      jv_err += dl * dl;
      ++cnt;
    }
    if (cnt > 0) {
      loss += jv_err / static_cast<double>(cnt);
    }
  }

  double data_loss = (wsum > 0.0) ? (loss / wsum) : 1.0e5;

  // Weak Gaussian MAP prior penalty to regularize underdetermined fits (P1-10).
  if (map_prior_reg > 0.0) {
    double prior_sq = 0.0;
    for (int d = 0; d < k_dim; ++d) {
      const auto du   = static_cast<std::size_t>(d);
      const double sp = std::max(hi[du] - lo[du], 1.0e-9);
      const double z  = (p[du] - p0[du]) / (0.5 * sp);
      prior_sq += z * z;
    }
    data_loss += map_prior_reg * (prior_sq / static_cast<double>(k_dim));
  }
  return data_loss;
}

struct simplex_vertex {
  param_vec u{}; // Logit-space coordinates
  double f = std::numeric_limits<double>::infinity();
};

double
simplex_diameter(const std::array<simplex_vertex, k_dim + 1> &s) noexcept {
  double max_d = 0.0;
  for (int i = 1; i <= k_dim; ++i) {
    double dist_sq = 0.0;
    for (int d = 0; d < k_dim; ++d) {
      const auto du     = static_cast<std::size_t>(d);
      const double diff = s[static_cast<std::size_t>(i)].u[du] - s[0].u[du];
      dist_sq += diff * diff;
    }
    max_d = std::max(max_d, std::sqrt(dist_sq));
  }
  return max_d;
}

} // namespace

inversion_result parameter_inverter::invert(
    const device_stack &initial_stack, const experimental_target &target,
    const dd_config &dd_cfg, const tmm_config &tmm_cfg,
    const exciton_params &exc_params, const inversion_config &inv_cfg) const {
  const auto t_start = std::chrono::steady_clock::now();
  inversion_result out{};

  const int eml_idx = find_eml_index(initial_stack);
  if (eml_idx < 0) {
    out.success = false;
    out.message = "Device stack has no emitting layer for parameter inversion";
    return out;
  }

  const param_vec lo = {inv_cfg.log10_mu_h_min, inv_cfg.log10_mu_e_min,
                        inv_cfg.log10_eta_min, inv_cfg.log10_ktta_min,
                        inv_cfg.plqy_min};
  const param_vec hi = {inv_cfg.log10_mu_h_max, inv_cfg.log10_mu_e_max,
                        inv_cfg.log10_eta_max, inv_cfg.log10_ktta_max,
                        inv_cfg.plqy_max};

  const auto &eml_mat =
      initial_stack.layers[static_cast<std::size_t>(eml_idx)].material;
  const param_vec x0 = {
      std::clamp(std::log10(std::max(eml_mat.mu_h_m2_vs, 1.0e-12)), lo[0],
                 hi[0]),
      std::clamp(std::log10(std::max(eml_mat.mu_e_m2_vs, 1.0e-12)), lo[1],
                 hi[1]),
      std::clamp(
          std::log10(std::clamp(eml_mat.langevin_prefactor, 1.0e-4, 1.0)),
          lo[2], hi[2]),
      std::clamp(std::log10(std::max(exc_params.k_tta_m3_s, 1.0e-22)), lo[3],
                 hi[3]),
      std::clamp(eml_mat.plqy, lo[4], hi[4]),
  };
  const param_vec u0 = to_logit(x0, lo, hi);

  // Use identical TMM resolution (tmm_cfg) for initial_loss, inner Nelder-Mead
  // evaluations, and final loss evaluation so optimization objective and
  // reported initial_loss / best_loss are strictly apples-to-apples (P1-10).
  oled_simulator sim_engine;
  std::atomic<int> total_evals{0};

  auto is_cancelled = [&]() noexcept -> bool { return dd_cfg.is_cancelled(); };

  dd_config eval_dd = dd_cfg;
  if (target.von_exp_v > 0.0) {
    apply_target_von_criterion(eval_dd, target);
  }

  tmm_config eval_tmm = tmm_cfg;
  if (eval_tmm.cancel_flag == nullptr && eval_dd.cancel_flag != nullptr) {
    eval_tmm.cancel_flag = eval_dd.cancel_flag;
  }
  if (!eval_tmm.cancel_flag_owner && eval_dd.cancel_flag_owner) {
    eval_tmm.cancel_flag_owner = eval_dd.cancel_flag_owner;
  }

  auto evaluate_logit = [&](const param_vec &u_cand) -> double {
    if (is_cancelled()) {
      return std::numeric_limits<double>::infinity();
    }
    const param_vec p = from_logit(u_cand, lo, hi);
    device_stack st   = initial_stack;
    exciton_params ep = exc_params;
    apply_params(p, eml_idx, st, ep);
    total_evals.fetch_add(1, std::memory_order_relaxed);
    const simulation_result res =
        sim_engine.run_full_simulation(st, eval_dd, eval_tmm, ep);
    return compute_loss(res, target, eval_dd, p, x0, lo, hi,
                        inv_cfg.map_prior_reg);
  };

  // Evaluate initial loss on tmm_cfg and retain initial simulation for
  // monotonic fallback without redundant recomputation.
  device_stack init_st   = initial_stack;
  exciton_params init_ep = exc_params;
  apply_params(x0, eml_idx, init_st, init_ep);
  simulation_result init_sim{};
  if (is_cancelled()) {
    out.success             = false;
    out.initial_loss        = std::numeric_limits<double>::infinity();
    out.best_loss           = std::numeric_limits<double>::infinity();
    out.evaluations         = 0;
    out.fitted_mu_h_m2_vs   = std::pow(10.0, x0[0]);
    out.fitted_mu_e_m2_vs   = std::pow(10.0, x0[1]);
    out.fitted_langevin_eta = std::pow(10.0, x0[2]);
    out.fitted_k_tta_m3_s   = std::pow(10.0, x0[3]);
    out.fitted_plqy         = x0[4];
    out.calibrated_stack    = std::move(init_st);
    out.message             = "Parameter inversion cancelled";
    const auto t_end        = std::chrono::steady_clock::now();
    out.elapsed_ms =
        std::chrono::duration<double, std::milli>(t_end - t_start).count();
    return out;
  }
  init_sim = sim_engine.run_full_simulation(init_st, eval_dd, eval_tmm, init_ep);
  out.initial_loss = compute_loss(init_sim, target, eval_dd, x0, x0, lo, hi,
                                  inv_cfg.map_prior_reg);

  // Generate deterministic space-filling multi-start seeds via Halton sequence
  // (no duplicate x0 restarts for arbitrary num_restarts > 3, P1-10).
  const int n_starts = std::max(1, inv_cfg.num_restarts);
  std::vector<param_vec> seeds_u(static_cast<std::size_t>(n_starts), u0);
  constexpr std::array<int, k_dim> k_primes = {2, 3, 5, 7, 11};
  for (int s = 1; s < n_starts; ++s) {
    param_vec xs{};
    for (int d = 0; d < k_dim; ++d) {
      const auto du  = static_cast<std::size_t>(d);
      const double h = halton(s, k_primes[du]);
      // Keep initial points strictly interior [0.15, 0.85] of physical box.
      const double t = 0.15 + 0.70 * h;
      xs[du]         = lo[du] + (hi[du] - lo[du]) * t;
    }
    seeds_u[static_cast<std::size_t>(s)] = to_logit(xs, lo, hi);
  }

  const int budget_per_start =
      std::max(1, inv_cfg.max_evaluations / std::max(n_starts, 1));
  std::vector<simplex_vertex> restart_best(static_cast<std::size_t>(n_starts));

  auto run_nelder_mead = [&](std::size_t s_idx) {
    const param_vec &seed_u = seeds_u[s_idx];
    constexpr double k_step =
        1.1; // Unconstrained logit step (never collapses!)

    std::array<simplex_vertex, k_dim + 1> simplex{};
    int local_evals       = 0;
    bool simplex_complete = true;

    simplex[0].u = seed_u;
    if (!is_cancelled() && local_evals < budget_per_start) {
      simplex[0].f = evaluate_logit(seed_u);
      ++local_evals;
    } else {
      simplex_complete = false;
    }

    for (int d = 0; d < k_dim; ++d) {
      const auto du   = static_cast<std::size_t>(d);
      param_vec v     = seed_u;
      const double sg = (seed_u[du] > 0.0) ? -1.0 : 1.0;
      v[du] += sg * k_step;
      simplex[du + 1U].u = v;
      if (is_cancelled() || local_evals >= budget_per_start) {
        simplex_complete = false;
        break;
      }
      simplex[du + 1U].f = evaluate_logit(v);
      ++local_evals;
    }

    while (simplex_complete && local_evals < budget_per_start) {
      if (is_cancelled()) {
        break;
      }

      std::sort(simplex.begin(), simplex.end(),
                [](const simplex_vertex &a, const simplex_vertex &b) {
                  return a.f < b.f;
                });

      if (simplex[0].f <= inv_cfg.loss_tol ||
          simplex_diameter(simplex) <= inv_cfg.simplex_tol) {
        break;
      }

      param_vec centroid{};
      centroid.fill(0.0);
      for (int i = 0; i < k_dim; ++i) {
        for (int d = 0; d < k_dim; ++d) {
          centroid[static_cast<std::size_t>(d)] +=
              simplex[static_cast<std::size_t>(i)]
                  .u[static_cast<std::size_t>(d)];
        }
      }
      for (double &c : centroid) {
        c /= static_cast<double>(k_dim);
      }

      const auto &worst = simplex[k_dim];
      param_vec ur{};
      for (int d = 0; d < k_dim; ++d) {
        const auto di = static_cast<std::size_t>(d);
        ur[di]        = centroid[di] + 1.0 * (centroid[di] - worst.u[di]);
      }
      const double fr = evaluate_logit(ur);
      ++local_evals;

      if (fr < simplex[0].f) {
        if (is_cancelled() || local_evals >= budget_per_start) {
          simplex[k_dim] = {ur, fr};
          break;
        }
        param_vec ue{};
        for (int d = 0; d < k_dim; ++d) {
          const auto di = static_cast<std::size_t>(d);
          ue[di]        = centroid[di] + 2.0 * (ur[di] - centroid[di]);
        }
        const double fe = evaluate_logit(ue);
        ++local_evals;
        simplex[k_dim] =
            (fe < fr) ? simplex_vertex{ue, fe} : simplex_vertex{ur, fr};
      } else if (fr < simplex[k_dim - 1].f) {
        simplex[k_dim] = {ur, fr};
      } else {
        if (is_cancelled() || local_evals >= budget_per_start) {
          break;
        }
        param_vec uc{};
        const bool outside = (fr < worst.f);
        for (int d = 0; d < k_dim; ++d) {
          const auto di = static_cast<std::size_t>(d);
          uc[di]        = outside
                              ? (centroid[di] + 0.5 * (ur[di] - centroid[di]))
                              : (centroid[di] + 0.5 * (worst.u[di] - centroid[di]));
        }
        const double fc = evaluate_logit(uc);
        ++local_evals;
        if (fc < std::min(fr, worst.f)) {
          simplex[k_dim] = {uc, fc};
        } else {
          for (int i = 1; i <= k_dim; ++i) {
            if (is_cancelled() || local_evals >= budget_per_start) {
              break;
            }
            for (int d = 0; d < k_dim; ++d) {
              const auto di = static_cast<std::size_t>(d);
              simplex[static_cast<std::size_t>(i)].u[di] =
                  simplex[0].u[di] +
                  0.5 * (simplex[static_cast<std::size_t>(i)].u[di] -
                         simplex[0].u[di]);
            }
            simplex[static_cast<std::size_t>(i)].f =
                evaluate_logit(simplex[static_cast<std::size_t>(i)].u);
            ++local_evals;
          }
        }
      }
    }

    std::sort(simplex.begin(), simplex.end(),
              [](const simplex_vertex &a, const simplex_vertex &b) {
                return a.f < b.f;
              });
    restart_best[s_idx] = simplex[0];
  };

  auto &sched = base::task_scheduler::instance();
  sched.parallel_for(0, static_cast<std::size_t>(n_starts), run_nelder_mead);

  auto best_it =
      std::min_element(restart_best.begin(), restart_best.end(),
                       [](const simplex_vertex &a, const simplex_vertex &b) {
                         return a.f < b.f;
                       });

  if (is_cancelled()) {
    out.success             = false;
    out.best_loss           = std::min(out.initial_loss, best_it->f);
    out.evaluations         = total_evals.load();
    out.fitted_mu_h_m2_vs   = std::pow(10.0, x0[0]);
    out.fitted_mu_e_m2_vs   = std::pow(10.0, x0[1]);
    out.fitted_langevin_eta = std::pow(10.0, x0[2]);
    out.fitted_k_tta_m3_s   = std::pow(10.0, x0[3]);
    out.fitted_plqy         = x0[4];
    out.calibrated_stack    = std::move(init_st);
    out.calibrated_sim      = std::move(init_sim);
    out.message             = "Parameter inversion cancelled";
    const auto t_end        = std::chrono::steady_clock::now();
    out.elapsed_ms =
        std::chrono::duration<double, std::milli>(t_end - t_start).count();
    return out;
  }

  param_vec chosen_x = x0;
  device_stack cal_st;
  simulation_result final_sim;
  double final_loss = out.initial_loss;

  if (std::isfinite(best_it->f) && best_it->f < out.initial_loss) {
    const param_vec best_x = from_logit(best_it->u, lo, hi);
    cal_st                 = initial_stack;
    exciton_params cal_ep  = exc_params;
    apply_params(best_x, eml_idx, cal_st, cal_ep);
    cal_st.layers[static_cast<std::size_t>(eml_idx)].material.provenance =
        "m6_inverted_calibration";

    final_sim = sim_engine.run_full_simulation(cal_st, eval_dd, eval_tmm, cal_ep);
    final_loss = compute_loss(final_sim, target, eval_dd, best_x, x0, lo, hi,
                              inv_cfg.map_prior_reg);
    chosen_x   = best_x;
  }

  // Retain initial x0 whenever it matches or outperforms the candidate so
  // best_loss <= initial_loss is guaranteed monotonically without re-running.
  if (!final_sim.success || final_loss > out.initial_loss) {
    if (init_sim.success) {
      cal_st     = std::move(init_st);
      final_sim  = std::move(init_sim);
      final_loss = out.initial_loss;
      chosen_x   = x0;
    }
  }

  out.success             = final_sim.success;
  out.best_loss           = final_loss;
  out.evaluations         = total_evals.load();
  out.fitted_mu_h_m2_vs   = std::pow(10.0, chosen_x[0]);
  out.fitted_mu_e_m2_vs   = std::pow(10.0, chosen_x[1]);
  out.fitted_langevin_eta = std::pow(10.0, chosen_x[2]);
  out.fitted_k_tta_m3_s   = std::pow(10.0, chosen_x[3]);
  out.fitted_plqy         = chosen_x[4];
  out.calibrated_stack    = std::move(cal_st);
  out.calibrated_sim      = std::move(final_sim);
  out.message             = out.success ? "Parameter inversion converged"
                                        : "Final simulation after inversion failed";

  const auto t_end        = std::chrono::steady_clock::now();
  out.elapsed_ms =
      std::chrono::duration<double, std::milli>(t_end - t_start).count();
  return out;
}

} // namespace sim
