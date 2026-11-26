#include "solver/parameterinversion.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <vector>

#ifdef OLED_SIM_HAS_TBB
#include <tbb/parallel_for.h>
#endif

#include "solver/simulator.hpp"
#include "utils/check.hpp"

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

param_vec clamp_params(const param_vec &p, const inversion_config &cfg) {
  return {
      std::clamp(p[0], cfg.log10_mu_h_min, cfg.log10_mu_h_max),
      std::clamp(p[1], cfg.log10_mu_e_min, cfg.log10_mu_e_max),
      std::clamp(p[2], cfg.log10_eta_min, cfg.log10_eta_max),
      std::clamp(p[3], cfg.log10_ktta_min, cfg.log10_ktta_max),
      std::clamp(p[4], cfg.plqy_min, cfg.plqy_max),
  };
}

void apply_params(const param_vec &p, int eml_idx, device_stack &stack,
                  exciton_params &exc) {
  auto &eml_mat      = stack.layers[static_cast<std::size_t>(eml_idx)].material;
  eml_mat.mu_h_m2_vs = std::pow(10.0, p[0]);
  eml_mat.mu_e_m2_vs = std::pow(10.0, p[1]);
  eml_mat.langevin_prefactor = std::pow(10.0, p[2]);
  eml_mat.plqy               = p[4];
  exc.k_tta_m3_s             = std::pow(10.0, p[3]);
  // Align non-radiative rate with fitted PLQY while keeping k_r^S fixed.
  const double q   = std::clamp(p[4], 0.05, 0.995);
  exc.knr_s_inv_s  = exc.kr_s_inv_s * ((1.0 - q) / q);
  exc.delta_est_ev = eml_mat.delta_est_ev;
}

double compute_loss(const simulation_result &sim_res,
                    const experimental_target &target) {
  if (!sim_res.success) {
    return 1.0e6;
  }
  double loss = 0.0;
  double wsum = 0.0;

  if (target.von_exp_v > 0.0 && sim_res.von_v > 0.0) {
    const double rel = (sim_res.von_v - target.von_exp_v) / target.von_exp_v;
    loss += target.von_weight * rel * rel;
    wsum += target.von_weight;
  }
  if (target.eqe_max_exp_pct > 0.0) {
    const double rel = (sim_res.eqe_max_percent - target.eqe_max_exp_pct) /
                       target.eqe_max_exp_pct;
    loss += target.eqe_max_weight * rel * rel;
    wsum += target.eqe_max_weight;
  }
  if (target.eqe_1000_exp_pct > 0.0 && sim_res.exciton.success) {
    const double eqe_1000_pct = sim_res.exciton.eqe_at_1000 * 100.0;
    const double rel =
        (eqe_1000_pct - target.eqe_1000_exp_pct) / target.eqe_1000_exp_pct;
    loss += target.eqe_1000_weight * rel * rel;
    wsum += target.eqe_1000_weight;
  }
  if (target.cie_x_exp >= 0.0 && target.cie_y_exp >= 0.0) {
    const double dx = sim_res.cie_x - target.cie_x_exp;
    const double dy = sim_res.cie_y - target.cie_y_exp;
    loss += target.cie_weight * (dx * dx + dy * dy);
    wsum += target.cie_weight;
  }
  if (!target.jv_exp_v_ma_cm2.empty() && !sim_res.electrical.iv_curve.empty()) {
    double jv_err = 0.0;
    int cnt       = 0;
    for (const auto &[v_exp, j_exp] : target.jv_exp_v_ma_cm2) {
      if (j_exp <= 0.0)
        continue;
      // Linear interpolation of simulated J at v_exp.
      const auto &curve = sim_res.electrical.iv_curve;
      for (std::size_t i = 1; i < curve.size(); ++i) {
        if (curve[i].voltage_v >= v_exp && curve[i - 1].voltage_v <= v_exp) {
          const double span = curve[i].voltage_v - curve[i - 1].voltage_v;
          const double w =
              (span > 1.0e-9) ? ((v_exp - curve[i - 1].voltage_v) / span) : 0.0;
          const double j_sim =
              std::max(curve[i - 1].j_total_ma_cm2 * (1.0 - w) +
                           curve[i].j_total_ma_cm2 * w,
                       1.0e-9);
          const double dl = std::log10(j_sim) - std::log10(j_exp);
          jv_err += dl * dl;
          ++cnt;
          break;
        }
      }
    }
    if (cnt > 0) {
      loss += 1.0 * (jv_err / static_cast<double>(cnt));
      wsum += 1.0;
    }
  }

  return (wsum > 0.0) ? (loss / wsum) : 1.0e5;
}

struct simplex_vertex {
  param_vec x{};
  double f = std::numeric_limits<double>::infinity();
};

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

  const auto &eml_mat =
      initial_stack.layers[static_cast<std::size_t>(eml_idx)].material;
  const param_vec x0 = clamp_params(
      {
          std::log10(std::max(eml_mat.mu_h_m2_vs, 1.0e-12)),
          std::log10(std::max(eml_mat.mu_e_m2_vs, 1.0e-12)),
          std::log10(std::clamp(eml_mat.langevin_prefactor, 1.0e-4, 1.0)),
          std::log10(std::max(exc_params.k_tta_m3_s, 1.0e-22)),
          std::clamp(eml_mat.plqy, inv_cfg.plqy_min, inv_cfg.plqy_max),
      },
      inv_cfg);

  // Use a slightly coarser optical grid during inner inversion iterations for
  // speed; final evaluation uses full requested tmm_cfg.
  tmm_config fast_tmm      = tmm_cfg;
  fast_tmm.num_wavelengths = std::min(tmm_cfg.num_wavelengths, 41);
  fast_tmm.num_u_air       = std::min(tmm_cfg.num_u_air, 24);
  fast_tmm.num_u_substrate = std::min(tmm_cfg.num_u_substrate, 16);
  fast_tmm.num_u_waveguide = std::min(tmm_cfg.num_u_waveguide, 20);
  fast_tmm.num_u_spp       = std::min(tmm_cfg.num_u_spp, 16);

  oled_simulator sim_engine;
  std::atomic<int> total_evals{0};

  auto evaluate_candidate = [&](const param_vec &raw_p) -> double {
    const param_vec p = clamp_params(raw_p, inv_cfg);
    device_stack st   = initial_stack;
    exciton_params ep = exc_params;
    apply_params(p, eml_idx, st, ep);
    total_evals.fetch_add(1, std::memory_order_relaxed);
    const simulation_result res =
        sim_engine.run_full_simulation(st, dd_cfg, fast_tmm, ep);
    return compute_loss(res, target);
  };

  out.initial_loss = evaluate_candidate(x0);

  // Build deterministic multi-start seeds covering physical mobility/PLQY
  // regimes.
  const int n_starts = std::max(1, inv_cfg.num_restarts);
  std::vector<param_vec> seeds(static_cast<std::size_t>(n_starts), x0);
  if (n_starts >= 2) {
    seeds[1] =
        clamp_params({x0[0] + 0.8, x0[1] + 0.8, -0.5, -17.5, 0.55}, inv_cfg);
  }
  if (n_starts >= 3) {
    seeds[2] =
        clamp_params({x0[0] - 0.7, x0[1] - 0.5, -1.5, -18.5, 0.75}, inv_cfg);
  }

  const int budget_per_start =
      std::max(12, inv_cfg.max_evaluations / std::max(n_starts, 1));
  std::vector<simplex_vertex> restart_best(static_cast<std::size_t>(n_starts));

  auto run_nelder_mead = [&](std::size_t s_idx) {
    const param_vec &seed = seeds[s_idx];
    const param_vec step  = {0.6, 0.6, 0.5, 0.6, 0.12};

    std::array<simplex_vertex, k_dim + 1> simplex{};
    simplex[0].x = seed;
    simplex[0].f = evaluate_candidate(seed);
    for (int d = 0; d < k_dim; ++d) {
      param_vec v = seed;
      v[static_cast<std::size_t>(d)] += step[static_cast<std::size_t>(d)];
      v                                          = clamp_params(v, inv_cfg);
      simplex[static_cast<std::size_t>(d + 1)].x = v;
      simplex[static_cast<std::size_t>(d + 1)].f = evaluate_candidate(v);
    }

    int local_evals = k_dim + 1;
    while (local_evals < budget_per_start) {
      std::sort(simplex.begin(), simplex.end(),
                [](const simplex_vertex &a, const simplex_vertex &b) {
                  return a.f < b.f;
                });

      if (simplex[0].f <= inv_cfg.loss_tol) {
        break;
      }

      // Centroid of best k_dim vertices.
      param_vec centroid{};
      centroid.fill(0.0);
      for (int i = 0; i < k_dim; ++i) {
        for (int d = 0; d < k_dim; ++d) {
          centroid[static_cast<std::size_t>(d)] +=
              simplex[static_cast<std::size_t>(i)]
                  .x[static_cast<std::size_t>(d)];
        }
      }
      for (double &c : centroid) {
        c /= static_cast<double>(k_dim);
      }

      const auto &worst = simplex[k_dim];
      param_vec xr{};
      for (int d = 0; d < k_dim; ++d) {
        const auto di = static_cast<std::size_t>(d);
        xr[di]        = centroid[di] + 1.0 * (centroid[di] - worst.x[di]);
      }
      xr              = clamp_params(xr, inv_cfg);
      const double fr = evaluate_candidate(xr);
      ++local_evals;

      if (fr < simplex[0].f) {
        // Expansion
        param_vec xe{};
        for (int d = 0; d < k_dim; ++d) {
          const auto di = static_cast<std::size_t>(d);
          xe[di]        = centroid[di] + 2.0 * (xr[di] - centroid[di]);
        }
        xe              = clamp_params(xe, inv_cfg);
        const double fe = evaluate_candidate(xe);
        ++local_evals;
        if (fe < fr) {
          simplex[k_dim] = {xe, fe};
        } else {
          simplex[k_dim] = {xr, fr};
        }
      } else if (fr < simplex[k_dim - 1].f) {
        simplex[k_dim] = {xr, fr};
      } else {
        // Contraction
        param_vec xc{};
        const bool outside = (fr < worst.f);
        for (int d = 0; d < k_dim; ++d) {
          const auto di = static_cast<std::size_t>(d);
          xc[di]        = outside
                              ? (centroid[di] + 0.5 * (xr[di] - centroid[di]))
                              : (centroid[di] + 0.5 * (worst.x[di] - centroid[di]));
        }
        xc              = clamp_params(xc, inv_cfg);
        const double fc = evaluate_candidate(xc);
        ++local_evals;
        if (fc < std::min(fr, worst.f)) {
          simplex[k_dim] = {xc, fc};
        } else {
          // Shrink toward best vertex
          for (int i = 1; i <= k_dim; ++i) {
            for (int d = 0; d < k_dim; ++d) {
              const auto di = static_cast<std::size_t>(d);
              simplex[static_cast<std::size_t>(i)].x[di] =
                  simplex[0].x[di] +
                  0.5 * (simplex[static_cast<std::size_t>(i)].x[di] -
                         simplex[0].x[di]);
            }
            simplex[static_cast<std::size_t>(i)].x =
                clamp_params(simplex[static_cast<std::size_t>(i)].x, inv_cfg);
            simplex[static_cast<std::size_t>(i)].f =
                evaluate_candidate(simplex[static_cast<std::size_t>(i)].x);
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

#ifdef OLED_SIM_HAS_TBB
  tbb::parallel_for(std::size_t{0}, static_cast<std::size_t>(n_starts),
                    run_nelder_mead);
#else
#pragma omp parallel for schedule(dynamic)
  for (int i = 0; i < n_starts; ++i) {
    run_nelder_mead(static_cast<std::size_t>(i));
  }
#endif

  auto best_it =
      std::min_element(restart_best.begin(), restart_best.end(),
                       [](const simplex_vertex &a, const simplex_vertex &b) {
                         return a.f < b.f;
                       });

  const param_vec best_x = best_it->x;
  device_stack cal_st    = initial_stack;
  exciton_params cal_ep  = exc_params;
  apply_params(best_x, eml_idx, cal_st, cal_ep);
  cal_st.layers[static_cast<std::size_t>(eml_idx)].material.provenance =
      "m6_inverted_calibration";

  // Final full-resolution simulation with best calibrated parameters.
  simulation_result final_sim =
      sim_engine.run_full_simulation(cal_st, dd_cfg, tmm_cfg, cal_ep);

  out.success             = final_sim.success;
  out.best_loss           = compute_loss(final_sim, target);
  out.evaluations         = total_evals.load();
  out.fitted_mu_h_m2_vs   = std::pow(10.0, best_x[0]);
  out.fitted_mu_e_m2_vs   = std::pow(10.0, best_x[1]);
  out.fitted_langevin_eta = std::pow(10.0, best_x[2]);
  out.fitted_k_tta_m3_s   = std::pow(10.0, best_x[3]);
  out.fitted_plqy         = best_x[4];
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
