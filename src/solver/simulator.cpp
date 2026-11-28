#include "solver/simulator.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <vector>

#include "base/constants.hpp"
#include "base/scheduler.hpp"
#include "solver/driftdiffusion.hpp"
#include "solver/excitonkinetics.hpp"
#include "solver/opticaltmm.hpp"
#include "solver/parameterinversion.hpp"
#include "utils/log.hpp"
#include "utils/mathutils.hpp"

namespace sim {
namespace {

double interpolate_eqe_at_j(const std::vector<exciton_point> &curve,
                            double j_ma_cm2) noexcept {
  if (curve.empty() || j_ma_cm2 <= 0.0) {
    return 0.0;
  }
  if (j_ma_cm2 <= curve.front().j_ma_cm2) {
    return curve.front().eqe;
  }
  if (j_ma_cm2 >= curve.back().j_ma_cm2) {
    return curve.back().eqe;
  }
  const double lj = std::log10(j_ma_cm2);
  for (std::size_t i = 1U; i < curve.size(); ++i) {
    if (curve[i].j_ma_cm2 >= j_ma_cm2) {
      const double la = std::log10(std::max(curve[i - 1U].j_ma_cm2, 1.0e-12));
      const double lb = std::log10(std::max(curve[i].j_ma_cm2, 1.0e-12));
      const double w  = (lb > la + 1.0e-12)
                            ? std::clamp((lj - la) / (lb - la), 0.0, 1.0)
                            : 1.0;
      return curve[i - 1U].eqe * (1.0 - w) + curve[i].eqe * w;
    }
  }
  return curve.back().eqe;
}

} // namespace

dd_result oled_simulator::run_drift_diffusion(const device_stack &stack,
                                              const dd_config &dd_cfg) const {
  drift_diffusion_solver solver;
  return solver.solve_jv_curve(stack, dd_cfg);
}

tmm_result oled_simulator::run_optical_tmm(
    const device_stack &stack, const tmm_config &tmm_cfg,
    const std::vector<double> &recomb_z_nm,
    const std::vector<double> &recomb_weights) const {
  optical_tmm_solver solver;
  return solver.solve(stack, tmm_cfg, recomb_z_nm, recomb_weights);
}

simulation_result oled_simulator::run_full_simulation(
    const device_stack &stack, const dd_config &dd_cfg,
    const tmm_config &tmm_cfg, const exciton_params &exc_params) const {
  simulation_result res{};
  res.device_name = stack.name;

  LOG(INFO) << "Running M9 full simulation for device '" << stack.name << "' ("
            << stack.layers.size() << " layers)";

  drift_diffusion_solver dd_solver;
  res.electrical = dd_solver.solve_jv_curve(stack, dd_cfg);
  if (res.electrical.status != solver_status::converged) {
    res.success = false;
    res.warnings.push_back("Electrical DD failed: " + res.electrical.message);
    LOG(WARNING) << "Electrical DD failed for '" << stack.name
                 << "': " << res.electrical.message;
    return res;
  }

  // Pass cell-integrated recombination weights R(z_i)*dz_i to Optical TMM so
  // non-uniform mesh clustering near interfaces does not bias dipole weighting
  // (P1-6).
  const auto &fs = res.electrical.final_state;
  std::vector<double> recomb_cell_weights(fs.z_nm.size(), 0.0);
  for (std::size_t i = 0; i < fs.z_nm.size(); ++i) {
    if (i < fs.recomb_profile_norm.size() && i < fs.dz_nm.size()) {
      recomb_cell_weights[i] =
          std::max(0.0, fs.recomb_profile_norm[i]) * fs.dz_nm[i];
    }
  }

  tmm_config eff_tmm = tmm_cfg;
  if (eff_tmm.cancel_flag == nullptr && dd_cfg.cancel_flag != nullptr) {
    eff_tmm.cancel_flag = dd_cfg.cancel_flag;
  }
  if (!eff_tmm.cancel_flag_owner && dd_cfg.cancel_flag_owner) {
    eff_tmm.cancel_flag_owner = dd_cfg.cancel_flag_owner;
  }
  if (dd_cfg.is_cancelled() || eff_tmm.is_cancelled()) {
    res.success = false;
    res.warnings.emplace_back("Simulation cancelled");
    return res;
  }

  optical_tmm_solver tmm_solver;
  res.optical = tmm_solver.solve(stack, eff_tmm, fs.z_nm, recomb_cell_weights);
  if (!res.optical.success) {
    res.success = false;
    res.warnings.push_back("Optical TMM failed: " + res.optical.message);
    return res;
  }

  exciton_params ep = exc_params;
  ep.temperature_k  = stack.temperature_k;
  if (ep.cancel_flag == nullptr && dd_cfg.cancel_flag != nullptr) {
    ep.cancel_flag = dd_cfg.cancel_flag;
  }
  if (!ep.cancel_flag_owner && dd_cfg.cancel_flag_owner) {
    ep.cancel_flag_owner = dd_cfg.cancel_flag_owner;
  }
  if (ep.is_cancelled()) {
    res.success = false;
    res.warnings.emplace_back("Simulation cancelled");
    return res;
  }
  bool found_eml    = false;
  for (const auto &l : stack.layers) {
    if (l.is_emitting) {
      ep.delta_est_ev = l.material.delta_est_ev;
      if (!exc_params.is_phosphorescent &&
          exc_params.emitter_kind == emitter_type::auto_detect) {
        ep.emitter_kind = l.material.emitter_kind;
      }
      found_eml = true;
      break;
    }
  }
  if (!found_eml) {
    for (const auto &l : stack.layers) {
      if (l.role == layer_role::eml) {
        ep.delta_est_ev = l.material.delta_est_ev;
        if (!exc_params.is_phosphorescent &&
            exc_params.emitter_kind == emitter_type::auto_detect) {
          ep.emitter_kind = l.material.emitter_kind;
        }
        break;
      }
    }
  }

  exciton_kinetics_solver exc_solver;
  res.exciton = exc_solver.solve(stack, res.electrical, res.optical, ep);
  if (!res.exciton.success) {
    res.success = false;
    res.warnings.emplace_back("Exciton kinetics solver failed");
    return res;
  }
  if (!res.exciton.reached_1000_cd_m2) {
    res.warnings.emplace_back(
        "Simulated luminance did not reach 1000 cd/m^2; eqe_at_1000 reports "
        "high-current endpoint value");
  }

  // Coupled electro-optical post-processing (P0-3): recompute exact photometric
  // luminance L(V), current efficiency [cd/A], and turn-on voltage Von using
  // TMM's real LER [lm/W], mean photon energy, and exciton-coupled EQE(J).
  const double ler  = std::max(res.optical.luminous_efficacy_lm_w, 1.0);
  const double e_ph = std::max(res.optical.mean_photon_energy_ev, 0.5);
  std::vector<double> v_arr;
  std::vector<double> lum_arr;
  std::vector<double> j_ma_arr;
  v_arr.reserve(res.electrical.iv_curve.size());
  lum_arr.reserve(res.electrical.iv_curve.size());
  j_ma_arr.reserve(res.electrical.iv_curve.size());

  for (auto &pt : res.electrical.iv_curve) {
    if (pt.voltage_v > 0.0 && pt.j_total_ma_cm2 > 0.0) {
      const double eqe_pt =
          interpolate_eqe_at_j(res.exciton.rolloff_curve, pt.j_total_ma_cm2);
      pt.luminance_cd_m2 =
          (pt.j_total_a_m2 * eqe_pt * e_ph * ler) / constants::pi;
      pt.current_efficiency_cd_a =
          pt.luminance_cd_m2 / std::max(pt.j_total_a_m2, 1.0e-12);
    } else {
      pt.luminance_cd_m2         = 0.0;
      pt.current_efficiency_cd_a = 0.0;
    }
    v_arr.push_back(pt.voltage_v);
    lum_arr.push_back(pt.luminance_cd_m2);
    j_ma_arr.push_back(pt.j_total_ma_cm2);
  }
  if (dd_cfg.von_mode == von_criterion::current_ma_cm2) {
    res.electrical.von_v =
        utils::log_linear_crossing(v_arr, j_ma_arr, dd_cfg.von_current_ma_cm2);
  } else {
    res.electrical.von_v =
        utils::log_linear_crossing(v_arr, lum_arr, dd_cfg.von_luminance_cd_m2);
  }

  res.eqe_max_percent = res.exciton.eqe_max * 100.0;
  res.von_v           = res.electrical.von_v;
  res.cie_x           = res.optical.cie_x;
  res.cie_y           = res.optical.cie_y;
  res.cie_x_normal    = res.optical.cie_x_normal;
  res.cie_y_normal    = res.optical.cie_y_normal;
  res.cie_x_hemi      = res.optical.cie_x_hemi;
  res.cie_y_hemi      = res.optical.cie_y_hemi;

  if (!std::isfinite(res.eqe_max_percent) || !std::isfinite(res.cie_x) ||
      !std::isfinite(res.cie_y)) {
    res.success = false;
    res.warnings.emplace_back("Simulation produced non-finite summary metrics");
    return res;
  }
  res.success = true;
  return res;
}

inversion_result oled_simulator::invert_literature_device(
    const device_stack &stack, const experimental_target &target,
    const dd_config &dd_cfg, const tmm_config &tmm_cfg,
    const exciton_params &exc_params, const inversion_config &inv_cfg) const {
  parameter_inverter inverter;
  return inverter.invert(stack, target, dd_cfg, tmm_cfg, exc_params, inv_cfg);
}

std::vector<simulation_result> oled_simulator::run_batch_simulation(
    const std::vector<device_stack> &stacks, const dd_config &dd_cfg,
    const tmm_config &tmm_cfg, const exciton_params &exc_params) const {
  std::vector<simulation_result> results(stacks.size());
  auto &sched = base::task_scheduler::instance();
  sched.parallel_for(0, stacks.size(), [&](std::size_t i) {
    if (dd_cfg.is_cancelled() || tmm_cfg.is_cancelled() ||
        exc_params.is_cancelled()) {
      results[i].success           = false;
      results[i].device_name       = stacks[i].name;
      results[i].electrical.status = solver_status::cancelled;
      results[i].electrical.message = "Simulation cancelled";
      results[i].warnings.emplace_back("Simulation cancelled");
      return;
    }
    try {
      results[i] = run_full_simulation(stacks[i], dd_cfg, tmm_cfg, exc_params);
    } catch (const std::exception &exc) {
      results[i].success     = false;
      results[i].device_name = stacks[i].name;
      results[i].warnings.push_back(std::string("Simulation exception: ") +
                                    exc.what());
    }
  });
  return results;
}

std::string oled_simulator::version_string() { return "1.1.0"; }

bool oled_simulator::has_cuda_backend() noexcept {
  return oled_sim_cuda_tmm_available() != 0;
}

} // namespace sim

#ifndef OLED_SIM_HAS_CUDA
extern "C" {

int oled_sim_cuda_tmm_available(void) { return 0; }

int oled_sim_cuda_tmm_spectrum(int, const double *, const double *,
                               const double *, int, int, const double *,
                               const double *, double, double, double, int,
                               const double *, int, int, int, int, double *,
                               double *, double *, double *, double *,
                               double *) {
  return -1;
}

int oled_sim_cuda_tmm_spectrum_dispersive(int, const double *, const double *,
                                          const double *, int, int,
                                          const double *, const double *,
                                          double, double, int, const double *,
                                          int, int, int, int, double *,
                                          double *, double *, double *,
                                          double *, double *, double *) {
  return -1;
}

int oled_sim_cuda_batch_block_thomas(int, int, const double *, const double *,
                                     const double *, const double *, double *) {
  return -1;
}

int oled_sim_cuda_batch_block_thomas_soa(int, int, const double *,
                                         const double *, const double *,
                                         const double *, double *, int *) {
  return -1;
}

} // extern "C"
#endif
