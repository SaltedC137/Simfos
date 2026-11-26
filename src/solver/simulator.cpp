#include "solver/simulator.hpp"

#ifdef OLED_SIM_HAS_TBB
#include <tbb/parallel_for.h>
#endif

#include "solver/driftdiffusion.hpp"
#include "solver/excitonkinetics.hpp"
#include "solver/opticaltmm.hpp"
#include "solver/parameterinversion.hpp"
#include "utils/check.hpp"

namespace sim {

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

  optical_tmm_solver tmm_solver;
  res.optical =
      tmm_solver.solve(stack, tmm_cfg, res.electrical.final_state.z_nm,
                       res.electrical.final_state.recomb_profile_norm);
  if (!res.optical.success) {
    res.success = false;
    res.warnings.push_back("Optical TMM failed: " + res.optical.message);
    return res;
  }

  exciton_params ep = exc_params;
  ep.temperature_k  = stack.temperature_k;
  bool found_eml    = false;
  for (const auto &l : stack.layers) {
    if (l.is_emitting) {
      ep.delta_est_ev = l.material.delta_est_ev;
      found_eml       = true;
      break;
    }
  }
  if (!found_eml) {
    for (const auto &l : stack.layers) {
      if (l.role == layer_role::eml) {
        ep.delta_est_ev = l.material.delta_est_ev;
        break;
      }
    }
  }

  exciton_kinetics_solver exc_solver;
  res.exciton = exc_solver.solve(stack, res.electrical, res.optical, ep);

  res.eqe_max_percent = res.exciton.eqe_max * 100.0;
  res.von_v           = res.electrical.von_v;
  res.cie_x           = res.optical.cie_x;
  res.cie_y           = res.optical.cie_y;
  res.success         = res.exciton.success;
  CHECK_FINITE(res.eqe_max_percent) << "Computed EQE_max must be finite";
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
#ifdef OLED_SIM_HAS_TBB
  tbb::parallel_for(std::size_t{0}, stacks.size(), [&](std::size_t i) {
    results[i] = run_full_simulation(stacks[i], dd_cfg, tmm_cfg, exc_params);
  });
#else
#pragma omp parallel for schedule(dynamic)
  for (std::size_t i = 0; i < stacks.size(); ++i) {
    results[i] = run_full_simulation(stacks[i], dd_cfg, tmm_cfg, exc_params);
  }
#endif
  return results;
}

std::string oled_simulator::version_string() { return "1.0.0"; }

bool oled_simulator::has_cuda_backend() noexcept {
  return oled_sim_cuda_tmm_available() != 0;
}

} // namespace sim

#ifndef OLED_SIM_HAS_CUDA
extern "C" {

int oled_sim_cuda_tmm_available(void) { return 0; }

int oled_sim_cuda_tmm_spectrum(int, const double *, const double *,
                               const double *, int, double, double, double,
                               double, double, int, const double *, int, int,
                               int, int, double *, double *, double *, double *,
                               double *) {
  return -1;
}

int oled_sim_cuda_batch_block_thomas(int, int, const double *, const double *,
                                     const double *, const double *, double *) {
  return -1;
}

} // extern "C"
#endif
