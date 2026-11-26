#pragma once

#include <string>
#include <vector>

#include "base/types.hpp"

namespace sim {

// High-level M9 OLED Tri-Physics Simulator Facade:
//   Drift-Diffusion (gamma, J-V-L, R(z))
//   + Optical TMM (Purcell F_cav, eta_out, CIE; optional CUDA GPU backend)
//   + Exciton Kinetics (detailed-balance 1/3 RISC, TTA/TPA roll-off)
//   + Literature Device Parameter Inversion
class oled_simulator {
public:
  oled_simulator() = default;

  [[nodiscard]] simulation_result
  run_full_simulation(const device_stack &stack, const dd_config &dd_cfg = {},
                      const tmm_config &tmm_cfg        = {},
                      const exciton_params &exc_params = {}) const;

  [[nodiscard]] dd_result
  run_drift_diffusion(const device_stack &stack,
                      const dd_config &dd_cfg = {}) const;

  [[nodiscard]] tmm_result
  run_optical_tmm(const device_stack &stack, const tmm_config &tmm_cfg = {},
                  const std::vector<double> &recomb_z_nm    = {},
                  const std::vector<double> &recomb_weights = {}) const;

  [[nodiscard]] inversion_result invert_literature_device(
      const device_stack &stack, const experimental_target &target,
      const dd_config &dd_cfg = {}, const tmm_config &tmm_cfg = {},
      const exciton_params &exc_params = {},
      const inversion_config &inv_cfg  = {}) const;

  [[nodiscard]] std::vector<simulation_result>
  run_batch_simulation(const std::vector<device_stack> &stacks,
                       const dd_config &dd_cfg          = {},
                       const tmm_config &tmm_cfg        = {},
                       const exciton_params &exc_params = {}) const;

  [[nodiscard]] static std::string version_string();
  [[nodiscard]] static bool has_cuda_backend() noexcept;
};

} // namespace sim

// Stable C-ABI hooks for CUDA (.cu) / Fortran (.f90) HPC kernels.
extern "C" {

int oled_sim_cuda_tmm_available(void);

// Full 4-region stratified Airy/CPS dipole radiation GPU kernel:
// computes air, substrate, waveguide, and SPP power per wavelength on GPU.
int oled_sim_cuda_tmm_spectrum(
    int num_layers, const double *thickness_nm, const double *n_real,
    const double *k_imag, int emit_layer_idx, double dipole_pos_frac,
    double horiz_ratio, double n_sub, double n_org, double u_max,
    int num_lambda, const double *lambda_nm, int num_u_air, int num_u_sub,
    int num_u_wg, int num_u_spp, double *out_purcell, double *out_air,
    double *out_sub, double *out_wg, double *out_spp);

// Batched 3x3 Block-Thomas GPU solver for solving `batch_size` independent
// 1D coupled Poisson-Electron-Hole Newton linear systems of size `n_cells`
// concurrently on CUDA cores. Matrix blocks stored row-major:
//   lower/diag/upper: [batch_size * n_cells * 9], rhs/sol: [batch_size *
//   n_cells * 3].
int oled_sim_cuda_batch_block_thomas(int batch_size, int n_cells,
                                     const double *lower_3x3,
                                     const double *diag_3x3,
                                     const double *upper_3x3,
                                     const double *rhs_3, double *sol_3);
}
