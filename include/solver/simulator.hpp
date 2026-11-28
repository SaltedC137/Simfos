#pragma once

#include <string>
#include <vector>

#include "base/types.hpp"

extern "C" {
// C-ABI hooks for optional CUDA GPU acceleration (compiled when
// BUILD_OLED_SIM_CUDA=ON; stubbed cleanly otherwise).
int oled_sim_cuda_tmm_available(void);

// 2D-parallel (lambda, u) CUDA Optical TMM kernel with singularity-free
// theta/cosh-s quadrature, multi-z recombination profile integration,
// polarized incoherent glass-air reflection, and 5-channel energy conservation.
int oled_sim_cuda_tmm_spectrum(int num_layers, const double *thickness_nm,
                               const double *n_real, const double *k_imag,
                               int emit_layer_idx, int num_z_pts,
                               const double *z_fracs, const double *z_weights,
                               double horiz_ratio, double n_sub, double u_max,
                               int num_lambda, const double *lambda_nm,
                               int num_u_air, int num_u_sub, int num_u_wg,
                               int num_u_spp, double *out_purcell,
                               double *out_air, double *out_sub, double *out_wg,
                               double *out_spp, double *out_abs);

// Dispersive 2D-parallel (lambda, u) CUDA Optical TMM kernel accepting
// per-wavelength complex refractive indices n_real_wl[lam * num_layers + l],
// k_imag_wl[lam * num_layers + l] (layer 0 = substrate, last layer = air),
// and also outputting normal-incidence (0 deg, u = 0) air power spectrum
// out_air_normal[lam] (optional, may be NULL).
int oled_sim_cuda_tmm_spectrum_dispersive(
    int num_layers, const double *thickness_nm, const double *n_real_wl,
    const double *k_imag_wl, int emit_layer_idx, int num_z_pts,
    const double *z_fracs, const double *z_weights, double horiz_ratio,
    double u_max, int num_lambda, const double *lambda_nm, int num_u_air,
    int num_u_sub, int num_u_wg, int num_u_spp, double *out_purcell,
    double *out_air, double *out_sub, double *out_wg, double *out_spp,
    double *out_abs, double *out_air_normal);
}

namespace sim {

// High-level M9 OLED Simulator facade unifying:
//   1. 1D Bipolar Organic Drift-Diffusion (GSG + Gauss-Fermi + Analytic
//   Jacobian)
//   2. Stratified Microcavity Optical TMM (CPS + Purcell + Furno Broadband EL)
//   3. Coupled 2x2 Exciton Kinetics (TADF / PhOLED / Fluorescence +
//   TTA/STA/TPA)
//   4. Literature Device Parameter Inversion (Multi-start logit Nelder-Mead)
class oled_simulator {
public:
  oled_simulator() = default;

  [[nodiscard]] dd_result
  run_drift_diffusion(const device_stack &stack,
                      const dd_config &dd_cfg = {}) const;

  [[nodiscard]] tmm_result
  run_optical_tmm(const device_stack &stack, const tmm_config &tmm_cfg = {},
                  const std::vector<double> &recomb_z_nm    = {},
                  const std::vector<double> &recomb_weights = {}) const;

  [[nodiscard]] simulation_result
  run_full_simulation(const device_stack &stack, const dd_config &dd_cfg = {},
                      const tmm_config &tmm_cfg        = {},
                      const exciton_params &exc_params = {}) const;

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
