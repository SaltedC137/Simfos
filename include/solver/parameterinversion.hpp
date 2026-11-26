#pragma once

#include "base/types.hpp"

namespace sim {

// Literature device parameter inversion engine (M6 / M9 calibration loop).
// Uses derivative-free bounded Nelder-Mead simplex with multi-start restarts
// (parallelized with TBB when available) to fit unmeasured EML/transport
// parameters (mu_h, mu_e, reduced Langevin prefactor, k_TTA, PLQY) against
// experimental literature targets (Von, EQE_max, EQE@1000, CIE, J-V points).
class parameter_inverter {
public:
  parameter_inverter() = default;

  [[nodiscard]] inversion_result
  invert(const device_stack &initial_stack, const experimental_target &target,
         const dd_config &dd_cfg, const tmm_config &tmm_cfg,
         const exciton_params &exc_params,
         const inversion_config &inv_cfg = {}) const;
};

} // namespace sim
