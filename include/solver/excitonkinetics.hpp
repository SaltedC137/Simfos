#pragma once

#include "base/types.hpp"

namespace sim {

// Nonlinear Singlet-Triplet exciton kinetics solver enforcing strict spin
// degeneracy detailed balance:
//   k_RISC = (1/3) * k_ISC * exp(-Delta_E_ST / (k_B * T))
// and modeling TTA + TPA roll-off across current density sweeps.
class exciton_kinetics_solver {
public:
  exciton_kinetics_solver() = default;

  [[nodiscard]] static double compute_k_risc(double k_isc_inv_s,
                                             double delta_est_ev,
                                             double temperature_k) noexcept;

  [[nodiscard]] exciton_result solve(const device_stack &stack,
                                     const dd_result &electrical,
                                     const tmm_result &optical,
                                     const exciton_params &params) const;
};

} // namespace sim
