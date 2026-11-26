#pragma once

#include <vector>

#include "base/types.hpp"

namespace sim {

// 1D bipolar organic semiconductor Drift-Diffusion solver orchestrating:
//   mesh::mesh_1d + fem::compute_gsg_face_flux + assembly::dd_assembler
//   + linalg::block_tridiagonal_solver + Bank-Rose damped Newton-Raphson
//   + adaptive secant voltage continuation + TBB/OpenMP batch parallelism.
class drift_diffusion_solver {
public:
  drift_diffusion_solver() = default;

  [[nodiscard]] dd_result solve_jv_curve(const device_stack &stack,
                                         const dd_config &cfg) const;

  [[nodiscard]] dd_state_1d solve_equilibrium(const device_stack &stack,
                                              const dd_config &cfg) const;

  [[nodiscard]] std::vector<dd_result>
  solve_batch(const std::vector<device_stack> &stacks,
              const dd_config &cfg) const;
};

} // namespace sim
