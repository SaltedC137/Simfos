#pragma once

#include <vector>

#include "base/types.hpp"

namespace sim {

// 1D Stratified Optical Transfer Matrix Method (TMM) + Chance-Prock-Silbey
// microcavity dipole radiation solver with Purcell-renormalized PLQY and
// CIE 1931 chromaticity calculation.
class optical_tmm_solver {
public:
  optical_tmm_solver() = default;

  // Computes cavity outcoupling, Purcell factor, mode fractions, EL spectrum,
  // and CIE 1931 (x, y). If recomb_z_nm and recomb_weights are non-empty,
  // recomb_weights are treated as cell-integrated weights (R(z_i) * dz_i)
  // binned inside the emitting layer; otherwise evaluates at the EML center.
  [[nodiscard]] tmm_result
  solve(const device_stack &stack, const tmm_config &cfg = {},
        const std::vector<double> &recomb_z_nm    = {},
        const std::vector<double> &recomb_weights = {}) const;

  // Analytical CIE 1931 2-deg color matching functions (Wyman et al., JCGT
  // 2013).
  static void cie1931_xyz_bar(double lambda_nm, double &x_bar, double &y_bar,
                              double &z_bar) noexcept;
};

} // namespace sim
