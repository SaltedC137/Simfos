#pragma once

#include <vector>

#include "base/constants.hpp"
#include "base/types.hpp"
#include "fem/sgdiscretization.hpp"
#include "linalg/blocktridiagonal.hpp"
#include "mesh/mesh1d.hpp"

namespace sim::assembly {

struct dd_system_workspace {
  mesh::mesh_1d grid;
  scaling_context scale;
  std::vector<fem::cell_properties> cells;
  std::vector<double> face_eps_cond_hat;
  double anode_eps_cond_hat   = 0.0;
  double cathode_eps_cond_hat = 0.0;
  double v_bi_v               = 0.0;

  std::vector<linalg::vec3> state; // [psi_hat, sn, sp]
  std::vector<linalg::vec3> residual;
  std::vector<linalg::vec3> perturbed_state;
  std::vector<linalg::vec3> perturbed_res;
  std::vector<linalg::vec3> delta;
  std::vector<linalg::vec3> trial_state;
  std::vector<double> eq_dpsi;

  linalg::scalar_tridiagonal_solver eq_linear_solver;
  linalg::block_tridiagonal_solver coupled_linear_solver;
};

class dd_assembler {
public:
  [[nodiscard]] static dd_system_workspace
  create_workspace(const device_stack &stack, const dd_config &cfg);

  // Updates equilibrium carrier log-densities for flat Fermi level E_F =
  // E_F_cathode.
  static void
  update_equilibrium_carriers(const dd_system_workspace &ws,
                              const device_stack &stack, const dd_config &cfg,
                              std::vector<linalg::vec3> &state) noexcept;

  // Assembles scalar M-matrix Poisson system for exact thermodynamic
  // equilibrium. Returns L2 residual norm.
  [[nodiscard]] static double
  assemble_equilibrium_poisson(dd_system_workspace &ws,
                               const dd_config &cfg) noexcept;

  // Evaluates global coupled Poisson + electron + hole residual F(x).
  static void evaluate_residuals(const dd_system_workspace &ws,
                                 const device_stack &stack,
                                 const dd_config &cfg, double voltage_v,
                                 const std::vector<linalg::vec3> &state,
                                 std::vector<linalg::vec3> &res,
                                 std::vector<double> *jn_faces_out = nullptr,
                                 std::vector<double> *jp_faces_out = nullptr,
                                 std::vector<double> *recomb_out   = nullptr);

  // Assembles exact 3x3 block-tridiagonal Jacobian via 3-color
  // Curtis-Powell-Reid graph coloring (9 residual evaluations independent of
  // mesh size N).
  static void assemble_jacobian_3color(dd_system_workspace &ws,
                                       const device_stack &stack,
                                       const dd_config &cfg, double voltage_v);

  [[nodiscard]] static double
  compute_residual_norm(const std::vector<linalg::vec3> &res) noexcept;
};

} // namespace sim::assembly
