#pragma once

#include <cstddef>
#include <vector>

#include "base/constants.hpp"
#include "base/types.hpp"
#include "fem/sgdiscretization.hpp"
#include "linalg/blocktridiagonal.hpp"
#include "mesh/mesh1d.hpp"

namespace sim::assembly {

// Reusable workspace holding mesh, scaled parameters, equilibrium contact
// fields, preallocated flux buffers (zero hot-loop heap allocations), and
// linear solvers.
struct dd_system_workspace {
  mesh::mesh_1d grid;
  scaling_context scale;
  std::vector<fem::cell_properties> cells;
  std::vector<double> face_eps_cond_hat;
  double anode_eps_cond_hat   = 0.0;
  double cathode_eps_cond_hat = 0.0;
  double v_bi_v               = 0.0;
  double e_anode_eq_v_m       = 0.0;
  double e_cathode_eq_v_m     = 0.0;

  // Reusable nonlinear & linear state buffers.
  std::vector<linalg::vec3> state; // (psi_hat, s_n, s_p)
  std::vector<linalg::vec3> residual;
  std::vector<linalg::vec3> perturbed_state;
  std::vector<linalg::vec3> perturbed_res;
  std::vector<linalg::vec3> delta;
  std::vector<linalg::vec3> trial_state;
  std::vector<double> eq_dpsi;

  // Scratch face & FD buffers avoiding per-iteration heap allocations.
  mutable std::vector<double> jn_face_buf;
  mutable std::vector<double> jp_face_buf;
  std::vector<double> fd_step_buf;

  // Reusable state-export scratch buffers avoiding per-voltage-step allocations.
  mutable std::vector<linalg::vec3> export_res_buf;
  mutable std::vector<double> export_jn_buf;
  mutable std::vector<double> export_jp_buf;
  mutable std::vector<double> export_recomb_buf;

  linalg::scalar_tridiagonal_solver eq_linear_solver;
  linalg::block_tridiagonal_solver coupled_linear_solver;
};

class dd_assembler {
public:
  static dd_system_workspace create_workspace(const device_stack &stack,
                                              const dd_config &cfg);

  static void
  update_equilibrium_carriers(const dd_system_workspace &ws,
                              const device_stack &stack, const dd_config &cfg,
                              std::vector<linalg::vec3> &state) noexcept;

  static void
  record_equilibrium_contact_fields(dd_system_workspace &ws) noexcept;

  static double assemble_equilibrium_poisson(dd_system_workspace &ws,
                                             const dd_config &cfg) noexcept;

  static void evaluate_residuals(const dd_system_workspace &ws,
                                 const device_stack &stack,
                                 const dd_config &cfg, double voltage_v,
                                 const std::vector<linalg::vec3> &state,
                                 std::vector<linalg::vec3> &res,
                                 std::vector<double> *jn_faces_out = nullptr,
                                 std::vector<double> *jp_faces_out = nullptr,
                                 std::vector<double> *recomb_out   = nullptr);

  // Exact analytical 3x3 block-tridiagonal Jacobian assembly (single mesh pass,
  // immune to minority-carrier FD cancellation).
  static void assemble_jacobian_analytic(dd_system_workspace &ws,
                                         const device_stack &stack,
                                         const dd_config &cfg,
                                         double voltage_v);

  // Curtis-Powell-Reid 3-color graph-colored finite-difference Jacobian
  // (retained as verification cross-check and fallback).
  static void assemble_jacobian_3color(dd_system_workspace &ws,
                                       const device_stack &stack,
                                       const dd_config &cfg, double voltage_v);

  [[nodiscard]] static double
  compute_residual_norm(const std::vector<linalg::vec3> &res) noexcept;

  // Flux-normalized residual metric preventing false convergence at tiny low-V
  // currents where absolute dimensionless fluxes are O(1e-12).
  [[nodiscard]] static double
  compute_weighted_residual_norm(const dd_system_workspace &ws,
                                 const std::vector<linalg::vec3> &state,
                                 const std::vector<linalg::vec3> &res,
                                 const dd_config &cfg) noexcept;
};

} // namespace sim::assembly
