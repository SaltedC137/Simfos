#pragma once

#include <cstddef>
#include <vector>

#include "base/constants.hpp"
#include "base/types.hpp"
#include "linalg/blocktridiagonal.hpp"
#include "mesh/mesh1d.hpp"

namespace sim::fem {

struct cell_properties {
  double eps_r     = 3.2;
  double homo_ev   = -5.6;
  double lumo_ev   = -2.4;
  double n0_hat    = 1.0;
  double sigma_hat = 3.0;
  double dop_hat   = 0.0;
  int layer_idx    = 0;
  bool is_emitting = false;
};

struct contact_boundary {
  double psi_anode_hat   = 0.0;
  double psi_cathode_hat = 0.0;
  double sn_anode        = constants::log_theta_min;
  double sp_anode        = constants::log_theta_min;
  double sn_cathode      = constants::log_theta_min;
  double sp_cathode      = constants::log_theta_min;
  // Exact sensitivities of Schottky-lowered boundary densities to adjacent cell
  // potential (for analytical Jacobian assembly).
  double dsp_anode_dpsi0    = 0.0;
  double dsn_cathode_dpsin1 = 0.0;
};

// Analytical partial derivatives of dimensionless GSG face fluxes (J_n, J_p)
// with respect to left/right cell states (psi, s_n, s_p).
struct gsg_face_flux_derivs {
  double jn_hat    = 0.0;
  double jp_hat    = 0.0;
  double djn_dpsil = 0.0;
  double djn_dpsir = 0.0;
  double djn_dsnl  = 0.0;
  double djn_dsnr  = 0.0;
  double djp_dpsil = 0.0;
  double djp_dpsir = 0.0;
  double djp_dspl  = 0.0;
  double djp_dspr  = 0.0;
};

// Harmonic-averaged dielectric face conductance (scaled by poisson_lambda_sq).
[[nodiscard]] double face_dielectric_conductance(double dz_l_hat, double eps_l,
                                                 double dz_r_hat, double eps_r,
                                                 double lambda_sq) noexcept;

// Computes equilibrium-preserving contact boundary potentials and carrier
// densities. Schottky lowering uses the excess injecting field relative to
// equilibrium (e_anode_eq, e_cathode_eq) so J(V=0) == 0 identically.
[[nodiscard]] contact_boundary compute_contact_boundary(
    const mesh::mesh_1d &m, const scaling_context &scale,
    const std::vector<cell_properties> &cells, const device_stack &stack,
    const dd_config &cfg, double v_bi_v, double voltage_v,
    const std::vector<linalg::vec3> &state, double e_anode_eq_v_m = 0.0,
    double e_cathode_eq_v_m = 0.0) noexcept;

// Koprucki-Gartner modified-electric-field Generalized Scharfetter-Gummel face
// flux with half-cell series mobility-density conductance and electric
// displacement continuity across dielectric interfaces.
void compute_gsg_face_flux(double psi_l, double sn_l, double sp_l,
                           const cell_properties &cl, double dz_l_m,
                           double psi_r, double sn_r, double sp_r,
                           const cell_properties &cr, double dz_r_m,
                           const device_stack &stack, const dd_config &cfg,
                           const scaling_context &scale, double &jn_hat_out,
                           double &jp_hat_out,
                           gsg_face_flux_derivs *derivs_out = nullptr) noexcept;

} // namespace sim::fem
