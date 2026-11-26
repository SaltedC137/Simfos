#pragma once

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
  double n0_hat    = 1.0; // N_sites / N_scale
  double sigma_hat = 0.0; // dos_sigma / V_T
  double dop_hat   = 0.0; // doping_net / N_scale
  int layer_idx    = 0;
};

struct contact_boundary {
  double psi_anode_hat   = 0.0;
  double psi_cathode_hat = 0.0;
  double sn_anode        = constants::log_theta_min;
  double sp_anode        = constants::log_theta_min;
  double sn_cathode      = constants::log_theta_min;
  double sp_cathode      = constants::log_theta_min;
};

// Computes dimensionless harmonic-mean dielectric conductance at a cell face.
[[nodiscard]] double face_dielectric_conductance(double dz_l_hat, double eps_l,
                                                 double dz_r_hat, double eps_r,
                                                 double lambda_sq) noexcept;

// Evaluates anode & cathode Dirichlet potentials and injection carrier
// densities (with optional Schottky image-force barrier lowering and
// Gauss-Fermi inversion).
[[nodiscard]] contact_boundary
compute_contact_boundary(const mesh::mesh_1d &m, const scaling_context &scale,
                         const std::vector<cell_properties> &cells,
                         const device_stack &stack, const dd_config &cfg,
                         double v_bi_v, double voltage_v,
                         const std::vector<linalg::vec3> &state) noexcept;

// Evaluates Koprucki-Gartner Generalized Scharfetter-Gummel dimensionless
// electron and hole face fluxes (J_n / J0, J_p / J0) across a control-volume
// face.
void compute_gsg_face_flux(double psi_l, double sn_l, double sp_l,
                           const cell_properties &cl, double psi_r, double sn_r,
                           double sp_r, const cell_properties &cr,
                           double dist_m, const device_stack &stack,
                           const dd_config &cfg, const scaling_context &scale,
                           double &jn_hat_out, double &jp_hat_out) noexcept;

} // namespace sim::fem
