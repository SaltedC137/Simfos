#pragma once

#include <Eigen/Dense>
#include <cstddef>
#include <vector>

#include "linalg/solvers.hpp"

extern "C" {
// Legacy AoS wrapper forwarding to SoA CUDA batched 3x3 Block-Thomas kernel.
// Each 3x3 block uses Row-Major storage (entry (r, c) at flat index r * 3 + c).
int oled_sim_cuda_batch_block_thomas(int batch_size, int n_cells,
                                     const double *lower_3x3,
                                     const double *diag_3x3,
                                     const double *upper_3x3,
                                     const double *rhs_3, double *sol_3);

// Coalesced Structure-of-Arrays (SoA) CUDA batched 3x3 Block-Thomas kernel:
//   lower/diag/upper layout: [cell][9][batch], with each 3x3 block stored in
//                            Row-Major order (k = r * 3 + c; note Eigen's
//                            Matrix3d defaults to Col-Major)
//   rhs/sol layout:          [cell][3][batch]
//   status_out (optional):   [batch] (0 = OK, non-zero = singular/diverged)
int oled_sim_cuda_batch_block_thomas_soa(int batch_size, int n_cells,
                                         const double *lower_soa,
                                         const double *diag_soa,
                                         const double *upper_soa,
                                         const double *rhs_soa, double *sol_soa,
                                         int *status_out);
}

namespace sim::linalg {

using vec3 = Eigen::Vector3d;
using mat3 = Eigen::Matrix3d;

// Exact O(N) scalar tridiagonal Thomas algorithm (equilibrium Poisson solver).
class scalar_tridiagonal_solver {
public:
  void resize(std::size_t n);
  void clear() noexcept;

  double &lower(std::size_t i) noexcept { return lower_[i]; }
  double &diag(std::size_t i) noexcept { return diag_[i]; }
  double &upper(std::size_t i) noexcept { return upper_[i]; }
  double &rhs(std::size_t i) noexcept { return rhs_[i]; }

  [[nodiscard]] bool solve(std::vector<double> &x);

private:
  std::size_t size_ = 0;
  std::vector<double> lower_;
  std::vector<double> diag_;
  std::vector<double> upper_;
  std::vector<double> rhs_;
  std::vector<double> c_prime_;
  std::vector<double> d_prime_;
};

// Exact O(N) 3x3 Block-Thomas direct solver with non-destructive row
// equilibration, FullPivLU pivot-ratio checking, and automatic fallback to
// bandwidth-5 partial-pivoting LU (banded_lu_solver) on severe
// ill-conditioning.
class block_tridiagonal_solver {
public:
  void resize(std::size_t num_blocks);
  void clear_matrices() noexcept;

  mat3 &lower(std::size_t i) noexcept { return lower_[i]; }
  mat3 &diag(std::size_t i) noexcept { return diag_[i]; }
  mat3 &upper(std::size_t i) noexcept { return upper_[i]; }
  vec3 &rhs(std::size_t i) noexcept { return rhs_[i]; }

  [[nodiscard]] const mat3 &lower(std::size_t i) const noexcept {
    return lower_[i];
  }
  [[nodiscard]] const mat3 &diag(std::size_t i) const noexcept {
    return diag_[i];
  }
  [[nodiscard]] const mat3 &upper(std::size_t i) const noexcept {
    return upper_[i];
  }
  [[nodiscard]] const vec3 &rhs(std::size_t i) const noexcept {
    return rhs_[i];
  }

  [[nodiscard]] std::size_t size() const noexcept { return size_; }
  [[nodiscard]] bool last_used_banded_fallback() const noexcept {
    return used_banded_fallback_;
  }

  [[nodiscard]] bool solve(std::vector<vec3> &x);

private:
  [[nodiscard]] bool solve_banded_fallback(std::vector<vec3> &x);

  std::size_t size_          = 0;
  bool used_banded_fallback_ = false;
  std::vector<mat3> lower_;
  std::vector<mat3> diag_;
  std::vector<mat3> upper_;
  std::vector<vec3> rhs_;

  // Non-destructive equilibrated workspace.
  std::vector<mat3> eq_lower_;
  std::vector<mat3> eq_diag_;
  std::vector<mat3> eq_upper_;
  std::vector<vec3> eq_rhs_;
  std::vector<mat3> c_prime_;
  std::vector<vec3> d_prime_;
  banded_lu_solver banded_fallback_;
  std::vector<double> rhs_flat_;
  std::vector<double> sol_flat_;
};

} // namespace sim::linalg
