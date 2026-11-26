#pragma once

#include <cstddef>
#include <vector>

#ifdef OLED_SIM_HAS_EIGEN
#include <Eigen/Dense>
#endif

namespace sim::linalg {

#ifdef OLED_SIM_HAS_EIGEN
using mat3 = Eigen::Matrix3d;
using vec3 = Eigen::Vector3d;
#else
#error "Eigen3 is required for sim::linalg solvers"
#endif

// Zero-allocation O(N) scalar tridiagonal Thomas solver (used for equilibrium
// Poisson).
class scalar_tridiagonal_solver {
public:
  void resize(std::size_t n);
  void clear() noexcept;

  [[nodiscard]] std::size_t size() const noexcept { return size_; }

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

// Zero-allocation O(N) 3x3 Block-Thomas solver for coupled 1D Poisson +
// Electron + Hole drift-diffusion Jacobian systems:
//   lower[i] * x[i-1] + diag[i] * x[i] + upper[i] * x[i+1] = rhs[i]
class block_tridiagonal_solver {
public:
  void resize(std::size_t num_blocks);
  void clear_matrices() noexcept;

  [[nodiscard]] std::size_t size() const noexcept { return size_; }

  mat3 &lower(std::size_t i) noexcept { return lower_[i]; }
  mat3 &diag(std::size_t i) noexcept { return diag_[i]; }
  mat3 &upper(std::size_t i) noexcept { return upper_[i]; }
  vec3 &rhs(std::size_t i) noexcept { return rhs_[i]; }

  [[nodiscard]] bool solve(std::vector<vec3> &x);

private:
  std::size_t size_ = 0;
  std::vector<mat3> lower_;
  std::vector<mat3> diag_;
  std::vector<mat3> upper_;
  std::vector<vec3> rhs_;
  std::vector<mat3> c_prime_;
  std::vector<vec3> d_prime_;
};

} // namespace sim::linalg
