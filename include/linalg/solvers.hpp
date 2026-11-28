/**
 * @file solvers.hpp
 * @brief Banded partial-pivoting LU solver (bandwidth 5 fallback for 3x3
 *        block-tridiagonal DD Jacobians) and Krylov solvers (CG,
 *        restarted GMRES) (namespace sim::linalg)
 */
#pragma once

#include <cstddef>
#include <vector>

#include "linalg/operator.hpp"
#include "linalg/vector.hpp"

namespace sim::linalg {

struct iterative_solver_result {
  bool converged     = false;
  int iterations     = 0;
  double final_resid = 0.0;
};

// Compact O(N * kl * (kl + ku)) banded LU solver with row partial pivoting
// (LAPACK DGBTRF / DGBTRS layout). For a 3x3 block-tridiagonal system, kl = ku
// = 5 covers every non-zero off-diagonal with full pivoting stability.
class banded_lu_solver {
public:
  banded_lu_solver() = default;
  banded_lu_solver(std::size_t n, std::size_t kl, std::size_t ku);

  void resize(std::size_t n, std::size_t kl, std::size_t ku);
  void clear() noexcept;

  // Set entry A(row, col); ignores out-of-band indices.
  void set(std::size_t row, std::size_t col, double val) noexcept;
  [[nodiscard]] double get(std::size_t row, std::size_t col) const noexcept;

  [[nodiscard]] bool factorize();
  [[nodiscard]] bool solve_factored(const double *rhs, double *x) const;
  [[nodiscard]] bool factor_and_solve(const std::vector<double> &rhs,
                                      std::vector<double> &x);

  [[nodiscard]] std::size_t size() const noexcept { return n_; }

private:
  [[nodiscard]] std::size_t band_index(std::size_t band_row,
                                       std::size_t col) const noexcept {
    return col * ldab_ + band_row;
  }

  std::size_t n_    = 0;
  std::size_t kl_   = 0;
  std::size_t ku_   = 0;
  std::size_t ldab_ = 0; // 2*kl + ku + 1
  bool factored_    = false;
  double piv_tol_   = 1.0e-30;
  std::vector<double> ab_;
  std::vector<std::size_t> piv_;
};

// Preconditioned Conjugate Gradient for symmetric positive-definite operators.
class cg_solver {
public:
  int max_iters  = 200;
  double rel_tol = 1.0e-10;
  double abs_tol = 1.0e-14;

  iterative_solver_result solve(const linear_operator &op, const vector &b,
                                vector &x,
                                const linear_operator *precond = nullptr) const;
};

// Right-preconditioned restarted GMRES(restart) for general non-symmetric
// operators.
class gmres_solver {
public:
  int max_iters  = 200;
  int restart    = 30;
  double rel_tol = 1.0e-10;
  double abs_tol = 1.0e-14;

  iterative_solver_result solve(const linear_operator &op, const vector &b,
                                vector &x,
                                const linear_operator *precond = nullptr) const;
};

} // namespace sim::linalg
