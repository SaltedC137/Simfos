#include "linalg/blocktridiagonal.hpp"

#include <cmath>

#include "utils/check.hpp"

namespace sim::linalg {

void scalar_tridiagonal_solver::resize(std::size_t n) {
  if (size_ == n) {
    return;
  }
  size_ = n;
  lower_.assign(n, 0.0);
  diag_.assign(n, 0.0);
  upper_.assign(n, 0.0);
  rhs_.assign(n, 0.0);
  c_prime_.assign(n, 0.0);
  d_prime_.assign(n, 0.0);
}

void scalar_tridiagonal_solver::clear() noexcept {
  for (std::size_t i = 0; i < size_; ++i) {
    lower_[i] = 0.0;
    diag_[i]  = 0.0;
    upper_[i] = 0.0;
    rhs_[i]   = 0.0;
  }
}

bool scalar_tridiagonal_solver::solve(std::vector<double> &x) {
  if (size_ == 0) {
    x.clear();
    return true;
  }
  x.resize(size_);

  if (std::abs(diag_[0]) < 1.0e-30 || !std::isfinite(diag_[0])) {
    return false;
  }
  c_prime_[0] = (size_ > 1) ? (upper_[0] / diag_[0]) : 0.0;
  d_prime_[0] = rhs_[0] / diag_[0];

  for (std::size_t i = 1; i < size_; ++i) {
    const double denom = diag_[i] - lower_[i] * c_prime_[i - 1];
    if (std::abs(denom) < 1.0e-30 || !std::isfinite(denom)) {
      return false;
    }
    c_prime_[i] = (i + 1 < size_) ? (upper_[i] / denom) : 0.0;
    d_prime_[i] = (rhs_[i] - lower_[i] * d_prime_[i - 1]) / denom;
  }

  x[size_ - 1] = d_prime_[size_ - 1];
  for (std::size_t i = size_ - 1; i > 0; --i) {
    x[i - 1] = d_prime_[i - 1] - c_prime_[i - 1] * x[i];
    if (!std::isfinite(x[i - 1])) {
      return false;
    }
  }
  return std::isfinite(x[size_ - 1]);
}

void block_tridiagonal_solver::resize(std::size_t num_blocks) {
  if (size_ == num_blocks) {
    return;
  }
  size_ = num_blocks;
  lower_.resize(num_blocks);
  diag_.resize(num_blocks);
  upper_.resize(num_blocks);
  rhs_.resize(num_blocks);
  c_prime_.resize(num_blocks);
  d_prime_.resize(num_blocks);
}

void block_tridiagonal_solver::clear_matrices() noexcept {
  for (std::size_t i = 0; i < size_; ++i) {
    lower_[i].setZero();
    diag_[i].setZero();
    upper_[i].setZero();
    rhs_[i].setZero();
  }
}

bool block_tridiagonal_solver::solve(std::vector<vec3> &x) {
  if (size_ == 0) {
    x.clear();
    return true;
  }
  x.resize(size_);

  // Row equilibration across every block row so wide-bandgap minority carrier
  // equations (O(1e-90)) and Poisson equations (O(1)) share O(1) pivot scale.
  for (std::size_t i = 0; i < size_; ++i) {
    for (int r = 0; r < 3; ++r) {
      double row_norm = diag_[i].row(r).cwiseAbs().maxCoeff();
      if (i > 0) {
        row_norm = std::max(row_norm, lower_[i].row(r).cwiseAbs().maxCoeff());
      }
      if (i + 1 < size_) {
        row_norm = std::max(row_norm, upper_[i].row(r).cwiseAbs().maxCoeff());
      }
      if (!std::isfinite(row_norm)) {
        return false;
      }
      if (row_norm < 1.0e-280) {
        // Completely decoupled depleted minority variable: lock delta = 0.
        if (i > 0) {
          lower_[i].row(r).setZero();
        }
        if (i + 1 < size_) {
          upper_[i].row(r).setZero();
        }
        diag_[i].row(r).setZero();
        diag_[i](r, r) = 1.0;
        rhs_[i](r)     = 0.0;
      } else {
        const double inv = 1.0 / row_norm;
        if (i > 0) {
          lower_[i].row(r) *= inv;
        }
        diag_[i].row(r) *= inv;
        if (i + 1 < size_) {
          upper_[i].row(r) *= inv;
        }
        rhs_[i](r) *= inv;
      }
    }
  }

  auto invert_block_3x3 = [](const mat3 &m, const mat3 &rhs_m,
                             const vec3 &rhs_v, bool has_upper, mat3 &out_m,
                             vec3 &out_v) -> bool {
    const Eigen::PartialPivLU<mat3> lu(m);
    if (has_upper) {
      out_m = lu.solve(rhs_m);
      if (!out_m.allFinite()) {
        return false;
      }
    }
    out_v = lu.solve(rhs_v);
    return out_v.allFinite();
  };

  if (!invert_block_3x3(diag_[0], upper_[0], rhs_[0], size_ > 1, c_prime_[0],
                        d_prime_[0])) {
    return false;
  }

  for (std::size_t i = 1; i < size_; ++i) {
    const mat3 pivot   = diag_[i] - lower_[i] * c_prime_[i - 1];
    const vec3 mod_rhs = rhs_[i] - lower_[i] * d_prime_[i - 1];
    if (!invert_block_3x3(pivot, upper_[i], mod_rhs, i + 1 < size_, c_prime_[i],
                          d_prime_[i])) {
      return false;
    }
  }

  x[size_ - 1] = d_prime_[size_ - 1];
  for (std::size_t i = size_ - 1; i > 0; --i) {
    x[i - 1] = d_prime_[i - 1] - c_prime_[i - 1] * x[i];
    if (!x[i - 1].allFinite()) {
      return false;
    }
  }
  return x[size_ - 1].allFinite();
}

} // namespace sim::linalg
