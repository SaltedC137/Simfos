#include "linalg/blocktridiagonal.hpp"

#include <algorithm>
#include <cmath>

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
  eq_lower_.resize(num_blocks);
  eq_diag_.resize(num_blocks);
  eq_upper_.resize(num_blocks);
  eq_rhs_.resize(num_blocks);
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

bool block_tridiagonal_solver::solve_banded_fallback(std::vector<vec3> &x) {
  const std::size_t m = 3U * size_;
  if (banded_fallback_.size() != m) {
    banded_fallback_.resize(m, 5U, 5U);
  }
  banded_fallback_.clear();

  std::vector<double> rhs_flat(m, 0.0);
  for (std::size_t i = 0; i < size_; ++i) {
    for (int r = 0; r < 3; ++r) {
      const std::size_t gr = 3U * i + static_cast<std::size_t>(r);
      rhs_flat[gr]         = eq_rhs_[i](r);
      for (int c = 0; c < 3; ++c) {
        const std::size_t gc = 3U * i + static_cast<std::size_t>(c);
        banded_fallback_.set(gr, gc, eq_diag_[i](r, c));
        if (i > 0) {
          banded_fallback_.set(gr, gc - 3U, eq_lower_[i](r, c));
        }
        if (i + 1 < size_) {
          banded_fallback_.set(gr, gc + 3U, eq_upper_[i](r, c));
        }
      }
    }
  }

  std::vector<double> sol_flat;
  if (!banded_fallback_.factor_and_solve(rhs_flat, sol_flat)) {
    return false;
  }
  for (std::size_t i = 0; i < size_; ++i) {
    x[i] = vec3(sol_flat[3U * i + 0U], sol_flat[3U * i + 1U],
                sol_flat[3U * i + 2U]);
    if (!x[i].allFinite()) {
      return false;
    }
  }
  used_banded_fallback_ = true;
  return true;
}

bool block_tridiagonal_solver::solve(std::vector<vec3> &x) {
  used_banded_fallback_ = false;
  if (size_ == 0) {
    x.clear();
    return true;
  }
  x.resize(size_);

  // Non-destructive row equilibration into eq_* workspace so original blocks
  // remain intact if caller applies diagonal regularization and retries.
  for (std::size_t i = 0; i < size_; ++i) {
    eq_lower_[i] = lower_[i];
    eq_diag_[i]  = diag_[i];
    eq_upper_[i] = upper_[i];
    eq_rhs_[i]   = rhs_[i];

    for (int r = 0; r < 3; ++r) {
      double row_norm = eq_diag_[i].row(r).cwiseAbs().maxCoeff();
      if (i > 0) {
        row_norm =
            std::max(row_norm, eq_lower_[i].row(r).cwiseAbs().maxCoeff());
      }
      if (i + 1 < size_) {
        row_norm =
            std::max(row_norm, eq_upper_[i].row(r).cwiseAbs().maxCoeff());
      }
      if (!std::isfinite(row_norm)) {
        return false;
      }
      if (row_norm < 1.0e-280) {
        if (i > 0) {
          eq_lower_[i].row(r).setZero();
        }
        if (i + 1 < size_) {
          eq_upper_[i].row(r).setZero();
        }
        eq_diag_[i].row(r).setZero();
        eq_diag_[i](r, r) = 1.0;
        eq_rhs_[i](r)     = 0.0;
      } else {
        const double inv = 1.0 / row_norm;
        if (i > 0) {
          eq_lower_[i].row(r) *= inv;
        }
        eq_diag_[i].row(r) *= inv;
        if (i + 1 < size_) {
          eq_upper_[i].row(r) *= inv;
        }
        eq_rhs_[i](r) *= inv;
      }
    }
  }

  auto invert_block_3x3 = [](const mat3 &m, const mat3 &rhs_m,
                             const vec3 &rhs_v, bool has_upper, mat3 &out_m,
                             vec3 &out_v) -> bool {
    const Eigen::FullPivLU<mat3> lu(m);
    const double max_piv = lu.maxPivot();
    if (!std::isfinite(max_piv) || max_piv < 1.0e-14) {
      return false;
    }
    const auto &lu_mat = lu.matrixLU();
    double min_diag    = std::abs(lu_mat(0, 0));
    double max_diag    = min_diag;
    for (int k = 1; k < 3; ++k) {
      const double d = std::abs(lu_mat(k, k));
      min_diag       = std::min(min_diag, d);
      max_diag       = std::max(max_diag, d);
    }
    if (!std::isfinite(min_diag) || min_diag < 1.0e-13 * max_diag) {
      return false;
    }
    if (has_upper) {
      out_m = lu.solve(rhs_m);
      if (!out_m.allFinite()) {
        return false;
      }
    }
    out_v = lu.solve(rhs_v);
    return out_v.allFinite();
  };

  bool thomas_ok = invert_block_3x3(eq_diag_[0], eq_upper_[0], eq_rhs_[0],
                                    size_ > 1, c_prime_[0], d_prime_[0]);
  if (thomas_ok) {
    for (std::size_t i = 1; i < size_; ++i) {
      const mat3 pivot   = eq_diag_[i] - eq_lower_[i] * c_prime_[i - 1];
      const vec3 mod_rhs = eq_rhs_[i] - eq_lower_[i] * d_prime_[i - 1];
      if (!invert_block_3x3(pivot, eq_upper_[i], mod_rhs, i + 1 < size_,
                            c_prime_[i], d_prime_[i])) {
        thomas_ok = false;
        break;
      }
    }
  }

  if (!thomas_ok) {
    return solve_banded_fallback(x);
  }

  x[size_ - 1] = d_prime_[size_ - 1];
  for (std::size_t i = size_ - 1; i > 0; --i) {
    x[i - 1] = d_prime_[i - 1] - c_prime_[i - 1] * x[i];
    if (!x[i - 1].allFinite()) {
      return solve_banded_fallback(x);
    }
  }
  if (!x[size_ - 1].allFinite()) {
    return solve_banded_fallback(x);
  }
  return true;
}

} // namespace sim::linalg
