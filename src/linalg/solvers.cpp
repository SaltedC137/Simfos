#include "linalg/solvers.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace sim::linalg {

banded_lu_solver::banded_lu_solver(std::size_t n, std::size_t kl,
                                   std::size_t ku) {
  resize(n, kl, ku);
}

void banded_lu_solver::resize(std::size_t n, std::size_t kl, std::size_t ku) {
  n_        = n;
  kl_       = kl;
  ku_       = ku;
  ldab_     = 2U * kl_ + ku_ + 1U;
  factored_ = false;
  ab_.assign(n_ * ldab_, 0.0);
  piv_.assign(n_, 0U);
}

void banded_lu_solver::clear() noexcept {
  std::fill(ab_.begin(), ab_.end(), 0.0);
  factored_ = false;
}

void banded_lu_solver::set(std::size_t row, std::size_t col,
                           double val) noexcept {
  if (row >= n_ || col >= n_) {
    return;
  }
  if (row > col + kl_ || col > row + ku_) {
    return;
  }
  const std::size_t band_row     = kl_ + ku_ + row - col;
  ab_[band_index(band_row, col)] = val;
}

double banded_lu_solver::get(std::size_t row, std::size_t col) const noexcept {
  if (row >= n_ || col >= n_ || row > col + kl_ || col > row + ku_) {
    return 0.0;
  }
  const std::size_t band_row = kl_ + ku_ + row - col;
  return ab_[band_index(band_row, col)];
}

bool banded_lu_solver::factorize() {
  if (n_ == 0) {
    factored_ = true;
    return true;
  }
  const std::size_t kv = kl_ + ku_;

  // Compute matrix infinity-entry scale for scale-invariant relative pivot
  // threshold (replaces hardcoded 1e-30 so 1e-40 equilibrated/scaled blocks
  // factorize accurately).
  double a_max = 0.0;
  for (std::size_t j = 0; j < n_; ++j) {
    const std::size_t r_lo = (j > ku_) ? (j - ku_) : 0U;
    const std::size_t r_hi = std::min(n_ - 1U, j + kl_);
    for (std::size_t i = r_lo; i <= r_hi; ++i) {
      const double av = std::abs(ab_[band_index(kv + i - j, j)]);
      if (!std::isfinite(av)) {
        factored_ = false;
        return false;
      }
      a_max = std::max(a_max, av);
    }
  }
  if (a_max == 0.0) {
    factored_ = false;
    return false;
  }
  piv_tol_ = std::max(1.0e-300, 1.0e-15 * a_max);

  for (std::size_t j = 0; j < n_; ++j) {
    const std::size_t row_max = std::min(n_ - 1U, j + kl_);
    // Find pivot in column j among rows [j .. row_max].
    std::size_t piv_row = j;
    double piv_abs      = std::abs(ab_[band_index(kv, j)]);
    for (std::size_t i = j + 1U; i <= row_max; ++i) {
      const double a = std::abs(ab_[band_index(kv + i - j, j)]);
      if (a > piv_abs) {
        piv_abs = a;
        piv_row = i;
      }
    }
    if (!std::isfinite(piv_abs) || piv_abs < piv_tol_) {
      factored_ = false;
      return false;
    }
    piv_[j] = piv_row;

    // Swap rows j and piv_row across columns [j .. min(n-1, j + kl + ku)].
    const std::size_t col_max = std::min(n_ - 1U, j + kv);
    if (piv_row != j) {
      for (std::size_t c = j; c <= col_max; ++c) {
        std::swap(ab_[band_index(kv + j - c, c)],
                  ab_[band_index(kv + piv_row - c, c)]);
      }
    }

    const double inv_piv = 1.0 / ab_[band_index(kv, j)];
    for (std::size_t i = j + 1U; i <= row_max; ++i) {
      double &mult = ab_[band_index(kv + i - j, j)];
      mult *= inv_piv;
      if (mult == 0.0) {
        continue;
      }
      for (std::size_t c = j + 1U; c <= col_max; ++c) {
        ab_[band_index(kv + i - c, c)] -= mult * ab_[band_index(kv + j - c, c)];
      }
    }
  }
  factored_ = true;
  return true;
}

bool banded_lu_solver::solve_factored(const double *rhs, double *x) const {
  if (!factored_) {
    return false;
  }
  if (n_ == 0) {
    return true;
  }
  for (std::size_t i = 0; i < n_; ++i) {
    x[i] = rhs[i];
  }
  const std::size_t kv = kl_ + ku_;

  // Forward substitution L * y = P * b.
  for (std::size_t j = 0; j < n_; ++j) {
    if (piv_[j] != j) {
      std::swap(x[j], x[piv_[j]]);
    }
    const double xj           = x[j];
    const std::size_t row_max = std::min(n_ - 1U, j + kl_);
    for (std::size_t i = j + 1U; i <= row_max; ++i) {
      x[i] -= ab_[band_index(kv + i - j, j)] * xj;
    }
  }

  // Back substitution U * x = y.
  for (std::size_t jj = n_; jj > 0; --jj) {
    const std::size_t j       = jj - 1U;
    double sum                = x[j];
    const std::size_t col_max = std::min(n_ - 1U, j + kv);
    for (std::size_t c = j + 1U; c <= col_max; ++c) {
      sum -= ab_[band_index(kv + j - c, c)] * x[c];
    }
    const double diag = ab_[band_index(kv, j)];
    if (std::abs(diag) < piv_tol_ || !std::isfinite(diag)) {
      return false;
    }
    x[j] = sum / diag;
    if (!std::isfinite(x[j])) {
      return false;
    }
  }
  return true;
}

bool banded_lu_solver::factor_and_solve(const std::vector<double> &rhs,
                                        std::vector<double> &x) {
  if (rhs.size() != n_) {
    return false;
  }
  x.resize(n_);
  if (!factorize()) {
    return false;
  }
  return solve_factored(rhs.data(), x.data());
}

iterative_solver_result cg_solver::solve(const linear_operator &op,
                                         const vector &b, vector &x,
                                         const linear_operator *precond) const {
  iterative_solver_result res{};
  const std::size_t n = b.size();
  if (x.size() != n) {
    x.resize(n);
    x.zero();
  }
  vector r(n), z(n), p(n), ap(n);
  op.mult(x, ap);
  r.assign_axpby(1.0, b, -1.0, ap);

  const double b_norm = std::max(b.norm_l2(), 1.0e-30);
  double r_norm       = r.norm_l2();
  res.final_resid     = r_norm;
  if (r_norm <= std::max(abs_tol, rel_tol * b_norm)) {
    res.converged = true;
    return res;
  }

  if (precond != nullptr) {
    precond->mult(r, z);
  } else {
    z = r;
  }
  p         = z;
  double rz = r.dot(z);

  for (int iter = 1; iter <= max_iters; ++iter) {
    op.mult(p, ap);
    const double pap = p.dot(ap);
    if (!std::isfinite(pap) || std::abs(pap) < 1.0e-30) {
      break;
    }
    const double alpha = rz / pap;
    x.axpy(alpha, p);
    r.axpy(-alpha, ap);
    r_norm          = r.norm_l2();
    res.iterations  = iter;
    res.final_resid = r_norm;
    if (r_norm <= std::max(abs_tol, rel_tol * b_norm)) {
      res.converged = true;
      return res;
    }

    if (precond != nullptr) {
      precond->mult(r, z);
    } else {
      z = r;
    }
    const double rz_new = r.dot(z);
    if (std::abs(rz) < 1.0e-30) {
      break;
    }
    const double beta = rz_new / rz;
    p.scale(beta);
    p.axpy(1.0, z);
    rz = rz_new;
  }
  return res;
}

iterative_solver_result
gmres_solver::solve(const linear_operator &op, const vector &b, vector &x,
                    const linear_operator *precond) const {
  iterative_solver_result res{};
  const std::size_t n = b.size();
  if (x.size() != n) {
    x.resize(n);
    x.zero();
  }
  const int m         = std::max(1, std::min<int>(restart, static_cast<int>(n)));
  const auto mu       = static_cast<std::size_t>(m);
  const double b_norm = std::max(b.norm_l2(), 1.0e-300);
  const double tol    = std::max(abs_tol, rel_tol * b_norm);

  // Hoist Arnoldi basis and Hessenberg buffers outside the restart loop so
  // restarts incur zero repeated heap allocations.
  vector r(n), w(n), z(n);
  std::vector<vector> v(mu + 1U);
  for (auto &vj : v) {
    vj.resize(n);
  }
  std::vector<double> h((mu + 1U) * mu, 0.0);
  std::vector<double> cs(mu, 0.0);
  std::vector<double> sn(mu, 0.0);
  std::vector<double> g(mu + 1U, 0.0);
  std::vector<double> y(mu, 0.0);

  auto h_at = [&](int row, int col) -> double & {
    return h[static_cast<std::size_t>(col) * (mu + 1U) +
             static_cast<std::size_t>(row)];
  };

  constexpr double k_dgks_eta = 0.70710678118654752440; // 1 / sqrt(2)
  int total_iters             = 0;

  while (total_iters < max_iters) {
    op.mult(x, w);
    r.assign_axpby(1.0, b, -1.0, w);
    const double beta = r.norm_l2();
    res.final_resid   = beta;
    if (beta <= tol) {
      res.converged = true;
      return res;
    }

    v[0].assign_axpby(1.0 / beta, r, 0.0, r);
    std::fill(h.begin(), h.end(), 0.0);
    std::fill(cs.begin(), cs.end(), 0.0);
    std::fill(sn.begin(), sn.end(), 0.0);
    std::fill(g.begin(), g.end(), 0.0);
    g[0]       = beta;

    int k_done = 0;
    for (int j = 0; j < m && total_iters < max_iters; ++j) {
      const auto ju = static_cast<std::size_t>(j);
      ++total_iters;
      if (precond != nullptr) {
        precond->mult(v[ju], z);
        op.mult(z, w);
      } else {
        op.mult(v[ju], w);
      }

      const double w_norm_before = w.norm_l2();

      // Modified Gram-Schmidt orthogonalization.
      for (int i = 0; i <= j; ++i) {
        const auto iu    = static_cast<std::size_t>(i);
        const double hij = w.dot(v[iu]);
        h_at(i, j)       = hij;
        w.axpy(-hij, v[iu]);
      }
      double h_sub = w.norm_l2();

      // DGKS selective second re-orthogonalization when severe cancellation
      // occurs, preserving machine-precision Arnoldi basis orthogonality on
      // ill-conditioned operators.
      if (h_sub < k_dgks_eta * w_norm_before) {
        for (int i = 0; i <= j; ++i) {
          const auto iu    = static_cast<std::size_t>(i);
          const double dh  = w.dot(v[iu]);
          h_at(i, j)      += dh;
          w.axpy(-dh, v[iu]);
        }
        h_sub = w.norm_l2();
      }
      h_at(j + 1, j) = h_sub;

      const double breakdown_tol =
          std::max(1.0e-300, 1.0e-14 * std::max(w_norm_before, 1.0));
      if (h_sub > breakdown_tol) {
        v[ju + 1U].assign_axpby(1.0 / h_sub, w, 0.0, w);
      } else {
        v[ju + 1U].zero();
      }

      // Apply previous Givens rotations to column j.
      for (int i = 0; i < j; ++i) {
        const auto iu     = static_cast<std::size_t>(i);
        const double c    = cs[iu];
        const double s    = sn[iu];
        const double temp = c * h_at(i, j) + s * h_at(i + 1, j);
        h_at(i + 1, j)    = -s * h_at(i, j) + c * h_at(i + 1, j);
        h_at(i, j)        = temp;
      }

      // Compute new Givens rotation eliminating h(j+1, j).
      const double a     = h_at(j, j);
      const double b_val = h_at(j + 1, j);
      const double denom = std::hypot(a, b_val);
      if (denom > 1.0e-300) {
        cs[ju] = a / denom;
        sn[ju] = b_val / denom;
      } else {
        cs[ju] = 1.0;
        sn[ju] = 0.0;
      }
      const double cj = cs[ju];
      const double sj = sn[ju];
      h_at(j, j)      = cj * a + sj * b_val;
      h_at(j + 1, j)  = 0.0;

      const double gj = g[ju];
      g[ju]           = cj * gj;
      g[ju + 1U]      = -sj * gj;

      k_done          = j + 1;
      res.iterations  = total_iters;
      res.final_resid = std::abs(g[ju + 1U]);
      if (res.final_resid <= tol) {
        break;
      }
    }

    // Back-solve upper triangular H(0:k_done, 0:k_done) * y = g(0:k_done).
    std::fill(y.begin(), y.begin() + k_done, 0.0);
    double h_diag_max = 0.0;
    for (int i = 0; i < k_done; ++i) {
      h_diag_max = std::max(h_diag_max, std::abs(h_at(i, i)));
    }
    const double h_tol = std::max(1.0e-300, 1.0e-15 * h_diag_max);
    for (int i = k_done - 1; i >= 0; --i) {
      double sum = g[static_cast<std::size_t>(i)];
      for (int j = i + 1; j < k_done; ++j) {
        sum -= h_at(i, j) * y[static_cast<std::size_t>(j)];
      }
      const double diag = h_at(i, i);
      if (std::abs(diag) > h_tol) {
        y[static_cast<std::size_t>(i)] = sum / diag;
      }
    }

    // Update x += M^-1 * sum_j y_j * v_j.
    w.zero();
    for (int j = 0; j < k_done; ++j) {
      w.axpy(y[static_cast<std::size_t>(j)], v[static_cast<std::size_t>(j)]);
    }
    if (precond != nullptr) {
      precond->mult(w, z);
      x.axpy(1.0, z);
    } else {
      x.axpy(1.0, w);
    }

    if (res.final_resid <= tol) {
      res.converged = true;
      return res;
    }
  }
  return res;
}

} // namespace sim::linalg
