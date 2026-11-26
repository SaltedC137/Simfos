/**
 * @file operator.hpp
 * @brief MFEM-style linear operator & libCEED-inspired quadrature-point
 *        matrix-free operator abstraction (namespace sim::linalg)
 */
#pragma once

#include <cstddef>
#include <functional>

#include "linalg/vector.hpp"

namespace sim::linalg {

// Abstract linear operator y = A * x (inspired by mfem::Operator).
class linear_operator {
public:
  linear_operator(std::size_t height, std::size_t width) noexcept
      : height_(height), width_(width) {}
  explicit linear_operator(std::size_t size) noexcept
      : height_(size), width_(size) {}
  virtual ~linear_operator() = default;

  [[nodiscard]] std::size_t height() const noexcept { return height_; }
  [[nodiscard]] std::size_t width() const noexcept { return width_; }

  virtual void mult(const vector &x, vector &y) const = 0;

  virtual void mult_add(const vector &x, vector &y,
                        double alpha = 1.0) const;

protected:
  std::size_t height_ = 0;
  std::size_t width_  = 0;
};

// Identity operator (default no-op preconditioner).
class identity_operator final : public linear_operator {
public:
  explicit identity_operator(std::size_t n) noexcept : linear_operator(n) {}
  void mult(const vector &x, vector &y) const override;
};

// Diagonal (Jacobi) preconditioner operator y_i = inv_diag_i * x_i.
class diagonal_operator final : public linear_operator {
public:
  explicit diagonal_operator(vector inv_diag);
  void mult(const vector &x, vector &y) const override;

private:
  vector inv_diag_;
};

// libCEED-inspired quadrature-point operator: applies a user QFunction across
// Q quadrature points (or FVM control volumes/faces) with unified scheduler
// parallel dispatch and zero global matrix assembly.
class qfunction_operator final : public linear_operator {
public:
  using qfunc_t = std::function<void(std::size_t q_idx, const double *u_in,
                                     const double *qdata, double *v_out)>;

  qfunction_operator(std::size_t num_qpts, std::size_t comp_in,
                     std::size_t comp_out, std::size_t qdata_stride,
                     vector qdata, qfunc_t qfunc);

  void mult(const vector &x, vector &y) const override;

  [[nodiscard]] std::size_t num_qpts() const noexcept { return num_qpts_; }

private:
  std::size_t num_qpts_     = 0;
  std::size_t comp_in_      = 1;
  std::size_t comp_out_     = 1;
  std::size_t qdata_stride_ = 0;
  vector qdata_;
  qfunc_t qfunc_;
};

} // namespace sim::linalg
