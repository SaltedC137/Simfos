#include "linalg/operator.hpp"

#include <cstring>
#include <stdexcept>
#include <utility>

#include "base/scheduler.hpp"

namespace sim::linalg {

void linear_operator::mult_add(const vector &x, vector &y,
                               double alpha) const {
  vector tmp(height_);
  mult(x, tmp);
  y.axpy(alpha, tmp);
}

void identity_operator::mult(const vector &x, vector &y) const {
  if (x.size() != width_) {
    throw std::invalid_argument("identity_operator input size mismatch");
  }
  y.resize(height_);
  if (height_ > 0) {
    std::memcpy(y.host_write(), x.host_read(), height_ * sizeof(double));
  }
}

diagonal_operator::diagonal_operator(vector inv_diag)
    : linear_operator(inv_diag.size()), inv_diag_(std::move(inv_diag)) {}

void diagonal_operator::mult(const vector &x, vector &y) const {
  if (x.size() != width_) {
    throw std::invalid_argument("diagonal_operator input size mismatch");
  }
  y.resize(height_);
  const double *px = x.host_read();
  const double *pd = inv_diag_.host_read();
  double *py       = y.host_write();
  for (std::size_t i = 0; i < height_; ++i) {
    py[i] = pd[i] * px[i];
  }
}

qfunction_operator::qfunction_operator(std::size_t num_qpts,
                                       std::size_t comp_in,
                                       std::size_t comp_out,
                                       std::size_t qdata_stride, vector qdata,
                                       qfunc_t qfunc)
    : linear_operator(num_qpts * comp_out, num_qpts * comp_in),
      num_qpts_(num_qpts), comp_in_(comp_in), comp_out_(comp_out),
      qdata_stride_(qdata_stride), qdata_(std::move(qdata)),
      qfunc_(std::move(qfunc)) {
  if (qdata_stride_ > 0 && qdata_.size() < num_qpts_ * qdata_stride_) {
    throw std::invalid_argument("qfunction_operator qdata size too small");
  }
}

void qfunction_operator::mult(const vector &x, vector &y) const {
  if (x.size() != width_) {
    throw std::invalid_argument("qfunction_operator input size mismatch");
  }
  y.resize(height_);
  const double *px = x.host_read();
  const double *pq = (qdata_stride_ > 0) ? qdata_.host_read() : nullptr;
  double *py       = y.host_write();

  auto &sched = base::task_scheduler::instance();
  sched.parallel_for(0, num_qpts_, [&](std::size_t q) {
    const double *u_q = px + q * comp_in_;
    const double *d_q = (pq != nullptr) ? (pq + q * qdata_stride_) : nullptr;
    double *v_q       = py + q * comp_out_;
    qfunc_(q, u_q, d_q, v_q);
  });
}

} // namespace sim::linalg
