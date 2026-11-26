#include "linalg/vector.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace sim::linalg {

vector::vector(std::size_t n, base::memory_type mt) : mem_(n, mt), size_(n) {
  if (n > 0 && mt != base::memory_type::device) {
    std::fill_n(mem_.host_write(), n, 0.0);
  }
}

vector::vector(std::size_t n, double init_val, base::memory_type mt)
    : mem_(n, mt), size_(n) {
  if (n > 0) {
    std::fill_n(mem_.host_write(), n, init_val);
  }
}

vector::vector(const vector &other) : size_(other.size_) {
  if (size_ > 0) {
    mem_.allocate(size_, base::memory_type::host);
    std::memcpy(mem_.host_write(), other.host_read(), size_ * sizeof(double));
  }
}

vector &vector::operator=(const vector &other) {
  if (this == &other) {
    return *this;
  }
  if (size_ != other.size_ || mem_.is_alias()) {
    mem_.allocate(other.size_, base::memory_type::host);
    size_ = other.size_;
  }
  if (size_ > 0) {
    std::memcpy(mem_.host_write(), other.host_read(), size_ * sizeof(double));
  }
  return *this;
}

void vector::resize(std::size_t n, base::memory_type mt) {
  if (n == size_ && !mem_.is_alias()) {
    return;
  }
  mem_.allocate(n, mt);
  size_ = n;
  if (n > 0 && mt != base::memory_type::device) {
    std::fill_n(mem_.host_write(), n, 0.0);
  }
}

void vector::wrap_host(double *external_ptr, std::size_t n) noexcept {
  mem_.wrap_host(external_ptr, n);
  size_ = n;
}

void vector::fill(double value) {
  if (size_ == 0) {
    return;
  }
  std::fill_n(mem_.host_write(), size_, value);
}

void vector::scale(double alpha) {
  if (size_ == 0) {
    return;
  }
  double *p = host_read_write();
  for (std::size_t i = 0; i < size_; ++i) {
    p[i] *= alpha;
  }
}

void vector::axpy(double alpha, const vector &x) {
  if (x.size_ != size_) {
    throw std::invalid_argument("sim::linalg::vector::axpy size mismatch");
  }
  if (size_ == 0 || alpha == 0.0) {
    return;
  }
  double *dst       = host_read_write();
  const double *src = x.host_read();
  for (std::size_t i = 0; i < size_; ++i) {
    dst[i] += alpha * src[i];
  }
}

void vector::assign_axpby(double alpha, const vector &x, double beta,
                          const vector &y) {
  if (x.size_ != y.size_) {
    throw std::invalid_argument(
        "sim::linalg::vector::assign_axpby size mismatch");
  }
  if (size_ != x.size_) {
    resize(x.size_);
  }
  double *dst      = host_write();
  const double *px = x.host_read();
  const double *py = y.host_read();
  for (std::size_t i = 0; i < size_; ++i) {
    dst[i] = alpha * px[i] + beta * py[i];
  }
}

double vector::dot(const vector &other) const {
  if (other.size_ != size_) {
    throw std::invalid_argument("sim::linalg::vector::dot size mismatch");
  }
  const double *a = host_read();
  const double *b = other.host_read();
  double sum      = 0.0;
  for (std::size_t i = 0; i < size_; ++i) {
    sum += a[i] * b[i];
  }
  return sum;
}

double vector::norm_l2() const {
  const double *a = host_read();
  double sum_sq   = 0.0;
  for (std::size_t i = 0; i < size_; ++i) {
    sum_sq += a[i] * a[i];
  }
  return std::sqrt(sum_sq);
}

double vector::norm_linf() const {
  const double *a = host_read();
  double m        = 0.0;
  for (std::size_t i = 0; i < size_; ++i) {
    m = std::max(m, std::abs(a[i]));
  }
  return m;
}

std::vector<double> vector::to_std_vector() const {
  std::vector<double> out(size_);
  if (size_ > 0) {
    std::memcpy(out.data(), host_read(), size_ * sizeof(double));
  }
  return out;
}

} // namespace sim::linalg
