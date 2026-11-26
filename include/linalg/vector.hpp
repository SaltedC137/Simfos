/**
 * @file vector.hpp
 * @brief MFEM-style dual host/device algebra vector backed by base::memory
 *        (namespace sim::linalg)
 */
#pragma once

#include <cstddef>
#include <vector>

#include "base/memory.hpp"

namespace sim::linalg {

class vector {
public:
  vector() noexcept = default;
  explicit vector(std::size_t n,
                  base::memory_type mt = base::memory_type::host);
  vector(std::size_t n, double init_val,
         base::memory_type mt = base::memory_type::host);
  vector(const vector &other);
  vector &operator=(const vector &other);
  vector(vector &&other) noexcept            = default;
  vector &operator=(vector &&other) noexcept = default;
  ~vector() noexcept                         = default;

  void resize(std::size_t n, base::memory_type mt = base::memory_type::host);
  void wrap_host(double *external_ptr, std::size_t n) noexcept;
  void fill(double value);
  void zero() { fill(0.0); }

  [[nodiscard]] std::size_t size() const noexcept { return size_; }
  [[nodiscard]] bool empty() const noexcept { return size_ == 0; }

  // MFEM host/device state-machine accessors.
  [[nodiscard]] const double *host_read() const { return mem_.host_read(); }
  [[nodiscard]] double *host_write() { return mem_.host_write(); }
  [[nodiscard]] double *host_read_write() { return mem_.host_read_write(); }
  [[nodiscard]] const double *device_read(void *stream = nullptr) const {
    return mem_.device_read(stream);
  }
  [[nodiscard]] double *device_write() { return mem_.device_write(); }
  [[nodiscard]] double *device_read_write(void *stream = nullptr) {
    return mem_.device_read_write(stream);
  }
  [[nodiscard]] const base::memory<double> &mem() const noexcept {
    return mem_;
  }

  double &operator[](std::size_t i) { return host_read_write()[i]; }
  const double &operator[](std::size_t i) const { return host_read()[i]; }

  // Level-1 BLAS operations.
  void scale(double alpha);
  void axpy(double alpha, const vector &x); // this += alpha * x
  void assign_axpby(double alpha, const vector &x, double beta,
                    const vector &y); // this = alpha*x + beta*y

  [[nodiscard]] double dot(const vector &other) const;
  [[nodiscard]] double norm_l2() const;
  [[nodiscard]] double norm_linf() const;
  [[nodiscard]] std::vector<double> to_std_vector() const;

private:
  base::memory<double> mem_;
  std::size_t size_ = 0;
};

} // namespace sim::linalg
