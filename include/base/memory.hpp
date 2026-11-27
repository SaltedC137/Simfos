/**
 * @file memory.hpp
 * @brief MFEM-inspired dual host/device memory state machine and arena manager
 *        (namespace sim::base)
 */
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <utility>

extern "C" {
int oled_sim_cuda_mem_available(void);
int oled_sim_cuda_malloc(void **ptr, std::size_t bytes);
int oled_sim_cuda_free(void *ptr);
int oled_sim_cuda_malloc_host(void **ptr, std::size_t bytes);
int oled_sim_cuda_free_host(void *ptr);
int oled_sim_cuda_memcpy_h2d(void *dst, const void *src, std::size_t bytes,
                             void *stream);
int oled_sim_cuda_memcpy_d2h(void *dst, const void *src, std::size_t bytes,
                             void *stream);
int oled_sim_cuda_memcpy_d2d(void *dst, const void *src, std::size_t bytes,
                             void *stream);
int oled_sim_cuda_stream_create(void **stream);
int oled_sim_cuda_stream_destroy(void *stream);
int oled_sim_cuda_stream_sync(void *stream);
}

namespace sim::base {

enum class memory_type : std::uint8_t {
  host        = 0,
  host_pinned = 1,
  device      = 2,
  managed     = 3
};

enum class memory_class : std::uint8_t { host = 0, device = 1 };

struct memory_stats {
  std::size_t active_host_bytes   = 0;
  std::size_t peak_host_bytes     = 0;
  std::size_t active_device_bytes = 0;
  std::size_t peak_device_bytes   = 0;
  std::size_t h2d_transfers       = 0;
  std::size_t d2h_transfers       = 0;
  std::size_t pool_hits           = 0;
  std::size_t pool_misses         = 0;
};

// Central memory manager inspired by MFEM's MemoryManager.
// Tracks host/device allocations, maintains a thread-safe reusable device
// scratch pool, and provides a managed non-blocking CUDA stream.
class memory_manager {
public:
  static memory_manager &instance() noexcept;

  static constexpr std::size_t k_alignment = 64U;

  [[nodiscard]] bool has_device_backend() const noexcept;

  [[nodiscard]] void *allocate_host(std::size_t bytes, bool pinned = false);
  void deallocate_host(void *ptr, std::size_t bytes,
                       bool pinned = false) noexcept;

  [[nodiscard]] void *allocate_device(std::size_t bytes);
  void deallocate_device(void *ptr, std::size_t bytes) noexcept;

  // Reusable device scratch pool (avoids per-kernel cudaMalloc/cudaFree).
  [[nodiscard]] void *acquire_device_scratch(std::size_t bytes,
                                             std::size_t &allocated_bytes);
  void release_device_scratch(void *ptr, std::size_t allocated_bytes) noexcept;
  void purge_device_pool() noexcept;

  // Non-blocking stream handle (returns nullptr in CPU-only builds).
  [[nodiscard]] void *default_stream() noexcept;
  // Thread-safe reusable non-blocking stream pool for concurrent GPU calls.
  [[nodiscard]] void *acquire_stream() noexcept;
  void release_stream(void *stream) noexcept;
  void synchronize_stream(void *stream = nullptr) noexcept;

  void copy_h2d(void *dst_dev, const void *src_host, std::size_t bytes,
                void *stream = nullptr);
  void copy_d2h(void *dst_host, const void *src_dev, std::size_t bytes,
                void *stream = nullptr);
  void copy_d2d(void *dst_dev, const void *src_dev, std::size_t bytes,
                void *stream = nullptr);

  [[nodiscard]] memory_stats stats() const noexcept;
  void reset_transfer_counters() noexcept;

  memory_manager(const memory_manager &)            = delete;
  memory_manager &operator=(const memory_manager &) = delete;

private:
  memory_manager();
  ~memory_manager();

  struct impl;
  impl *impl_ = nullptr;
};

// MFEM-style dual host/device memory state machine for trivially copyable T.
// Tracks host/device validity bitflags and performs lazy, minimal H2D/D2H
// synchronization strictly on state transitions.
template <typename t> class memory {
  static_assert(std::is_trivially_copyable_v<t>,
                "sim::base::memory<T> requires trivially copyable T");

public:
  static constexpr std::uint32_t k_flag_owns_host   = 1U << 0U;
  static constexpr std::uint32_t k_flag_owns_device = 1U << 1U;
  static constexpr std::uint32_t k_flag_h_valid     = 1U << 2U;
  static constexpr std::uint32_t k_flag_d_valid     = 1U << 3U;
  static constexpr std::uint32_t k_flag_pinned      = 1U << 4U;
  static constexpr std::uint32_t k_flag_alias       = 1U << 5U;

  memory() noexcept                                 = default;

  explicit memory(std::size_t count, memory_type mt = memory_type::host) {
    allocate(count, mt);
  }

  ~memory() noexcept { reset(); }

  memory(const memory &)            = delete;
  memory &operator=(const memory &) = delete;

  memory(memory &&other) noexcept
      : h_ptr_(other.h_ptr_), d_ptr_(other.d_ptr_), capacity_(other.capacity_),
        flags_(other.flags_) {
    other.h_ptr_    = nullptr;
    other.d_ptr_    = nullptr;
    other.capacity_ = 0;
    other.flags_    = 0;
  }

  memory &operator=(memory &&other) noexcept {
    if (this != &other) {
      reset();
      h_ptr_          = other.h_ptr_;
      d_ptr_          = other.d_ptr_;
      capacity_       = other.capacity_;
      flags_          = other.flags_;
      other.h_ptr_    = nullptr;
      other.d_ptr_    = nullptr;
      other.capacity_ = 0;
      other.flags_    = 0;
    }
    return *this;
  }

  void allocate(std::size_t count, memory_type mt = memory_type::host) {
    reset();
    if (count == 0) {
      return;
    }
    auto &mm               = memory_manager::instance();
    const std::size_t nbyt = count * sizeof(t);
    capacity_              = count;

    if (mt == memory_type::device && mm.has_device_backend()) {
      d_ptr_ = static_cast<t *>(mm.allocate_device(nbyt));
      flags_ = k_flag_owns_device | k_flag_d_valid;
    } else {
      const bool pinned =
          (mt == memory_type::host_pinned) && mm.has_device_backend();
      h_ptr_ = static_cast<t *>(mm.allocate_host(nbyt, pinned));
      flags_ =
          k_flag_owns_host | k_flag_h_valid | (pinned ? k_flag_pinned : 0U);
    }
  }

  // Non-owning zero-copy host view (e.g. wrapping NumPy/std::vector buffers).
  void wrap_host(t *external_ptr, std::size_t count) noexcept {
    reset();
    h_ptr_    = external_ptr;
    d_ptr_    = nullptr;
    capacity_ = count;
    flags_    = k_flag_alias | k_flag_h_valid;
  }

  void reset() noexcept {
    auto &mm               = memory_manager::instance();
    const std::size_t nbyt = capacity_ * sizeof(t);
    if (d_ptr_ != nullptr && (flags_ & k_flag_owns_device) != 0U) {
      mm.deallocate_device(d_ptr_, nbyt);
    }
    if (h_ptr_ != nullptr && (flags_ & k_flag_owns_host) != 0U) {
      mm.deallocate_host(h_ptr_, nbyt, (flags_ & k_flag_pinned) != 0U);
    }
    h_ptr_    = nullptr;
    d_ptr_    = nullptr;
    capacity_ = 0;
    flags_    = 0;
  }

  [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }
  [[nodiscard]] bool empty() const noexcept { return capacity_ == 0; }
  [[nodiscard]] bool is_host_valid() const noexcept {
    return (flags_ & k_flag_h_valid) != 0U;
  }
  [[nodiscard]] bool is_device_valid() const noexcept {
    return (flags_ & k_flag_d_valid) != 0U;
  }
  [[nodiscard]] bool is_alias() const noexcept {
    return (flags_ & k_flag_alias) != 0U;
  }

  // ---- MFEM State-Machine Accessors ----

  [[nodiscard]] const t *host_read(void *stream = nullptr) const {
    if (capacity_ == 0) {
      return nullptr;
    }
    ensure_host_allocated();
    if (!is_host_valid() && is_device_valid() && d_ptr_ != nullptr) {
      auto &mm = memory_manager::instance();
      mm.copy_d2h(h_ptr_, d_ptr_, capacity_ * sizeof(t), stream);
      mm.synchronize_stream(stream);
      flags_ |= k_flag_h_valid;
    }
    return h_ptr_;
  }

  [[nodiscard]] t *host_write() {
    if (capacity_ == 0) {
      return nullptr;
    }
    ensure_host_allocated();
    flags_ |= k_flag_h_valid;
    flags_ &= ~k_flag_d_valid;
    return h_ptr_;
  }

  [[nodiscard]] t *host_read_write(void *stream = nullptr) {
    (void)host_read(stream);
    flags_ &= ~k_flag_d_valid;
    return h_ptr_;
  }

  [[nodiscard]] const t *device_read(void *stream = nullptr) const {
    if (capacity_ == 0) {
      return nullptr;
    }
    auto &mm = memory_manager::instance();
    if (!mm.has_device_backend()) {
      return host_read(stream);
    }
    ensure_device_allocated();
    if (!is_device_valid() && is_host_valid() && h_ptr_ != nullptr) {
      mm.copy_h2d(d_ptr_, h_ptr_, capacity_ * sizeof(t), stream);
      flags_ |= k_flag_d_valid;
    }
    return d_ptr_;
  }

  [[nodiscard]] t *device_write() {
    if (capacity_ == 0) {
      return nullptr;
    }
    auto &mm = memory_manager::instance();
    if (!mm.has_device_backend()) {
      return host_write();
    }
    ensure_device_allocated();
    flags_ |= k_flag_d_valid;
    flags_ &= ~k_flag_h_valid;
    return d_ptr_;
  }

  [[nodiscard]] t *device_read_write(void *stream = nullptr) {
    (void)device_read(stream);
    if (memory_manager::instance().has_device_backend()) {
      flags_ &= ~k_flag_h_valid;
      return d_ptr_;
    }
    flags_ &= ~k_flag_d_valid;
    return h_ptr_;
  }

  void copy_from(const memory<t> &src, std::size_t count,
                 void *stream = nullptr) {
    if (count > capacity_ || count > src.capacity_) {
      throw std::out_of_range(
          "sim::base::memory::copy_from count exceeds size");
    }
    if (count == 0 || &src == this) {
      return;
    }
    const bool partial = (count < capacity_);
    auto &mm           = memory_manager::instance();
    if (mm.has_device_backend() && src.is_device_valid() && d_ptr_ != nullptr) {
      const t *src_dev = src.device_read(stream);
      t *dst_dev       = partial ? device_read_write(stream) : device_write();
      mm.copy_d2d(dst_dev, src_dev, count * sizeof(t), stream);
    } else {
      const t *src_host = src.host_read(stream);
      t *dst_host       = partial ? host_read_write(stream) : host_write();
      std::memmove(dst_host, src_host, count * sizeof(t));
    }
  }

private:
  void ensure_host_allocated() const {
    if (h_ptr_ == nullptr && capacity_ > 0) {
      h_ptr_ = static_cast<t *>(memory_manager::instance().allocate_host(
          capacity_ * sizeof(t), false));
      flags_ |= k_flag_owns_host;
    }
  }

  void ensure_device_allocated() const {
    if (d_ptr_ == nullptr && capacity_ > 0) {
      d_ptr_ = static_cast<t *>(
          memory_manager::instance().allocate_device(capacity_ * sizeof(t)));
      flags_ |= k_flag_owns_device;
    }
  }

  mutable t *h_ptr_            = nullptr;
  mutable t *d_ptr_            = nullptr;
  std::size_t capacity_        = 0;
  mutable std::uint32_t flags_ = 0;
};

} // namespace sim::base
