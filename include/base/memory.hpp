/**
 * @file memory.hpp
 * @brief  Dual host/device memory state machine and arena manager
 *        (namespace sim::base)
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <type_traits>

extern "C" {
int oled_sim_cuda_mem_available(void);
int oled_sim_cuda_malloc(void **ptr, std::size_t bytes);
int oled_sim_cuda_free(void *ptr);
int oled_sim_cuda_malloc_host(void **ptr, std::size_t bytes);
int oled_sim_cuda_free_host(void *ptr);
int oled_sim_cuda_malloc_managed(void **ptr, std::size_t bytes);
int oled_sim_cuda_fill_double(double *dst, std::size_t count, double value,
                              void *stream);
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

// Tracks host/device allocations, maintains thread-safe byte-capped reusable
// device & pinned-host staging pools with independent locks, and provides a
// non-blocking CUDA stream pool.
class memory_manager {
public:
  static memory_manager &instance() noexcept;

  static constexpr std::size_t k_alignment = 64U;
  static constexpr std::size_t k_default_max_device_pool_bytes =
      256ULL * 1024ULL * 1024ULL;
  static constexpr std::size_t k_default_max_pinned_pool_bytes =
      64ULL * 1024ULL * 1024ULL;

  [[nodiscard]] bool has_device_backend() const noexcept;

  [[nodiscard]] void *allocate_host(std::size_t bytes, bool pinned = false);
  void deallocate_host(void *ptr, std::size_t bytes,
                       bool pinned = false) noexcept;

  [[nodiscard]] void *allocate_device(std::size_t bytes);
  void deallocate_device(void *ptr, std::size_t bytes) noexcept;

  [[nodiscard]] void *allocate_managed(std::size_t bytes);
  void deallocate_managed(void *ptr, std::size_t bytes) noexcept;

  // Reusable device scratch pool with byte cap (prevents OOM on large batches).
  [[nodiscard]] void *acquire_device_scratch(std::size_t bytes,
                                             std::size_t &allocated_bytes);
  void release_device_scratch(void *ptr, std::size_t allocated_bytes) noexcept;
  void purge_device_pool() noexcept;
  void set_max_device_pool_bytes(std::size_t max_bytes) noexcept;
  [[nodiscard]] std::size_t max_device_pool_bytes() const noexcept;
  [[nodiscard]] std::size_t cached_device_pool_bytes() const noexcept;

  // Reusable pinned host staging buffer pool for coalesced GPU H2D/D2H packs.
  [[nodiscard]] void *acquire_pinned_scratch(std::size_t bytes,
                                             std::size_t &allocated_bytes);
  void release_pinned_scratch(void *ptr, std::size_t allocated_bytes) noexcept;
  void purge_pinned_pool() noexcept;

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
  void fill_device_double(double *dst_dev, std::size_t count, double value,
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

// Tracks host/device validity bitflags and pending asynchronous CUDA stream
// state, performing lazy H2D/D2H transfers and stream synchronization strictly
// on hazardous transitions (host_write, cross-stream host_read, reset).
template <typename t> class memory {
  static_assert(std::is_trivially_copyable_v<t>,
                "sim::base::memory<T> requires trivially copyable T");

public:
  static constexpr std::uint32_t k_flag_owns_host     = 1U << 0U;
  static constexpr std::uint32_t k_flag_owns_device   = 1U << 1U;
  static constexpr std::uint32_t k_flag_h_valid       = 1U << 2U;
  static constexpr std::uint32_t k_flag_d_valid       = 1U << 3U;
  static constexpr std::uint32_t k_flag_pinned        = 1U << 4U;
  static constexpr std::uint32_t k_flag_alias         = 1U << 5U;
  static constexpr std::uint32_t k_flag_async_pending = 1U << 6U;
  static constexpr std::uint32_t k_flag_managed       = 1U << 7U;

  memory() noexcept                                   = default;

  explicit memory(std::size_t count, memory_type mt = memory_type::host) {
    allocate(count, mt);
  }

  ~memory() noexcept { reset(); }

  memory(const memory &)            = delete;
  memory &operator=(const memory &) = delete;

  memory(memory &&other) noexcept
      : h_ptr_(other.h_ptr_), d_ptr_(other.d_ptr_), capacity_(other.capacity_),
        flags_(other.flags_), last_stream_(other.last_stream_) {
    other.h_ptr_       = nullptr;
    other.d_ptr_       = nullptr;
    other.capacity_    = 0;
    other.flags_       = 0;
    other.last_stream_ = nullptr;
  }

  memory &operator=(memory &&other) noexcept {
    if (this != &other) {
      reset();
      h_ptr_             = other.h_ptr_;
      d_ptr_             = other.d_ptr_;
      capacity_          = other.capacity_;
      flags_             = other.flags_;
      last_stream_       = other.last_stream_;
      other.h_ptr_       = nullptr;
      other.d_ptr_       = nullptr;
      other.capacity_    = 0;
      other.flags_       = 0;
      other.last_stream_ = nullptr;
    }
    return *this;
  }

  // Strong exception-safe allocation: allocates new backing memory BEFORE
  // releasing existing storage or updating capacity_.
  void allocate(std::size_t count, memory_type mt = memory_type::host) {
    if (count == 0) {
      reset();
      return;
    }
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(t)) {
      throw std::bad_alloc();
    }
    auto &mm               = memory_manager::instance();
    const std::size_t nbyt = count * sizeof(t);

    t *new_h               = nullptr;
    t *new_d               = nullptr;
    std::uint32_t new_flag = 0U;

    if (mt == memory_type::managed && mm.has_device_backend()) {
      void *raw = mm.allocate_managed(nbyt);
      new_h     = static_cast<t *>(raw);
      new_d     = static_cast<t *>(raw);
      new_flag  = k_flag_owns_host | k_flag_owns_device | k_flag_h_valid |
                 k_flag_d_valid | k_flag_managed;
    } else if (mt == memory_type::device && mm.has_device_backend()) {
      new_d    = static_cast<t *>(mm.allocate_device(nbyt));
      new_flag = k_flag_owns_device | k_flag_d_valid;
    } else {
      const bool pinned =
          (mt == memory_type::host_pinned) && mm.has_device_backend();
      new_h = static_cast<t *>(mm.allocate_host(nbyt, pinned));
      new_flag =
          k_flag_owns_host | k_flag_h_valid | (pinned ? k_flag_pinned : 0U);
    }

    reset();
    h_ptr_       = new_h;
    d_ptr_       = new_d;
    capacity_    = count;
    flags_       = new_flag;
    last_stream_ = nullptr;
  }

  // Non-owning zero-copy host view (e.g. wrapping NumPy/std::vector buffers).
  void wrap_host(t *external_ptr, std::size_t count) noexcept {
    reset();
    h_ptr_       = external_ptr;
    d_ptr_       = nullptr;
    capacity_    = count;
    flags_       = k_flag_alias | k_flag_h_valid;
    last_stream_ = nullptr;
  }

  void reset() noexcept {
    sync_if_pending();
    auto &mm               = memory_manager::instance();
    const std::size_t nbyt = capacity_ * sizeof(t);
    if ((flags_ & k_flag_managed) != 0U) {
      if (h_ptr_ != nullptr) {
        mm.deallocate_managed(h_ptr_, nbyt);
      }
    } else {
      if (d_ptr_ != nullptr && (flags_ & k_flag_owns_device) != 0U) {
        mm.deallocate_device(d_ptr_, nbyt);
      }
      if (h_ptr_ != nullptr && (flags_ & k_flag_owns_host) != 0U) {
        mm.deallocate_host(h_ptr_, nbyt, (flags_ & k_flag_pinned) != 0U);
      }
    }
    h_ptr_       = nullptr;
    d_ptr_       = nullptr;
    capacity_    = 0;
    flags_       = 0;
    last_stream_ = nullptr;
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
  [[nodiscard]] bool is_managed() const noexcept {
    return (flags_ & k_flag_managed) != 0U;
  }
  [[nodiscard]] bool has_async_pending() const noexcept {
    return (flags_ & k_flag_async_pending) != 0U;
  }

  // Records that an asynchronous device operation referencing this buffer was
  // queued on `stream` (nullptr => manager default_stream).
  void mark_async_pending(void *stream = nullptr) const noexcept {
    auto &mm = memory_manager::instance();
    if (!mm.has_device_backend()) {
      return;
    }
    last_stream_ = (stream != nullptr) ? stream : mm.default_stream();
    flags_ |= k_flag_async_pending;
  }

  void sync_if_pending() const noexcept {
    if ((flags_ & k_flag_async_pending) != 0U) {
      memory_manager::instance().synchronize_stream(last_stream_);
      flags_ &= ~k_flag_async_pending;
      last_stream_ = nullptr;
    }
  }



  [[nodiscard]] const t *host_read(void *stream = nullptr) const {
    if (capacity_ == 0) {
      return nullptr;
    }
    if (is_managed()) {
      sync_if_pending();
      return h_ptr_;
    }
    ensure_host_allocated();
    if (!is_host_valid() && is_device_valid() && d_ptr_ != nullptr) {
      auto &mm         = memory_manager::instance();
      void *target_str = (stream != nullptr) ? stream : mm.default_stream();
      if ((flags_ & k_flag_async_pending) != 0U && last_stream_ != nullptr &&
          target_str != last_stream_) {
        mm.synchronize_stream(last_stream_);
      }
      mm.copy_d2h(h_ptr_, d_ptr_, capacity_ * sizeof(t), target_str);
      mm.synchronize_stream(target_str);
      flags_ &= ~k_flag_async_pending;
      last_stream_ = nullptr;
      flags_ |= k_flag_h_valid;
    }
    return h_ptr_;
  }

  [[nodiscard]] t *host_write() {
    if (capacity_ == 0) {
      return nullptr;
    }
    // Prevent CPU overwrite while an asynchronous H2D DMA or managed kernel is
    // still reading/writing this buffer.
    sync_if_pending();
    if (is_managed()) {
      flags_ |= k_flag_h_valid | k_flag_d_valid;
      return h_ptr_;
    }
    ensure_host_allocated();
    flags_ |= k_flag_h_valid;
    flags_ &= ~k_flag_d_valid;
    return h_ptr_;
  }

  [[nodiscard]] t *host_read_write(void *stream = nullptr) {
    (void)host_read(stream);
    sync_if_pending();
    if (!is_managed()) {
      flags_ &= ~k_flag_d_valid;
    }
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
    if (is_managed()) {
      mark_async_pending(stream);
      return d_ptr_;
    }
    ensure_device_allocated();
    if (!is_device_valid() && is_host_valid() && h_ptr_ != nullptr) {
      void *target_str = (stream != nullptr) ? stream : mm.default_stream();
      mm.copy_h2d(d_ptr_, h_ptr_, capacity_ * sizeof(t), target_str);
      flags_ |= k_flag_d_valid;
      mark_async_pending(target_str);
    }
    return d_ptr_;
  }

  [[nodiscard]] t *device_write(void *stream = nullptr) {
    if (capacity_ == 0) {
      return nullptr;
    }
    auto &mm = memory_manager::instance();
    if (!mm.has_device_backend()) {
      return host_write();
    }
    if (is_managed()) {
      mark_async_pending(stream);
      flags_ |= k_flag_h_valid | k_flag_d_valid;
      return d_ptr_;
    }
    ensure_device_allocated();
    flags_ |= k_flag_d_valid;
    flags_ &= ~k_flag_h_valid;
    mark_async_pending(stream);
    return d_ptr_;
  }

  [[nodiscard]] t *device_read_write(void *stream = nullptr) {
    (void)device_read(stream);
    if (memory_manager::instance().has_device_backend()) {
      if (!is_managed()) {
        flags_ &= ~k_flag_h_valid;
      }
      mark_async_pending(stream);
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
      void *target_str = (stream != nullptr) ? stream : mm.default_stream();
      const t *src_dev = src.device_read(target_str);
      if (src.has_async_pending() && src.last_stream_ != nullptr &&
          src.last_stream_ != target_str) {
        src.sync_if_pending();
      }
      t *dst_dev =
          partial ? device_read_write(target_str) : device_write(target_str);
      mm.copy_d2d(dst_dev, src_dev, count * sizeof(t), target_str);
      mark_async_pending(target_str);
      src.mark_async_pending(target_str);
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
  mutable void *last_stream_   = nullptr;
};

} // namespace sim::base
