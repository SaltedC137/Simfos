#include "base/memory.hpp"

#include <atomic>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace sim::base {

namespace {

void update_peak(std::atomic<std::size_t> &peak, std::size_t current) noexcept {
  std::size_t prev = peak.load(std::memory_order_relaxed);
  while (current > prev && !peak.compare_exchange_weak(
                               prev, current, std::memory_order_relaxed)) {
  }
}

std::size_t round_up_align(std::size_t bytes, std::size_t align) noexcept {
  return ((bytes + align - 1U) / align) * align;
}

// Cache-line-isolated atomic counter eliminating false sharing across threads.
struct alignas(64) padded_counter {
  std::atomic<std::size_t> value{0};
};

std::atomic<bool> g_used_cuda_pinned{false};

} // namespace

struct memory_manager::impl {
  struct pool_block {
    void *ptr         = nullptr;
    std::size_t bytes = 0;
  };

  // Independent locks prevent contention between device scratch, pinned host
  // staging buffers, and CUDA stream acquisition/release.
  std::mutex device_pool_mutex;
  std::vector<pool_block> free_device_blocks;
  std::size_t cached_device_bytes = 0;
  std::atomic<std::size_t> max_device_pool_bytes{
      k_default_max_device_pool_bytes};

  std::mutex pinned_pool_mutex;
  std::vector<pool_block> free_pinned_blocks;
  std::size_t cached_pinned_bytes = 0;
  std::size_t max_pinned_pool_bytes{k_default_max_pinned_pool_bytes};

  std::mutex stream_pool_mutex;
  std::vector<void *> free_streams;
  void *stream = nullptr;

  padded_counter active_host_bytes;
  padded_counter peak_host_bytes;
  padded_counter active_device_bytes;
  padded_counter peak_device_bytes;
  padded_counter h2d_transfers;
  padded_counter d2h_transfers;
  padded_counter pool_hits;
  padded_counter pool_misses;
};

memory_manager &memory_manager::instance() noexcept {
  static memory_manager mgr;
  return mgr;
}

memory_manager::memory_manager() : impl_(new impl()) {}

memory_manager::~memory_manager() {
  if (impl_ != nullptr) {
    // Guard against cudaErrorCudartUnloading during static process teardown.
    if (has_device_backend()) {
      purge_device_pool();
      purge_pinned_pool();
      std::vector<void *> streams_to_destroy;
      void *def_stream = nullptr;
      {
        const std::scoped_lock lock(impl_->stream_pool_mutex);
        streams_to_destroy.swap(impl_->free_streams);
        def_stream    = impl_->stream;
        impl_->stream = nullptr;
      }
      for (void *s : streams_to_destroy) {
        if (s != nullptr) {
          oled_sim_cuda_stream_destroy(s);
        }
      }
      if (def_stream != nullptr) {
        oled_sim_cuda_stream_destroy(def_stream);
      }
    } else {
      {
        const std::scoped_lock lock(impl_->device_pool_mutex);
        impl_->free_device_blocks.clear();
        impl_->cached_device_bytes = 0;
      }
      {
        const std::scoped_lock lock(impl_->pinned_pool_mutex);
        for (const auto &blk : impl_->free_pinned_blocks) {
          deallocate_host(blk.ptr, blk.bytes, false);
        }
        impl_->free_pinned_blocks.clear();
        impl_->cached_pinned_bytes = 0;
      }
      {
        const std::scoped_lock lock(impl_->stream_pool_mutex);
        impl_->free_streams.clear();
        impl_->stream = nullptr;
      }
    }
    impl *dead = impl_;
    impl_      = nullptr;
    delete dead;
  }
}

bool memory_manager::has_device_backend() const noexcept {
  return oled_sim_cuda_mem_available() != 0;
}

void *memory_manager::allocate_host(std::size_t bytes, bool pinned) {
  if (bytes == 0) {
    return nullptr;
  }
  void *ptr = nullptr;
  if (pinned && has_device_backend()) {
    if (oled_sim_cuda_malloc_host(&ptr, bytes) != 0 || ptr == nullptr) {
      throw std::bad_alloc();
    }
    g_used_cuda_pinned.store(true, std::memory_order_relaxed);
  } else {
    const std::size_t aligned_bytes = round_up_align(bytes, k_alignment);
#if defined(_WIN32)
    ptr = _aligned_malloc(aligned_bytes, k_alignment);
#else
    if (::posix_memalign(&ptr, k_alignment, aligned_bytes) != 0) {
      ptr = nullptr;
    }
#endif
    if (ptr == nullptr) {
      throw std::bad_alloc();
    }
  }
  if (impl_ != nullptr) {
    const std::size_t active = impl_->active_host_bytes.value.fetch_add(
                                   bytes, std::memory_order_relaxed) +
                               bytes;
    update_peak(impl_->peak_host_bytes.value, active);
  }
  return ptr;
}

void memory_manager::deallocate_host(void *ptr, std::size_t bytes,
                                     bool pinned) noexcept {
  if (ptr == nullptr) {
    return;
  }
  if (pinned && has_device_backend()) {
    oled_sim_cuda_free_host(ptr);
  } else if (!pinned || !g_used_cuda_pinned.load(std::memory_order_relaxed)) {
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
  }
  if (impl_ != nullptr) {
    impl_->active_host_bytes.value.fetch_sub(bytes, std::memory_order_relaxed);
  }
}

void *memory_manager::allocate_device(std::size_t bytes) {
  if (bytes == 0) {
    return nullptr;
  }
  if (!has_device_backend()) {
    throw std::runtime_error("CUDA device backend unavailable");
  }
  void *ptr = nullptr;
  if (oled_sim_cuda_malloc(&ptr, bytes) != 0 || ptr == nullptr) {
    throw std::bad_alloc();
  }
  if (impl_ != nullptr) {
    const std::size_t active = impl_->active_device_bytes.value.fetch_add(
                                   bytes, std::memory_order_relaxed) +
                               bytes;
    update_peak(impl_->peak_device_bytes.value, active);
  }
  return ptr;
}

void memory_manager::deallocate_device(void *ptr, std::size_t bytes) noexcept {
  if (ptr == nullptr) {
    return;
  }
  if (has_device_backend()) {
    oled_sim_cuda_free(ptr);
  }
  if (impl_ != nullptr) {
    impl_->active_device_bytes.value.fetch_sub(bytes,
                                               std::memory_order_relaxed);
  }
}

void *memory_manager::allocate_managed(std::size_t bytes) {
  if (bytes == 0) {
    return nullptr;
  }
  if (!has_device_backend()) {
    return allocate_host(bytes, false);
  }
  void *ptr = nullptr;
  if (oled_sim_cuda_malloc_managed(&ptr, bytes) != 0 || ptr == nullptr) {
    throw std::bad_alloc();
  }
  if (impl_ != nullptr) {
    const std::size_t active = impl_->active_device_bytes.value.fetch_add(
                                   bytes, std::memory_order_relaxed) +
                               bytes;
    update_peak(impl_->peak_device_bytes.value, active);
  }
  return ptr;
}

void memory_manager::deallocate_managed(void *ptr, std::size_t bytes) noexcept {
  if (ptr == nullptr) {
    return;
  }
  if (has_device_backend()) {
    oled_sim_cuda_free(ptr);
    if (impl_ != nullptr) {
      impl_->active_device_bytes.value.fetch_sub(bytes,
                                                 std::memory_order_relaxed);
    }
  } else {
    deallocate_host(ptr, bytes, false);
  }
}

void *memory_manager::acquire_device_scratch(std::size_t bytes,
                                             std::size_t &allocated_bytes) {
  if (bytes == 0) {
    allocated_bytes = 0;
    return nullptr;
  }
  const std::size_t req = round_up_align(bytes, 256U);
  if (impl_ != nullptr) {
    const std::scoped_lock lock(impl_->device_pool_mutex);
    // Best-fit search within 2x requested size to limit fragmentation.
    std::size_t best_idx   = impl_->free_device_blocks.size();
    std::size_t best_bytes = ~std::size_t{0};
    for (std::size_t i = 0; i < impl_->free_device_blocks.size(); ++i) {
      const auto &blk = impl_->free_device_blocks[i];
      if (blk.bytes >= req && blk.bytes <= req * 2U && blk.bytes < best_bytes) {
        best_idx   = i;
        best_bytes = blk.bytes;
      }
    }
    if (best_idx < impl_->free_device_blocks.size()) {
      void *ptr       = impl_->free_device_blocks[best_idx].ptr;
      allocated_bytes = impl_->free_device_blocks[best_idx].bytes;
      impl_->free_device_blocks.erase(impl_->free_device_blocks.begin() +
                                      static_cast<std::ptrdiff_t>(best_idx));
      impl_->cached_device_bytes = (impl_->cached_device_bytes >= allocated_bytes)
                                       ? (impl_->cached_device_bytes -
                                          allocated_bytes)
                                       : 0U;
      impl_->pool_hits.value.fetch_add(1, std::memory_order_relaxed);
      return ptr;
    }
    impl_->pool_misses.value.fetch_add(1, std::memory_order_relaxed);
  }
  allocated_bytes = req;
  return allocate_device(req);
}

void memory_manager::release_device_scratch(
    void *ptr, std::size_t allocated_bytes) noexcept {
  if (ptr == nullptr || allocated_bytes == 0) {
    return;
  }
  if (impl_ == nullptr) {
    deallocate_device(ptr, allocated_bytes);
    return;
  }
  std::vector<impl::pool_block> to_free;
  {
    const std::scoped_lock lock(impl_->device_pool_mutex);
    const std::size_t cap =
        impl_->max_device_pool_bytes.load(std::memory_order_relaxed);
    constexpr std::size_t k_max_cached_blocks = 32U;
    if (allocated_bytes > cap) {
      to_free.push_back({ptr, allocated_bytes});
    } else {
      while (!impl_->free_device_blocks.empty() &&
             (impl_->cached_device_bytes + allocated_bytes > cap ||
              impl_->free_device_blocks.size() >= k_max_cached_blocks)) {
        const auto victim = impl_->free_device_blocks.front();
        impl_->free_device_blocks.erase(impl_->free_device_blocks.begin());
        impl_->cached_device_bytes =
            (impl_->cached_device_bytes >= victim.bytes)
                ? (impl_->cached_device_bytes - victim.bytes)
                : 0U;
        to_free.push_back(victim);
      }
      impl_->free_device_blocks.push_back({ptr, allocated_bytes});
      impl_->cached_device_bytes += allocated_bytes;
    }
  }
  for (const auto &blk : to_free) {
    deallocate_device(blk.ptr, blk.bytes);
  }
}

void memory_manager::purge_device_pool() noexcept {
  if (impl_ == nullptr) {
    return;
  }
  std::vector<impl::pool_block> to_free;
  {
    const std::scoped_lock lock(impl_->device_pool_mutex);
    to_free.swap(impl_->free_device_blocks);
    impl_->cached_device_bytes = 0;
  }
  for (const auto &blk : to_free) {
    deallocate_device(blk.ptr, blk.bytes);
  }
}

void memory_manager::set_max_device_pool_bytes(std::size_t max_bytes) noexcept {
  if (impl_ == nullptr) {
    return;
  }
  impl_->max_device_pool_bytes.store(max_bytes, std::memory_order_relaxed);
  std::vector<impl::pool_block> to_free;
  {
    const std::scoped_lock lock(impl_->device_pool_mutex);
    while (!impl_->free_device_blocks.empty() &&
           impl_->cached_device_bytes > max_bytes) {
      const auto victim = impl_->free_device_blocks.front();
      impl_->free_device_blocks.erase(impl_->free_device_blocks.begin());
      impl_->cached_device_bytes = (impl_->cached_device_bytes >= victim.bytes)
                                       ? (impl_->cached_device_bytes -
                                          victim.bytes)
                                       : 0U;
      to_free.push_back(victim);
    }
  }
  for (const auto &blk : to_free) {
    deallocate_device(blk.ptr, blk.bytes);
  }
}

std::size_t memory_manager::max_device_pool_bytes() const noexcept {
  if (impl_ == nullptr) {
    return 0U;
  }
  return impl_->max_device_pool_bytes.load(std::memory_order_relaxed);
}

std::size_t memory_manager::cached_device_pool_bytes() const noexcept {
  if (impl_ == nullptr) {
    return 0U;
  }
  const std::scoped_lock lock(impl_->device_pool_mutex);
  return impl_->cached_device_bytes;
}

void *memory_manager::acquire_pinned_scratch(std::size_t bytes,
                                             std::size_t &allocated_bytes) {
  if (bytes == 0) {
    allocated_bytes = 0;
    return nullptr;
  }
  const std::size_t req = round_up_align(bytes, 256U);
  if (impl_ != nullptr) {
    const std::scoped_lock lock(impl_->pinned_pool_mutex);
    std::size_t best_idx   = impl_->free_pinned_blocks.size();
    std::size_t best_bytes = ~std::size_t{0};
    for (std::size_t i = 0; i < impl_->free_pinned_blocks.size(); ++i) {
      const auto &blk = impl_->free_pinned_blocks[i];
      if (blk.bytes >= req && blk.bytes <= req * 2U && blk.bytes < best_bytes) {
        best_idx   = i;
        best_bytes = blk.bytes;
      }
    }
    if (best_idx < impl_->free_pinned_blocks.size()) {
      void *ptr       = impl_->free_pinned_blocks[best_idx].ptr;
      allocated_bytes = impl_->free_pinned_blocks[best_idx].bytes;
      impl_->free_pinned_blocks.erase(impl_->free_pinned_blocks.begin() +
                                      static_cast<std::ptrdiff_t>(best_idx));
      impl_->cached_pinned_bytes = (impl_->cached_pinned_bytes >= allocated_bytes)
                                       ? (impl_->cached_pinned_bytes -
                                          allocated_bytes)
                                       : 0U;
      return ptr;
    }
  }
  allocated_bytes = req;
  return allocate_host(req, has_device_backend());
}

void memory_manager::release_pinned_scratch(
    void *ptr, std::size_t allocated_bytes) noexcept {
  if (ptr == nullptr || allocated_bytes == 0) {
    return;
  }
  const bool pinned = has_device_backend();
  if (impl_ == nullptr) {
    deallocate_host(ptr, allocated_bytes, pinned);
    return;
  }
  std::vector<impl::pool_block> to_free;
  {
    const std::scoped_lock lock(impl_->pinned_pool_mutex);
    const std::size_t cap                     = impl_->max_pinned_pool_bytes;
    constexpr std::size_t k_max_cached_blocks = 32U;
    if (allocated_bytes > cap) {
      to_free.push_back({ptr, allocated_bytes});
    } else {
      while (!impl_->free_pinned_blocks.empty() &&
             (impl_->cached_pinned_bytes + allocated_bytes > cap ||
              impl_->free_pinned_blocks.size() >= k_max_cached_blocks)) {
        const auto victim = impl_->free_pinned_blocks.front();
        impl_->free_pinned_blocks.erase(impl_->free_pinned_blocks.begin());
        impl_->cached_pinned_bytes =
            (impl_->cached_pinned_bytes >= victim.bytes)
                ? (impl_->cached_pinned_bytes - victim.bytes)
                : 0U;
        to_free.push_back(victim);
      }
      impl_->free_pinned_blocks.push_back({ptr, allocated_bytes});
      impl_->cached_pinned_bytes += allocated_bytes;
    }
  }
  for (const auto &blk : to_free) {
    deallocate_host(blk.ptr, blk.bytes, pinned);
  }
}

void memory_manager::purge_pinned_pool() noexcept {
  if (impl_ == nullptr) {
    return;
  }
  std::vector<impl::pool_block> to_free;
  {
    const std::scoped_lock lock(impl_->pinned_pool_mutex);
    to_free.swap(impl_->free_pinned_blocks);
    impl_->cached_pinned_bytes = 0;
  }
  const bool pinned = has_device_backend();
  for (const auto &blk : to_free) {
    deallocate_host(blk.ptr, blk.bytes, pinned);
  }
}

void *memory_manager::default_stream() noexcept {
  if (impl_ == nullptr || !has_device_backend()) {
    return nullptr;
  }
  const std::scoped_lock lock(impl_->stream_pool_mutex);
  if (impl_->stream == nullptr) {
    void *s = nullptr;
    if (oled_sim_cuda_stream_create(&s) == 0) {
      impl_->stream = s;
    }
  }
  return impl_->stream;
}

void *memory_manager::acquire_stream() noexcept {
  if (impl_ == nullptr || !has_device_backend()) {
    return nullptr;
  }
  {
    const std::scoped_lock lock(impl_->stream_pool_mutex);
    if (!impl_->free_streams.empty()) {
      void *s = impl_->free_streams.back();
      impl_->free_streams.pop_back();
      return s;
    }
  }
  void *s = nullptr;
  if (oled_sim_cuda_stream_create(&s) == 0) {
    return s;
  }
  return nullptr;
}

void memory_manager::release_stream(void *stream) noexcept {
  if (stream == nullptr) {
    return;
  }
  if (impl_ == nullptr) {
    if (has_device_backend()) {
      oled_sim_cuda_stream_destroy(stream);
    }
    return;
  }
  bool should_destroy = false;
  {
    const std::scoped_lock lock(impl_->stream_pool_mutex);
    if (stream == impl_->stream) {
      return;
    }
    constexpr std::size_t k_max_cached_streams = 32U;
    if (impl_->free_streams.size() >= k_max_cached_streams) {
      should_destroy = true;
    } else {
      impl_->free_streams.push_back(stream);
    }
  }
  if (should_destroy && has_device_backend()) {
    oled_sim_cuda_stream_destroy(stream);
  }
}

void memory_manager::synchronize_stream(void *stream) noexcept {
  if (impl_ == nullptr || !has_device_backend()) {
    return;
  }
  void *target = stream;
  if (target == nullptr) {
    const std::scoped_lock lock(impl_->stream_pool_mutex);
    target = impl_->stream;
  }
  if (target != nullptr) {
    oled_sim_cuda_stream_sync(target);
  }
}

void memory_manager::copy_h2d(void *dst_dev, const void *src_host,
                              std::size_t bytes, void *stream) {
  if (bytes == 0) {
    return;
  }
  void *st = (stream != nullptr) ? stream : default_stream();
  if (oled_sim_cuda_memcpy_h2d(dst_dev, src_host, bytes, st) != 0) {
    throw std::runtime_error("CUDA H2D memory transfer failed");
  }
  if (impl_ != nullptr) {
    impl_->h2d_transfers.value.fetch_add(1, std::memory_order_relaxed);
  }
}

void memory_manager::copy_d2h(void *dst_host, const void *src_dev,
                              std::size_t bytes, void *stream) {
  if (bytes == 0) {
    return;
  }
  void *st = (stream != nullptr) ? stream : default_stream();
  if (oled_sim_cuda_memcpy_d2h(dst_host, src_dev, bytes, st) != 0) {
    throw std::runtime_error("CUDA D2H memory transfer failed");
  }
  if (impl_ != nullptr) {
    impl_->d2h_transfers.value.fetch_add(1, std::memory_order_relaxed);
  }
}

void memory_manager::copy_d2d(void *dst_dev, const void *src_dev,
                              std::size_t bytes, void *stream) {
  if (bytes == 0) {
    return;
  }
  void *st = (stream != nullptr) ? stream : default_stream();
  if (oled_sim_cuda_memcpy_d2d(dst_dev, src_dev, bytes, st) != 0) {
    throw std::runtime_error("CUDA D2D memory transfer failed");
  }
}

void memory_manager::fill_device_double(double *dst_dev, std::size_t count,
                                        double value, void *stream) {
  if (count == 0) {
    return;
  }
  void *st = (stream != nullptr) ? stream : default_stream();
  if (oled_sim_cuda_fill_double(dst_dev, count, value, st) != 0) {
    throw std::runtime_error("CUDA device fill failed");
  }
}

memory_stats memory_manager::stats() const noexcept {
  memory_stats st{};
  if (impl_ == nullptr) {
    return st;
  }
  st.active_host_bytes =
      impl_->active_host_bytes.value.load(std::memory_order_relaxed);
  st.peak_host_bytes =
      impl_->peak_host_bytes.value.load(std::memory_order_relaxed);
  st.active_device_bytes =
      impl_->active_device_bytes.value.load(std::memory_order_relaxed);
  st.peak_device_bytes =
      impl_->peak_device_bytes.value.load(std::memory_order_relaxed);
  st.h2d_transfers = impl_->h2d_transfers.value.load(std::memory_order_relaxed);
  st.d2h_transfers = impl_->d2h_transfers.value.load(std::memory_order_relaxed);
  st.pool_hits     = impl_->pool_hits.value.load(std::memory_order_relaxed);
  st.pool_misses   = impl_->pool_misses.value.load(std::memory_order_relaxed);
  return st;
}

void memory_manager::reset_transfer_counters() noexcept {
  if (impl_ == nullptr) {
    return;
  }
  impl_->h2d_transfers.value.store(0, std::memory_order_relaxed);
  impl_->d2h_transfers.value.store(0, std::memory_order_relaxed);
  impl_->pool_hits.value.store(0, std::memory_order_relaxed);
  impl_->pool_misses.value.store(0, std::memory_order_relaxed);
}

} // namespace sim::base

#ifndef OLED_SIM_HAS_CUDA
extern "C" {

int oled_sim_cuda_mem_available(void) { return 0; }
int oled_sim_cuda_malloc(void **, std::size_t) { return -1; }
int oled_sim_cuda_free(void *) { return -1; }
int oled_sim_cuda_malloc_host(void **, std::size_t) { return -1; }
int oled_sim_cuda_free_host(void *) { return -1; }
int oled_sim_cuda_malloc_managed(void **, std::size_t) { return -1; }
int oled_sim_cuda_fill_double(double *, std::size_t, double, void *) {
  return -1;
}
int oled_sim_cuda_memcpy_h2d(void *, const void *, std::size_t, void *) {
  return -1;
}
int oled_sim_cuda_memcpy_d2h(void *, const void *, std::size_t, void *) {
  return -1;
}
int oled_sim_cuda_memcpy_d2d(void *, const void *, std::size_t, void *) {
  return -1;
}
int oled_sim_cuda_stream_create(void **) { return -1; }
int oled_sim_cuda_stream_destroy(void *) { return -1; }
int oled_sim_cuda_stream_sync(void *) { return -1; }

} // extern "C"
#endif
