#include "cudacommon.cuh"

#include "base/memory.hpp"

namespace {

__global__ void fill_double_kernel(double *dst, size_t count, double value) {
  const size_t idx =
      static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
      static_cast<size_t>(threadIdx.x);
  if (idx < count) {
    dst[idx] = value;
  }
}

} // namespace

extern "C" {

// Memory Manager CUDA C-ABI Hooks.

int oled_sim_cuda_mem_available(void) {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess) {
    return 0;
  }
  return count > 0 ? 1 : 0;
}

int oled_sim_cuda_malloc(void **ptr, size_t bytes) {
  return (cudaMalloc(ptr, bytes) == cudaSuccess) ? 0 : -1;
}

int oled_sim_cuda_free(void *ptr) {
  const cudaError_t err = cudaFree(ptr);
  return (err == cudaSuccess || err == cudaErrorCudartUnloading) ? 0 : -1;
}

int oled_sim_cuda_malloc_host(void **ptr, size_t bytes) {
  return (cudaMallocHost(ptr, bytes) == cudaSuccess) ? 0 : -1;
}

int oled_sim_cuda_free_host(void *ptr) {
  const cudaError_t err = cudaFreeHost(ptr);
  return (err == cudaSuccess || err == cudaErrorCudartUnloading) ? 0 : -1;
}

int oled_sim_cuda_malloc_managed(void **ptr, size_t bytes) {
  return (cudaMallocManaged(ptr, bytes, cudaMemAttachGlobal) == cudaSuccess)
             ? 0
             : -1;
}

int oled_sim_cuda_fill_double(double *dst, size_t count, double value,
                              void *stream) {
  if (count == 0) {
    return 0;
  }
  if (dst == nullptr) {
    return -1;
  }
  auto st = static_cast<cudaStream_t>(stream);
  if (value == 0.0) {
    return (cudaMemsetAsync(dst, 0, count * sizeof(double), st) == cudaSuccess)
               ? 0
               : -1;
  }
  constexpr int k_threads = 256;
  const int blocks =
      static_cast<int>((count + static_cast<size_t>(k_threads) - 1U) /
                       static_cast<size_t>(k_threads));
  fill_double_kernel<<<blocks, k_threads, 0, st>>>(dst, count, value);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int oled_sim_cuda_memcpy_h2d(void *dst, const void *src, size_t bytes,
                             void *stream) {
  if (stream != nullptr) {
    return (cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice,
                            static_cast<cudaStream_t>(stream)) == cudaSuccess)
               ? 0
               : -1;
  }
  return (cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice) == cudaSuccess)
             ? 0
             : -1;
}

int oled_sim_cuda_memcpy_d2h(void *dst, const void *src, size_t bytes,
                             void *stream) {
  if (stream != nullptr) {
    return (cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost,
                            static_cast<cudaStream_t>(stream)) == cudaSuccess)
               ? 0
               : -1;
  }
  return (cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost) == cudaSuccess)
             ? 0
             : -1;
}

int oled_sim_cuda_memcpy_d2d(void *dst, const void *src, size_t bytes,
                             void *stream) {
  if (stream != nullptr) {
    return (cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice,
                            static_cast<cudaStream_t>(stream)) == cudaSuccess)
               ? 0
               : -1;
  }
  return (cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice) == cudaSuccess)
             ? 0
             : -1;
}

int oled_sim_cuda_stream_create(void **stream) {
  cudaStream_t s = nullptr;
  if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
    return -1;
  }
  *stream = static_cast<void *>(s);
  return 0;
}

int oled_sim_cuda_stream_destroy(void *stream) {
  if (stream == nullptr) {
    return 0;
  }
  const cudaError_t err = cudaStreamDestroy(static_cast<cudaStream_t>(stream));
  return (err == cudaSuccess || err == cudaErrorCudartUnloading) ? 0 : -1;
}

int oled_sim_cuda_stream_sync(void *stream) {
  if (stream == nullptr) {
    return (cudaDeviceSynchronize() == cudaSuccess) ? 0 : -1;
  }
  return (cudaStreamSynchronize(static_cast<cudaStream_t>(stream)) ==
          cudaSuccess)
             ? 0
             : -1;
}

} // extern "C"
