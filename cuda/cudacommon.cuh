#pragma once

#include <cmath>
#include <cstddef>
#include <cuda_runtime.h>

#if defined(__clang__) && defined(__CUDA__)
// Clang 21 IDE parsing shim for CUDA 13.2 (-nocudainc mode); invisible to nvcc.
// NOLINTNEXTLINE(readability-identifier-naming,bugprone-reserved-identifier,conflicting_types)
extern "C" unsigned __cudaPushCallConfiguration(dim3, dim3, size_t = 0,
                                                cudaStream_t = nullptr);
#endif

// Checks a CUDA runtime call, invokes local `cleanup()`, and returns `err_code`
// on failure.
#define SIM_CUDA_CHECK(call, err_code)                                         \
  do {                                                                         \
    const cudaError_t sim_cuda_err_ = (call);                                  \
    if (sim_cuda_err_ != cudaSuccess) {                                        \
      cleanup();                                                               \
      return (err_code);                                                       \
    }                                                                          \
  } while (false)

namespace sim::cuda_detail {

__device__ __forceinline__ double warp_reduce_sum(double val) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, offset);
  }
  return val;
}

} // namespace sim::cuda_detail
