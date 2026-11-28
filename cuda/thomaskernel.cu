#include "cudacommon.cuh"

#include <vector>

#include "base/memory.hpp"
#include "linalg/blocktridiagonal.hpp"

namespace {

// 3x3 linear solve with row partial pivoting and scale-invariant relative pivot
// threshold (fixes P1-8 unpivoted adjugate and hardcoded 1e-28 cutoff).
__device__ bool solve_3x3_pivoted(const double a_in[9], const double rhs_m[9],
                                  const double rhs_v[3], bool has_upper,
                                  double out_m[9], double out_v[3]) {
  double lu[9];
  double a_max = 0.0;
  for (int k = 0; k < 9; ++k) {
    lu[k]           = a_in[k];
    const double av = fabs(lu[k]);
    if (!isfinite(av)) {
      return false;
    }
    if (av > a_max) {
      a_max = av;
    }
  }
  if (a_max == 0.0) {
    return false;
  }
  const double piv_tol = fmax(1.0e-300, 1.0e-14 * a_max);
  int piv[3]           = {0, 1, 2};

  for (int col = 0; col < 3; ++col) {
    int best       = col;
    double best_ab = fabs(lu[col * 3 + col]);
    for (int r = col + 1; r < 3; ++r) {
      const double v = fabs(lu[r * 3 + col]);
      if (v > best_ab) {
        best_ab = v;
        best    = r;
      }
    }
    if (!isfinite(best_ab) || best_ab < piv_tol) {
      return false;
    }
    if (best != col) {
      const int tp = piv[col];
      piv[col]     = piv[best];
      piv[best]    = tp;
      for (int c = 0; c < 3; ++c) {
        const double tv  = lu[col * 3 + c];
        lu[col * 3 + c]  = lu[best * 3 + c];
        lu[best * 3 + c] = tv;
      }
    }
    const double inv_d = 1.0 / lu[col * 3 + col];
    for (int r = col + 1; r < 3; ++r) {
      const double mult = lu[r * 3 + col] * inv_d;
      lu[r * 3 + col]   = mult;
      for (int c = col + 1; c < 3; ++c) {
        lu[r * 3 + c] -= mult * lu[col * 3 + c];
      }
    }
  }

  auto apply_lu = [&](const double b[3], double x[3]) {
    double y[3];
    y[0] = b[piv[0]];
    y[1] = b[piv[1]] - lu[3] * y[0];
    y[2] = b[piv[2]] - lu[6] * y[0] - lu[7] * y[1];
    x[2] = y[2] / lu[8];
    x[1] = (y[1] - lu[5] * x[2]) / lu[4];
    x[0] = (y[0] - lu[1] * x[1] - lu[2] * x[2]) / lu[0];
  };

  apply_lu(rhs_v, out_v);
  if (!isfinite(out_v[0]) || !isfinite(out_v[1]) || !isfinite(out_v[2])) {
    return false;
  }

  if (has_upper) {
    for (int col = 0; col < 3; ++col) {
      const double bc[3] = {rhs_m[0 * 3 + col], rhs_m[1 * 3 + col],
                            rhs_m[2 * 3 + col]};
      double xc[3];
      apply_lu(bc, xc);
      if (!isfinite(xc[0]) || !isfinite(xc[1]) || !isfinite(xc[2])) {
        return false;
      }
      out_m[0 * 3 + col] = xc[0];
      out_m[1 * 3 + col] = xc[1];
      out_m[2 * 3 + col] = xc[2];
    }
  }
  return true;
}

// Non-destructive row equilibration matching CPU blocktridiagonal.cpp:
// normalizes each of the 3 rows by its infinity norm across [lower, diag,
// upper] so depleted-layer equations (~1e-40 row scale) stay O(1) for
// solve_3x3_pivoted, while near-zero (< 1e-280) rows become identity / rhs 0.
__device__ bool equilibrate_block_row(int cell, int n_cells, double lo[9],
                                      double di[9], double up[9],
                                      double rv[3]) {
  for (int r = 0; r < 3; ++r) {
    double row_norm = 0.0;
    for (int c = 0; c < 3; ++c) {
      const double vd = fabs(di[r * 3 + c]);
      if (!isfinite(vd)) {
        return false;
      }
      if (vd > row_norm) {
        row_norm = vd;
      }
      if (cell > 0) {
        const double vl = fabs(lo[r * 3 + c]);
        if (!isfinite(vl)) {
          return false;
        }
        if (vl > row_norm) {
          row_norm = vl;
        }
      }
      if (cell + 1 < n_cells) {
        const double vu = fabs(up[r * 3 + c]);
        if (!isfinite(vu)) {
          return false;
        }
        if (vu > row_norm) {
          row_norm = vu;
        }
      }
    }
    if (!isfinite(rv[r])) {
      return false;
    }
    if (row_norm < 1.0e-280) {
      for (int c = 0; c < 3; ++c) {
        if (cell > 0) {
          lo[r * 3 + c] = 0.0;
        }
        di[r * 3 + c] = 0.0;
        if (cell + 1 < n_cells) {
          up[r * 3 + c] = 0.0;
        }
      }
      di[r * 3 + r] = 1.0;
      rv[r]         = 0.0;
    } else {
      const double inv = 1.0 / row_norm;
      for (int c = 0; c < 3; ++c) {
        if (cell > 0) {
          lo[r * 3 + c] *= inv;
        }
        di[r * 3 + c] *= inv;
        if (cell + 1 < n_cells) {
          up[r * 3 + c] *= inv;
        }
      }
      rv[r] *= inv;
    }
  }
  return true;
}

// Coalesced SoA Batched 3x3 Block-Thomas kernel (P1-8):
//   M layout: [cell][9][batch]  -> stride-1 across adjacent threads in a warp!
//   V layout: [cell][3][batch]  -> stride-1 across adjacent threads in a warp!
//   status_out: [batch] (0 = OK, non-zero = singular/non-finite)
__global__ void batch_block_thomas_soa_kernel(
    int batch_size, int n_cells, const double *lower_soa,
    const double *diag_soa, const double *upper_soa, const double *rhs_soa,
    double *cp_soa, double *dp_soa, double *sol_soa, int *status_out) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= batch_size) {
    return;
  }

  const size_t batch_cnt = static_cast<size_t>(batch_size);
  auto load_m            = [&](const double *arr, int cell, double out[9]) {
    const size_t base =
        static_cast<size_t>(cell) * 9U * batch_cnt + static_cast<size_t>(b);
    for (int k = 0; k < 9; ++k) {
      out[k] = arr[base + static_cast<size_t>(k) * batch_cnt];
    }
  };
  auto store_m = [&](double *arr, int cell, const double in[9]) {
    const size_t base =
        static_cast<size_t>(cell) * 9U * batch_cnt + static_cast<size_t>(b);
    for (int k = 0; k < 9; ++k) {
      arr[base + static_cast<size_t>(k) * batch_cnt] = in[k];
    }
  };
  auto load_v = [&](const double *arr, int cell, double out[3]) {
    const size_t base =
        static_cast<size_t>(cell) * 3U * batch_cnt + static_cast<size_t>(b);
    for (int k = 0; k < 3; ++k) {
      out[k] = arr[base + static_cast<size_t>(k) * batch_cnt];
    }
  };
  auto store_v = [&](double *arr, int cell, const double in[3]) {
    const size_t base =
        static_cast<size_t>(cell) * 3U * batch_cnt + static_cast<size_t>(b);
    for (int k = 0; k < 3; ++k) {
      arr[base + static_cast<size_t>(k) * batch_cnt] = in[k];
    }
  };

  double di[9], up[9], lo[9], rv[3], cp_prev[9], dp_prev[3];
  double cp_cur[9], dp_cur[3];

  load_m(diag_soa, 0, di);
  load_m(upper_soa, 0, up);
  load_v(rhs_soa, 0, rv);

  if (!equilibrate_block_row(0, n_cells, lo, di, up, rv) ||
      !solve_3x3_pivoted(di, up, rv, n_cells > 1, cp_cur, dp_cur)) {
    status_out[b] = -1;
    return;
  }
  store_m(cp_soa, 0, cp_cur);
  store_v(dp_soa, 0, dp_cur);

  for (int i = 1; i < n_cells; ++i) {
    load_m(lower_soa, i, lo);
    load_m(diag_soa, i, di);
    load_m(upper_soa, i, up);
    load_v(rhs_soa, i, rv);
    if (!equilibrate_block_row(i, n_cells, lo, di, up, rv)) {
      status_out[b] = -(i + 1);
      return;
    }
    for (int k = 0; k < 9; ++k) {
      cp_prev[k] = cp_cur[k];
    }
    for (int k = 0; k < 3; ++k) {
      dp_prev[k] = dp_cur[k];
    }

    double piv[9];
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        piv[r * 3 + c] = di[r * 3 + c] - (lo[r * 3 + 0] * cp_prev[0 * 3 + c] +
                                          lo[r * 3 + 1] * cp_prev[1 * 3 + c] +
                                          lo[r * 3 + 2] * cp_prev[2 * 3 + c]);
      }
      rv[r] -= (lo[r * 3 + 0] * dp_prev[0] + lo[r * 3 + 1] * dp_prev[1] +
                lo[r * 3 + 2] * dp_prev[2]);
    }
    if (!solve_3x3_pivoted(piv, up, rv, i + 1 < n_cells, cp_cur, dp_cur)) {
      status_out[b] = -(i + 1);
      return;
    }
    store_m(cp_soa, i, cp_cur);
    store_v(dp_soa, i, dp_cur);
  }

  double x_next[3] = {dp_cur[0], dp_cur[1], dp_cur[2]};
  store_v(sol_soa, n_cells - 1, x_next);

  for (int i = n_cells - 2; i >= 0; --i) {
    load_m(cp_soa, i, cp_cur);
    load_v(dp_soa, i, dp_cur);
    double x_cur[3];
    for (int r = 0; r < 3; ++r) {
      x_cur[r] = dp_cur[r] - (cp_cur[r * 3 + 0] * x_next[0] +
                              cp_cur[r * 3 + 1] * x_next[1] +
                              cp_cur[r * 3 + 2] * x_next[2]);
    }
    store_v(sol_soa, i, x_cur);
    x_next[0] = x_cur[0];
    x_next[1] = x_cur[1];
    x_next[2] = x_cur[2];
  }
  status_out[b] = 0;
}

} // namespace

extern "C" {

// Coalesced SoA Batched 3x3 Block-Thomas GPU Entry.

int oled_sim_cuda_batch_block_thomas_soa(int batch_size, int n_cells,
                                         const double *lower_soa,
                                         const double *diag_soa,
                                         const double *upper_soa,
                                         const double *rhs_soa, double *sol_soa,
                                         int *status_out) {
  if (batch_size <= 0 || n_cells <= 0 || !lower_soa || !diag_soa ||
      !upper_soa || !rhs_soa || !sol_soa) {
    return -1;
  }

  std::vector<int> local_status;
  if (status_out == nullptr) {
    local_status.assign(static_cast<size_t>(batch_size), 0);
  }
  int *host_stat = (status_out != nullptr) ? status_out : local_status.data();

  auto &mm       = sim::base::memory_manager::instance();
  void *pooled_stream   = mm.acquire_stream();
  const bool own_stream = (pooled_stream != nullptr);
  auto stream           = static_cast<cudaStream_t>(own_stream ? pooled_stream
                                                               : mm.default_stream());
  const size_t tb =
      static_cast<size_t>(batch_size) * static_cast<size_t>(n_cells);
  const size_t me    = tb * 9U;
  const size_t ve    = tb * 3U;
  const size_t mb    = me * sizeof(double);
  const size_t vb    = ve * sizeof(double);
  const size_t sb    = static_cast<size_t>(batch_size) * sizeof(int);
  const size_t tot   = (4U * me + 3U * ve) * sizeof(double) + sb + 64U;

  size_t alloc_bytes = 0;
  char *d_arena      = nullptr;
  try {
    d_arena = static_cast<char *>(mm.acquire_device_scratch(tot, alloc_bytes));
  } catch (...) {
    if (own_stream && pooled_stream != nullptr) {
      mm.release_stream(pooled_stream);
    }
    return -2;
  }
  bool stream_synced = false;
  auto cleanup       = [&]() {
    bool safe_to_pool = stream_synced;
    if (!stream_synced && d_arena != nullptr) {
      const cudaError_t sync_err = (stream != nullptr)
                                             ? cudaStreamSynchronize(stream)
                                             : cudaDeviceSynchronize();
      safe_to_pool               = (sync_err == cudaSuccess);
    }
    if (d_arena != nullptr) {
      if (safe_to_pool) {
        mm.release_device_scratch(d_arena, alloc_bytes);
      } else {
        mm.deallocate_device(d_arena, alloc_bytes);
      }
      d_arena = nullptr;
    }
    if (own_stream && pooled_stream != nullptr) {
      if (safe_to_pool) {
        mm.release_stream(pooled_stream);
      } else {
        oled_sim_cuda_stream_destroy(pooled_stream);
      }
      pooled_stream = nullptr;
    }
  };

  auto *d_base  = reinterpret_cast<double *>(d_arena);
  double *d_lo  = d_base;
  double *d_di  = d_lo + me;
  double *d_up  = d_di + me;
  double *d_cp  = d_up + me;
  double *d_rhs = d_cp + me;
  double *d_dp  = d_rhs + ve;
  double *d_sol = d_dp + ve;
  int *d_stat   = reinterpret_cast<int *>(d_sol + ve);

  SIM_CUDA_CHECK(
      cudaMemcpyAsync(d_lo, lower_soa, mb, cudaMemcpyHostToDevice, stream), -2);
  SIM_CUDA_CHECK(
      cudaMemcpyAsync(d_di, diag_soa, mb, cudaMemcpyHostToDevice, stream), -2);
  SIM_CUDA_CHECK(
      cudaMemcpyAsync(d_up, upper_soa, mb, cudaMemcpyHostToDevice, stream), -2);
  SIM_CUDA_CHECK(
      cudaMemcpyAsync(d_rhs, rhs_soa, vb, cudaMemcpyHostToDevice, stream), -2);
  SIM_CUDA_CHECK(cudaMemsetAsync(d_stat, 0, sb, stream), -2);

  const int threads = 128;
  const int blocks  = (batch_size + threads - 1) / threads;
  batch_block_thomas_soa_kernel<<<blocks, threads, 0, stream>>>(
      batch_size, n_cells, d_lo, d_di, d_up, d_rhs, d_cp, d_dp, d_sol, d_stat);
  SIM_CUDA_CHECK(cudaGetLastError(), -3);

  SIM_CUDA_CHECK(
      cudaMemcpyAsync(host_stat, d_stat, sb, cudaMemcpyDeviceToHost, stream),
      -3);
  SIM_CUDA_CHECK(
      cudaMemcpyAsync(sol_soa, d_sol, vb, cudaMemcpyDeviceToHost, stream), -3);
  if (cudaStreamSynchronize(stream) != cudaSuccess) {
    if (d_arena != nullptr) {
      mm.deallocate_device(d_arena, alloc_bytes);
      d_arena = nullptr;
    }
    if (own_stream && pooled_stream != nullptr) {
      oled_sim_cuda_stream_destroy(pooled_stream);
      pooled_stream = nullptr;
    }
    return -3;
  }
  stream_synced = true;

  int any_err   = 0;
  for (int b = 0; b < batch_size; ++b) {
    if (host_stat[b] != 0) {
      any_err = -4;
      break;
    }
  }
  cleanup();
  return any_err;
}

// Legacy AoS compatibility wrapper transposing to coalesced SoA on host.
int oled_sim_cuda_batch_block_thomas(int batch_size, int n_cells,
                                     const double *lower_3x3,
                                     const double *diag_3x3,
                                     const double *upper_3x3,
                                     const double *rhs_3, double *sol_3) {
  if (batch_size <= 0 || n_cells <= 0 || !lower_3x3 || !diag_3x3 ||
      !upper_3x3 || !rhs_3 || !sol_3) {
    return -1;
  }
  const size_t batch_cnt = static_cast<size_t>(batch_size);
  const size_t cell_cnt  = static_cast<size_t>(n_cells);
  std::vector<double> lo_soa(cell_cnt * 9U * batch_cnt);
  std::vector<double> di_soa(cell_cnt * 9U * batch_cnt);
  std::vector<double> up_soa(cell_cnt * 9U * batch_cnt);
  std::vector<double> rh_soa(cell_cnt * 3U * batch_cnt);
  std::vector<double> so_soa(cell_cnt * 3U * batch_cnt);

  for (size_t b_idx = 0; b_idx < batch_cnt; ++b_idx) {
    for (size_t i = 0; i < cell_cnt; ++i) {
      const size_t mo_aos = (b_idx * cell_cnt + i) * 9U;
      const size_t vo_aos = (b_idx * cell_cnt + i) * 3U;
      for (size_t k = 0; k < 9U; ++k) {
        const size_t dst = (i * 9U + k) * batch_cnt + b_idx;
        lo_soa[dst]      = lower_3x3[mo_aos + k];
        di_soa[dst]      = diag_3x3[mo_aos + k];
        up_soa[dst]      = upper_3x3[mo_aos + k];
      }
      for (size_t k = 0; k < 3U; ++k) {
        rh_soa[(i * 3U + k) * batch_cnt + b_idx] = rhs_3[vo_aos + k];
      }
    }
  }

  const int rc = oled_sim_cuda_batch_block_thomas_soa(
      batch_size, n_cells, lo_soa.data(), di_soa.data(), up_soa.data(),
      rh_soa.data(), so_soa.data(), nullptr);
  if (rc != 0) {
    return rc;
  }

  for (size_t b_idx = 0; b_idx < batch_cnt; ++b_idx) {
    for (size_t i = 0; i < cell_cnt; ++i) {
      const size_t vo_aos = (b_idx * cell_cnt + i) * 3U;
      for (size_t k = 0; k < 3U; ++k) {
        sol_3[vo_aos + k] = so_soa[(i * 3U + k) * batch_cnt + b_idx];
      }
    }
  }
  return 0;
}

} // extern "C"
