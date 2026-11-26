#include <cuComplex.h>
#include <cuda_runtime.h>
#include <math.h>

#include "solver/simulator.hpp"

namespace {

constexpr int k_max_opt_layers = 32;

__device__ inline cuDoubleComplex c_add(cuDoubleComplex a, cuDoubleComplex b) {
  return cuCadd(a, b);
}
__device__ inline cuDoubleComplex c_sub(cuDoubleComplex a, cuDoubleComplex b) {
  return cuCsub(a, b);
}
__device__ inline cuDoubleComplex c_mul(cuDoubleComplex a, cuDoubleComplex b) {
  return cuCmul(a, b);
}
__device__ inline cuDoubleComplex c_div(cuDoubleComplex a, cuDoubleComplex b) {
  return cuCdiv(a, b);
}
__device__ inline double c_norm(cuDoubleComplex z) {
  return cuCreal(z) * cuCreal(z) + cuCimag(z) * cuCimag(z);
}

__device__ inline cuDoubleComplex c_exp_i(cuDoubleComplex z) {
  const double mag = exp(-cuCimag(z));
  return make_cuDoubleComplex(mag * cos(cuCreal(z)), mag * sin(cuCreal(z)));
}

__device__ inline cuDoubleComplex c_sqrt_pos_imag(cuDoubleComplex z) {
  const double r      = hypot(cuCreal(z), cuCimag(z));
  const double re     = sqrt(0.5 * fmax(0.0, r + cuCreal(z)));
  const double im     = sqrt(0.5 * fmax(0.0, r - cuCreal(z)));
  const double s_im   = (cuCimag(z) < 0.0) ? -im : im;
  cuDoubleComplex out = make_cuDoubleComplex(re, s_im);
  if (cuCimag(out) < 0.0 || (cuCimag(out) == 0.0 && cuCreal(out) < 0.0)) {
    out = make_cuDoubleComplex(-cuCreal(out), -cuCimag(out));
  }
  return out;
}

__device__ void cuda_half_stack(int num_layers, const double *thick,
                                const double *n_re, const double *k_im,
                                int emit_idx, int step, double lambda_nm,
                                double u, bool is_tm, cuDoubleComplex &r_cum,
                                cuDoubleComplex &t_cum) {
  const double k0 = 6.2831853071795864769 / lambda_nm;
  const int end   = (step < 0) ? 0 : (num_layers - 1);
  r_cum           = make_cuDoubleComplex(0.0, 0.0);
  t_cum           = make_cuDoubleComplex(1.0, 0.0);

  int curr        = end - step;
  while (curr != emit_idx - step) {
    const int next           = curr + step;
    const cuDoubleComplex nc = make_cuDoubleComplex(n_re[curr], k_im[curr]);
    const cuDoubleComplex nn = make_cuDoubleComplex(n_re[next], k_im[next]);
    const cuDoubleComplex kzc =
        c_sqrt_pos_imag(c_sub(c_mul(nc, nc), make_cuDoubleComplex(u * u, 0.0)));
    const cuDoubleComplex kzn =
        c_sqrt_pos_imag(c_sub(c_mul(nn, nn), make_cuDoubleComplex(u * u, 0.0)));

    cuDoubleComplex r_if, t_if;
    if (!is_tm) {
      const cuDoubleComplex den = c_add(kzc, kzn);
      r_if                      = c_div(c_sub(kzc, kzn), den);
      t_if = c_div(make_cuDoubleComplex(2.0 * cuCreal(kzc), 2.0 * cuCimag(kzc)),
                   den);
    } else {
      const cuDoubleComplex nc2 = c_mul(nc, nc);
      const cuDoubleComplex nn2 = c_mul(nn, nn);
      const cuDoubleComplex t1  = c_mul(nn2, kzc);
      const cuDoubleComplex t2  = c_mul(nc2, kzn);
      const cuDoubleComplex den = c_add(t1, t2);
      r_if                      = c_div(c_sub(t1, t2), den);
      const cuDoubleComplex num = c_mul(c_mul(nc, nn), kzc);
      t_if = c_div(make_cuDoubleComplex(2.0 * cuCreal(num), 2.0 * cuCimag(num)),
                   den);
    }

    cuDoubleComplex ph1 = make_cuDoubleComplex(1.0, 0.0);
    if (next != end) {
      const double d = thick[next];
      ph1            = c_exp_i(
          make_cuDoubleComplex(k0 * d * cuCreal(kzn), k0 * d * cuCimag(kzn)));
    }
    const cuDoubleComplex ph2 = c_mul(ph1, ph1);
    const cuDoubleComplex den =
        c_add(make_cuDoubleComplex(1.0, 0.0), c_mul(c_mul(r_if, r_cum), ph2));
    r_cum = c_div(c_add(r_if, c_mul(r_cum, ph2)), den);
    t_cum = c_div(c_mul(c_mul(t_if, t_cum), ph1), den);
    if (curr == emit_idx) {
      break;
    }
    curr -= step;
  }
}

__device__ void cuda_eval_cps(int num_layers, const double *thick,
                              const double *n_re, const double *k_im,
                              int emit_idx, double zm, double zp,
                              double horiz_ratio, double lam, double u,
                              double n_sub, double &kt_out, double &ks_out) {
  const double k0 = 6.2831853071795864769 / lam;
  const cuDoubleComplex nce =
      make_cuDoubleComplex(n_re[emit_idx], k_im[emit_idx]);
  const double ne = fmax(cuCreal(nce), 1.0);
  const double ue = u / ne;
  const cuDoubleComplex kze =
      c_sqrt_pos_imag(c_sub(c_mul(nce, nce), make_cuDoubleComplex(u * u, 0.0)));
  const cuDoubleComplex he = c_div(kze, nce);
  if (hypot(cuCreal(he), cuCimag(he)) < 1.0e-7) {
    kt_out = 0.0;
    ks_out = 0.0;
    return;
  }

  cuDoubleComplex rms, tms, rps, tps, rmp, tmp, rpp, tpp;
  cuda_half_stack(num_layers, thick, n_re, k_im, emit_idx, -1, lam, u, false,
                  rms, tms);
  cuda_half_stack(num_layers, thick, n_re, k_im, emit_idx, +1, lam, u, false,
                  rps, tps);
  cuda_half_stack(num_layers, thick, n_re, k_im, emit_idx, -1, lam, u, true,
                  rmp, tmp);
  cuda_half_stack(num_layers, thick, n_re, k_im, emit_idx, +1, lam, u, true,
                  rpp, tpp);

  const cuDoubleComplex phm = c_exp_i(
      make_cuDoubleComplex(k0 * zm * cuCreal(kze), k0 * zm * cuCimag(kze)));
  const cuDoubleComplex php = c_exp_i(
      make_cuDoubleComplex(k0 * zp * cuCreal(kze), k0 * zp * cuCimag(kze)));
  const cuDoubleComplex ams  = c_mul(rms, c_mul(phm, phm));
  const cuDoubleComplex aps  = c_mul(rps, c_mul(php, php));
  const cuDoubleComplex amp  = c_mul(rmp, c_mul(phm, phm));
  const cuDoubleComplex app  = c_mul(rpp, c_mul(php, php));
  const cuDoubleComplex one  = make_cuDoubleComplex(1.0, 0.0);
  const cuDoubleComplex dens = c_sub(one, c_mul(ams, aps));
  const cuDoubleComplex denp = c_sub(one, c_mul(amp, app));

  const cuDoubleComplex gp =
      c_div(c_mul(c_add(one, amp), c_add(one, app)), denp);
  const cuDoubleComplex ghs =
      c_div(c_mul(c_add(one, ams), c_add(one, aps)), dens);
  const cuDoubleComplex ghp =
      c_div(c_mul(c_sub(one, amp), c_sub(one, app)), denp);

  const double inv_ne = 1.0 / ne;
  const double k_perp =
      1.5 * inv_ne *
      cuCreal(c_mul(c_div(make_cuDoubleComplex(ue * ue * ue, 0.0), he), gp));
  const double k_par = 0.75 * inv_ne *
                       cuCreal(c_mul(c_div(make_cuDoubleComplex(ue, 0.0), he),
                                     c_add(ghs, c_mul(c_mul(he, he), ghp))));
  kt_out = fmax(0.0, horiz_ratio * k_par + (1.0 - horiz_ratio) * k_perp);

  ks_out = 0.0;
  if (u < n_sub - 1.0e-6) {
    const double kz_sub = sqrt(fmax(0.0, n_sub * n_sub - u * u));
    const double kz_er  = fmax(cuCreal(kze), 1.0e-9);

    const cuDoubleComplex e_s =
        c_div(c_mul(c_mul(tms, phm), c_add(one, aps)), dens);
    const cuDoubleComplex e_ph =
        c_div(c_mul(c_mul(tmp, phm), c_sub(one, app)), denp);
    const cuDoubleComplex e_pv =
        c_div(c_mul(c_mul(tmp, phm), c_add(one, app)), denp);

    const double p_s    = (kz_sub / kz_er) * c_norm(e_s);
    const double p_ph   = (kz_sub / kz_er) * c_norm(e_ph);
    const double p_pv   = (kz_sub / kz_er) * c_norm(e_pv);

    const double he_n2  = fmax(c_norm(he), 1.0e-12);
    const double f_perp = 0.75 * inv_ne * (ue * ue * ue / he_n2) * (kz_er / ne);
    const double f_par_s = 0.375 * inv_ne * (ue / he_n2) * (kz_er / ne);
    const double f_par_p = 0.375 * inv_ne * ue * (kz_er / ne);

    const double ks_perp = f_perp * p_pv;
    const double ks_par  = f_par_s * p_s + f_par_p * p_ph;
    ks_out               = fmin(kt_out, fmax(0.0, horiz_ratio * ks_par +
                                                      (1.0 - horiz_ratio) * ks_perp));
  }
}

__device__ inline double cuda_glass_air_trans(double u, double n_sub) {
  if (u >= 1.0 - 1.0e-7) {
    return 0.0;
  }
  const double cos_air = sqrt(1.0 - u * u);
  const double cos_sub = sqrt(1.0 - (u / n_sub) * (u / n_sub));
  const double rs = (n_sub * cos_sub - cos_air) / (n_sub * cos_sub + cos_air);
  const double rp = (cos_sub - n_sub * cos_air) / (cos_sub + n_sub * cos_air);
  return 1.0 - 0.5 * (rs * rs + rp * rp);
}

__global__ void
tmm_full_4region_kernel(int num_layers, const double *thick, const double *n_re,
                        const double *k_im, int emit_idx, double dipole_frac,
                        double horiz_ratio, double n_sub, double n_org,
                        double u_max, int num_lambda, const double *lambda_nm,
                        int num_u_air, int num_u_sub, int num_u_wg,
                        int num_u_spp, double *out_purcell, double *out_air,
                        double *out_sub, double *out_wg, double *out_spp) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_lambda) {
    return;
  }

  const double lam = lambda_nm[i];
  const double zm  = dipole_frac * thick[emit_idx];
  const double zp  = (1.0 - dipole_frac) * thick[emit_idx];

  double p_air = 0.0, p_sub = 0.0, p_wg = 0.0, p_spp = 0.0, p_tot_air = 0.0;

  // Region 1: Air outcoupling cone [0, 1)
  {
    const double du = 0.999 / static_cast<double>(num_u_air);
    for (int k = 0; k < num_u_air; ++k) {
      const double u = (static_cast<double>(k) + 0.5) * du;
      double kt = 0.0, ks = 0.0;
      cuda_eval_cps(num_layers, thick, n_re, k_im, emit_idx, zm, zp,
                    horiz_ratio, lam, u, n_sub, kt, ks);
      const double t_ga = cuda_glass_air_trans(u, n_sub);
      p_tot_air += kt * du;
      p_air += ks * t_ga * du;
      p_sub += ks * (1.0 - t_ga) * du;
    }
  }

  // Region 2: Substrate mode [1, n_sub)
  if (n_sub > 1.002 && num_u_sub > 0) {
    const double du = (n_sub - 1.002) / static_cast<double>(num_u_sub);
    for (int k = 0; k < num_u_sub; ++k) {
      const double u = 1.001 + (static_cast<double>(k) + 0.5) * du;
      double kt = 0.0, ks = 0.0;
      cuda_eval_cps(num_layers, thick, n_re, k_im, emit_idx, zm, zp,
                    horiz_ratio, lam, u, n_sub, kt, ks);
      p_sub += kt * du;
    }
  }

  // Region 3: Organic waveguide mode [n_sub, n_org)
  if (n_org > n_sub + 0.004 && num_u_wg > 0) {
    const double du = (n_org - n_sub - 0.004) / static_cast<double>(num_u_wg);
    for (int k = 0; k < num_u_wg; ++k) {
      const double u = (n_sub + 0.002) + (static_cast<double>(k) + 0.5) * du;
      double kt = 0.0, ks = 0.0;
      cuda_eval_cps(num_layers, thick, n_re, k_im, emit_idx, zm, zp,
                    horiz_ratio, lam, u, n_sub, kt, ks);
      p_wg += kt * du;
    }
  }

  // Region 4: SPP + near-field loss [n_org, u_max]
  if (u_max > n_org + 0.002 && num_u_spp > 0) {
    const double du = (u_max - n_org - 0.002) / static_cast<double>(num_u_spp);
    for (int k = 0; k < num_u_spp; ++k) {
      const double u = (n_org + 0.002) + (static_cast<double>(k) + 0.5) * du;
      double kt = 0.0, ks = 0.0;
      cuda_eval_cps(num_layers, thick, n_re, k_im, emit_idx, zm, zp,
                    horiz_ratio, lam, u, n_sub, kt, ks);
      p_spp += kt * du;
    }
  }

  out_purcell[i] = fmax(p_tot_air + p_sub + p_wg + p_spp, 1.0e-6);
  out_air[i]     = p_air;
  out_sub[i]     = fmax(0.0, p_sub);
  out_wg[i]      = p_wg;
  out_spp[i]     = p_spp;
}

// ============================================================================
// CUDA Batched 3x3 Block-Thomas GPU Solver (One 1D Device System per Thread)
// ============================================================================
__device__ bool invert_3x3(const double a[9], double inv[9]) {
  const double c00 = a[4] * a[8] - a[5] * a[7];
  const double c01 = -(a[3] * a[8] - a[5] * a[6]);
  const double c02 = a[3] * a[7] - a[4] * a[6];
  const double det = a[0] * c00 + a[1] * c01 + a[2] * c02;
  if (fabs(det) < 1.0e-280 || !isfinite(det)) {
    return false;
  }
  const double id = 1.0 / det;
  inv[0]          = c00 * id;
  inv[1]          = -(a[1] * a[8] - a[2] * a[7]) * id;
  inv[2]          = (a[1] * a[5] - a[2] * a[4]) * id;
  inv[3]          = c01 * id;
  inv[4]          = (a[0] * a[8] - a[2] * a[6]) * id;
  inv[5]          = -(a[0] * a[5] - a[2] * a[3]) * id;
  inv[6]          = c02 * id;
  inv[7]          = -(a[0] * a[7] - a[1] * a[6]) * id;
  inv[8]          = (a[0] * a[4] - a[1] * a[3]) * id;
  return true;
}

__device__ void mat3_mul(const double a[9], const double b[9], double out[9]) {
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      out[r * 3 + c] = a[r * 3 + 0] * b[0 * 3 + c] +
                       a[r * 3 + 1] * b[1 * 3 + c] +
                       a[r * 3 + 2] * b[2 * 3 + c];
    }
  }
}

__device__ void mat3_vec3(const double a[9], const double v[3], double out[3]) {
  for (int r = 0; r < 3; ++r) {
    out[r] = a[r * 3 + 0] * v[0] + a[r * 3 + 1] * v[1] + a[r * 3 + 2] * v[2];
  }
}

__global__ void
batch_block_thomas_kernel(int batch_size, int n_cells, const double *lower_all,
                          const double *diag_all, const double *upper_all,
                          const double *rhs_all, double *c_prime_all,
                          double *d_prime_all, double *sol_all, int *err_flag) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= batch_size) {
    return;
  }

  const size_t mat_base =
      static_cast<size_t>(b) * static_cast<size_t>(n_cells) * 9U;
  const size_t vec_base =
      static_cast<size_t>(b) * static_cast<size_t>(n_cells) * 3U;

  // Forward elimination sweep
  for (int i = 0; i < n_cells; ++i) {
    const size_t mo = mat_base + static_cast<size_t>(i) * 9U;
    const size_t vo = vec_base + static_cast<size_t>(i) * 3U;

    double pivot[9];
    double mod_rhs[3];
    if (i == 0) {
      for (int k = 0; k < 9; ++k) {
        pivot[k] = diag_all[mo + k];
      }
      for (int k = 0; k < 3; ++k) {
        mod_rhs[k] = rhs_all[vo + k];
      }
    } else {
      double l_cp[9];
      double l_dp[3];
      mat3_mul(&lower_all[mo], &c_prime_all[mo - 9U], l_cp);
      mat3_vec3(&lower_all[mo], &d_prime_all[vo - 3U], l_dp);
      for (int k = 0; k < 9; ++k) {
        pivot[k] = diag_all[mo + k] - l_cp[k];
      }
      for (int k = 0; k < 3; ++k) {
        mod_rhs[k] = rhs_all[vo + k] - l_dp[k];
      }
    }

    double inv_p[9];
    if (!invert_3x3(pivot, inv_p)) {
      atomicExch(err_flag, 1);
      return;
    }
    if (i + 1 < n_cells) {
      mat3_mul(inv_p, &upper_all[mo], &c_prime_all[mo]);
    }
    mat3_vec3(inv_p, mod_rhs, &d_prime_all[vo]);
  }

  // Back-substitution sweep
  {
    const size_t last_vo = vec_base + static_cast<size_t>(n_cells - 1) * 3U;
    for (int k = 0; k < 3; ++k) {
      sol_all[last_vo + k] = d_prime_all[last_vo + k];
    }
  }
  for (int i = n_cells - 1; i > 0; --i) {
    const size_t prev_mo = mat_base + static_cast<size_t>(i - 1) * 9U;
    const size_t prev_vo = vec_base + static_cast<size_t>(i - 1) * 3U;
    const size_t curr_vo = vec_base + static_cast<size_t>(i) * 3U;
    double cp_x[3];
    mat3_vec3(&c_prime_all[prev_mo], &sol_all[curr_vo], cp_x);
    for (int k = 0; k < 3; ++k) {
      sol_all[prev_vo + k] = d_prime_all[prev_vo + k] - cp_x[k];
    }
  }
}

} // namespace

extern "C" {

int oled_sim_cuda_tmm_available(void) {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess) {
    return 0;
  }
  return count > 0 ? 1 : 0;
}

int oled_sim_cuda_tmm_spectrum(
    int num_layers, const double *thickness_nm, const double *n_real,
    const double *k_imag, int emit_layer_idx, double dipole_pos_frac,
    double horiz_ratio, double n_sub, double n_org, double u_max,
    int num_lambda, const double *lambda_nm, int num_u_air, int num_u_sub,
    int num_u_wg, int num_u_spp, double *out_purcell, double *out_air,
    double *out_sub, double *out_wg, double *out_spp) {
  if (num_layers <= 0 || num_layers > k_max_opt_layers || num_lambda <= 0) {
    return -1;
  }
  double *d_th = nullptr, *d_nr = nullptr, *d_ki = nullptr, *d_lam = nullptr;
  double *d_pur = nullptr, *d_air = nullptr, *d_sub = nullptr;
  double *d_wg = nullptr, *d_spp = nullptr;

  const size_t lbytes = static_cast<size_t>(num_layers) * sizeof(double);
  const size_t wbytes = static_cast<size_t>(num_lambda) * sizeof(double);

  auto cleanup        = [&]() {
    if (d_th) {
      cudaFree(d_th);
    }
    if (d_nr) {
      cudaFree(d_nr);
    }
    if (d_ki) {
      cudaFree(d_ki);
    }
    if (d_lam) {
      cudaFree(d_lam);
    }
    if (d_pur) {
      cudaFree(d_pur);
    }
    if (d_air) {
      cudaFree(d_air);
    }
    if (d_sub) {
      cudaFree(d_sub);
    }
    if (d_wg) {
      cudaFree(d_wg);
    }
    if (d_spp) {
      cudaFree(d_spp);
    }
  };

  if (cudaMalloc(&d_th, lbytes) != cudaSuccess ||
      cudaMalloc(&d_nr, lbytes) != cudaSuccess ||
      cudaMalloc(&d_ki, lbytes) != cudaSuccess ||
      cudaMalloc(&d_lam, wbytes) != cudaSuccess ||
      cudaMalloc(&d_pur, wbytes) != cudaSuccess ||
      cudaMalloc(&d_air, wbytes) != cudaSuccess ||
      cudaMalloc(&d_sub, wbytes) != cudaSuccess ||
      cudaMalloc(&d_wg, wbytes) != cudaSuccess ||
      cudaMalloc(&d_spp, wbytes) != cudaSuccess) {
    cleanup();
    return -2;
  }

  cudaMemcpy(d_th, thickness_nm, lbytes, cudaMemcpyHostToDevice);
  cudaMemcpy(d_nr, n_real, lbytes, cudaMemcpyHostToDevice);
  cudaMemcpy(d_ki, k_imag, lbytes, cudaMemcpyHostToDevice);
  cudaMemcpy(d_lam, lambda_nm, wbytes, cudaMemcpyHostToDevice);

  const int threads = 64;
  const int blocks  = (num_lambda + threads - 1) / threads;
  tmm_full_4region_kernel<<<blocks, threads>>>(
      num_layers, d_th, d_nr, d_ki, emit_layer_idx, dipole_pos_frac,
      horiz_ratio, n_sub, n_org, u_max, num_lambda, d_lam, num_u_air, num_u_sub,
      num_u_wg, num_u_spp, d_pur, d_air, d_sub, d_wg, d_spp);

  if (cudaDeviceSynchronize() != cudaSuccess) {
    cleanup();
    return -3;
  }

  cudaMemcpy(out_purcell, d_pur, wbytes, cudaMemcpyDeviceToHost);
  cudaMemcpy(out_air, d_air, wbytes, cudaMemcpyDeviceToHost);
  cudaMemcpy(out_sub, d_sub, wbytes, cudaMemcpyDeviceToHost);
  cudaMemcpy(out_wg, d_wg, wbytes, cudaMemcpyDeviceToHost);
  cudaMemcpy(out_spp, d_spp, wbytes, cudaMemcpyDeviceToHost);
  cleanup();
  return 0;
}

int oled_sim_cuda_batch_block_thomas(int batch_size, int n_cells,
                                     const double *lower_3x3,
                                     const double *diag_3x3,
                                     const double *upper_3x3,
                                     const double *rhs_3, double *sol_3) {
  if (batch_size <= 0 || n_cells <= 0) {
    return -1;
  }
  const size_t total_blocks =
      static_cast<size_t>(batch_size) * static_cast<size_t>(n_cells);
  const size_t mbytes = total_blocks * 9U * sizeof(double);
  const size_t vbytes = total_blocks * 3U * sizeof(double);

  double *d_lo = nullptr, *d_di = nullptr, *d_up = nullptr, *d_rhs = nullptr;
  double *d_cp = nullptr, *d_dp = nullptr, *d_sol = nullptr;
  int *d_err   = nullptr;

  auto cleanup = [&]() {
    if (d_lo) {
      cudaFree(d_lo);
    }
    if (d_di) {
      cudaFree(d_di);
    }
    if (d_up) {
      cudaFree(d_up);
    }
    if (d_rhs) {
      cudaFree(d_rhs);
    }
    if (d_cp) {
      cudaFree(d_cp);
    }
    if (d_dp) {
      cudaFree(d_dp);
    }
    if (d_sol) {
      cudaFree(d_sol);
    }
    if (d_err) {
      cudaFree(d_err);
    }
  };

  if (cudaMalloc(&d_lo, mbytes) != cudaSuccess ||
      cudaMalloc(&d_di, mbytes) != cudaSuccess ||
      cudaMalloc(&d_up, mbytes) != cudaSuccess ||
      cudaMalloc(&d_rhs, vbytes) != cudaSuccess ||
      cudaMalloc(&d_cp, mbytes) != cudaSuccess ||
      cudaMalloc(&d_dp, vbytes) != cudaSuccess ||
      cudaMalloc(&d_sol, vbytes) != cudaSuccess ||
      cudaMalloc(&d_err, sizeof(int)) != cudaSuccess) {
    cleanup();
    return -2;
  }

  const int zero = 0;
  cudaMemcpy(d_lo, lower_3x3, mbytes, cudaMemcpyHostToDevice);
  cudaMemcpy(d_di, diag_3x3, mbytes, cudaMemcpyHostToDevice);
  cudaMemcpy(d_up, upper_3x3, mbytes, cudaMemcpyHostToDevice);
  cudaMemcpy(d_rhs, rhs_3, vbytes, cudaMemcpyHostToDevice);
  cudaMemcpy(d_err, &zero, sizeof(int), cudaMemcpyHostToDevice);

  const int threads = 128;
  const int blocks  = (batch_size + threads - 1) / threads;
  batch_block_thomas_kernel<<<blocks, threads>>>(
      batch_size, n_cells, d_lo, d_di, d_up, d_rhs, d_cp, d_dp, d_sol, d_err);

  if (cudaDeviceSynchronize() != cudaSuccess) {
    cleanup();
    return -3;
  }

  int host_err = 0;
  cudaMemcpy(&host_err, d_err, sizeof(int), cudaMemcpyDeviceToHost);
  if (host_err != 0) {
    cleanup();
    return -4;
  }

  cudaMemcpy(sol_3, d_sol, vbytes, cudaMemcpyDeviceToHost);
  cleanup();
  return 0;
}

} // extern "C"
