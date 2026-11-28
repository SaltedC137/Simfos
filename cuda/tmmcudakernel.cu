#include <cmath>
#include <cstddef>
#include <cuda_runtime.h>

#if defined(__clang__) && defined(__CUDA__)
// Clang 21 IDE parsing shim for CUDA 13.2 (-nocudainc mode); invisible to nvcc.
// NOLINTNEXTLINE(readability-identifier-naming,bugprone-reserved-identifier)
extern "C" unsigned __cudaPushCallConfiguration(dim3, dim3, size_t = 0,
                                                cudaStream_t = nullptr);
#endif

#include "base/memory.hpp"
#include "linalg/blocktridiagonal.hpp"
#include "solver/simulator.hpp"

namespace {

constexpr int k_max_opt_layers = 32;
constexpr int k_max_dipoles    = 16;
constexpr int k_tmm_block_size = 128;

#define SIM_CUDA_CHECK(call, err_code)                                         \
  do {                                                                         \
    const cudaError_t sim_cuda_err_ = (call);                                  \
    if (sim_cuda_err_ != cudaSuccess) {                                        \
      cleanup();                                                               \
      return (err_code);                                                       \
    }                                                                          \
  } while (false)

struct d_cplx {
  double re;
  double im;
};

__device__ __forceinline__ d_cplx c_add(d_cplx a, d_cplx b) {
  return {a.re + b.re, a.im + b.im};
}

__device__ __forceinline__ d_cplx c_sub(d_cplx a, d_cplx b) {
  return {a.re - b.re, a.im - b.im};
}

__device__ __forceinline__ d_cplx c_mul(d_cplx a, d_cplx b) {
  return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}

// Smith's scaled complex division preventing intermediate overflow/underflow
// when |b| > 1e154 or |b| < 1e-154 (preserving strict IEEE-754 FP64 accuracy).
__device__ __forceinline__ d_cplx c_div(d_cplx a, d_cplx b) {
  const double abr = fabs(b.re);
  const double abi = fabs(b.im);
  if (abr == 0.0 && abi == 0.0) {
    return {0.0, 0.0};
  }
  if (abr >= abi) {
    const double r   = b.im / b.re;
    const double den = b.re + b.im * r;
    return {(a.re + a.im * r) / den, (a.im - a.re * r) / den};
  }
  const double r   = b.re / b.im;
  const double den = b.im + b.re * r;
  return {(a.re * r + a.im) / den, (a.im * r - a.re) / den};
}

__device__ __forceinline__ double c_norm(d_cplx a) {
  return a.re * a.re + a.im * a.im;
}

__device__ __forceinline__ d_cplx c_exp(d_cplx a) {
  const double er = exp(fmax(-700.0, fmin(700.0, a.re)));
  double s        = 0.0;
  double c        = 0.0;
  sincos(a.im, &s, &c);
  return {er * c, er * s};
}

// Branch-safe complex square root avoiding catastrophic cancellation in
// evanescent waves (P1-8): guarantees Im(kz) >= 0 (and Re(kz) >= 0 if Im == 0).
__device__ __forceinline__ d_cplx c_sqrt_pos_imag(d_cplx a) {
  const double r = hypot(a.re, a.im);
  double xr      = 0.0;
  double xi      = 0.0;
  if (a.re >= 0.0) {
    xr = sqrt(0.5 * (r + a.re));
    xi = (xr > 0.0) ? (0.5 * a.im / xr) : 0.0;
  } else {
    xi = sqrt(0.5 * (r - a.re));
    xr = (xi > 0.0) ? (0.5 * fabs(a.im) / xi) : 0.0;
    if (a.im < 0.0) {
      xi = -xi;
    }
  }
  if (xi < 0.0 || (xi == 0.0 && xr < 0.0)) {
    xr = -xr;
    xi = -xi;
  }
  return {xr, xi};
}

__device__ __forceinline__ d_cplx safe_kz(d_cplx n_val, double u) {
  const d_cplx n2  = c_mul(n_val, n_val);
  const d_cplx arg = {n2.re - u * u, n2.im};
  return c_sqrt_pos_imag(arg);
}

__device__ __forceinline__ void fresnel_rt_dev(d_cplx n_a, d_cplx kz_a,
                                               d_cplx n_b, d_cplx kz_b,
                                               bool is_tm, d_cplx &r_ab,
                                               d_cplx &t_ab) {
  if (!is_tm) {
    const d_cplx denom = c_add(kz_a, kz_b);
    r_ab               = c_div(c_sub(kz_a, kz_b), denom);
    t_ab               = c_div({2.0 * kz_a.re, 2.0 * kz_a.im}, denom);
  } else {
    const d_cplx na2   = c_mul(n_a, n_a);
    const d_cplx nb2   = c_mul(n_b, n_b);
    const d_cplx t1    = c_mul(nb2, kz_a);
    const d_cplx t2    = c_mul(na2, kz_b);
    const d_cplx denom = c_add(t1, t2);
    r_ab               = c_div(c_sub(t1, t2), denom);
    const d_cplx num   = c_mul(c_mul(n_a, n_b), {2.0 * kz_a.re, 2.0 * kz_a.im});
    t_ab               = c_div(num, denom);
  }
}

__device__ void half_stack_rt_dev(int num_layers, const double *thickness_nm,
                                  const double *n_real, const double *k_imag,
                                  int start_idx, int step, double k0, double u,
                                  bool is_tm, d_cplx &r_cum, d_cplx &t_cum) {
  const int end = (step < 0) ? 0 : (num_layers - 1);
  r_cum         = {0.0, 0.0};
  t_cum         = {1.0, 0.0};
  if (start_idx == end) {
    return;
  }

  int curr = end - step;
  while (curr != start_idx - step) {
    const int next      = curr + step;
    const d_cplx n_curr = {n_real[curr], k_imag[curr]};
    const d_cplx n_next = {n_real[next], k_imag[next]};
    const d_cplx kz_c   = safe_kz(n_curr, u);
    const d_cplx kz_n   = safe_kz(n_next, u);

    d_cplx r_if{};
    d_cplx t_if{};
    fresnel_rt_dev(n_curr, kz_c, n_next, kz_n, is_tm, r_if, t_if);

    d_cplx ph1 = {1.0, 0.0};
    if (next != end) {
      const double d_next = thickness_nm[next];
      const d_cplx i_arg  = {-k0 * kz_n.im * d_next, k0 * kz_n.re * d_next};
      ph1                 = c_exp(i_arg);
    }
    const d_cplx ph2   = c_mul(ph1, ph1);
    const d_cplx r_ph2 = c_mul(r_cum, ph2);
    const d_cplx denom = c_add({1.0, 0.0}, c_mul(r_if, r_ph2));

    r_cum              = c_div(c_add(r_if, r_ph2), denom);
    t_cum              = c_div(c_mul(c_mul(t_if, t_cum), ph1), denom);

    if (curr == start_idx) {
      break;
    }
    curr -= step;
  }
}

__device__ void
eval_cps_prop_dev(int num_layers, const double *thickness_nm,
                  const double *n_real, const double *k_imag, int emit_idx,
                  int num_z_pts, const double *z_fracs, const double *z_weights,
                  double horiz_ratio, double k0, double theta, double n_sub,
                  double &kt_out, double &ks_s_out, double &ks_p_out) {
  const d_cplx n_e = {n_real[emit_idx], k_imag[emit_idx]};
  const double ne  = fmax(n_e.re, 1.0);
  const double ue  = sin(theta);
  const double ce  = cos(theta);
  const double u   = ne * ue;
  const d_cplx kz  = safe_kz(n_e, u);
  const double kzr = fmax(kz.re, 1.0e-12);
  const double d_e = thickness_nm[emit_idx];

  d_cplx rm_s{}, tm_s{}, rp_s{}, tp_s{};
  d_cplx rm_p{}, tm_p{}, rp_p{}, tp_p{};
  half_stack_rt_dev(num_layers, thickness_nm, n_real, k_imag, emit_idx, -1, k0,
                    u, false, rm_s, tm_s);
  half_stack_rt_dev(num_layers, thickness_nm, n_real, k_imag, emit_idx, +1, k0,
                    u, false, rp_s, tp_s);
  half_stack_rt_dev(num_layers, thickness_nm, n_real, k_imag, emit_idx, -1, k0,
                    u, true, rm_p, tm_p);
  half_stack_rt_dev(num_layers, thickness_nm, n_real, k_imag, emit_idx, +1, k0,
                    u, true, rp_p, tp_p);

  const bool into_sub = (u < n_sub - 1.0e-9);
  const double kz_sub = into_sub ? sqrt(fmax(0.0, n_sub * n_sub - u * u)) : 0.0;
  const double p_pref = into_sub ? (kz_sub / kzr) : 0.0;

  double acc_tot      = 0.0;
  double acc_ss       = 0.0;
  double acc_sp       = 0.0;

  for (int dz_i = 0; dz_i < num_z_pts; ++dz_i) {
    const double zm    = z_fracs[dz_i] * d_e;
    const double zp    = (1.0 - z_fracs[dz_i]) * d_e;
    const double w     = z_weights[dz_i];
    const d_cplx ph_m  = c_exp({-k0 * kz.im * zm, k0 * kz.re * zm});
    const d_cplx ph_p  = c_exp({-k0 * kz.im * zp, k0 * kz.re * zp});

    const d_cplx am_s  = c_mul(rm_s, c_mul(ph_m, ph_m));
    const d_cplx ap_s  = c_mul(rp_s, c_mul(ph_p, ph_p));
    const d_cplx am_p  = c_mul(rm_p, c_mul(ph_m, ph_m));
    const d_cplx ap_p  = c_mul(rp_p, c_mul(ph_p, ph_p));

    const d_cplx one   = {1.0, 0.0};
    const d_cplx den_s = c_sub(one, c_mul(am_s, ap_s));
    const d_cplx den_p = c_sub(one, c_mul(am_p, ap_p));

    const d_cplx g_perp =
        c_div(c_mul(c_add(one, am_p), c_add(one, ap_p)), den_p);
    const d_cplx g_par_s =
        c_div(c_mul(c_add(one, am_s), c_add(one, ap_s)), den_s);
    const d_cplx g_par_p =
        c_div(c_mul(c_sub(one, am_p), c_sub(one, ap_p)), den_p);

    const double k_perp = 1.5 * ue * ue * ue * g_perp.re;
    const double k_par  = 0.75 * ue * (g_par_s.re + ce * ce * g_par_p.re);
    const double kt_i =
        fmax(0.0, horiz_ratio * k_par + (1.0 - horiz_ratio) * k_perp);
    acc_tot += w * kt_i;

    if (into_sub) {
      const d_cplx eo_s =
          c_div(c_mul(c_mul(tm_s, ph_m), c_add(one, ap_s)), den_s);
      const d_cplx eo_p_h =
          c_div(c_mul(c_mul(tm_p, ph_m), c_sub(one, ap_p)), den_p);
      const d_cplx eo_p_v =
          c_div(c_mul(c_mul(tm_p, ph_m), c_add(one, ap_p)), den_p);

      const double ks_s_i = horiz_ratio * 0.375 * ue * p_pref * c_norm(eo_s);
      const double ks_p_i =
          (horiz_ratio * 0.375 * ue * ce * ce * c_norm(eo_p_h) +
           (1.0 - horiz_ratio) * 0.75 * ue * ue * ue * c_norm(eo_p_v)) *
          p_pref;
      const double s_sum = ks_s_i + ks_p_i;
      if (s_sum > kt_i && s_sum > 0.0) {
        const double sc = kt_i / s_sum;
        acc_ss += w * ks_s_i * sc;
        acc_sp += w * ks_p_i * sc;
      } else {
        acc_ss += w * fmax(0.0, ks_s_i);
        acc_sp += w * fmax(0.0, ks_p_i);
      }
    }
  }

  kt_out   = acc_tot;
  ks_s_out = acc_ss;
  ks_p_out = acc_sp;
}

__device__ double eval_cps_evan_dev(int num_layers, const double *thickness_nm,
                                    const double *n_real, const double *k_imag,
                                    int emit_idx, int num_z_pts,
                                    const double *z_fracs,
                                    const double *z_weights, double horiz_ratio,
                                    double k0, double s_var) {
  const d_cplx n_e = {n_real[emit_idx], k_imag[emit_idx]};
  const double ne  = fmax(n_e.re, 1.0);
  const double ch  = cosh(s_var);
  const double sh  = sinh(s_var);
  const double u   = ne * ch;
  const d_cplx kz  = safe_kz(n_e, u);
  const double d_e = thickness_nm[emit_idx];

  d_cplx rm_s{}, tm_s{}, rp_s{}, tp_s{};
  d_cplx rm_p{}, tm_p{}, rp_p{}, tp_p{};
  half_stack_rt_dev(num_layers, thickness_nm, n_real, k_imag, emit_idx, -1, k0,
                    u, false, rm_s, tm_s);
  half_stack_rt_dev(num_layers, thickness_nm, n_real, k_imag, emit_idx, +1, k0,
                    u, false, rp_s, tp_s);
  half_stack_rt_dev(num_layers, thickness_nm, n_real, k_imag, emit_idx, -1, k0,
                    u, true, rm_p, tm_p);
  half_stack_rt_dev(num_layers, thickness_nm, n_real, k_imag, emit_idx, +1, k0,
                    u, true, rp_p, tp_p);

  double acc_tot = 0.0;
  for (int dz_i = 0; dz_i < num_z_pts; ++dz_i) {
    const double zm    = z_fracs[dz_i] * d_e;
    const double zp    = (1.0 - z_fracs[dz_i]) * d_e;
    const double w     = z_weights[dz_i];
    const d_cplx ph_m  = c_exp({-k0 * kz.im * zm, k0 * kz.re * zm});
    const d_cplx ph_p  = c_exp({-k0 * kz.im * zp, k0 * kz.re * zp});

    const d_cplx am_s  = c_mul(rm_s, c_mul(ph_m, ph_m));
    const d_cplx ap_s  = c_mul(rp_s, c_mul(ph_p, ph_p));
    const d_cplx am_p  = c_mul(rm_p, c_mul(ph_m, ph_m));
    const d_cplx ap_p  = c_mul(rp_p, c_mul(ph_p, ph_p));

    const d_cplx one   = {1.0, 0.0};
    const d_cplx den_s = c_sub(one, c_mul(am_s, ap_s));
    const d_cplx den_p = c_sub(one, c_mul(am_p, ap_p));

    const d_cplx g_perp =
        c_div(c_mul(c_add(one, am_p), c_add(one, ap_p)), den_p);
    const d_cplx g_par_s =
        c_div(c_mul(c_add(one, am_s), c_add(one, ap_s)), den_s);
    const d_cplx g_par_p =
        c_div(c_mul(c_sub(one, am_p), c_sub(one, ap_p)), den_p);

    const double k_perp = 1.5 * ch * ch * ch * g_perp.im;
    const double k_par  = 0.75 * ch * (g_par_s.im - sh * sh * g_par_p.im);
    acc_tot +=
        w * fmax(0.0, horiz_ratio * k_par + (1.0 - horiz_ratio) * k_perp);
  }
  return acc_tot;
}

__device__ __forceinline__ double warp_reduce_sum(double val) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, offset);
  }
  return val;
}

__global__ void fill_double_kernel(double *dst, size_t count, double value) {
  const size_t idx =
      static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
      static_cast<size_t>(threadIdx.x);
  if (idx < count) {
    dst[idx] = value;
  }
}

__device__ double eval_cps_normal_air_dev(
    int num_layers, const double *thickness_nm, const double *n_real,
    const double *k_imag, int emit_idx, int num_z_pts, const double *z_fracs,
    const double *z_weights, double horiz_ratio, double k0, double n_sub) {
  if (horiz_ratio <= 0.0) {
    return 0.0;
  }
  const d_cplx n_e = {n_real[emit_idx], k_imag[emit_idx]};
  const double ne  = fmax(n_e.re, 1.0);
  const d_cplx kz  = safe_kz(n_e, 0.0);
  const double kzr = fmax(kz.re, 1.0e-12);
  const double d_e = thickness_nm[emit_idx];

  d_cplx rm_s{}, tm_s{}, rp_s{}, tp_s{};
  half_stack_rt_dev(num_layers, thickness_nm, n_real, k_imag, emit_idx, -1, k0,
                    0.0, false, rm_s, tm_s);
  half_stack_rt_dev(num_layers, thickness_nm, n_real, k_imag, emit_idx, +1, k0,
                    0.0, false, rp_s, tp_s);

  const double rs_ga = (n_sub - 1.0) / (n_sub + 1.0);
  const double r_ga  = rs_ga * rs_ga;
  d_cplx r_ss{}, t_ss{};
  half_stack_rt_dev(num_layers, thickness_nm, n_real, k_imag, 0, +1, k0, 0.0,
                    false, r_ss, t_ss);
  const double rss     = fmin(0.999999, fmax(0.0, c_norm(r_ss)));
  const double t_eff_s = (1.0 - r_ga) / fmax(1.0 - r_ga * rss, 1.0e-9);

  double acc_norm = 0.0;
  for (int dz_i = 0; dz_i < num_z_pts; ++dz_i) {
    const double zm    = z_fracs[dz_i] * d_e;
    const double zp    = (1.0 - z_fracs[dz_i]) * d_e;
    const double w     = z_weights[dz_i];
    const d_cplx ph_m  = c_exp({-k0 * kz.im * zm, k0 * kz.re * zm});
    const d_cplx ph_p  = c_exp({-k0 * kz.im * zp, k0 * kz.re * zp});
    const d_cplx am_s  = c_mul(rm_s, c_mul(ph_m, ph_m));
    const d_cplx ap_s  = c_mul(rp_s, c_mul(ph_p, ph_p));
    const d_cplx one   = {1.0, 0.0};
    const d_cplx den_s = c_sub(one, c_mul(am_s, ap_s));
    const d_cplx eo_s =
        c_div(c_mul(c_mul(tm_s, ph_m), c_add(one, ap_s)), den_s);
    acc_norm += w * c_norm(eo_s);
  }
  const double p_pref = n_sub / kzr;
  return fmax(0.0, (horiz_ratio * 0.75 * p_pref * t_eff_s * acc_norm) /
                       (ne * ne));
}

// 2D GPU TMM Kernel: blockIdx.x = wavelength index, threadIdx.x = u quadrature
// lane. Supports both constant-nk (nk_stride == 0) and wavelength-dispersive
// (nk_stride == num_layers) optical stacks in strict IEEE-754 FP64, processing
// all 4 optical regions in separate warp-uniform loops with __shfl_down_sync
// reduction, plus optional 0-deg normal air radiance output.
__global__ void tmm_2d_4region_kernel(
    int num_layers, const double *thickness_nm, const double *n_real,
    const double *k_imag, int nk_stride, int emit_idx, int num_z_pts,
    const double *z_fracs, const double *z_weights, double horiz_ratio,
    double n_sub_scalar, double u_max, int num_lambda, const double *lambda_nm,
    int num_u_air, int num_u_sub, int num_u_wg, int num_u_spp,
    double *out_purcell, double *out_air, double *out_sub, double *out_wg,
    double *out_spp, double *out_abs, double *out_air_normal) {
  const int lam_idx = blockIdx.x;
  if (lam_idx >= num_lambda) {
    return;
  }

  __shared__ double sh_th[k_max_opt_layers];
  __shared__ double sh_nr[k_max_opt_layers];
  __shared__ double sh_ki[k_max_opt_layers];
  __shared__ double sh_zf[k_max_dipoles];
  __shared__ double sh_zw[k_max_dipoles];

  const int tid       = threadIdx.x;
  const int nk_offset = lam_idx * nk_stride;
  if (tid < num_layers) {
    sh_th[tid] = thickness_nm[tid];
    sh_nr[tid] = n_real[nk_offset + tid];
    sh_ki[tid] = k_imag[nk_offset + tid];
  }
  if (tid < num_z_pts) {
    sh_zf[tid] = z_fracs[tid];
    sh_zw[tid] = z_weights[tid];
  }
  __syncthreads();

  const double lam   = lambda_nm[lam_idx];
  const double k0    = 6.283185307179586476925286766559 / lam;
  const double n_sub = (nk_stride > 0) ? fmax(sh_nr[0], 1.0) : n_sub_scalar;
  const double ne    = fmax(sh_nr[emit_idx], 1.0);

  if (tid == 0 && out_air_normal != nullptr) {
    out_air_normal[lam_idx] =
        eval_cps_normal_air_dev(num_layers, sh_th, sh_nr, sh_ki, emit_idx,
                                num_z_pts, sh_zf, sh_zw, horiz_ratio, k0,
                                n_sub);
  }

  const double theta_air = asin(fmin(1.0, fmax(0.0, 1.0 / ne)));
  const double theta_sub = asin(fmin(1.0, fmax(0.0, n_sub / ne)));
  const double theta_end = 1.5707963267948966192313216916398;
  const double s_end     = acosh(fmax(u_max / ne, 1.0001));

  double loc_tot1        = 0.0;
  double loc_air         = 0.0;
  double loc_tot2        = 0.0;
  double loc_sub         = 0.0;
  double loc_wg          = 0.0;
  double loc_spp         = 0.0;

  // Region 1: Air outcoupling cone (warp-uniform).
  if (theta_air > 1.0e-9) {
    const double dth = theta_air / static_cast<double>(num_u_air);
    for (int k = tid; k < num_u_air; k += blockDim.x) {
      const double th = (static_cast<double>(k) + 0.5) * dth;
      const double u  = ne * sin(th);
      double kt = 0.0, ks_s = 0.0, ks_p = 0.0;
      eval_cps_prop_dev(num_layers, sh_th, sh_nr, sh_ki, emit_idx, num_z_pts,
                        sh_zf, sh_zw, horiz_ratio, k0, th, n_sub, kt, ks_s,
                        ks_p);
      double t_eff_s = 0.0;
      double t_eff_p = 0.0;
      if (u < 1.0 - 1.0e-9) {
        const double ca  = sqrt(fmax(0.0, 1.0 - u * u));
        const double cs  = sqrt(fmax(0.0, 1.0 - (u / n_sub) * (u / n_sub)));
        const double rs  = (n_sub * cs - ca) / (n_sub * cs + ca);
        const double rp  = (cs - n_sub * ca) / (cs + n_sub * ca);
        const double rgs = rs * rs;
        const double rgp = rp * rp;
        d_cplx r_ss{}, t_ss{}, r_sp{}, t_sp{};
        half_stack_rt_dev(num_layers, sh_th, sh_nr, sh_ki, 0, +1, k0, u, false,
                          r_ss, t_ss);
        half_stack_rt_dev(num_layers, sh_th, sh_nr, sh_ki, 0, +1, k0, u, true,
                          r_sp, t_sp);
        const double rss = fmin(0.999999, fmax(0.0, c_norm(r_ss)));
        const double rsp = fmin(0.999999, fmax(0.0, c_norm(r_sp)));
        t_eff_s          = (1.0 - rgs) / fmax(1.0 - rgs * rss, 1.0e-9);
        t_eff_p          = (1.0 - rgp) / fmax(1.0 - rgp * rsp, 1.0e-9);
      }
      loc_tot1 += kt * dth;
      loc_air += fmin(kt, ks_s * t_eff_s + ks_p * t_eff_p) * dth;
    }
  }

  // Region 2: Substrate trapped mode (warp-uniform).
  if (theta_sub > theta_air + 1.0e-9) {
    const double dth = (theta_sub - theta_air) / static_cast<double>(num_u_sub);
    for (int k = tid; k < num_u_sub; k += blockDim.x) {
      const double th = theta_air + (static_cast<double>(k) + 0.5) * dth;
      double kt = 0.0, ks_s = 0.0, ks_p = 0.0;
      eval_cps_prop_dev(num_layers, sh_th, sh_nr, sh_ki, emit_idx, num_z_pts,
                        sh_zf, sh_zw, horiz_ratio, k0, th, n_sub, kt, ks_s,
                        ks_p);
      loc_tot2 += kt * dth;
      loc_sub += fmin(kt, ks_s + ks_p) * dth;
    }
  }

  // Region 3: Organic waveguide mode (warp-uniform).
  if (theta_end > theta_sub + 1.0e-9) {
    const double dth = (theta_end - theta_sub) / static_cast<double>(num_u_wg);
    for (int k = tid; k < num_u_wg; k += blockDim.x) {
      const double th = theta_sub + (static_cast<double>(k) + 0.5) * dth;
      double kt = 0.0, ks_s = 0.0, ks_p = 0.0;
      eval_cps_prop_dev(num_layers, sh_th, sh_nr, sh_ki, emit_idx, num_z_pts,
                        sh_zf, sh_zw, horiz_ratio, k0, th, n_sub, kt, ks_s,
                        ks_p);
      loc_wg += kt * dth;
    }
  }

  // Region 4: Evanescent SPP + near-field quenching (warp-uniform).
  {
    const double ds = s_end / static_cast<double>(num_u_spp);
    for (int k = tid; k < num_u_spp; k += blockDim.x) {
      const double sv = (static_cast<double>(k) + 0.5) * ds;
      loc_spp +=
          eval_cps_evan_dev(num_layers, sh_th, sh_nr, sh_ki, emit_idx,
                            num_z_pts, sh_zf, sh_zw, horiz_ratio, k0, sv) *
          ds;
    }
  }

  // Two-stage warp-shuffle reduction (k_tmm_block_size = 128 => 4 warps).
  constexpr int k_num_warps = k_tmm_block_size / 32;
  __shared__ double w_tot1[k_num_warps];
  __shared__ double w_air[k_num_warps];
  __shared__ double w_tot2[k_num_warps];
  __shared__ double w_sub[k_num_warps];
  __shared__ double w_wg[k_num_warps];
  __shared__ double w_spp[k_num_warps];

  loc_tot1       = warp_reduce_sum(loc_tot1);
  loc_air        = warp_reduce_sum(loc_air);
  loc_tot2       = warp_reduce_sum(loc_tot2);
  loc_sub        = warp_reduce_sum(loc_sub);
  loc_wg         = warp_reduce_sum(loc_wg);
  loc_spp        = warp_reduce_sum(loc_spp);

  const int lane = tid & 31;
  const int wid  = tid >> 5;
  if (lane == 0) {
    w_tot1[wid] = loc_tot1;
    w_air[wid]  = loc_air;
    w_tot2[wid] = loc_tot2;
    w_sub[wid]  = loc_sub;
    w_wg[wid]   = loc_wg;
    w_spp[wid]  = loc_spp;
  }
  __syncthreads();

  if (wid == 0) {
    double pt1 = (lane < k_num_warps) ? w_tot1[lane] : 0.0;
    double pa  = (lane < k_num_warps) ? w_air[lane] : 0.0;
    double pt2 = (lane < k_num_warps) ? w_tot2[lane] : 0.0;
    double ps  = (lane < k_num_warps) ? w_sub[lane] : 0.0;
    double pw  = (lane < k_num_warps) ? w_wg[lane] : 0.0;
    double psp = (lane < k_num_warps) ? w_spp[lane] : 0.0;

    pt1        = warp_reduce_sum(pt1);
    pa         = warp_reduce_sum(pa);
    pt2        = warp_reduce_sum(pt2);
    ps         = warp_reduce_sum(ps);
    pw         = warp_reduce_sum(pw);
    psp        = warp_reduce_sum(psp);

    if (lane == 0) {
      const double pab     = fmax(0.0, (pt1 - pa) + (pt2 - ps));
      out_purcell[lam_idx] = fmax(pt1 + pt2 + pw + psp, 1.0e-9);
      out_air[lam_idx]     = pa;
      out_sub[lam_idx]     = ps;
      out_wg[lam_idx]      = pw;
      out_spp[lam_idx]     = psp;
      out_abs[lam_idx]     = pab;
    }
  }
}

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

// ---- Memory Manager CUDA C-ABI Hooks ----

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

// ---- Optical TMM GPU Entry ----

int oled_sim_cuda_tmm_available(void) { return oled_sim_cuda_mem_available(); }

// Shared host launch helper for constant-nk (nk_stride == 0) and dispersive
// (nk_stride == num_layers) GPU Optical TMM spectra using 1 coalesced pinned
// H2D + 1 coalesced pinned D2H DMA on a pooled non-blocking CUDA stream.
static int launch_tmm_spectrum_impl(int num_layers, const double *thickness_nm,
                             const double *n_real, const double *k_imag,
                             int nk_stride, int emit_layer_idx, int num_z_pts,
                             const double *z_fracs, const double *z_weights,
                             double horiz_ratio, double n_sub, double u_max,
                             int num_lambda, const double *lambda_nm,
                             int num_u_air, int num_u_sub, int num_u_wg,
                             int num_u_spp, double *out_purcell,
                             double *out_air, double *out_sub, double *out_wg,
                             double *out_spp, double *out_abs,
                             double *out_air_normal) {
  if (num_layers <= 2 || num_layers > k_max_opt_layers || emit_layer_idx <= 0 ||
      emit_layer_idx >= num_layers - 1 || num_z_pts <= 0 ||
      num_z_pts > k_max_dipoles || num_lambda <= 0 || num_u_air <= 0 ||
      num_u_sub <= 0 || num_u_wg <= 0 || num_u_spp <= 0 || !thickness_nm ||
      !n_real || !k_imag || !z_fracs || !z_weights || !lambda_nm ||
      !out_purcell || !out_air || !out_sub || !out_wg || !out_spp || !out_abs) {
    return -1;
  }

  auto &mm              = sim::base::memory_manager::instance();
  void *pooled_stream   = mm.acquire_stream();
  const bool own_stream = (pooled_stream != nullptr);
  auto stream           = static_cast<cudaStream_t>(own_stream ? pooled_stream
                                                               : mm.default_stream());
  const size_t nl       = static_cast<size_t>(num_layers);
  const size_t nz       = static_cast<size_t>(num_z_pts);
  const size_t nw       = static_cast<size_t>(num_lambda);
  const size_t nk_cnt   = (nk_stride > 0) ? (nw * nl) : nl;
  const bool want_norm  = (out_air_normal != nullptr);
  const size_t in_cnt   = nl + 2U * nk_cnt + 2U * nz + nw;
  const size_t out_cnt  = (want_norm ? 7U : 6U) * nw;
  const size_t in_b     = in_cnt * sizeof(double);
  const size_t out_b    = out_cnt * sizeof(double);
  const size_t tot      = (in_cnt + out_cnt) * sizeof(double);

  size_t alloc_bytes        = 0;
  double *d_arena           = nullptr;
  size_t pinned_alloc_bytes = 0;
  double *h_staging         = nullptr;
  try {
    d_arena =
        static_cast<double *>(mm.acquire_device_scratch(tot, alloc_bytes));
    h_staging = static_cast<double *>(
        mm.acquire_pinned_scratch(tot, pinned_alloc_bytes));
  } catch (...) {
    if (d_arena != nullptr) {
      mm.release_device_scratch(d_arena, alloc_bytes);
    }
    if (h_staging != nullptr) {
      mm.release_pinned_scratch(h_staging, pinned_alloc_bytes);
    }
    if (own_stream && pooled_stream != nullptr) {
      mm.release_stream(pooled_stream);
    }
    return -2;
  }
  bool stream_synced = false;
  auto cleanup       = [&]() {
    bool safe_to_pool = stream_synced;
    if (!stream_synced && (d_arena != nullptr || h_staging != nullptr)) {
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
    if (h_staging != nullptr) {
      if (safe_to_pool) {
        mm.release_pinned_scratch(h_staging, pinned_alloc_bytes);
      } else {
        mm.deallocate_host(h_staging, pinned_alloc_bytes, true);
      }
      h_staging = nullptr;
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

  double *d_th   = d_arena;
  double *d_nr   = d_th + nl;
  double *d_ki   = d_nr + nk_cnt;
  double *d_zf   = d_ki + nk_cnt;
  double *d_zw   = d_zf + nz;
  double *d_lam  = d_zw + nz;
  double *d_out  = d_arena + in_cnt;
  double *d_pur  = d_out;
  double *d_air  = d_pur + nw;
  double *d_sub  = d_air + nw;
  double *d_wg   = d_sub + nw;
  double *d_spp  = d_wg + nw;
  double *d_abs  = d_spp + nw;
  double *d_norm = want_norm ? (d_abs + nw) : nullptr;

  const size_t lb  = nl * sizeof(double);
  const size_t nkb = nk_cnt * sizeof(double);
  const size_t zb  = nz * sizeof(double);
  const size_t wb  = nw * sizeof(double);

  // Coalesce all 6 inputs into 1 contiguous pinned host buffer -> 1 H2D DMA.
  double *h_in  = h_staging;
  double *h_out = h_staging + in_cnt;
  memcpy(h_in, thickness_nm, lb);
  memcpy(h_in + nl, n_real, nkb);
  memcpy(h_in + nl + nk_cnt, k_imag, nkb);
  memcpy(h_in + nl + 2U * nk_cnt, z_fracs, zb);
  memcpy(h_in + nl + 2U * nk_cnt + nz, z_weights, zb);
  memcpy(h_in + nl + 2U * nk_cnt + 2U * nz, lambda_nm, wb);

  SIM_CUDA_CHECK(
      cudaMemcpyAsync(d_arena, h_in, in_b, cudaMemcpyHostToDevice, stream), -2);

  tmm_2d_4region_kernel<<<num_lambda, k_tmm_block_size, 0, stream>>>(
      num_layers, d_th, d_nr, d_ki, nk_stride, emit_layer_idx, num_z_pts, d_zf,
      d_zw, horiz_ratio, n_sub, u_max, num_lambda, d_lam, num_u_air, num_u_sub,
      num_u_wg, num_u_spp, d_pur, d_air, d_sub, d_wg, d_spp, d_abs, d_norm);

  SIM_CUDA_CHECK(cudaGetLastError(), -3);

  // Coalesce all outputs into 1 contiguous pinned D2H DMA.
  SIM_CUDA_CHECK(
      cudaMemcpyAsync(h_out, d_out, out_b, cudaMemcpyDeviceToHost, stream), -3);
  if (cudaStreamSynchronize(stream) != cudaSuccess) {
    if (d_arena != nullptr) {
      mm.deallocate_device(d_arena, alloc_bytes);
      d_arena = nullptr;
    }
    if (h_staging != nullptr) {
      mm.deallocate_host(h_staging, pinned_alloc_bytes, true);
      h_staging = nullptr;
    }
    if (own_stream && pooled_stream != nullptr) {
      oled_sim_cuda_stream_destroy(pooled_stream);
      pooled_stream = nullptr;
    }
    return -3;
  }
  stream_synced = true;

  memcpy(out_purcell, h_out, wb);
  memcpy(out_air, h_out + nw, wb);
  memcpy(out_sub, h_out + 2U * nw, wb);
  memcpy(out_wg, h_out + 3U * nw, wb);
  memcpy(out_spp, h_out + 4U * nw, wb);
  memcpy(out_abs, h_out + 5U * nw, wb);
  if (want_norm) {
    memcpy(out_air_normal, h_out + 6U * nw, wb);
  }

  cleanup();
  return 0;
}

int oled_sim_cuda_tmm_spectrum(int num_layers, const double *thickness_nm,
                               const double *n_real, const double *k_imag,
                               int emit_layer_idx, int num_z_pts,
                               const double *z_fracs, const double *z_weights,
                               double horiz_ratio, double n_sub, double u_max,
                               int num_lambda, const double *lambda_nm,
                               int num_u_air, int num_u_sub, int num_u_wg,
                               int num_u_spp, double *out_purcell,
                               double *out_air, double *out_sub, double *out_wg,
                               double *out_spp, double *out_abs) {
  return launch_tmm_spectrum_impl(
      num_layers, thickness_nm, n_real, k_imag, 0, emit_layer_idx, num_z_pts,
      z_fracs, z_weights, horiz_ratio, n_sub, u_max, num_lambda, lambda_nm,
      num_u_air, num_u_sub, num_u_wg, num_u_spp, out_purcell, out_air, out_sub,
      out_wg, out_spp, out_abs, nullptr);
}

int oled_sim_cuda_tmm_spectrum_dispersive(
    int num_layers, const double *thickness_nm, const double *n_real_wl,
    const double *k_imag_wl, int emit_layer_idx, int num_z_pts,
    const double *z_fracs, const double *z_weights, double horiz_ratio,
    double u_max, int num_lambda, const double *lambda_nm, int num_u_air,
    int num_u_sub, int num_u_wg, int num_u_spp, double *out_purcell,
    double *out_air, double *out_sub, double *out_wg, double *out_spp,
    double *out_abs, double *out_air_normal) {
  return launch_tmm_spectrum_impl(
      num_layers, thickness_nm, n_real_wl, k_imag_wl, num_layers,
      emit_layer_idx, num_z_pts, z_fracs, z_weights, horiz_ratio, 1.0, u_max,
      num_lambda, lambda_nm, num_u_air, num_u_sub, num_u_wg, num_u_spp,
      out_purcell, out_air, out_sub, out_wg, out_spp, out_abs, out_air_normal);
}

// ---- Coalesced SoA Batched 3x3 Block-Thomas GPU Entry ----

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
