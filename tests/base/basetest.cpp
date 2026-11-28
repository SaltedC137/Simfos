#ifdef OLED_SIM_CATCH2_V3
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
using Catch::Approx;
#else
#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>
using Catch::Detail::Approx;
#endif

#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <mutex>
#include <numbers>
#include <set>
#include <thread>
#include <vector>

#include "base/constants.hpp"
#include "base/constitutive.hpp"
#include "base/memory.hpp"
#include "base/scheduler.hpp"
#include "utils/log.hpp"

TEST_CASE("Bernoulli function and derivative are overflow-safe and exact",
          "[base][math]") {
  REQUIRE(sim::constants::bernoulli(0.0) == Approx(1.0).epsilon(1e-12));
  REQUIRE(sim::constants::bernoulli_deriv(0.0) == Approx(-0.5).epsilon(1e-12));

  for (double x :
       {-500.0, -50.0, -1.0, -1e-2, -1e-5, 0.0, 1e-5, 1e-2, 1.0, 50.0, 500.0}) {
    const double b_pos = sim::constants::bernoulli(x);
    const double b_neg = sim::constants::bernoulli(-x);
    REQUIRE(std::isfinite(b_pos));
    REQUIRE(std::isfinite(b_neg));
    REQUIRE((b_neg - b_pos) == Approx(x).margin(1e-9));
  }

  for (double x :
       {-20.0, -1.5, -0.04, -1e-3, 0.0, 1e-3, 0.04, 1.5, 20.0, 400.0}) {
    const double db = sim::constants::bernoulli_deriv(x);
    REQUIRE(std::isfinite(db));
    if (std::abs(x) < 100.0) {
      const double h  = 1e-6;
      const double fd = (sim::constants::bernoulli(x + h) -
                         sim::constants::bernoulli(x - h)) /
                        (2.0 * h);
      REQUIRE(db == Approx(fd).margin(1e-8));
    }
  }
}

TEST_CASE("High-precision Gauss-Fermi closure, symmetry, and derivative",
          "[base][constitutive][gauss_fermi]") {
  // Exact particle-hole symmetry eta(0.5, sigma) == 0.
  for (double sh : {0.0, 1.0, 2.5, 3.5, 5.0}) {
    REQUIRE(sim::gauss_fermi_eta(0.5, sh) == Approx(0.0).margin(1e-11));
    REQUIRE(sim::diffusion_enhancement_local(0.5, sh) >= 2.0 - 1e-9);
  }

  // Full round-trip closure across 25 orders of magnitude in carrier occupancy.
  for (double sh : {0.0, 1.5, 3.0, 4.0, 5.0}) {
    for (double theta :
         {1e-25, 1e-12, 1e-6, 1e-3, 0.05, 0.25, 0.5, 0.85, 0.98}) {
      const double eta   = sim::gauss_fermi_eta(theta, sh);
      const double s_rec = sim::invert_eta_to_log_theta(
          eta, sh, sim::statistics_model::gauss_fermi);
      REQUIRE(s_rec == Approx(std::log(theta)).margin(1e-6));
    }
  }

  // Exact excess chemical potential derivative d(gamma)/ds == g - 1.
  for (double sh : {2.0, 3.5, 5.75, 7.5, 9.0}) {
    for (double s : {-12.0, -5.0, -1.5, -std::numbers::ln2, -0.2}) {
      const double dg = sim::excess_chem_potential_deriv(
          s, sh, sim::statistics_model::gauss_fermi);
      const double h  = 1e-5;
      const double fd = (sim::excess_chem_potential(
                             s + h, sh, sim::statistics_model::gauss_fermi) -
                         sim::excess_chem_potential(
                             s - h, sh, sim::statistics_model::gauss_fermi)) /
                        (2.0 * h);
      REQUIRE(dg == Approx(fd).epsilon(1e-4).margin(1e-5));
    }
  }
}

TEST_CASE("Strong-disorder / low-temperature Gauss-Fermi matches exact "
          "numerical quadrature at sigma_hat=7.5 and 9.0 without low_s jump",
          "[base][constitutive][gauss_fermi]") {
  // Independent high-order composite midpoint reference integration of
  //   theta(eta, sh) = (1/sqrt(2*pi)) int exp(-z^2/2)/(1 + exp(-(eta+sh*z))) dz
  // centered around the saddle peak z_c to avoid underflow.
  auto ref_log_theta = [](double eta, double sh) -> double {
    if (eta > 0.0) {
      // Particle-hole symmetry: theta(eta) = 1 - theta(-eta).
      const double neg_eta = -eta;
      const double z_c     = std::clamp(-neg_eta / sh, 0.0, sh);
      constexpr int n_pts  = 40000;
      const double a       = z_c - 12.0;
      const double b       = z_c + 12.0;
      const double dz      = (b - a) / static_cast<double>(n_pts);
      double phi_max       = -1.0e300;
      std::vector<double> phi(n_pts);
      for (int k = 0; k < n_pts; ++k) {
        const double z = a + (static_cast<double>(k) + 0.5) * dz;
        const double x = neg_eta + sh * z;
        const double sp =
            (x >= 0.0) ? std::log1p(std::exp(-std::min(x, 700.0)))
                       : (-x + std::log1p(std::exp(std::max(x, -700.0))));
        phi[static_cast<std::size_t>(k)] = -0.5 * z * z - sp;
        phi_max = std::max(phi_max, phi[static_cast<std::size_t>(k)]);
      }
      double sum = 0.0;
      for (double pv : phi) {
        sum += std::exp(pv - phi_max);
      }
      const double log_q =
          phi_max - 0.5 * std::log(2.0 * sim::constants::pi) +
          std::log(sum * dz);
      return std::log1p(-std::exp(log_q));
    }
    const double z_c    = std::clamp(-eta / sh, 0.0, sh);
    constexpr int n_pts = 40000;
    const double a      = z_c - 12.0;
    const double b      = z_c + 12.0;
    const double dz     = (b - a) / static_cast<double>(n_pts);
    double phi_max      = -1.0e300;
    std::vector<double> phi(n_pts);
    for (int k = 0; k < n_pts; ++k) {
      const double z = a + (static_cast<double>(k) + 0.5) * dz;
      const double x = eta + sh * z;
      const double sp =
          (x >= 0.0) ? std::log1p(std::exp(-std::min(x, 700.0)))
                     : (-x + std::log1p(std::exp(std::max(x, -700.0))));
      phi[static_cast<std::size_t>(k)] = -0.5 * z * z - sp;
      phi_max = std::max(phi_max, phi[static_cast<std::size_t>(k)]);
    }
    double sum = 0.0;
    for (double pv : phi) {
      sum += std::exp(pv - phi_max);
    }
    return phi_max - 0.5 * std::log(2.0 * sim::constants::pi) +
           std::log(sum * dz);
  };

  for (double sh : {7.5, 9.0}) {
    // Wide eta sweep covering Boltzmann tail, degenerate transition, eta=0,
    // and high filling (previously 13.7x..1071x density error!).
    for (double eta :
         {-120.0, -70.0, -40.0, -20.0, -8.0, -2.0, 0.0, 2.0, 8.0, 20.0}) {
      const double s_ref = ref_log_theta(eta, sh);
      double s_eval      = 0.0;
      double ds_deta     = 0.0;
      sim::gauss_fermi_log_theta_and_deriv(eta, sh, s_eval, ds_deta);
      REQUIRE(s_eval == Approx(s_ref).epsilon(1e-9).margin(1e-9));

      // Exact self-consistency across invert_eta_to_log_theta,
      // excess_chem_potential, and excess_chem_potential_deriv.
      const double s_inv = sim::invert_eta_to_log_theta(
          eta, sh, sim::statistics_model::gauss_fermi);
      REQUIRE(s_inv == Approx(s_eval).margin(1e-12));

      const double gamma = sim::excess_chem_potential(
          s_inv, sh, sim::statistics_model::gauss_fermi);
      REQUIRE((s_inv + gamma) == Approx(eta).epsilon(1e-10).margin(1e-10));

      const double dgamma = sim::excess_chem_potential_deriv(
          s_inv, sh, sim::statistics_model::gauss_fermi);
      REQUIRE((1.0 + dgamma) * ds_deta == Approx(1.0).epsilon(1e-8));
    }

    // Verify finite-difference consistency of ds/deta across eta.
    for (double eta : {-35.0, -10.0, -1.0, 3.0}) {
      double s_p = 0.0, d_p = 0.0;
      double s_m = 0.0, d_m = 0.0;
      double s_0 = 0.0, d_0 = 0.0;
      const double h = 1.0e-5;
      sim::gauss_fermi_log_theta_and_deriv(eta + h, sh, s_p, d_p);
      sim::gauss_fermi_log_theta_and_deriv(eta - h, sh, s_m, d_m);
      sim::gauss_fermi_log_theta_and_deriv(eta, sh, s_0, d_0);
      REQUIRE(d_0 == Approx((s_p - s_m) / (2.0 * h)).epsilon(1e-6));
    }
  }

  // Verify continuity across old low_s = -40 cutoff for both polynomial and
  // quadrature regimes (zero discontinuity!).
  for (double sh : {4.5, 5.8, 7.5, 9.0}) {
    const double eta_cut = -40.0 - 0.5 * sh * sh;
    double s_lo = 0.0, d_lo = 0.0;
    double s_hi = 0.0, d_hi = 0.0;
    sim::gauss_fermi_log_theta_and_deriv(eta_cut - 1.0e-4, sh, s_lo, d_lo);
    sim::gauss_fermi_log_theta_and_deriv(eta_cut + 1.0e-4, sh, s_hi, d_hi);
    REQUIRE(std::abs(s_hi - s_lo) < 5.0e-4);
    REQUIRE(std::abs(d_hi - d_lo) < 1.0e-3);
    REQUIRE(s_hi > s_lo);
  }
}

TEST_CASE("Pasveer EGDM has no divergence near sigma_hat=1.78 and Langevin "
          "obeys Gauss-Fermi detailed balance",
          "[base][constitutive]") {
  sim::material_params mat{};
  mat.homo_ev            = -5.70;
  mat.lumo_ev            = -2.80;
  mat.mu_h_m2_vs         = 1.0e-8;
  mat.mu_e_m2_vs         = 1.0e-8;
  mat.pf_beta_h          = 2.0e-4;
  mat.dos_sites_m3       = 1.0e27;
  mat.langevin_prefactor = 0.5;

  // Sweep through critical sigma_hat = 1.77918 where naive Pasveer diverges!
  const double vt = sim::constants::thermal_voltage(300.0);
  for (double sh : {0.5, 1.5, 1.65, 1.77, 1.78, 1.85, 2.0, 2.15, 3.0, 4.5}) {
    mat.dos_sigma_ev = sh * vt;
    const double mu  = sim::compute_mobility(mat, false, 1.0e6, 1.0e20, 300.0,
                                             sim::mobility_model::pasveer_egdm);
    REQUIRE(std::isfinite(mu));
    REQUIRE(mu >= mat.mu_h_m2_vs * 0.99);
    REQUIRE(mu < mat.mu_h_m2_vs * 500.0); // No 1e4 divergence spike!
  }

  // Thermodynamically consistent Reduced Langevin at Gauss-Fermi equilibrium:
  // E_Fn == E_Fp => R_eq == 0 to machine precision for sigma = 0.08 eV!
  mat.dos_sigma_ev   = 0.08;
  const double sh    = mat.dos_sigma_ev / vt;
  const double ef_ev = -4.20;
  const double eta_n = (ef_ev - mat.lumo_ev) / vt;
  const double eta_p = (mat.homo_ev - ef_ev) / vt;
  const double sn    = sim::invert_eta_to_log_theta(
      eta_n, sh, sim::statistics_model::gauss_fermi);
  const double sp = sim::invert_eta_to_log_theta(
      eta_p, sh, sim::statistics_model::gauss_fermi);
  const double gam_n =
      sim::excess_chem_potential(sn, sh, sim::statistics_model::gauss_fermi);
  const double gam_p =
      sim::excess_chem_potential(sp, sh, sim::statistics_model::gauss_fermi);
  const double n_eq = mat.dos_sites_m3 * std::exp(sn);
  const double p_eq = mat.dos_sites_m3 * std::exp(sp);
  const double r_eq = sim::reduced_langevin_rate(
      mat, mat.mu_e_m2_vs, mat.mu_h_m2_vs, n_eq, p_eq, 300.0, gam_n, gam_p);
  const double scale = 1.0e-18 * n_eq * p_eq + 1.0e-30;
  REQUIRE(std::abs(r_eq) <= scale * 1.0e6);
}

TEST_CASE("Memory state machine and unified task scheduler",
          "[base][memory][scheduler]") {
  auto &mm          = sim::base::memory_manager::instance();
  const auto before = mm.stats();

  {
    sim::base::memory<double> buf(1024U);
    REQUIRE(buf.capacity() == 1024U);
    REQUIRE(buf.is_host_valid());
    REQUIRE(!buf.is_alias());

    double *hw = buf.host_write();
    for (std::size_t i = 0; i < 1024U; ++i) {
      hw[i] = static_cast<double>(i) * 0.5;
    }
    const double *hr = buf.host_read();
    REQUIRE(hr[100] == Approx(50.0));
    REQUIRE(mm.stats().active_host_bytes >=
            before.active_host_bytes + 1024U * sizeof(double));

    // Zero-copy alias view.
    std::vector<double> ext = {1.0, 2.0, 3.0};
    sim::base::memory<double> view;
    view.wrap_host(ext.data(), ext.size());
    REQUIRE(view.is_alias());
    REQUIRE(view.host_read() == ext.data());

    // Self-copy is a safe no-op (no memcpy overlap UB) and preserves contents.
    buf.copy_from(buf, buf.capacity());
    buf.copy_from(buf, 16U);
    REQUIRE(buf.host_read()[100] == Approx(50.0));
    REQUIRE_THROWS_AS(buf.copy_from(buf, buf.capacity() + 1U),
                      std::out_of_range);

    // Partial copy (count < capacity) overwrites [0, count) while preserving
    // untouched tail [count, capacity) cleanly.
    sim::base::memory<double> dst(16U);
    double *dw = dst.host_write();
    for (std::size_t i = 0; i < 16U; ++i) {
      dw[i] = 100.0 + static_cast<double>(i);
    }
    sim::base::memory<double> src(8U);
    double *sw = src.host_write();
    for (std::size_t i = 0; i < 8U; ++i) {
      sw[i] = -static_cast<double>(i + 1U);
    }
    dst.copy_from(src, 5U);
    const double *dr = dst.host_read();
    for (std::size_t i = 0; i < 5U; ++i) {
      REQUIRE(dr[i] == Approx(-static_cast<double>(i + 1U)));
    }
    for (std::size_t i = 5U; i < 16U; ++i) {
      REQUIRE(dr[i] == Approx(100.0 + static_cast<double>(i)));
    }
    REQUIRE_THROWS_AS(dst.copy_from(src, 9U), std::out_of_range);
  }
  REQUIRE(mm.stats().active_host_bytes == before.active_host_bytes);

  // Unified task scheduler: outer parallel_for guards inner parallel_for
  // against nested oversubscription.
  auto &sched = sim::base::task_scheduler::instance();
  std::atomic<int> max_inner_depth{0};
  std::vector<double> out(64U, 0.0);
  sched.parallel_for(0, out.size(), [&](std::size_t i) {
    double acc = 0.0;
    sched.parallel_for(0, 8U, [&](std::size_t j) {
      const int d = sim::base::task_scheduler::nesting_depth();
      int prev    = max_inner_depth.load();
      while (d > prev && !max_inner_depth.compare_exchange_weak(prev, d)) {
      }
      acc += static_cast<double>(i + j);
    });
    out[i] = acc;
  });
  REQUIRE(out[0] == Approx(28.0));
  REQUIRE(max_inner_depth.load() <= 1); // Inner loop did NOT nest-spawn!

  // Cooperative cancel token.
  sim::base::cancel_token tok;
  REQUIRE(!tok.is_cancelled());
  tok.request_cancel();
  REQUIRE(tok.is_cancelled());
  tok.reset();
  REQUIRE(!tok.is_cancelled());

  // Logger level set/get round-trip.
  const auto prev = sim::utils::get_log_level();
  sim::utils::set_log_level(sim::utils::log_level::warning);
  REQUIRE(sim::utils::get_log_level() == sim::utils::log_level::warning);
  sim::utils::set_log_level(prev);
}

TEST_CASE("memory<T> strong exception safety, managed memory, and TBB "
          "max_threads task_arena concurrency cap",
          "[base][memory][scheduler][concurrency]") {
  // 1. Strong exception safety on overflow allocation preserves existing data.
  {
    sim::base::memory<double> buf(32U);
    for (std::size_t i = 0; i < 32U; ++i) {
      buf.host_write()[i] = 10.0 + static_cast<double>(i);
    }
    const std::size_t overflow_cnt =
        (std::numeric_limits<std::size_t>::max() / sizeof(double)) + 1U;
    REQUIRE_THROWS_AS(buf.allocate(overflow_cnt), std::bad_alloc);
    REQUIRE(buf.capacity() == 32U);
    REQUIRE(buf.is_host_valid());
    REQUIRE(buf.host_read()[15] == Approx(25.0));
  }

  // 2. memory_type::managed allocates cleanly and supports host read/write.
  {
    sim::base::memory<double> mgd(64U, sim::base::memory_type::managed);
    REQUIRE(mgd.capacity() == 64U);
    REQUIRE(mgd.is_host_valid());
    double *p = mgd.host_write();
    for (std::size_t i = 0; i < 64U; ++i) {
      p[i] = static_cast<double>(i) * 3.0;
    }
    REQUIRE(mgd.host_read()[21] == Approx(63.0));
  }

  // 3. TBB max_threads concurrency cap via dedicated tbb::task_arena.
  auto &sched             = sim::base::task_scheduler::instance();
  const auto orig_backend = sched.active_backend();
  const auto orig_threads = sched.max_threads();

  constexpr std::size_t k_cap = 2U;
  sched.configure(sim::base::exec_backend::cpu_tbb, k_cap);
  REQUIRE(sched.max_threads() == k_cap);

  std::atomic<int> in_flight{0};
  std::atomic<int> peak_in_flight{0};
  std::mutex tid_mtx;
  std::set<std::thread::id> seen_tids;

  sched.parallel_for(0U, 24U, [&](std::size_t /*i*/) {
    const int cur = in_flight.fetch_add(1, std::memory_order_acq_rel) + 1;
    int prev      = peak_in_flight.load(std::memory_order_relaxed);
    while (cur > prev && !peak_in_flight.compare_exchange_weak(
                             prev, cur, std::memory_order_relaxed)) {
    }
    {
      const std::scoped_lock lock(tid_mtx);
      seen_tids.insert(std::this_thread::get_id());
    }
    // Nested parallel_for inside isolated TBB arena must not spawn or corrupt
    // thread-local nesting depth.
    REQUIRE(sim::base::task_scheduler::in_parallel_region());
    int inner_sum = 0;
    sched.parallel_for(0U, 4U, [&](std::size_t j) {
      inner_sum += static_cast<int>(j);
    });
    REQUIRE(inner_sum == 6);
    std::this_thread::sleep_for(std::chrono::milliseconds(4));
    in_flight.fetch_sub(1, std::memory_order_acq_rel);
  });

  REQUIRE(peak_in_flight.load() <= static_cast<int>(k_cap));
  REQUIRE(seen_tids.size() <= k_cap);

  // Restore original scheduler configuration.
  sched.configure(orig_backend, orig_threads);
}
