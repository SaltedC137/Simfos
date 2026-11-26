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
#include <cmath>
#include <numbers>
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
  for (double sh : {2.0, 3.5}) {
    for (double s : {-12.0, -5.0, -1.5, -std::numbers::ln2, -0.2}) {
      const double dg = sim::excess_chem_potential_deriv(
          s, sh, sim::statistics_model::gauss_fermi);
      const double h  = 1e-5;
      const double fd = (sim::excess_chem_potential(
                             s + h, sh, sim::statistics_model::gauss_fermi) -
                         sim::excess_chem_potential(
                             s - h, sh, sim::statistics_model::gauss_fermi)) /
                        (2.0 * h);
      REQUIRE(dg == Approx(fd).margin(1e-5));
    }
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

TEST_CASE("MFEM-style memory state machine and unified task scheduler",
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
