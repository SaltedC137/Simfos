#ifdef OLED_SIM_CATCH2_V3
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
using Catch::Approx;
#else
#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>
using Catch::Detail::Approx;
#endif

#include <cmath>

#include "base/constants.hpp"
#include "base/constitutive.hpp"
#include "utils/log.hpp"
#include "utils/mathutils.hpp"

TEST_CASE("Bernoulli function and derivative are overflow-safe and exact",
          "[base][math]") {
  REQUIRE(sim::constants::bernoulli(0.0) == Approx(1.0).epsilon(1e-12));
  REQUIRE(sim::constants::bernoulli_deriv(0.0) == Approx(-0.5).epsilon(1e-12));

  for (double x : {-500.0, -50.0, -1.0, -1e-5, 0.0, 1e-5, 1.0, 50.0, 500.0}) {
    const double b_pos = sim::constants::bernoulli(x);
    const double b_neg = sim::constants::bernoulli(-x);
    REQUIRE(std::isfinite(b_pos));
    REQUIRE(std::isfinite(b_neg));
    REQUIRE((b_neg - b_pos) == Approx(x).margin(1e-9));
  }

  for (double x : {-20.0, -1.5, 0.0, 1.5, 20.0, 400.0}) {
    const double db = sim::constants::bernoulli_deriv(x);
    REQUIRE(std::isfinite(db));
    if (std::abs(x) < 100.0) {
      const double h  = 1e-6;
      const double fd = (sim::constants::bernoulli(x + h) -
                         sim::constants::bernoulli(x - h)) /
                        (2.0 * h);
      REQUIRE(db == Approx(fd).margin(1e-7));
    }
  }
}

TEST_CASE(
    "Organic constitutive models (Poole-Frenkel, Pasveer EGDM, Gauss-Fermi)",
    "[base][constitutive]") {
  sim::material_params mat{};
  mat.mu_h_m2_vs        = 1.0e-8;
  mat.pf_beta_h         = 2.0e-4;
  mat.dos_sigma_ev      = 0.08;
  mat.dos_sites_m3      = 1.0e27;

  const double mu_const = sim::compute_mobility(
      mat, false, 1.0e7, 1.0e23, 300.0, sim::mobility_model::constant);
  const double mu_pf = sim::compute_mobility(
      mat, false, 1.0e7, 1.0e23, 300.0, sim::mobility_model::poole_frenkel);
  const double mu_egdm = sim::compute_mobility(
      mat, false, 1.0e7, 1.0e24, 300.0, sim::mobility_model::pasveer_egdm);

  REQUIRE(mu_const == Approx(1.0e-8));
  REQUIRE(mu_pf > mu_const);
  REQUIRE(mu_egdm > mu_const);

  // Gauss-Fermi particle-hole symmetry: eta(0.5) == 0 and g >= 1.
  REQUIRE(sim::gauss_fermi_eta(0.5, 3.0) == Approx(0.0).margin(1e-12));
  REQUIRE(sim::diffusion_enhancement_local(0.1, 3.0) > 1.0);

  // Logger level set/get round-trip.
  const auto prev = sim::utils::get_log_level();
  sim::utils::set_log_level(sim::utils::log_level::warning);
  REQUIRE(sim::utils::get_log_level() == sim::utils::log_level::warning);
  sim::utils::set_log_level(prev);
}
