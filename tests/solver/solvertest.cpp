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
#include <filesystem>

#include "base/constants.hpp"
#include "io/datainterface.hpp"
#include "solver/driftdiffusion.hpp"
#include "solver/excitonkinetics.hpp"
#include "solver/simulator.hpp"

namespace {

sim::device_stack make_single_layer_hole_sclc_stack(double thickness_nm,
                                                    double mu_h_m2_vs,
                                                    double eps_r) {
  sim::device_stack st{};
  st.name                 = "hole_only_sclc";
  st.temperature_k        = 300.0;
  st.anode_work_func_ev   = -5.20;
  st.cathode_work_func_ev = -5.20;

  sim::layer_spec layer{};
  layer.label                          = "HTL";
  layer.role                           = sim::layer_role::htl;
  layer.thickness_nm                   = thickness_nm;
  layer.is_emitting                    = true;
  layer.material.name                  = "HTL";
  layer.material.homo_ev               = -5.20;
  layer.material.lumo_ev               = -2.00;
  layer.material.mu_h_m2_vs            = mu_h_m2_vs;
  layer.material.mu_e_m2_vs            = 1.0e-12;
  layer.material.relative_permittivity = eps_r;
  layer.material.dos_sites_m3          = 1.0e27;
  layer.material.dos_sigma_ev          = 0.0;
  st.layers.push_back(layer);
  return st;
}

sim::device_stack make_three_layer_oled_stack() {
  sim::device_stack st{};
  st.name                 = "three_layer_green_oled";
  st.temperature_k        = 300.0;
  st.anode_work_func_ev   = -5.30;
  st.cathode_work_func_ev = -2.90;

  sim::layer_spec htl{};
  htl.label                          = "TAPC";
  htl.role                           = sim::layer_role::htl;
  htl.thickness_nm                   = 35.0;
  htl.material.name                  = "TAPC";
  htl.material.homo_ev               = -5.50;
  htl.material.lumo_ev               = -2.00;
  htl.material.mu_h_m2_vs            = 1.0e-6;
  htl.material.mu_e_m2_vs            = 1.0e-12;
  htl.material.relative_permittivity = 3.1;
  htl.material.dos_sigma_ev          = 0.07;
  htl.material.refractive_index_n    = 1.70;

  sim::layer_spec eml{};
  eml.label                          = "EML";
  eml.role                           = sim::layer_role::eml;
  eml.thickness_nm                   = 25.0;
  eml.is_emitting                    = true;
  eml.material.name                  = "TADF_Green";
  eml.material.homo_ev               = -5.70;
  eml.material.lumo_ev               = -2.80;
  eml.material.mu_h_m2_vs            = 2.0e-8;
  eml.material.mu_e_m2_vs            = 2.0e-8;
  eml.material.relative_permittivity = 3.2;
  eml.material.dos_sigma_ev          = 0.08;
  eml.material.langevin_prefactor    = 0.30;
  eml.material.plqy                  = 0.85;
  eml.material.lambda_em_nm          = 520.0;
  eml.material.fwhm_nm               = 60.0;
  eml.material.delta_est_ev          = 0.04;
  eml.material.refractive_index_n    = 1.76;

  sim::layer_spec etl{};
  etl.label                          = "PO-T2T";
  etl.role                           = sim::layer_role::etl;
  etl.thickness_nm                   = 45.0;
  etl.material.name                  = "PO-T2T";
  etl.material.homo_ev               = -7.00;
  etl.material.lumo_ev               = -3.00;
  etl.material.mu_h_m2_vs            = 1.0e-11;
  etl.material.mu_e_m2_vs            = 1.0e-7;
  etl.material.relative_permittivity = 3.3;
  etl.material.dos_sigma_ev          = 0.08;
  etl.material.refractive_index_n    = 1.76;

  st.layers = {htl, eml, etl};
  return st;
}

} // namespace

TEST_CASE("Multilayer heterojunction equilibrium has zero leakage current",
          "[solver][drift_diffusion]") {
  const auto                  st = make_three_layer_oled_stack();
  sim::drift_diffusion_solver solver;

  SECTION("Boltzmann statistics") {
    sim::dd_config cfg{};
    cfg.stats_mode = sim::statistics_model::boltzmann;
    const auto eq  = solver.solve_equilibrium(st, cfg);
    REQUIRE(eq.status == sim::solver_status::converged);
    REQUIRE(std::abs(eq.j_total_a_m2) < 1.0e-7);
  }

  SECTION("Gauss-Fermi generalized statistics") {
    sim::dd_config cfg{};
    cfg.stats_mode = sim::statistics_model::gauss_fermi;
    const auto eq  = solver.solve_equilibrium(st, cfg);
    REQUIRE(eq.status == sim::solver_status::converged);
    REQUIRE(std::abs(eq.j_total_a_m2) < 1.0e-7);
  }
}

TEST_CASE("Single-carrier hole-only SCLC matches analytical Mott-Gurney law",
          "[solver][drift_diffusion][sclc]") {
  const double thick_nm = 500.0;
  const double thick_m  = thick_nm * sim::constants::nm_to_m;
  const double mu_h     = 1.0e-8;
  const double eps_r    = 3.0;

  const auto st = make_single_layer_hole_sclc_stack(thick_nm, mu_h, eps_r);

  sim::dd_config cfg{};
  cfg.mobility_mode            = sim::mobility_model::constant;
  cfg.stats_mode               = sim::statistics_model::boltzmann;
  cfg.enable_bipolar           = false;
  cfg.enable_recomb            = false;
  cfg.enable_schottky_lowering = false;
  cfg.v_start_v                = 0.0;
  cfg.v_end_v                  = 15.0;
  cfg.v_step_v                 = 0.75;
  cfg.min_mesh_step_nm         = 0.5;
  cfg.max_mesh_step_nm         = 5.0;

  sim::drift_diffusion_solver solver;
  const auto                  res = solver.solve_jv_curve(st, cfg);
  REQUIRE(res.status == sim::solver_status::converged);
  REQUIRE(res.final_state.j_conservation_err < 1.0e-4);

  const double v_eval = res.final_state.voltage_v;
  const double j_mg   = (9.0 / 8.0) * sim::constants::vacuum_permittivity *
                        eps_r * mu_h * v_eval * v_eval /
                        (thick_m * thick_m * thick_m);
  const double ratio  = res.final_state.j_total_a_m2 / j_mg;
  REQUIRE(ratio > 0.95);
  REQUIRE(ratio < 1.15);

  double j_half = 0.0;
  for (const auto &pt : res.iv_curve) {
    if (std::abs(pt.voltage_v - 7.5) < 0.05) {
      j_half = pt.j_total_a_m2;
    }
  }
  REQUIRE(j_half > 0.0);
  const double quad_ratio = res.final_state.j_total_a_m2 / j_half;
  REQUIRE(quad_ratio > 3.7);
  REQUIRE(quad_ratio < 4.3);
}

TEST_CASE("Bipolar 3-layer OLED satisfies current conservation and EML recombination",
          "[solver][oled]") {
  const auto st = make_three_layer_oled_stack();

  sim::dd_config cfg{};
  cfg.mobility_mode = sim::mobility_model::poole_frenkel;
  cfg.stats_mode    = sim::statistics_model::gauss_fermi;
  cfg.v_start_v     = 0.0;
  cfg.v_end_v       = 5.0;
  cfg.v_step_v      = 0.25;

  sim::oled_simulator engine;
  const auto          full = engine.run_full_simulation(st, cfg);

  REQUIRE(full.success);
  REQUIRE(full.electrical.status == sim::solver_status::converged);
  REQUIRE(full.electrical.final_state.j_total_a_m2 > 0.0);
  REQUIRE(full.electrical.final_state.j_conservation_err < 1.0e-3);
  REQUIRE(full.electrical.final_state.charge_balance_gamma > 0.1);
  REQUIRE(full.electrical.final_state.charge_balance_gamma <= 1.0);
  REQUIRE(full.electrical.final_state.recomb_center_nm >= 30.0);
  REQUIRE(full.electrical.final_state.recomb_center_nm <= 65.0);

  REQUIRE(full.optical.success);
  REQUIRE(full.optical.outcoupling_efficiency > 0.05);
  REQUIRE(full.optical.outcoupling_efficiency < 0.50);
  REQUIRE(full.optical.cie_y > full.optical.cie_x);

  const double k_risc =
      sim::exciton_kinetics_solver::compute_k_risc(3.0e7, 0.0, 300.0);
  REQUIRE(k_risc == Approx(1.0e7).epsilon(1e-12));
  REQUIRE(full.eqe_max_percent > 1.0);
  REQUIRE(full.eqe_max_percent < 45.0);
}

TEST_CASE("Prior material library, stack parser, and Tian 2020 Green1 inversion",
          "[solver][inversion]") {
  const std::filesystem::path prior_path =
      std::filesystem::path(OLED_SIM_SOURCE_DIR) / "config" /
      "prior_materials.json";
  sim::prior_material_library prior_lib;
  std::string                 err;
  REQUIRE(prior_lib.load_from_file(prior_path.string(), &err));
  REQUIRE(prior_lib.size() >= 20);
  REQUIRE(prior_lib.lookup("TAPC").has_value());
  REQUIRE(prior_lib.lookup("PO-T2T").has_value());

  const std::string tian_green1_stack =
      "ITO/HAT-CN (10 nm)/TAPC (30 nm)/DEX (10 nm)/DEX:PO-T2T (20 nm)/"
      "PO-T2T (45 nm)/Liq (2 nm)/Al (120 nm)";
  auto bundle = sim::json_literature_provider::parse_stack_string(
      tian_green1_stack, "Green1", prior_lib);
  REQUIRE(bundle.stack.layers.size() == 4);

  bundle.target.von_exp_v        = 2.5;
  bundle.target.eqe_max_exp_pct  = 11.2;
  bundle.target.eqe_1000_exp_pct = 5.8;
  bundle.target.cie_x_exp        = 0.29;
  bundle.target.cie_y_exp        = 0.55;

  sim::dd_config dd_cfg{};
  dd_cfg.v_end_v  = 5.0;
  dd_cfg.v_step_v = 0.25;

  sim::inversion_config inv_cfg{};
  inv_cfg.max_evaluations = 30;
  inv_cfg.num_restarts    = 2;

  sim::oled_simulator engine;
  const auto inv = engine.invert_literature_device(bundle.stack, bundle.target,
                                                   dd_cfg, {}, {}, inv_cfg);

  REQUIRE(inv.success);
  REQUIRE(inv.best_loss <= inv.initial_loss + 1.0e-9);
  REQUIRE(inv.calibrated_sim.success);
  REQUIRE(inv.calibrated_sim.eqe_max_percent > 2.0);
  REQUIRE(inv.calibrated_sim.eqe_max_percent < 30.0);
}
