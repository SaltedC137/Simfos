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
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <unordered_map>

#include "osim.hpp"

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
  eml.material.emitter_kind          = sim::emitter_type::tadf;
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

  st.layers                          = {htl, eml, etl};
  return st;
}

} // namespace

// ============================================================================
// 1. OPTICAL TMM ANALYTICAL GOLDEN TRUTHS (P0-2, P1-6)
// ============================================================================

TEST_CASE("Optical TMM matches uniform medium F=1, Barnes (1998) exact PEC "
          "mirror Purcell curves, and 5-channel energy conservation",
          "[solver][tmm][analytical]") {
  sim::optical_tmm_solver tmm;

  SECTION("Uniform unbounded dielectric has exact Purcell F == 1.000") {
    sim::device_stack st{};
    st.substrate_n          = 1.75;
    st.anode_n              = 1.75;
    st.anode_k              = 0.0;
    st.anode_thickness_nm   = 50.0;
    st.cathode_n            = 1.75;
    st.cathode_k            = 0.0;
    st.cathode_thickness_nm = 50.0;
    sim::layer_spec eml{};
    eml.thickness_nm                     = 40.0;
    eml.is_emitting                      = true;
    eml.material.refractive_index_n      = 1.75;
    eml.material.extinction_coeff_k      = 0.0;
    eml.material.lambda_em_nm            = 520.0;
    eml.material.dipole_horizontal_ratio = 2.0 / 3.0;
    st.layers.push_back(eml);

    // Note: behind cathode is air (n=1), so make cathode thick or test single
    // wavelength with matched index on both semi-infinite boundaries? Even with
    // air at the far side of cathode (index mismatch 1.75->1.0), verify Fresnel
    // reflection is bounded; to get true unbounded medium set n=1.0 everywhere!
    st.substrate_n                           = 1.0;
    st.anode_n                               = 1.0;
    st.cathode_n                             = 1.0;
    st.layers[0].material.refractive_index_n = 1.0;

    sim::tmm_config cfg{};
    cfg.lambda_min_nm   = 519.0;
    cfg.lambda_max_nm   = 521.0;
    cfg.num_wavelengths = 3;
    cfg.num_u_air       = 64;
    const auto r        = tmm.solve(st, cfg);
    REQUIRE(r.success);
    REQUIRE(r.purcell_factor[1] == Approx(1.0).margin(5e-4));
    const double sum_frac = r.air_mode_fraction + r.substrate_fraction +
                            r.waveguide_fraction + r.spp_fraction +
                            r.absorption_fraction;
    REQUIRE(sum_frac == Approx(1.0).margin(1e-10));
  }

  SECTION("Barnes (1998) exact analytical PEC mirror Purcell curves") {
    const double ne  = 1.75;
    const double lam = 520.0;

    for (double d_norm : {0.10, 0.25, 0.45, 0.70}) {
      const double d_nm = d_norm * lam / ne;
      const double x    = 4.0 * sim::constants::pi * d_norm;
      const double f_par_exact =
          1.0 - 1.5 * (std::sin(x) / x + std::cos(x) / (x * x) -
                       std::sin(x) / (x * x * x));
      const double f_perp_exact =
          1.0 - 3.0 * (std::cos(x) / (x * x) - std::sin(x) / (x * x * x));

      auto run_pec = [&](double horiz_ratio) -> double {
        sim::device_stack st{};
        st.substrate_n        = ne;
        st.anode_n            = ne;
        st.anode_k            = 0.0;
        st.anode_thickness_nm = 10.0;
        // Near-ideal PEC mirror (|n| = 1e4): r_s -> -1, r_p -> +1.
        st.cathode_n            = 1.0e-2;
        st.cathode_k            = 1.0e4;
        st.cathode_thickness_nm = 200.0;

        sim::layer_spec eml{};
        eml.thickness_nm = 2.0 * d_nm; // dipole at center -> d_nm from mirror
        eml.is_emitting  = true;
        eml.material.refractive_index_n      = ne;
        eml.material.extinction_coeff_k      = 0.0;
        eml.material.lambda_em_nm            = lam;
        eml.material.dipole_horizontal_ratio = horiz_ratio;
        st.layers.push_back(eml);

        sim::tmm_config cfg{};
        cfg.lambda_min_nm   = lam - 1.0;
        cfg.lambda_max_nm   = lam + 1.0;
        cfg.num_wavelengths = 3;
        cfg.num_u_air       = 64;
        cfg.num_u_substrate = 64;
        cfg.num_u_waveguide = 32;
        cfg.num_u_spp       = 32;
        const auto r        = tmm.solve(st, cfg);
        REQUIRE(r.success);
        return r.purcell_factor[1];
      };

      REQUIRE(run_pec(1.0) == Approx(f_par_exact).epsilon(0.01));
      REQUIRE(run_pec(0.0) == Approx(f_perp_exact).epsilon(0.01));
    }
  }

  SECTION("Realistic 3-layer OLED microcavity strictly conserves energy") {
    const auto st = make_three_layer_oled_stack();
    const auto r  = tmm.solve(st);
    REQUIRE(r.success);
    const double sum_frac = r.air_mode_fraction + r.substrate_fraction +
                            r.waveguide_fraction + r.spp_fraction +
                            r.absorption_fraction;
    REQUIRE(sum_frac == Approx(1.0).margin(1e-9));
    REQUIRE(r.luminous_efficacy_lm_w > 250.0);
    REQUIRE(r.luminous_efficacy_lm_w < 683.1);
  }

  SECTION("Top-emitting metal anode captures near-field quenching and "
          "conserves 5-channel energy") {
    auto st                   = make_three_layer_oled_stack();
    st.anode_n                = 0.13;
    st.anode_k                = 3.80; // Reflective Ag anode near thin HTL
    st.anode_thickness_nm     = 100.0;
    st.cathode_n              = 1.85;
    st.cathode_k              = 0.01; // Transparent top electrode
    st.cathode_thickness_nm   = 80.0;
    st.layers[0].thickness_nm = 12.0; // Emitter close to lossy metal anode

    const auto r = tmm.solve(st);
    REQUIRE(r.success);
    REQUIRE(r.spp_fraction > 0.05);
    const double sum_frac = r.air_mode_fraction + r.substrate_fraction +
                            r.waveguide_fraction + r.spp_fraction +
                            r.absorption_fraction;
    REQUIRE(sum_frac == Approx(1.0).margin(1e-9));
  }
}

// ============================================================================
// 2. EXCITON KINETICS ANALYTICAL GOLDEN TRUTHS (P0-1, P0-4)
// ============================================================================

TEST_CASE("Exciton kinetics obeys PLQY monotonicity, Baldo TTA J50, and "
          "detailed balance",
          "[solver][exciton][analytical]") {
  sim::exciton_kinetics_solver exc_solver;

  SECTION(
      "Higher PLQY strictly increases EQE under Purcell enhancement (P0-1)") {
    sim::tmm_result opt{};
    opt.success                = true;
    opt.mean_purcell_factor    = 1.35;
    opt.outcoupling_efficiency = 0.25;
    opt.luminous_efficacy_lm_w = 500.0;
    opt.mean_photon_energy_ev  = 2.38;

    sim::dd_result elec{};
    for (auto kind :
         {sim::emitter_type::tadf, sim::emitter_type::phosphorescence,
          sim::emitter_type::fluorescence}) {
      double prev_eqe = -1.0;
      for (double q0 : {0.20, 0.50, 0.80, 0.95}) {
        auto st                            = make_three_layer_oled_stack();
        st.layers[1].material.plqy         = q0;
        st.layers[1].material.emitter_kind = kind;
        opt.cavity_plqy                    = (opt.mean_purcell_factor * q0) /
                          (1.0 - q0 + opt.mean_purcell_factor * q0);

        sim::exciton_params ep{};
        ep.emitter_kind         = kind;
        ep.anchor_rates_to_plqy = true;
        ep.delta_est_ev         = 0.04;
        const auto res          = exc_solver.solve(st, elec, opt, ep);
        REQUIRE(res.success);
        REQUIRE(res.eqe_max > prev_eqe);
        prev_eqe = res.eqe_max;
      }
    }
  }

  SECTION(
      "Baldo (2000) analytical phosphorescent TTA J50 = 4*q*d/(k_TTA*tau^2)") {
    auto st                            = make_three_layer_oled_stack();
    st.layers[1].thickness_nm          = 20.0;
    st.layers[1].material.plqy         = 1.0;
    st.layers[1].material.emitter_kind = sim::emitter_type::phosphorescence;

    sim::tmm_result opt{};
    opt.success                = true;
    opt.mean_purcell_factor    = 1.0;
    opt.cavity_plqy            = 1.0;
    opt.outcoupling_efficiency = 0.25;
    opt.luminous_efficacy_lm_w = 500.0;
    opt.mean_photon_energy_ev  = 2.38;

    sim::exciton_params ep{};
    ep.emitter_kind         = sim::emitter_type::phosphorescence;
    ep.kr_t_inv_s           = 1.0e6; // tau_T = 1 us
    ep.knr_t_inv_s          = 0.0;
    ep.k_tta_m3_s           = 3.0e-18;
    ep.k_tpa_m3_s           = 0.0;
    ep.k_sta_m3_s           = 0.0;
    ep.k_spa_m3_s           = 0.0;
    ep.tta_singlet_fraction = 0.0; // Pure Baldo triplet annihilation
    ep.anchor_rates_to_plqy = false;

    const auto res          = exc_solver.solve(st, {}, opt, ep);
    REQUIRE(res.success);

    const double d_m      = 20.0 * sim::constants::nm_to_m;
    const double tau_t    = 1.0 / ep.kr_t_inv_s;
    const double j50_a_m2 = (4.0 * sim::constants::elementary_charge * d_m) /
                            (ep.k_tta_m3_s * tau_t * tau_t);
    const double j50_exact = j50_a_m2 * sim::constants::a_m2_to_ma_cm2;
    REQUIRE(res.j50_ma_cm2 == Approx(j50_exact).epsilon(0.03));
  }

  SECTION(
      "Non-zero Delta E_ST detailed balance and TTA->S1 upconversion boost") {
    const double vt = sim::constants::thermal_voltage(300.0);
    const double k_risc =
        sim::exciton_kinetics_solver::compute_k_risc(3.0e7, 0.08, 300.0);
    REQUIRE(k_risc == Approx(1.0e7 * std::exp(-0.08 / vt)).epsilon(1e-12));

    // Negative rate rejected safely (P0-4).
    auto st = make_three_layer_oled_stack();
    sim::tmm_result opt{};
    opt.success = true;
    sim::exciton_params bad{};
    bad.k_tta_m3_s = -1.0;
    REQUIRE(!exc_solver.solve(st, {}, opt, bad).success);
  }

  SECTION("Explicit tadf override works on phosphorescent and fluorescent "
          "materials while auto_detect inherits material kind") {
    sim::tmm_result opt{};
    opt.success                = true;
    opt.mean_purcell_factor    = 1.20;
    opt.cavity_plqy            = 0.85;
    opt.outcoupling_efficiency = 0.25;
    opt.luminous_efficacy_lm_w = 500.0;
    opt.mean_photon_energy_ev  = 2.38;

    for (auto base_kind :
         {sim::emitter_type::phosphorescence, sim::emitter_type::fluorescence}) {
      auto st                            = make_three_layer_oled_stack();
      st.layers[1].material.emitter_kind = base_kind;
      st.layers[1].material.delta_est_ev = 0.04;

      // Default auto_detect inherits material's phosphorescence / fluorescence:
      // k_risc == 0!
      sim::exciton_params ep_auto{};
      REQUIRE(ep_auto.emitter_kind == sim::emitter_type::auto_detect);
      const auto r_auto = exc_solver.solve(st, {}, opt, ep_auto);
      REQUIRE(r_auto.success);
      REQUIRE(r_auto.k_risc_inv_s == Approx(0.0).margin(1e-12));

      // Explicit override to TADF must activate RISC (k_risc > 0) even though
      // material.emitter_kind is phosphorescence / fluorescence!
      sim::exciton_params ep_tadf{};
      ep_tadf.emitter_kind = sim::emitter_type::tadf;
      ep_tadf.delta_est_ev = 0.04;
      const auto r_tadf    = exc_solver.solve(st, {}, opt, ep_tadf);
      REQUIRE(r_tadf.success);
      REQUIRE(r_tadf.k_risc_inv_s > 1.0e6);
      if (base_kind == sim::emitter_type::fluorescence) {
        // TADF harvests triplets -> strictly higher EQE than fluorescence!
        REQUIRE(r_tadf.eqe_max > r_auto.eqe_max * 2.0);
      }
    }

    // Also verify end-to-end through oled_simulator::run_full_simulation.
    auto st_phos = make_three_layer_oled_stack();
    st_phos.layers[1].material.emitter_kind = sim::emitter_type::phosphorescence;
    sim::dd_config dd_cfg{};
    dd_cfg.v_end_v  = 4.5;
    dd_cfg.v_step_v = 0.5;
    sim::oled_simulator engine;

    const auto full_auto = engine.run_full_simulation(st_phos, dd_cfg);
    REQUIRE(full_auto.success);
    REQUIRE(full_auto.exciton.k_risc_inv_s == Approx(0.0).margin(1e-12));

    sim::exciton_params override_tadf{};
    override_tadf.emitter_kind = sim::emitter_type::tadf;
    const auto full_tadf =
        engine.run_full_simulation(st_phos, dd_cfg, {}, override_tadf);
    REQUIRE(full_tadf.success);
    REQUIRE(full_tadf.exciton.k_risc_inv_s > 1.0e6);
  }
}

// ============================================================================
// 3. DRIFT-DIFFUSION ANALYTICAL & NUMERICAL VERIFICATION
// ============================================================================

TEST_CASE("Multilayer heterojunction equilibrium has zero leakage even with "
          "Gauss-Fermi, Langevin, and Schottky lowering enabled",
          "[solver][drift_diffusion]") {
  const auto st = make_three_layer_oled_stack();
  sim::drift_diffusion_solver solver;

  for (auto stat :
       {sim::statistics_model::boltzmann, sim::statistics_model::gauss_fermi}) {
    sim::dd_config cfg{};
    cfg.stats_mode               = stat;
    cfg.enable_recomb            = true;
    cfg.enable_schottky_lowering = true;
    const auto eq                = solver.solve_equilibrium(st, cfg);
    REQUIRE(eq.status == sim::solver_status::converged);
    REQUIRE(std::abs(eq.j_total_a_m2) < 1.0e-7);
  }
}

TEST_CASE("Single-carrier hole-only SCLC matches Mott-Gurney, zeroes cathode "
          "electron flux, and converges with mesh refinement",
          "[solver][drift_diffusion][sclc]") {
  const double thick_nm = 500.0;
  const double thick_m  = thick_nm * sim::constants::nm_to_m;
  const double mu_h     = 1.0e-8;
  const double eps_r    = 3.0;
  const auto st = make_single_layer_hole_sclc_stack(thick_nm, mu_h, eps_r);

  sim::drift_diffusion_solver solver;
  auto run_with_step = [&](double max_h_nm) {
    sim::dd_config cfg{};
    cfg.mobility_mode            = sim::mobility_model::constant;
    cfg.stats_mode               = sim::statistics_model::boltzmann;
    cfg.mesh_mode                = sim::mesh_grading_mode::tanh_interface;
    cfg.enable_bipolar           = false;
    cfg.enable_recomb            = false;
    cfg.enable_schottky_lowering = false;
    cfg.v_start_v                = 0.0;
    cfg.v_end_v                  = 15.0;
    cfg.v_step_v                 = 1.5;
    cfg.min_mesh_step_nm         = 0.25 * max_h_nm;
    cfg.max_mesh_step_nm         = max_h_nm;
    return solver.solve_jv_curve(st, cfg);
  };

  const auto res_coarse = run_with_step(20.0);
  const auto res_fine   = run_with_step(4.0);
  const auto res_ultra  = run_with_step(1.5);
  REQUIRE(res_coarse.status == sim::solver_status::converged);
  REQUIRE(res_fine.status == sim::solver_status::converged);
  REQUIRE(res_ultra.status == sim::solver_status::converged);
  // P0-6: unipolar mode must have identically zero cathode electron current!
  REQUIRE(res_fine.final_state.j_electron_a_m2 == Approx(0.0).margin(1e-18));
  REQUIRE(res_fine.final_state.j_conservation_err < 1.0e-4);

  // Monotonic spatial mesh convergence toward continuum limit.
  const double err_coarse = std::abs(res_coarse.final_state.j_total_a_m2 -
                                     res_ultra.final_state.j_total_a_m2);
  const double err_fine   = std::abs(res_fine.final_state.j_total_a_m2 -
                                     res_ultra.final_state.j_total_a_m2);
  REQUIRE(err_fine < err_coarse);

  const double v_eval = res_ultra.final_state.voltage_v;
  const double j_mg   = (9.0 / 8.0) * sim::constants::vacuum_permittivity *
                      eps_r * mu_h * v_eval * v_eval /
                      (thick_m * thick_m * thick_m);
  const double ratio = res_ultra.final_state.j_total_a_m2 / j_mg;
  REQUIRE(ratio > 0.96);
  REQUIRE(ratio < 1.15);
}

TEST_CASE("Analytic 3x3 block-tridiagonal Jacobian matches 3-color FD Jacobian "
          "and bidirectional J-V sweep works",
          "[solver][jacobian][sweep]") {
  const auto st = make_three_layer_oled_stack();
  sim::dd_config cfg{};
  cfg.mobility_mode            = sim::mobility_model::poole_frenkel;
  cfg.stats_mode               = sim::statistics_model::gauss_fermi;
  cfg.enable_schottky_lowering = true;
  cfg.v_start_v                = -1.0;
  cfg.v_end_v                  = 4.5;
  cfg.v_step_v                 = 0.5;

  // Compare analytic vs 3-color FD Jacobian on a biased workspace.
  auto ws_a = sim::assembly::dd_assembler::create_workspace(st, cfg);
  auto ws_f = sim::assembly::dd_assembler::create_workspace(st, cfg);
  for (std::size_t i = 0; i < ws_a.grid.num_cells(); ++i) {
    const double frac = ws_a.grid.z_m[i] / ws_a.grid.total_length_m;
    ws_a.state[i] = sim::linalg::vec3(15.0 * (1.0 - frac), -12.0 - 4.0 * frac,
                                      -10.0 - 5.0 * (1.0 - frac));
  }
  ws_f.state = ws_a.state;
  sim::assembly::dd_assembler::evaluate_residuals(ws_a, st, cfg, 3.0,
                                                  ws_a.state, ws_a.residual);
  ws_f.residual = ws_a.residual;

  sim::assembly::dd_assembler::assemble_jacobian_analytic(ws_a, st, cfg, 3.0);
  sim::assembly::dd_assembler::assemble_jacobian_3color(ws_f, st, cfg, 3.0);

  double max_rel = 0.0;
  for (std::size_t i = 0; i < ws_a.grid.num_cells(); ++i) {
    const double dn = (ws_a.coupled_linear_solver.diag(i) -
                       ws_f.coupled_linear_solver.diag(i))
                          .norm();
    const double sc =
        std::max(ws_f.coupled_linear_solver.diag(i).norm(), 1.0e-12);
    max_rel = std::max(max_rel, dn / sc);
  }
  REQUIRE(max_rel < 1.0e-3);

  // Bidirectional negative-to-positive full coupled simulation (P1-4, P0-3).
  sim::oled_simulator engine;
  const auto full = engine.run_full_simulation(st, cfg);
  REQUIRE(full.success);
  REQUIRE(full.electrical.iv_curve.front().voltage_v ==
          Approx(-1.0).margin(1e-6));
  REQUIRE(full.electrical.iv_curve.back().voltage_v ==
          Approx(4.5).margin(1e-6));
  REQUIRE(full.electrical.final_state.j_conservation_err < 1.0e-3);
  REQUIRE(full.von_v > 1.5);
  REQUIRE(full.von_v < 4.5);
  REQUIRE(full.eqe_max_percent > 2.0);
  REQUIRE(full.eqe_max_percent < 40.0);
}

// ============================================================================
// 4. NERRE LITERATURE PARSER & SYNTHETIC GROUND-TRUTH INVERSION (P0-9..P0-13)
// ============================================================================

TEST_CASE("Stack parser preserves Ir(MDQ)2(acac), PEDOT:PSS HIL, n-doped "
          "Bphen:LiH ETL, and real NERRE JSON records",
          "[io][parser]") {
  const std::filesystem::path prior_path =
      std::filesystem::path(OLED_SIM_SOURCE_DIR) / "config" /
      "prior_materials.json";
  sim::prior_material_library prior_lib;
  std::string err;
  REQUIRE(prior_lib.load_from_file(prior_path.string(), &err));

  // P0-9 & P0-10: Tian 2020 Red5 has Ir(MDQ)2(acac) AND Bphen:0.1wt% LiH!
  const std::string red5_stack =
      "ITO/HAT-CN (10 nm)/TAPC (30 nm)/DEX (10 nm)/"
      "DEX:PO-T2T:Ir(MDQ)2(acac) (1:1, 5wt%, 20 nm)/"
      "PO-T2T (5 nm)/Bphen:0.1wt% LiH (45 nm)/Al (120 nm)";
  const auto red5 = sim::json_literature_provider::parse_stack_string(
      red5_stack, "Red5", prior_lib);

  int eml_count        = 0;
  bool found_red_eml   = false;
  bool found_ndoped    = false;
  bool found_hatcn_opt = false;
  for (const auto &l : red5.stack.layers) {
    if (l.optical_only && l.label == "HAT-CN") {
      found_hatcn_opt = true;
    }
    if (l.is_emitting) {
      ++eml_count;
      if (l.material.lambda_em_nm > 590.0 &&
          l.material.emitter_kind == sim::emitter_type::phosphorescence) {
        found_red_eml = true;
      }
    }
    if (l.label.find("Bphen") != std::string::npos) {
      REQUIRE(!l.is_emitting);
      REQUIRE(l.role == sim::layer_role::etl);
      REQUIRE(l.material.doping_net_m3 > 0.0);
      found_ndoped = true;
    }
  }
  REQUIRE(eml_count == 1);
  REQUIRE(found_red_eml);
  REQUIRE(found_ndoped);
  REQUIRE(found_hatcn_opt);

  // P0-10: PEDOT:PSS must resolve as HIL, never hijacking EML.
  const std::string pedot_stack =
      "ITO/PEDOT:PSS (30 nm)/TAPC (20 nm)/CBP:Ir(ppy)3 (20 nm)/TPBi (40 nm)/"
      "LiF (1 nm)/Al (100 nm)";
  const auto ped = sim::json_literature_provider::parse_stack_string(
      pedot_stack, "PEDOT_Test", prior_lib);
  REQUIRE(ped.stack.layers.front().role == sim::layer_role::hil);
  REQUIRE(!ped.stack.layers.front().is_emitting);

  // P0-11 & P0-12: Real Chapran 2019 JSON if present in repo workspace.
  const std::filesystem::path chapran_json =
      std::filesystem::path(OLED_SIM_SOURCE_DIR) / ".." / ".." / "output" /
      "workbench" / "runs" / "chapran2019__抽取_004.json";
  if (std::filesystem::is_regular_file(chapran_json)) {
    sim::json_literature_provider prov(chapran_json.string(), prior_lib);
    const auto b2 = prov.load_device("B2");
    REQUIRE(b2.has_value());
    // "≈0.01" string deltaEST parsed cleanly (P0-11)!
    bool found_dest = false;
    for (const auto &l : b2->stack.layers) {
      if (l.is_emitting) {
        REQUIRE(l.material.delta_est_ev == Approx(0.01).margin(1e-4));
        REQUIRE(l.material.lambda_em_nm < 500.0); // Blue, NOT 520 nm!
        found_dest = true;
      }
    }
    REQUIRE(found_dest);

    // G2 EQE classification: EQE_max >= EQE@1000 == 12% (P0-12)!
    const auto g2 = prov.load_device("G2");
    REQUIRE(g2.has_value());
    REQUIRE(g2->target.eqe_1000_exp_pct == Approx(12.0));
    REQUIRE(g2->target.eqe_max_exp_pct >= g2->target.eqe_1000_exp_pct);
  }
}

TEST_CASE("Synthetic ground-truth parameter inversion strictly reduces loss "
          "and recovers target EQE and Von",
          "[solver][inversion]") {
  // Generate synthetic experimental targets from a known ground-truth device.
  auto truth_stack                          = make_three_layer_oled_stack();
  truth_stack.layers[1].material.plqy       = 0.65;
  truth_stack.layers[1].material.mu_h_m2_vs = 4.0e-8;
  truth_stack.layers[1].material.mu_e_m2_vs = 4.0e-8;

  sim::dd_config dd_cfg{};
  dd_cfg.v_end_v  = 5.0;
  dd_cfg.v_step_v = 0.25;

  sim::oled_simulator engine;
  const auto truth_sim = engine.run_full_simulation(truth_stack, dd_cfg);
  REQUIRE(truth_sim.success);

  sim::experimental_target target{};
  target.device_label     = "synthetic_truth";
  target.von_exp_v        = truth_sim.von_v;
  target.eqe_max_exp_pct  = truth_sim.eqe_max_percent;
  target.eqe_1000_exp_pct = truth_sim.exciton.eqe_at_1000 * 100.0;

  // Perturb initial guess strongly away from truth (including eta=1.0 on upper
  // boundary to test P0-13 logit no-collapse!).
  auto init_stack                                  = truth_stack;
  init_stack.layers[1].material.plqy               = 0.30;
  init_stack.layers[1].material.langevin_prefactor = 1.0;

  sim::inversion_config inv_cfg{};
  inv_cfg.max_evaluations = 48;
  inv_cfg.num_restarts    = 2;
  inv_cfg.map_prior_reg   = 1.0e-4;

  const auto inv = engine.invert_literature_device(init_stack, target, dd_cfg,
                                                   {}, {}, inv_cfg);
  REQUIRE(inv.success);
  REQUIRE(inv.best_loss < inv.initial_loss * 0.35);
  REQUIRE(inv.calibrated_sim.eqe_max_percent ==
          Approx(truth_sim.eqe_max_percent).epsilon(0.15));
}

TEST_CASE("Parameter inversion clamps low-voltage JV targets to curve.front() "
          "and strictly honors budget and cancellation",
          "[solver][inversion]") {
  const auto st = make_three_layer_oled_stack();
  sim::dd_config dd_cfg{};
  dd_cfg.v_start_v = 2.0;
  dd_cfg.v_end_v   = 5.0;
  dd_cfg.v_step_v  = 0.5;

  sim::oled_simulator engine;
  const auto ref_sim = engine.run_full_simulation(st, dd_cfg);
  REQUIRE(ref_sim.success);
  REQUIRE(!ref_sim.electrical.iv_curve.empty());
  const double j_front =
      std::max(ref_sim.electrical.iv_curve.front().j_total_ma_cm2, 1.0e-9);
  const double j_back =
      std::max(ref_sim.electrical.iv_curve.back().j_total_ma_cm2, 1.0e-9);
  REQUIRE(j_back > j_front * 100.0);

  // Target point strictly below curve.front().voltage_v (0.5 V < 2.0 V) with
  // current matching curve.front(): loss must be ~0 (not extrapolated from
  // curve.back()!).
  sim::experimental_target low_v_target{};
  low_v_target.device_label    = "low_v_clamp_test";
  low_v_target.jv_exp_v_ma_cm2 = {{0.5, j_front}};

  sim::inversion_config tiny_cfg{};
  tiny_cfg.max_evaluations = 4;
  tiny_cfg.num_restarts    = 1;
  tiny_cfg.map_prior_reg   = 0.0;

  const auto inv = engine.invert_literature_device(st, low_v_target, dd_cfg, {},
                                                   {}, tiny_cfg);
  REQUIRE(inv.success);
  REQUIRE(inv.initial_loss < 1.0e-6);
  REQUIRE(inv.best_loss <= inv.initial_loss + 1.0e-12);
  // Strict evaluation budget compliance even inside initial simplex build!
  REQUIRE(inv.evaluations <= tiny_cfg.max_evaluations);

  // Verify pre-set cancel_flag stops optimization immediately with 0 search
  // evaluations.
  std::atomic<bool> cancel{true};
  dd_cfg.cancel_flag = &cancel;
  const auto inv_cancelled = engine.invert_literature_device(
      st, low_v_target, dd_cfg, {}, {}, tiny_cfg);
  REQUIRE(!inv_cancelled.success);
  REQUIRE(inv_cancelled.evaluations == 0);
}

// ============================================================================
// 5. REGRESSION TESTS FOR PARSER, LITERATURE JSON, DD CONVERGENCE & CANCEL
// ============================================================================

namespace {

struct scoped_temp_file {
  std::filesystem::path path;
  explicit scoped_temp_file(std::filesystem::path p) : path(std::move(p)) {}
  ~scoped_temp_file() {
    std::error_code ec;
    std::filesystem::remove(path, ec);
  }
};

} // namespace

TEST_CASE("Host vs emitter role separation, Host:Guest EML, Mg:Ag cathode, "
          "Unicode Angstrom, nested modifier parens, and PEDOT:PSS override",
          "[io][parser][regression]") {
  const std::filesystem::path prior_path =
      std::filesystem::path(OLED_SIM_SOURCE_DIR) / "config" /
      "prior_materials.json";
  sim::prior_material_library prior_lib;
  std::string err;
  REQUIRE(prior_lib.load_from_file(prior_path.string(), &err));

  SECTION("CBP host role is layer_role::host and exports role=='host' in JSON") {
    const auto cbp = prior_lib.lookup("CBP");
    REQUIRE(cbp.has_value());
    REQUIRE(cbp->role == sim::layer_role::host);
    REQUIRE(sim::io::role_to_string(sim::layer_role::host) == "host");
    REQUIRE(sim::io::parse_role("host") == sim::layer_role::host);
    REQUIRE(sim::io::parse_role("emitter") == sim::layer_role::eml);

    const auto b = sim::json_literature_provider::parse_stack_string(
        "ITO/TAPC (30 nm)/CBP (10 nm)/CBP:Ir(ppy)3 (20 nm)/TPBi (40 nm)/"
        "LiF (1 nm)/Al (100 nm)",
        "HostRoleCheck", prior_lib);
    REQUIRE(b.stack.layers.size() == 4U);
    REQUIRE(b.stack.layers[1].label == "CBP");
    REQUIRE(b.stack.layers[1].role == sim::layer_role::host);
    REQUIRE(!b.stack.layers[1].is_emitting);

    const std::string dumped = sim::to_json_string(b.stack, -1);
    REQUIRE(dumped.find("\"role\":\"host\"") != std::string::npos);
  }

  SECTION("CBP:Ir(ppy)3 inherits phosphorescence, 514 nm, PLQY 0.95, k_risc==0") {
    const auto b = sim::json_literature_provider::parse_stack_string(
        "ITO/TAPC (30 nm)/CBP:Ir(ppy)3 (20 nm)/TPBi (40 nm)/LiF (1 nm)/Al (100 nm)",
        "PhOLED_Irppy3", prior_lib);
    REQUIRE(b.stack.layers.size() == 3U);
    const auto &eml = b.stack.layers[1];
    REQUIRE(eml.is_emitting);
    REQUIRE(eml.role == sim::layer_role::eml);
    REQUIRE(eml.material.emitter_kind == sim::emitter_type::phosphorescence);
    REQUIRE(eml.material.lambda_em_nm == Approx(514.0).margin(1.0));
    REQUIRE(eml.material.plqy == Approx(0.95).margin(0.01));
    REQUIRE(eml.material.delta_est_ev == Approx(0.0).margin(1e-6));
    // Host transport/electronic levels preserved from CBP (not exciplex formula).
    REQUIRE(eml.material.homo_ev == Approx(-6.00).margin(1e-3));
    REQUIRE(eml.material.lumo_ev == Approx(-2.60).margin(1e-3));

    sim::dd_config dd_cfg{};
    dd_cfg.v_end_v  = 5.5;
    dd_cfg.v_step_v = 0.25;
    sim::oled_simulator engine;
    const auto res = engine.run_full_simulation(b.stack, dd_cfg);
    REQUIRE(res.success);
    REQUIRE(res.exciton.k_risc_inv_s == Approx(0.0).margin(1e-12));
    REQUIRE(res.eqe_max_percent > 10.0);
  }

  SECTION("Single-component 4CzIPN EML + Mg:Ag (100 nm) cathode") {
    const auto b = sim::json_literature_provider::parse_stack_string(
        "ITO/TAPC (30 nm)/4CzIPN (20 nm)/PO-T2T (40 nm)/Mg:Ag (100 nm)",
        "Neat4CzIPN_MgAg", prior_lib);
    REQUIRE(b.stack.layers.size() == 3U);
    int eml_cnt = 0;
    for (const auto &l : b.stack.layers) {
      if (l.is_emitting) {
        ++eml_cnt;
      }
    }
    REQUIRE(eml_cnt == 1);
    REQUIRE(b.stack.layers[1].label == "4CzIPN");
    REQUIRE(b.stack.layers[1].is_emitting);
    REQUIRE(b.stack.layers[1].role == sim::layer_role::eml);
    REQUIRE(b.stack.cathode_work_func_ev == Approx(-3.70).margin(0.05));
    REQUIRE(b.stack.cathode_thickness_nm == Approx(100.0).margin(1e-6));
    REQUIRE(b.stack.cathode_k > 3.0);

    sim::dd_config dd_cfg{};
    dd_cfg.v_end_v  = 5.5;
    dd_cfg.v_step_v = 0.25;
    sim::oled_simulator engine;
    const auto res = engine.run_full_simulation(b.stack, dd_cfg);
    REQUIRE(res.success);
    // Bare Mg:Ag (-3.70 eV) on unified PO-T2T (-2.80 eV) carries a realistic
    // 0.90 eV electron injection barrier at 5.5 V (moderate charge balance).
    REQUIRE(res.eqe_max_percent > 2.0);
    REQUIRE(res.eqe_max_percent < 35.0);
  }

  SECTION("Unicode U+212B Angstrom, nested modifier parens, conc prefix, "
          "FTO/Ca electrodes, PEDOT:PSS lit override, and deterministic blend lit") {
    // U+212B Angstrom sign (UTF-8: 0xE2 0x84 0xAB) -> 10 A == 1.0 nm LiF EIL.
    const std::string stack_ang =
        "FTO/PEDOT:PSS (30 nm (nominal))/5 wt% 4CzIPN (20 nm)/TPBi (40 nm)/"
        "LiF (10 \xE2\x84\xAB)/Ca (100 nm)";
    std::unordered_map<std::string, sim::material_params> lit_mats;
    sim::material_params ped_override = *prior_lib.lookup("PEDOT:PSS");
    ped_override.work_function_ev     = -5.25;
    ped_override.homo_ev              = -5.25;
    ped_override.provenance           = "literature+lit_homo";
    lit_mats["PEDOT:PSS"]             = ped_override;

    const auto b = sim::json_literature_provider::parse_stack_string(
        stack_ang, "UnicodeAndOverrides", prior_lib, lit_mats);
    REQUIRE(b.stack.layers.size() == 3U);
    REQUIRE(b.stack.layers[0].label == "PEDOT:PSS");
    REQUIRE(b.stack.layers[0].role == sim::layer_role::hil);
    REQUIRE(b.stack.layers[0].thickness_nm == Approx(30.0).margin(1e-6));
    REQUIRE(b.stack.layers[0].material.homo_ev == Approx(-5.25).margin(1e-6));
    REQUIRE(b.stack.layers[1].label == "4CzIPN");
    REQUIRE(b.stack.layers[1].is_emitting);
    REQUIRE(b.stack.layers[1].material.doping_wt_percent == Approx(5.0));
    REQUIRE(b.stack.cathode_work_func_ev == Approx(-2.90).margin(0.05));

    // Deterministic blend lit_materials matching: Ir(ppy)3 inside CBP:Ir(ppy)3
    // with priority exact full blend > guest component > host ignored.
    std::unordered_map<std::string, sim::material_params> blend_lit;
    sim::material_params ir_lit = *prior_lib.lookup("Ir(ppy)3");
    ir_lit.lambda_em_nm         = 518.0;
    ir_lit.plqy                 = 0.91;
    ir_lit.provenance           = "literature+lit_lambda+lit_plqy";
    blend_lit["Ir(ppy)3"]       = ir_lit;

    sim::material_params cbp_lit = *prior_lib.lookup("CBP");
    cbp_lit.lambda_em_nm         = 390.0;
    cbp_lit.provenance           = "literature+lit_lambda";
    blend_lit["CBP"]             = cbp_lit;

    const auto b2 = sim::json_literature_provider::parse_stack_string(
        "ITO/TAPC (30 nm)/CBP:Ir(ppy)3 (20 nm)/TPBi (40 nm)/LiF (1 nm)/Al (100 nm)",
        "BlendLitPriority", prior_lib, blend_lit);
    REQUIRE(b2.stack.layers[1].material.lambda_em_nm == Approx(518.0).margin(1e-4));
    REQUIRE(b2.stack.layers[1].material.plqy == Approx(0.91).margin(1e-4));
  }
}

TEST_CASE("Literature JSON handles multi-sample_ids without EML overwrite, "
          "null string fields, eV/meV FWHM conversion, and EQE luminance vs current",
          "[io][jsonprovider][regression]") {
  const std::filesystem::path prior_path =
      std::filesystem::path(OLED_SIM_SOURCE_DIR) / "config" /
      "prior_materials.json";
  sim::prior_material_library prior_lib;
  std::string err;
  REQUIRE(prior_lib.load_from_file(prior_path.string(), &err));

  const auto tmp_path = std::filesystem::temp_directory_path() /
                        "oled_sim_regression_lit_test.json";
  scoped_temp_file guard(tmp_path);

  const std::string json_payload = R"JSON({
    "data": {
      "materials": [
        {
          "sample_id": "s_eml",
          "sample_name": "4CzIPN",
          "properties": {
            "lambda_em": [{"value": 510, "unit": "nm", "conditions": null}],
            "FWHM": [{"value": 0.25, "unit": "eV", "conditions": "PL film"}],
            "PLQY": [{"value": 92, "unit": "%", "conditions": null}],
            "deltaEST": [{"value": 80, "unit": "meV", "conditions": null}]
          }
        },
        {
          "sample_id": "s_htl",
          "sample_name": "TAPC",
          "properties": {
            "HOMO": [{"value": -5.45, "unit": "eV", "conditions": "UPS"}],
            "lambda_em": [{"value": 385, "unit": "nm", "conditions": "solution PL"}],
            "PLQY": [{"value": 15, "unit": "%", "conditions": null}]
          }
        },
        {
          "sample_id": "s_host",
          "sample_name": "CBP",
          "properties": {
            "HOMO": [{"value": -6.05, "unit": "eV", "conditions": "UPS"}],
            "lambda_em": [{"value": 395, "unit": "nm", "conditions": "host PL"}],
            "PLQY": [{"value": 40, "unit": "%", "conditions": null}]
          }
        },
        {
          "sample_id": "s_mev",
          "sample_name": "NarrowEmitter",
          "properties": {
            "lambda_em": [{"value": 460, "unit": "nm", "conditions": null}],
            "FWHM": [{"value": 120, "unit": "meV", "conditions": null}],
            "PLQY": [{"value": 0.90, "unit": null, "conditions": null}]
          }
        },
        {
          "sample_id": "s_unknown_lam",
          "sample_name": "MysteryEmitter",
          "properties": {
            "HOMO": null,
            "FWHM": [{"value": 0.15, "unit": "eV", "conditions": null}]
          }
        },
        {
          "sample_id": null,
          "sample_name": null,
          "properties": {}
        }
      ],
      "devices": [
        {
          "label": "DevMultiSample",
          "sample_ids": ["s_eml", "s_htl", "s_host"],
          "stack": [{"value": "ITO/TAPC (30 nm)/CBP:4CzIPN (20 nm)/TPBi (40 nm)/LiF (1 nm)/Al (100 nm)"}],
          "Von": [{"value": 2.9, "unit": null, "conditions": null}],
          "CIE": [{"value": [0.28, 0.56], "evidence": null}],
          "EQE": [
            {"value": 22.5, "unit": "%", "conditions": "maximum EQE"},
            {"value": 18.4, "unit": "%", "conditions": "at 1,000 cd/m2"},
            {"value": 4.2, "unit": "%", "conditions": "at 1000 mA/cm2"},
            {"value": 9.1, "unit": "%", "conditions": "at 10,000 cd/m2"}
          ]
        },
        {
          "label": "DevCurrOnly1000",
          "sample_ids": ["s_mev"],
          "stack": [{"value": "ITO/TAPC (30 nm)/CBP:NarrowEmitter (20 nm)/TPBi (40 nm)/LiF (1 nm)/Al (100 nm)"}],
          "EQE": [
            {"value": 25.0, "unit": "%", "conditions": "peak EQE"},
            {"value": 5.5, "unit": "%", "conditions": "at 1000 mA/cm2"}
          ]
        },
        {
          "label": "DevNit1000AndUnknownFwhm",
          "sample_ids": ["s_unknown_lam"],
          "stack": [{"value": "ITO/TAPC (30 nm)/CBP:MysteryEmitter (20 nm)/TPBi (40 nm)/LiF (1 nm)/Al (100 nm)"}],
          "CIE": [{"value": null, "evidence": null}],
          "EQE": [
            {"value": 16.0, "unit": null, "conditions": "at 1,000 nit"}
          ]
        }
      ]
    }
  })JSON";

  {
    std::ofstream ofs(tmp_path);
    REQUIRE(ofs.is_open());
    ofs << json_payload;
  }

  sim::json_literature_provider prov(tmp_path.string(), prior_lib);

  // 1. Multi-sample_ids + null fields + eV FWHM + comma 1,000 cd/m2 vs 1000 mA/cm2.
  const auto dev1 = prov.load_device("DevMultiSample");
  REQUIRE(dev1.has_value());
  REQUIRE(dev1->stack.layers.size() == 3U);
  // TAPC HTL received its own UPS HOMO overlay (-5.45 eV).
  REQUIRE(dev1->stack.layers[0].material.homo_ev == Approx(-5.45).margin(1e-4));
  // EML emission was NOT overwritten by TAPC (385 nm) or CBP (395 nm).
  const auto &eml1 = dev1->stack.layers[1];
  REQUIRE(eml1.is_emitting);
  REQUIRE(eml1.material.lambda_em_nm == Approx(510.0).margin(1e-3));
  REQUIRE(eml1.material.plqy == Approx(0.92).margin(1e-3));
  REQUIRE(eml1.material.delta_est_ev == Approx(0.08).margin(1e-4));
  // EML host HOMO came from CBP (-6.05 eV), NOT overwritten by TAPC (-5.45 eV).
  REQUIRE(eml1.material.homo_ev == Approx(-6.05).margin(1e-3));
  // FWHM = 0.25 eV at 510 nm -> 0.25 * 510^2 / 1239.841984 = 52.446 nm.
  const double expected_fwhm_ev = (0.25 * 510.0 * 510.0) / 1239.841984;
  REQUIRE(eml1.material.fwhm_nm == Approx(expected_fwhm_ev).margin(0.1));
  // EQE @ 1,000 cd/m2 == 18.4% (NOT 4.2% from 1000 mA/cm2 and NOT 9.1% from 10,000 cd/m2).
  REQUIRE(dev1->target.eqe_max_exp_pct == Approx(22.5).margin(1e-4));
  REQUIRE(dev1->target.eqe_1000_exp_pct == Approx(18.4).margin(1e-4));
  REQUIRE(dev1->target.von_exp_v == Approx(2.9).margin(1e-4));

  // 2. meV FWHM conversion & EQE @ 1000 mA/cm2 strictly ignored for eqe_1000_exp_pct.
  const auto dev2 = prov.load_device("DevCurrOnly1000");
  REQUIRE(dev2.has_value());
  const double expected_fwhm_mev = (0.12 * 460.0 * 460.0) / 1239.841984;
  REQUIRE(dev2->stack.layers[1].material.fwhm_nm ==
          Approx(expected_fwhm_mev).margin(0.1));
  REQUIRE(dev2->target.eqe_max_exp_pct == Approx(25.0).margin(1e-4));
  REQUIRE(dev2->target.eqe_1000_exp_pct < 0.0); // Unassigned!

  // 3. "1,000 nit" accepted; unknown lambda_em energy-unit FWHM skipped (never 0.15 nm).
  const auto dev3 = prov.load_device("DevNit1000AndUnknownFwhm");
  REQUIRE(dev3.has_value());
  REQUIRE(dev3->target.eqe_1000_exp_pct == Approx(16.0).margin(1e-4));
  REQUIRE(dev3->stack.layers[1].material.fwhm_nm > 10.0);
  REQUIRE(!dev3->warnings.empty());
}

TEST_CASE("High-barrier EIL-free device achieves tight current conservation, "
          "reverse sweep returns v_end_v state, and cancellation reports clear message",
          "[solver][drift_diffusion][regression]") {
  const std::filesystem::path prior_path =
      std::filesystem::path(OLED_SIM_SOURCE_DIR) / "config" /
      "prior_materials.json";
  sim::prior_material_library prior_lib;
  std::string err;
  REQUIRE(prior_lib.load_from_file(prior_path.string(), &err));

  SECTION("High-barrier EIL-free ITO/TAPC/CBP:4CzIPN/TPBi/Al at 4 V") {
    const auto b = sim::json_literature_provider::parse_stack_string(
        "ITO/TAPC (40 nm)/CBP:4CzIPN (20 nm)/TPBi (40 nm)/Al (100 nm)",
        "EILFreeHighBarrier", prior_lib);
    sim::dd_config dd_cfg{};
    dd_cfg.v_start_v = 0.0;
    dd_cfg.v_end_v   = 4.0;
    dd_cfg.v_step_v  = 0.2;

    sim::oled_simulator engine;
    const auto sim_res = engine.run_full_simulation(b.stack, dd_cfg);
    REQUIRE(sim_res.success);
    REQUIRE(sim_res.electrical.status == sim::solver_status::converged);
    REQUIRE(sim_res.electrical.final_state.j_conservation_err < 1.0e-3);
    REQUIRE(!sim_res.exciton.reached_1000_cd_m2);
    REQUIRE(!sim_res.warnings.empty());
  }

  SECTION("Reverse voltage sweeps return final_state at cfg.v_end_v") {
    const auto st = make_three_layer_oled_stack();
    sim::drift_diffusion_solver dd_solver;

    // Non-divisor step (0.6 V) forces explicit pinning at v_end_v = 2.0 V.
    sim::dd_config rev_cfg{};
    rev_cfg.v_start_v = 5.0;
    rev_cfg.v_end_v   = 2.0;
    rev_cfg.v_step_v  = 0.6;
    const auto rev    = dd_solver.solve_jv_curve(st, rev_cfg);
    REQUIRE(rev.status == sim::solver_status::converged);
    REQUIRE(rev.final_state.voltage_v == Approx(2.0).margin(1e-6));

    // Reverse sweep down to 0 V returns equilibrium state at 0.0 V.
    sim::dd_config rev0_cfg{};
    rev0_cfg.v_start_v = 4.0;
    rev0_cfg.v_end_v   = 0.0;
    rev0_cfg.v_step_v  = 0.5;
    const auto rev0    = dd_solver.solve_jv_curve(st, rev0_cfg);
    REQUIRE(rev0.status == sim::solver_status::converged);
    REQUIRE(rev0.final_state.voltage_v == Approx(0.0).margin(1e-9));
  }

  SECTION("Cancellation returns solver_status::cancelled with explicit message") {
    const auto st = make_three_layer_oled_stack();
    sim::drift_diffusion_solver dd_solver;

    // 1. Pre-cancelled via raw cancel_flag before equilibrium solve.
    sim::base::cancel_token tok1;
    tok1.request_cancel();
    sim::dd_config cfg1{};
    cfg1.v_end_v     = 4.0;
    cfg1.cancel_flag = tok1.raw_flag();
    const auto r1    = dd_solver.solve_jv_curve(st, cfg1);
    REQUIRE(r1.status == sim::solver_status::cancelled);
    REQUIRE(r1.message == "Simulation cancelled");

    // 2. Cancelled via shared cancel_flag_owner (lifetime-safe ownership).
    sim::dd_config cfg2{};
    cfg2.v_end_v = 4.0;
    {
      sim::base::cancel_token tok2;
      cfg2.cancel_flag_owner = tok2.shared_flag();
      cfg2.cancel_flag       = cfg2.cancel_flag_owner.get();
      tok2.request_cancel();
    } // tok2 destroyed here; cancel_flag_owner keeps atomic alive!
    const auto r2 = dd_solver.solve_jv_curve(st, cfg2);
    REQUIRE(r2.status == sim::solver_status::cancelled);
    REQUIRE(r2.message == "Simulation cancelled");
  }

  SECTION("Multi-threaded concurrent cancellation stops optical TMM, batch "
          "simulation, and inversion cleanly") {
    const auto st = make_three_layer_oled_stack();

    // 1. Optical TMM wavelength-loop cancellation.
    {
      sim::base::cancel_token tok;
      sim::tmm_config tcfg{};
      tcfg.num_wavelengths   = 401;
      tcfg.use_gpu_if_avail  = false;
      tcfg.cancel_flag_owner = tok.shared_flag();
      tcfg.cancel_flag       = tcfg.cancel_flag_owner.get();
      tok.request_cancel();

      sim::optical_tmm_solver tmm;
      const auto r = tmm.solve(st, tcfg);
      REQUIRE(!r.success);
      REQUIRE(r.message == "Simulation cancelled");
    }

    // 2. Concurrent cancellation from another thread during batch simulation.
    {
      sim::base::cancel_token tok;
      sim::dd_config dd_cfg{};
      dd_cfg.v_end_v           = 5.0;
      dd_cfg.v_step_v          = 0.1;
      dd_cfg.cancel_flag_owner = tok.shared_flag();
      dd_cfg.cancel_flag       = dd_cfg.cancel_flag_owner.get();

      std::vector<sim::device_stack> batch(24U, st);
      sim::oled_simulator engine;

      std::thread canceller([&]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        tok.request_cancel();
      });
      const auto results = engine.run_batch_simulation(batch, dd_cfg);
      canceller.join();

      REQUIRE(results.size() == batch.size());
      int cancelled_cnt = 0;
      for (const auto &r : results) {
        if (!r.success &&
            (r.electrical.status == sim::solver_status::cancelled ||
             (!r.warnings.empty() &&
              r.warnings.back().find("cancelled") != std::string::npos))) {
          ++cancelled_cnt;
        }
      }
      REQUIRE(cancelled_cnt >= 1);
    }

    // 3. Pre-cancelled inversion via cancel_flag_owner executes 0 evaluations.
    {
      sim::base::cancel_token tok;
      tok.request_cancel();
      sim::dd_config dd_cfg{};
      dd_cfg.v_end_v           = 4.5;
      dd_cfg.cancel_flag_owner = tok.shared_flag();
      dd_cfg.cancel_flag       = dd_cfg.cancel_flag_owner.get();

      sim::experimental_target tgt{};
      tgt.device_label    = "cancel_inv";
      tgt.eqe_max_exp_pct = 20.0;

      sim::inversion_config icfg{};
      icfg.max_evaluations = 24;
      icfg.num_restarts    = 2;

      sim::oled_simulator engine;
      const auto inv =
          engine.invert_literature_device(st, tgt, dd_cfg, {}, {}, icfg);
      REQUIRE(!inv.success);
      REQUIRE(inv.evaluations == 0);
      REQUIRE(inv.message == "Parameter inversion cancelled");
    }
  }
}

// ============================================================================
// 6. SIMSALABIM CODE-TO-CODE 1D DRIFT-DIFFUSION CROSS-VALIDATION
// ============================================================================

TEST_CASE("Drift-diffusion solver matches SIMsalabim v5.37 steady-state 1D "
          "references (Test 4 SCLC+diffusion, Test 2 Poole-Frenkel Murgatroyd, "
          "Test 3 bipolar double-injection)",
          "[solver][drift_diffusion][simsalabim]") {
  auto interp_j_a_m2 = [](const std::vector<sim::dd_iv_point> &iv,
                          double v_target) -> double {
    for (std::size_t i = 1U; i < iv.size(); ++i) {
      const double v0 = iv[i - 1U].voltage_v;
      const double v1 = iv[i].voltage_v;
      if (v0 <= v_target && v_target <= v1) {
        const double j0 = iv[i - 1U].j_total_a_m2;
        const double j1 = iv[i].j_total_a_m2;
        const double w =
            (v1 > v0 + 1.0e-12) ? ((v_target - v0) / (v1 - v0)) : 0.0;
        return j0 * (1.0 - w) + j1 * w;
      }
    }
    return -1.0;
  };

  // Reference checkpoints from kostergroup/SIMsalabim (data/03_simsalabim_dd_reference):
  //   L = 200 nm, eps_r = 22, E_c = -2.0 eV, E_v = -6.0 eV, W_L = W_R = -2.0 eV,
  //   N_c = 1e26 m^-3, T = 295 K, mu_n = mu_p = 1e-7 m^2/(V*s), Boltzmann stats.
  SECTION("SIMsalabim Test 4: SCLC with diffusion regime (constant mobility)") {
    sim::device_stack st{};
    st.name                 = "SIMsalabim_Test4";
    st.temperature_k        = 295.0;
    st.anode_work_func_ev   = -2.0;
    st.cathode_work_func_ev = -2.0;

    sim::layer_spec l1{};
    l1.label                          = "L1";
    l1.role                           = sim::layer_role::eml;
    l1.thickness_nm                   = 200.0;
    l1.is_emitting                    = true;
    l1.material.name                  = "L1";
    l1.material.homo_ev               = -6.0;
    l1.material.lumo_ev               = -2.0;
    l1.material.mu_e_m2_vs            = 1.0e-7;
    l1.material.mu_h_m2_vs            = 1.0e-7;
    l1.material.relative_permittivity = 22.0;
    l1.material.dos_sites_m3          = 1.0e26;
    l1.material.dos_sigma_ev          = 0.0;
    l1.material.langevin_prefactor    = 1.0;
    st.layers.push_back(l1);

    sim::dd_config cfg{};
    cfg.mobility_mode            = sim::mobility_model::constant;
    cfg.stats_mode               = sim::statistics_model::boltzmann;
    cfg.mesh_mode                = sim::mesh_grading_mode::tanh_interface;
    cfg.enable_bipolar           = true;
    cfg.enable_recomb            = true;
    cfg.enable_schottky_lowering = false;
    cfg.v_start_v                = 0.0;
    cfg.v_end_v                  = 10.6;
    cfg.v_step_v                 = 0.025;
    cfg.min_mesh_step_nm         = 0.2;
    cfg.max_mesh_step_nm         = 2.0;
    cfg.min_cells_per_layer      = 120;

    sim::drift_diffusion_solver solver;
    const auto res = solver.solve_jv_curve(st, cfg);
    REQUIRE(res.status == sim::solver_status::converged);
    const double j0_scale =
        sim::constants::elementary_charge * 1.0e-7 * 1.0e26 *
        sim::constants::thermal_voltage(295.0) / 200.0e-9;
    REQUIRE(std::abs(res.equilibrium_state.j_total_a_m2) / j0_scale < 1.0e-14);
    REQUIRE(res.final_state.j_conservation_err < 1.0e-5);

    // Exact (Vext [V], Jext [A/m^2]) from SIMsalabim Tests/test_4/test4.dat
    // spanning both Moving-Electrode low-V diffusion and Mott-Gurney SCLC.
    const std::vector<std::pair<double, double>> ref_test4 = {
        {0.095410, 238.090670},
        {0.202359, 559.934365},
        {0.517947, 1953.547070},
        {1.098541, 6190.432431},
        {2.329952, 21950.702774},
        {4.941713, 84609.755375},
        {8.685114, 242089.457463},
        {10.481131, 345661.473278},
    };
    for (const auto &[v_ref, j_ref] : ref_test4) {
      const double j_sim   = interp_j_a_m2(res.iv_curve, v_ref);
      const double rel_err = std::abs(j_sim - j_ref) / j_ref;
      REQUIRE(rel_err < 0.01); // < 1% code-to-code agreement across 3+ decades
    }
  }

  SECTION("SIMsalabim Test 2: SCLC with Poole-Frenkel field-dependent mobility "
          "(Murgatroyd)") {
    sim::device_stack st{};
    st.name                 = "SIMsalabim_Test2";
    st.temperature_k        = 295.0;
    st.anode_work_func_ev   = -2.0;
    st.cathode_work_func_ev = -2.0;

    sim::layer_spec l1{};
    l1.label                          = "L1";
    l1.role                           = sim::layer_role::eml;
    l1.thickness_nm                   = 200.0;
    l1.is_emitting                    = true;
    l1.material.name                  = "L1";
    l1.material.homo_ev               = -6.0;
    l1.material.lumo_ev               = -2.0;
    l1.material.mu_e_m2_vs            = 1.0e-7;
    l1.material.mu_h_m2_vs            = 1.0e-7;
    l1.material.pf_beta_e             = 1.0e-4;
    l1.material.pf_beta_h             = 0.0;
    l1.material.relative_permittivity = 22.0;
    l1.material.dos_sites_m3          = 1.0e26;
    l1.material.dos_sigma_ev          = 0.0;
    l1.material.langevin_prefactor    = 1.0;
    st.layers.push_back(l1);

    sim::dd_config cfg{};
    cfg.mobility_mode            = sim::mobility_model::poole_frenkel;
    cfg.stats_mode               = sim::statistics_model::boltzmann;
    cfg.mesh_mode                = sim::mesh_grading_mode::tanh_interface;
    cfg.enable_bipolar           = true;
    cfg.enable_recomb            = true;
    cfg.enable_schottky_lowering = false;
    cfg.v_start_v                = 0.0;
    cfg.v_end_v                  = 10.6;
    cfg.v_step_v                 = 0.025;
    cfg.min_mesh_step_nm         = 0.2;
    cfg.max_mesh_step_nm         = 2.0;
    cfg.min_cells_per_layer      = 120;

    sim::drift_diffusion_solver solver;
    const auto res = solver.solve_jv_curve(st, cfg);
    REQUIRE(res.status == sim::solver_status::converged);
    const double j0_scale =
        sim::constants::elementary_charge * 1.0e-7 * 1.0e26 *
        sim::constants::thermal_voltage(295.0) / 200.0e-9;
    REQUIRE(std::abs(res.equilibrium_state.j_total_a_m2) / j0_scale < 1.0e-14);
    REQUIRE(res.final_state.j_conservation_err < 1.0e-5);

    // Exact (Vext [V], Jext [A/m^2]) from SIMsalabim Tests/test_2/test2.dat.
    const std::vector<std::pair<double, double>> ref_test2 = {
        {0.095410, 257.755901},
        {0.202359, 619.865169},
        {0.517947, 2265.089267},
        {1.098541, 7608.807314},
        {2.329952, 29440.116153},
        {4.941713, 129085.646481},
        {8.685114, 423014.976244},
        {10.481131, 637931.656866},
    };
    for (const auto &[v_ref, j_ref] : ref_test2) {
      const double j_sim   = interp_j_a_m2(res.iv_curve, v_ref);
      const double rel_err = std::abs(j_sim - j_ref) / j_ref;
      REQUIRE(rel_err < 0.01); // < 1% code-to-code agreement with PF mobility
    }
  }

  SECTION("SIMsalabim Test 3: Bipolar double-injection plasma limit "
          "(Rosenberg-Lampert)") {
    const double eps = 22.0 * sim::constants::vacuum_permittivity;
    const double k_l0 =
        (sim::constants::elementary_charge / eps) * (1.0e-7 + 1.0e-7);
    const double eta_pre = 1.0e-20 / k_l0;

    sim::device_stack st{};
    st.name                 = "SIMsalabim_Test3";
    st.temperature_k        = 295.0;
    st.anode_work_func_ev   = -4.0;
    st.cathode_work_func_ev = -3.0;

    sim::layer_spec l1{};
    l1.label                          = "L1";
    l1.role                           = sim::layer_role::eml;
    l1.thickness_nm                   = 200.0;
    l1.is_emitting                    = true;
    l1.material.name                  = "L1";
    l1.material.homo_ev               = -4.0;
    l1.material.lumo_ev               = -3.0;
    l1.material.mu_e_m2_vs            = 1.0e-7;
    l1.material.mu_h_m2_vs            = 1.0e-7;
    l1.material.pf_beta_e             = 1.0e-4;
    l1.material.pf_beta_h             = 0.0;
    l1.material.relative_permittivity = 22.0;
    l1.material.dos_sites_m3          = 1.0e26;
    l1.material.dos_sigma_ev          = 0.0;
    l1.material.langevin_prefactor    = eta_pre;
    st.layers.push_back(l1);

    sim::dd_config cfg{};
    cfg.mobility_mode            = sim::mobility_model::poole_frenkel;
    cfg.stats_mode               = sim::statistics_model::boltzmann;
    cfg.mesh_mode                = sim::mesh_grading_mode::tanh_interface;
    cfg.enable_bipolar           = true;
    cfg.enable_recomb            = true;
    cfg.enable_schottky_lowering = false;
    cfg.v_start_v                = 0.0;
    cfg.v_end_v                  = 10.0;
    cfg.v_step_v                 = 0.25;
    cfg.min_mesh_step_nm         = 0.2;
    cfg.max_mesh_step_nm         = 2.0;
    cfg.min_cells_per_layer      = 120;

    sim::drift_diffusion_solver solver;
    const auto res = solver.solve_jv_curve(st, cfg);
    REQUIRE(res.status == sim::solver_status::converged);
    REQUIRE(res.built_in_voltage_v == Approx(1.0).margin(1e-6));
    const double j0_scale =
        sim::constants::elementary_charge * 1.0e-7 * 1.0e26 *
        sim::constants::thermal_voltage(295.0) / 200.0e-9;
    REQUIRE(std::abs(res.equilibrium_state.j_total_a_m2) / j0_scale < 1.0e-14);
    REQUIRE(res.final_state.j_conservation_err < 1.0e-4);

    // SIMsalabim test3.dat at V=10 V is 1.5307e8 A/m^2 (using constant
    // k_direct=1e-20 vs Langevin field-dependent mu_n(E)+mu_p -> ~8% lower).
    const double j_10v = interp_j_a_m2(res.iv_curve, 10.0);
    REQUIRE(j_10v > 1.2e8);
    REQUIRE(j_10v < 1.7e8);
  }
}

// ============================================================================
// 7. OPTICAL DISPERSION, NORMAL VS HEMISPHERICAL CIE & LITERATURE VON CRITERIA
// ============================================================================

TEST_CASE("Optical dispersion tables, trapezoidal integration, normal vs "
          "hemispherical CIE, exciplex FWHM, and literature Von criteria",
          "[solver][tmm][dispersion][io]") {
  const std::filesystem::path prior_path =
      std::filesystem::path(OLED_SIM_SOURCE_DIR) / "config" /
      "prior_materials.json";
  sim::prior_material_library prior_lib;
  std::string err;
  REQUIRE(prior_lib.load_from_file(prior_path.string(), &err));
  REQUIRE(prior_lib.dispersion_size() >= 25U);

  // Verify nk_dispersion_table interpolation & scalar fallback compatibility.
  {
    const auto al_disp = prior_lib.lookup_dispersion("Al");
    REQUIRE(al_disp.has_value());
    REQUIRE(!al_disp->empty());
    double n520 = 0.0, k520 = 0.0;
    al_disp->evaluate(520.0, 0.85, 6.20, n520, k520);
    REQUIRE(n520 == Approx(0.888).margin(0.01));
    REQUIRE(k520 == Approx(6.281).margin(0.02));
    double n380 = 0.0, k380 = 0.0, n780 = 0.0, k780 = 0.0;
    al_disp->evaluate(380.0, 0.85, 6.20, n380, k380);
    al_disp->evaluate(780.0, 0.85, 6.20, n780, k780);
    REQUIRE(n780 > n380 * 4.0); // Strong visible-band metallic dispersion

    sim::nk_dispersion_table empty_tbl{};
    double nf = 0.0, kf = 0.0;
    empty_tbl.evaluate(520.0, 1.73, 0.012, nf, kf);
    REQUIRE(nf == Approx(1.73));
    REQUIRE(kf == Approx(0.012));
  }

  // Verify unified PO-T2T CV scale & exciplex broadband FWHM (~85-100 nm).
  {
    const auto pot2t = prior_lib.lookup("PO-T2T");
    REQUIRE(pot2t.has_value());
    REQUIRE(pot2t->homo_ev == Approx(-6.80).margin(1e-3));
    REQUIRE(pot2t->lumo_ev == Approx(-2.80).margin(1e-3));
    REQUIRE(!pot2t->dispersion_nk.empty());

    const auto ex_b = sim::json_literature_provider::parse_stack_string(
        "ITO/NPB (20 nm)/TCTA (10 nm)/TCTA:PO-T2T (20 nm)/PO-T2T (45 nm)/"
        "LiF (1 nm)/Al (100 nm)",
        "ExciplexDispTest", prior_lib);
    REQUIRE(!ex_b.stack.substrate_dispersion_nk.empty());
    REQUIRE(!ex_b.stack.anode_dispersion_nk.empty());
    REQUIRE(!ex_b.stack.cathode_dispersion_nk.empty());
    bool found_eml = false;
    for (const auto &l : ex_b.stack.layers) {
      if (l.is_emitting) {
        found_eml = true;
        REQUIRE(l.material.fwhm_nm >= 85.0);
        REQUIRE(l.material.fwhm_nm <= 100.0);
        REQUIRE(!l.material.dispersion_nk.empty());
      }
    }
    REQUIRE(found_eml);

    // Dispersive TMM preserves exact 5-channel energy conservation and reports
    // both normal (0 deg) and hemispherical (2*pi) CIE coordinates.
    sim::optical_tmm_solver tmm;
    const auto r_disp = tmm.solve(ex_b.stack);
    REQUIRE(r_disp.success);
    const double sum_disp = r_disp.air_mode_fraction +
                            r_disp.substrate_fraction +
                            r_disp.waveguide_fraction + r_disp.spp_fraction +
                            r_disp.absorption_fraction;
    REQUIRE(sum_disp == Approx(1.0).margin(1e-9));
    REQUIRE(r_disp.cie_x == Approx(r_disp.cie_x_normal).margin(1e-12));
    REQUIRE(r_disp.cie_y == Approx(r_disp.cie_y_normal).margin(1e-12));
    REQUIRE(r_disp.cie_x_normal > 0.05);
    REQUIRE(r_disp.cie_y_normal > 0.05);
    REQUIRE(r_disp.cie_x_hemi > 0.05);
    REQUIRE(r_disp.cie_y_hemi > 0.05);
    REQUIRE(r_disp.el_spectrum_normal_norm.size() ==
            r_disp.wavelengths_nm.size());
  }

  // Verify Von criterion parsing (luminance 1 cd/m^2 vs current 0.2 mA/cm^2)
  // and simulator post-processing honoring dd_cfg.von_mode.
  {
    const std::filesystem::path tian_json =
        std::filesystem::path(OLED_SIM_SOURCE_DIR) / ".." / ".." / "output" /
        "workbench" / "runs" / "tian2020__抽取_001.json";
    if (std::filesystem::is_regular_file(tian_json)) {
      sim::json_literature_provider prov(tian_json.string(), prior_lib);
      const auto g1 = prov.load_device("Green1");
      REQUIRE(g1.has_value());
      REQUIRE(g1->target.von_mode == sim::von_criterion::current_ma_cm2);
      REQUIRE(g1->target.von_threshold == Approx(0.2).margin(1e-6));

      sim::dd_config cfg_lum{};
      cfg_lum.v_end_v             = 5.0;
      cfg_lum.von_mode            = sim::von_criterion::luminance_cd_m2;
      cfg_lum.von_luminance_cd_m2 = 1.0;

      sim::dd_config cfg_curr = cfg_lum;
      sim::apply_target_von_criterion(cfg_curr, g1->target);
      REQUIRE(cfg_curr.von_mode == sim::von_criterion::current_ma_cm2);
      REQUIRE(cfg_curr.von_current_ma_cm2 == Approx(0.2).margin(1e-6));

      sim::oled_simulator engine;
      const auto r_lum  = engine.run_full_simulation(g1->stack, cfg_lum);
      const auto r_curr = engine.run_full_simulation(g1->stack, cfg_curr);
      REQUIRE(r_lum.success);
      REQUIRE(r_curr.success);
      // At ~30-50 cd/A, 0.2 mA/cm^2 corresponds to ~60-100 cd/m^2 > 1 cd/m^2.
      REQUIRE(r_curr.von_v > r_lum.von_v);
    }
  }
}
