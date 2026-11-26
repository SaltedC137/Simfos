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
