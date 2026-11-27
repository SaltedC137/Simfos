#ifdef OLED_SIM_CATCH2_V3
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
using Catch::Approx;
#else
#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>
using Catch::Detail::Approx;
#endif

#include "base/constants.hpp"
#include "mesh/mesh1d.hpp"

namespace {

sim::device_stack make_multilayer_stack() {
  sim::device_stack st{};
  st.temperature_k = 300.0;
  sim::layer_spec l0{};
  l0.label        = "HTL";
  l0.thickness_nm = 35.0;
  sim::layer_spec l1{};
  l1.label        = "EML";
  l1.thickness_nm = 25.0;
  l1.is_emitting  = true;
  sim::layer_spec l2{};
  l2.label        = "ETL";
  l2.thickness_nm = 45.0;
  st.layers       = {l0, l1, l2};
  return st;
}

} // namespace

TEST_CASE(
    "All 4 1D TCAD mesh grading modes preserve interfaces and grading guard",
    "[mesh]") {
  const auto st = make_multilayer_stack();

  for (auto mode :
       {sim::mesh_grading_mode::uniform, sim::mesh_grading_mode::tanh_interface,
        sim::mesh_grading_mode::geometric_interface,
        sim::mesh_grading_mode::debye_adaptive}) {
    sim::dd_config cfg{};
    cfg.mesh_mode         = mode;
    cfg.max_grading_ratio = 1.35;

    const auto m          = sim::mesh::build_heterojunction_mesh(st, cfg);
    const auto rep        = m.inspect_quality();
    REQUIRE(rep.num_cells >= 36);
    REQUIRE(rep.num_interfaces == 2);
    REQUIRE(rep.total_length_nm == Approx(105.0).margin(1e-6));
    REQUIRE(rep.min_dz_nm > 0.0);
    REQUIRE(rep.max_grading_ratio <= cfg.max_grading_ratio + 1e-6);

    const auto [eml_begin, eml_end] = m.layer_cell_range(1);
    REQUIRE(eml_end > eml_begin);
    const auto idx_mid = m.locate_cell(47.5 * sim::constants::nm_to_m);
    REQUIRE(idx_mid >= eml_begin);
    REQUIRE(idx_mid < eml_end);
    REQUIRE(m.export_vtk_z_nm().size() == rep.num_cells);
  }
}

TEST_CASE("Thick layer has no 100-cell cap jump and optical_only layers are "
          "skipped electrically",
          "[mesh]") {
  sim::device_stack st{};
  st.temperature_k = 300.0;
  sim::layer_spec hil_opt{};
  hil_opt.label        = "HAT-CN";
  hil_opt.thickness_nm = 10.0;
  hil_opt.optical_only = true;
  sim::layer_spec thick{};
  thick.label        = "ThickBulk";
  thick.thickness_nm = 600.0;
  thick.is_emitting  = true;
  st.layers          = {hil_opt, thick};

  sim::dd_config cfg{};
  cfg.mesh_mode         = sim::mesh_grading_mode::geometric_interface;
  cfg.min_mesh_step_nm  = 0.5;
  cfg.max_mesh_step_nm  = 2.0;
  cfg.max_grading_ratio = 1.35;

  const auto m          = sim::mesh::build_heterojunction_mesh(st, cfg);
  const auto rep        = m.inspect_quality();
  REQUIRE(rep.total_length_nm == Approx(600.0).margin(1e-6));
  REQUIRE(rep.num_cells > 250);
  REQUIRE(rep.max_grading_ratio <= cfg.max_grading_ratio + 1e-6);
}

TEST_CASE("Asymmetric 3 nm / 60 nm / 10 nm multilayer mesh strictly honors "
          "max_grading_ratio across all grading modes",
          "[mesh][asymmetric]") {
  sim::device_stack st{};
  st.temperature_k = 300.0;
  sim::layer_spec l0{};
  l0.label        = "ThinEBL";
  l0.thickness_nm = 3.0;
  sim::layer_spec l1{};
  l1.label        = "ThickEML";
  l1.thickness_nm = 60.0;
  l1.is_emitting  = true;
  sim::layer_spec l2{};
  l2.label        = "MedETL";
  l2.thickness_nm = 10.0;
  st.layers       = {l0, l1, l2};

  for (auto mode :
       {sim::mesh_grading_mode::uniform, sim::mesh_grading_mode::tanh_interface,
        sim::mesh_grading_mode::geometric_interface,
        sim::mesh_grading_mode::debye_adaptive}) {
    for (double max_gr : {1.20, 1.35}) {
      sim::dd_config cfg{};
      cfg.mesh_mode         = mode;
      cfg.max_grading_ratio = max_gr;

      const auto m   = sim::mesh::build_heterojunction_mesh(st, cfg);
      const auto rep = m.inspect_quality();
      REQUIRE(rep.num_interfaces == 2);
      REQUIRE(rep.total_length_nm == Approx(73.0).margin(1e-6));
      REQUIRE(rep.min_dz_nm > 0.0);
      REQUIRE(rep.max_grading_ratio <= cfg.max_grading_ratio + 1e-6);
      for (std::size_t l = 0; l < 3U; ++l) {
        const auto [b, e] = m.layer_cell_range(l);
        REQUIRE(e - b >= static_cast<std::size_t>(cfg.min_cells_per_layer));
      }
    }
  }
}

TEST_CASE("Adaptive recombination-zone refinement preserves length, zone "
          "center, and interfaces",
          "[mesh]") {
  const auto st = make_multilayer_stack();
  sim::dd_config cfg{};
  cfg.mesh_mode         = sim::mesh_grading_mode::uniform;
  cfg.max_mesh_step_nm  = 2.0;

  const double z_center = 47.5 * sim::constants::nm_to_m;
  const auto coarse     = sim::mesh::build_heterojunction_mesh(st, cfg);
  const auto refined    = sim::mesh::refine_mesh_around_zone(
      coarse, z_center, 7.5 * sim::constants::nm_to_m,
      0.4 * sim::constants::nm_to_m, 1.35);

  REQUIRE(refined.num_cells() > coarse.num_cells());
  REQUIRE(refined.total_length_m ==
          Approx(coarse.total_length_m).margin(1e-12));
  REQUIRE(refined.inspect_quality().num_interfaces == 2);
  // Cell at z_center must actually be refined below 0.5 nm (not shifted away!).
  const auto c_idx = refined.locate_cell(z_center);
  REQUIRE(refined.dz_m[c_idx] <= 0.55 * sim::constants::nm_to_m);
}
