#ifdef OLED_SIM_CATCH2_V3
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
using Catch::Approx;
#else
#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>
using Catch::Detail::Approx;
#endif

#include <vector>

#include "linalg/blocktridiagonal.hpp"
#include "solver/opticaltmm.hpp"
#include "solver/simulator.hpp"

namespace {

sim::device_stack make_green_cavity_stack() {
  sim::device_stack st{};
  st.name                 = "cuda_cavity_test";
  st.temperature_k        = 300.0;
  st.anode_work_func_ev   = -5.30;
  st.cathode_work_func_ev = -2.90;

  sim::layer_spec htl{};
  htl.label                       = "TAPC";
  htl.role                        = sim::layer_role::htl;
  htl.thickness_nm                = 35.0;
  htl.material.refractive_index_n = 1.70;

  sim::layer_spec eml{};
  eml.label                       = "EML";
  eml.role                        = sim::layer_role::eml;
  eml.thickness_nm                = 25.0;
  eml.is_emitting                 = true;
  eml.material.plqy               = 0.85;
  eml.material.lambda_em_nm       = 520.0;
  eml.material.fwhm_nm            = 60.0;
  eml.material.refractive_index_n = 1.76;

  sim::layer_spec etl{};
  etl.label                       = "PO-T2T";
  etl.role                        = sim::layer_role::etl;
  etl.thickness_nm                = 45.0;
  etl.material.refractive_index_n = 1.76;

  st.layers                       = {htl, eml, etl};
  return st;
}

} // namespace

TEST_CASE("CUDA GPU 4-region Optical TMM matches CPU solver", "[cuda][tmm]") {
  REQUIRE(sim::oled_simulator::has_cuda_backend());

  const auto st = make_green_cavity_stack();
  sim::tmm_config cfg_cpu{};
  cfg_cpu.use_gpu_if_avail = false;
  sim::tmm_config cfg_gpu  = cfg_cpu;
  cfg_gpu.use_gpu_if_avail = true;

  sim::optical_tmm_solver tmm;
  const auto r_cpu = tmm.solve(st, cfg_cpu);
  const auto r_gpu = tmm.solve(st, cfg_gpu);

  REQUIRE(r_cpu.success);
  REQUIRE(r_gpu.success);
  REQUIRE(r_gpu.outcoupling_efficiency ==
          Approx(r_cpu.outcoupling_efficiency).margin(1e-6));
  REQUIRE(r_gpu.mean_purcell_factor ==
          Approx(r_cpu.mean_purcell_factor).margin(1e-6));
  REQUIRE(r_gpu.cie_x == Approx(r_cpu.cie_x).margin(1e-6));
  REQUIRE(r_gpu.cie_y == Approx(r_cpu.cie_y).margin(1e-6));
}

TEST_CASE("CUDA Batched 3x3 Block-Thomas GPU solver matches CPU Eigen3",
          "[cuda][linalg]") {
  REQUIRE(sim::oled_simulator::has_cuda_backend());

  constexpr int batch       = 128;
  constexpr int n_cells     = 48;
  const std::size_t total_b = static_cast<std::size_t>(batch * n_cells);
  std::vector<double> lo(total_b * 9U, 0.0);
  std::vector<double> di(total_b * 9U, 0.0);
  std::vector<double> up(total_b * 9U, 0.0);
  std::vector<double> rh(total_b * 3U, 0.0);
  std::vector<double> sol_gpu(total_b * 3U, 0.0);

  for (int b = 0; b < batch; ++b) {
    const double shift = 0.015 * static_cast<double>(b);
    for (int i = 0; i < n_cells; ++i) {
      const std::size_t mo = static_cast<std::size_t>(b * n_cells + i) * 9U;
      const std::size_t vo = static_cast<std::size_t>(b * n_cells + i) * 3U;
      di[mo + 0]           = 4.5 + shift;
      di[mo + 1]           = -0.2;
      di[mo + 4]           = 5.0 + shift;
      di[mo + 5]           = -0.3;
      di[mo + 8]           = 3.8 + shift;
      if (i > 0) {
        lo[mo + 0] = -0.5;
        lo[mo + 4] = -0.6;
        lo[mo + 8] = -0.4;
      }
      if (i + 1 < n_cells) {
        up[mo + 0] = -0.4;
        up[mo + 4] = -0.5;
        up[mo + 8] = -0.3;
      }
      rh[vo + 0] = 1.0 + shift;
      rh[vo + 1] = -0.5;
      rh[vo + 2] = 2.0 - shift;
    }
  }

  const int rc =
      oled_sim_cuda_batch_block_thomas(batch, n_cells, lo.data(), di.data(),
                                       up.data(), rh.data(), sol_gpu.data());
  REQUIRE(rc == 0);

  for (int b : {0, batch / 2, batch - 1}) {
    sim::linalg::block_tridiagonal_solver cpu_solver;
    cpu_solver.resize(static_cast<std::size_t>(n_cells));
    cpu_solver.clear_matrices();
    for (int i = 0; i < n_cells; ++i) {
      const std::size_t mo = static_cast<std::size_t>(b * n_cells + i) * 9U;
      const std::size_t vo = static_cast<std::size_t>(b * n_cells + i) * 3U;
      for (int r = 0; r < 3; ++r) {
        cpu_solver.rhs(static_cast<std::size_t>(i))(r) = rh[vo + r];
        for (int c = 0; c < 3; ++c) {
          cpu_solver.lower(static_cast<std::size_t>(i))(r, c) =
              lo[mo + r * 3 + c];
          cpu_solver.diag(static_cast<std::size_t>(i))(r, c) =
              di[mo + r * 3 + c];
          cpu_solver.upper(static_cast<std::size_t>(i))(r, c) =
              up[mo + r * 3 + c];
        }
      }
    }
    std::vector<sim::linalg::vec3> sol_cpu;
    REQUIRE(cpu_solver.solve(sol_cpu));
    for (int i = 0; i < n_cells; ++i) {
      const std::size_t vo = static_cast<std::size_t>(b * n_cells + i) * 3U;
      for (int r = 0; r < 3; ++r) {
        REQUIRE(sol_gpu[vo + r] ==
                Approx(sol_cpu[static_cast<std::size_t>(i)](r)).margin(1e-11));
      }
    }
  }
}
