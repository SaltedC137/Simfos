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

#include "osim.hpp"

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

TEST_CASE("2D CUDA Optical TMM matches CPU solver across all 5 channels and "
          "reuses device memory pool",
          "[cuda][tmm]") {
  REQUIRE(sim::oled_simulator::has_cuda_backend());

  auto &mm = sim::base::memory_manager::instance();
  mm.reset_transfer_counters();

  const auto st = make_green_cavity_stack();
  sim::tmm_config cfg_cpu{};
  cfg_cpu.use_gpu_if_avail = false;
  sim::tmm_config cfg_gpu  = cfg_cpu;
  cfg_gpu.use_gpu_if_avail = true;

  sim::optical_tmm_solver tmm;
  const auto r_cpu  = tmm.solve(st, cfg_cpu);
  const auto r_gpu1 = tmm.solve(st, cfg_gpu);
  const auto r_gpu2 = tmm.solve(st, cfg_gpu);

  REQUIRE(r_cpu.success);
  REQUIRE(r_gpu1.success);
  REQUIRE(r_gpu2.success);
  REQUIRE(r_gpu1.outcoupling_efficiency ==
          Approx(r_cpu.outcoupling_efficiency).margin(1e-6));
  REQUIRE(r_gpu1.mean_purcell_factor ==
          Approx(r_cpu.mean_purcell_factor).margin(1e-6));
  REQUIRE(r_gpu1.substrate_fraction ==
          Approx(r_cpu.substrate_fraction).margin(1e-6));
  REQUIRE(r_gpu1.waveguide_fraction ==
          Approx(r_cpu.waveguide_fraction).margin(1e-6));
  REQUIRE(r_gpu1.spp_fraction == Approx(r_cpu.spp_fraction).margin(1e-6));
  REQUIRE(r_gpu1.absorption_fraction ==
          Approx(r_cpu.absorption_fraction).margin(1e-6));
  REQUIRE(r_gpu1.cie_x == Approx(r_cpu.cie_x).margin(1e-6));
  REQUIRE(r_gpu1.cie_y == Approx(r_cpu.cie_y).margin(1e-6));

  const double sum_gpu = r_gpu1.air_mode_fraction + r_gpu1.substrate_fraction +
                         r_gpu1.waveguide_fraction + r_gpu1.spp_fraction +
                         r_gpu1.absorption_fraction;
  REQUIRE(sum_gpu == Approx(1.0).margin(1e-9));

  // Verify second GPU call hit the MFEM-style device scratch pool (P0-14)!
  REQUIRE(mm.stats().pool_hits >= 1U);

  // Verify MFEM memory<double> host <-> CUDA device state machine transitions!
  sim::base::memory<double> dev_buf(64U);
  double *hw = dev_buf.host_write();
  for (std::size_t i = 0; i < 64U; ++i) {
    hw[i] = static_cast<double>(i) * 2.0 + 1.0;
  }
  REQUIRE(dev_buf.is_host_valid());
  REQUIRE(!dev_buf.is_device_valid());
  const double *dr = dev_buf.device_read();
  REQUIRE(dr != nullptr);
  REQUIRE(dev_buf.is_device_valid());
  REQUIRE(dev_buf.is_host_valid());
  REQUIRE(mm.stats().h2d_transfers >= 1U);
}

TEST_CASE("Coalesced SoA CUDA Batched 3x3 Block-Thomas matches CPU Eigen3 and "
          "reports per-sample singularity",
          "[cuda][linalg]") {
  REQUIRE(sim::oled_simulator::has_cuda_backend());

  constexpr int batch   = 256;
  constexpr int n_cells = 48;
  const std::size_t B   = static_cast<std::size_t>(batch);
  const std::size_t N   = static_cast<std::size_t>(n_cells);

  std::vector<double> lo_soa(N * 9U * B, 0.0);
  std::vector<double> di_soa(N * 9U * B, 0.0);
  std::vector<double> up_soa(N * 9U * B, 0.0);
  std::vector<double> rh_soa(N * 3U * B, 0.0);
  std::vector<double> so_soa(N * 3U * B, 0.0);
  std::vector<int> status(B, -99);

  auto set_m = [&](std::vector<double> &arr, int cell, int k, int b, double v) {
    arr[(static_cast<std::size_t>(cell) * 9U + static_cast<std::size_t>(k)) *
            B +
        static_cast<std::size_t>(b)] = v;
  };
  auto set_v = [&](std::vector<double> &arr, int cell, int k, int b, double v) {
    arr[(static_cast<std::size_t>(cell) * 3U + static_cast<std::size_t>(k)) *
            B +
        static_cast<std::size_t>(b)] = v;
  };
  auto get_v = [&](const std::vector<double> &arr, int cell, int k,
                   int b) -> double {
    return arr[(static_cast<std::size_t>(cell) * 3U +
                static_cast<std::size_t>(k)) *
                   B +
               static_cast<std::size_t>(b)];
  };

  for (int b = 0; b < batch; ++b) {
    const double shift = 0.01 * static_cast<double>(b);
    for (int i = 0; i < n_cells; ++i) {
      set_m(di_soa, i, 0, b, 4.5 + shift);
      set_m(di_soa, i, 1, b, -0.2);
      set_m(di_soa, i, 4, b, 5.0 + shift);
      set_m(di_soa, i, 5, b, -0.3);
      set_m(di_soa, i, 8, b, 3.8 + shift);
      if (i > 0) {
        set_m(lo_soa, i, 0, b, -0.5);
        set_m(lo_soa, i, 4, b, -0.6);
        set_m(lo_soa, i, 8, b, -0.4);
      }
      if (i + 1 < n_cells) {
        set_m(up_soa, i, 0, b, -0.4);
        set_m(up_soa, i, 4, b, -0.5);
        set_m(up_soa, i, 8, b, -0.3);
      }
      set_v(rh_soa, i, 0, b, 1.0 + shift);
      set_v(rh_soa, i, 1, b, -0.5);
      set_v(rh_soa, i, 2, b, 2.0 - shift);
    }
  }

  const int rc = oled_sim_cuda_batch_block_thomas_soa(
      batch, n_cells, lo_soa.data(), di_soa.data(), up_soa.data(),
      rh_soa.data(), so_soa.data(), status.data());
  REQUIRE(rc == 0);
  for (int b = 0; b < batch; ++b) {
    REQUIRE(status[static_cast<std::size_t>(b)] == 0);
  }

  for (int b : {0, batch / 2, batch - 1}) {
    sim::linalg::block_tridiagonal_solver cpu_solver;
    cpu_solver.resize(N);
    cpu_solver.clear_matrices();
    for (int i = 0; i < n_cells; ++i) {
      for (int r = 0; r < 3; ++r) {
        cpu_solver.rhs(static_cast<std::size_t>(i))(r) = get_v(rh_soa, i, r, b);
        for (int c = 0; c < 3; ++c) {
          const int k = r * 3 + c;
          cpu_solver.lower(static_cast<std::size_t>(i))(r, c) =
              lo_soa[(static_cast<std::size_t>(i) * 9U + k) * B + b];
          cpu_solver.diag(static_cast<std::size_t>(i))(r, c) =
              di_soa[(static_cast<std::size_t>(i) * 9U + k) * B + b];
          cpu_solver.upper(static_cast<std::size_t>(i))(r, c) =
              up_soa[(static_cast<std::size_t>(i) * 9U + k) * B + b];
        }
      }
    }
    std::vector<sim::linalg::vec3> sol_cpu;
    REQUIRE(cpu_solver.solve(sol_cpu));
    for (int i = 0; i < n_cells; ++i) {
      for (int r = 0; r < 3; ++r) {
        REQUIRE(get_v(so_soa, i, r, b) ==
                Approx(sol_cpu[static_cast<std::size_t>(i)](r)).margin(1e-11));
      }
    }
  }

  // Deliberately zero out sample b = 7 to verify per-sample error status
  // (P1-8).
  for (int k = 0; k < 9; ++k) {
    set_m(di_soa, 0, k, 7, 0.0);
  }
  const int rc_sing = oled_sim_cuda_batch_block_thomas_soa(
      batch, n_cells, lo_soa.data(), di_soa.data(), up_soa.data(),
      rh_soa.data(), so_soa.data(), status.data());
  REQUIRE(rc_sing == -4);
  REQUIRE(status[7] != 0);
  REQUIRE(status[0] == 0);
  REQUIRE(status[8] == 0);
}
