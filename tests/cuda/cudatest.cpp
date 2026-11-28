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
#include <thread>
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

  
  REQUIRE(mm.stats().pool_hits >= 1U);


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

  // Verify partial copy_from preserves untouched tail across H<->D transitions
  // and self-copy is a safe no-op even when device-only valid.
  sim::base::memory<double> dst(16U);
  for (std::size_t i = 0; i < 16U; ++i) {
    dst.host_write()[i] = 100.0 + static_cast<double>(i);
  }
  (void)dst.device_read(); // Populate d_ptr_ with 100..115
  for (std::size_t i = 0; i < 16U; ++i) {
    dst.host_write()[i] = 200.0 + static_cast<double>(i);
  }
  REQUIRE(dst.is_host_valid());
  REQUIRE(!dst.is_device_valid());

  sim::base::memory<double> src_dev(8U);
  for (std::size_t i = 0; i < 8U; ++i) {
    src_dev.host_write()[i] = -static_cast<double>(i + 1U);
  }
  (void)src_dev.device_read(); // Device-valid source

  // Partial D2D copy must sync dst's host 200..215 to device before copying
  // [0..3], preserving tail 204..215 instead of stale 104..115.
  dst.copy_from(src_dev, 4U);
  mm.synchronize_stream();
  dst.copy_from(dst, 16U); // Self-copy on device-only buffer must preserve data
  const double *dst_after_d2d = dst.host_read();
  for (std::size_t i = 0; i < 4U; ++i) {
    REQUIRE(dst_after_d2d[i] == Approx(-static_cast<double>(i + 1U)));
  }
  for (std::size_t i = 4U; i < 16U; ++i) {
    REQUIRE(dst_after_d2d[i] == Approx(200.0 + static_cast<double>(i)));
  }

  // Reverse direction: dst valid ONLY on device with 300..315, host-only src.
  sim::base::memory<double> src_full(16U);
  for (std::size_t i = 0; i < 16U; ++i) {
    src_full.host_write()[i] = 300.0 + static_cast<double>(i);
  }
  (void)src_full.device_read();
  dst.copy_from(src_full, 16U); // dst now device-only valid (300..315)
  mm.synchronize_stream();
  REQUIRE(dst.is_device_valid());
  REQUIRE(!dst.is_host_valid());

  sim::base::memory<double> src_host(8U);
  for (std::size_t i = 0; i < 8U; ++i) {
    src_host.host_write()[i] = 50.0 + static_cast<double>(i);
  }
  dst.copy_from(src_host, 3U); // Partial host copy must D2H sync 303..315 first
  const double *dst_after_h = dst.host_read();
  for (std::size_t i = 0; i < 3U; ++i) {
    REQUIRE(dst_after_h[i] == Approx(50.0 + static_cast<double>(i)));
  }
  for (std::size_t i = 3U; i < 16U; ++i) {
    REQUIRE(dst_after_h[i] == Approx(300.0 + static_cast<double>(i)));
  }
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

TEST_CASE("CUDA Batched 3x3 Block-Thomas equilibrates 1e-40 depleted rows and "
          "legacy AoS wrapper matches CPU Eigen3",
          "[cuda][linalg][equilibration]") {
  REQUIRE(sim::oled_simulator::has_cuda_backend());

  constexpr int batch   = 16;
  constexpr int n_cells = 24;
  const std::size_t B   = static_cast<std::size_t>(batch);
  const std::size_t N   = static_cast<std::size_t>(n_cells);

  std::vector<double> lo_soa(N * 9U * B, 0.0);
  std::vector<double> di_soa(N * 9U * B, 0.0);
  std::vector<double> up_soa(N * 9U * B, 0.0);
  std::vector<double> rh_soa(N * 3U * B, 0.0);
  std::vector<double> so_soa(N * 3U * B, 0.0);
  std::vector<int> status(B, -99);

  // Legacy AoS buffers [batch][cell][9] / [batch][cell][3] (Row-Major 3x3).
  std::vector<double> lo_aos(B * N * 9U, 0.0);
  std::vector<double> di_aos(B * N * 9U, 0.0);
  std::vector<double> up_aos(B * N * 9U, 0.0);
  std::vector<double> rh_aos(B * N * 3U, 0.0);
  std::vector<double> so_aos(B * N * 3U, 0.0);

  auto set_m = [&](std::vector<double> &soa, std::vector<double> &aos, int cell,
                   int r, int c, int b, double v) {
    const int k = r * 3 + c;
    soa[(static_cast<std::size_t>(cell) * 9U + static_cast<std::size_t>(k)) *
            B +
        static_cast<std::size_t>(b)] = v;
    aos[(static_cast<std::size_t>(b) * N + static_cast<std::size_t>(cell)) *
            9U +
        static_cast<std::size_t>(k)] = v;
  };
  auto set_v = [&](std::vector<double> &soa, std::vector<double> &aos, int cell,
                   int r, int b, double v) {
    soa[(static_cast<std::size_t>(cell) * 3U + static_cast<std::size_t>(r)) *
            B +
        static_cast<std::size_t>(b)] = v;
    aos[(static_cast<std::size_t>(b) * N + static_cast<std::size_t>(cell)) *
            3U +
        static_cast<std::size_t>(r)] = v;
  };

  for (int b = 0; b < batch; ++b) {
    // Scale row 1 by 1e-40 (severe carrier depletion) and row 2 by 1e-35.
    const double row_scale[3] = {1.0, 1.0e-40, 1.0e-35};
    const double shift        = 0.05 * static_cast<double>(b);
    for (int i = 0; i < n_cells; ++i) {
      // Non-symmetric off-diagonal entries to explicitly verify Row-Major order
      // vs Eigen3 Col-Major.
      const double d_base[3][3] = {
          {4.2 + shift, -0.3, 0.15},
          {0.25, 5.1 + shift, -0.4},
          {-0.1, 0.35, 3.9 + shift},
      };
      for (int r = 0; r < 3; ++r) {
        const double sc = row_scale[r];
        for (int c = 0; c < 3; ++c) {
          set_m(di_soa, di_aos, i, r, c, b, d_base[r][c] * sc);
          if (i > 0) {
            const double lv = (r == c) ? -0.5 : (r == 0 && c == 1 ? 0.08 : 0.0);
            set_m(lo_soa, lo_aos, i, r, c, b, lv * sc);
          }
          if (i + 1 < n_cells) {
            const double uv = (r == c) ? -0.4 : (r == 1 && c == 2 ? -0.07 : 0.0);
            set_m(up_soa, up_aos, i, r, c, b, uv * sc);
          }
        }
        const double rv = (r == 0 ? 1.2 : (r == 1 ? -0.7 : 1.8)) + shift;
        set_v(rh_soa, rh_aos, i, r, b, rv * sc);
      }
    }
  }

  // Also test near-zero (< 1e-280) decoupled row handling on sample b = 3,
  // cell = 5, row = 1: both GPU and CPU must set diagonal = 1, rhs = 0.
  for (int c = 0; c < 3; ++c) {
    set_m(lo_soa, lo_aos, 5, 1, c, 3, 0.0);
    set_m(di_soa, di_aos, 5, 1, c, 3, 0.0);
    set_m(up_soa, up_aos, 5, 1, c, 3, 0.0);
  }
  set_v(rh_soa, rh_aos, 5, 1, 3, 0.0);

  const int rc_soa = oled_sim_cuda_batch_block_thomas_soa(
      batch, n_cells, lo_soa.data(), di_soa.data(), up_soa.data(),
      rh_soa.data(), so_soa.data(), status.data());
  REQUIRE(rc_soa == 0);
  for (int b = 0; b < batch; ++b) {
    REQUIRE(status[static_cast<std::size_t>(b)] == 0);
  }

  const int rc_aos = oled_sim_cuda_batch_block_thomas(
      batch, n_cells, lo_aos.data(), di_aos.data(), up_aos.data(),
      rh_aos.data(), so_aos.data());
  REQUIRE(rc_aos == 0);

  for (int b : {0, 3, batch - 1}) {
    sim::linalg::block_tridiagonal_solver cpu_solver;
    cpu_solver.resize(N);
    cpu_solver.clear_matrices();
    for (int i = 0; i < n_cells; ++i) {
      for (int r = 0; r < 3; ++r) {
        const std::size_t vo_aos =
            (static_cast<std::size_t>(b) * N + static_cast<std::size_t>(i)) *
                3U +
            static_cast<std::size_t>(r);
        cpu_solver.rhs(static_cast<std::size_t>(i))(r) = rh_aos[vo_aos];
        for (int c = 0; c < 3; ++c) {
          const std::size_t mo_aos =
              (static_cast<std::size_t>(b) * N + static_cast<std::size_t>(i)) *
                  9U +
              static_cast<std::size_t>(r * 3 + c);
          cpu_solver.lower(static_cast<std::size_t>(i))(r, c) = lo_aos[mo_aos];
          cpu_solver.diag(static_cast<std::size_t>(i))(r, c)  = di_aos[mo_aos];
          cpu_solver.upper(static_cast<std::size_t>(i))(r, c) = up_aos[mo_aos];
        }
      }
    }
    std::vector<sim::linalg::vec3> sol_cpu;
    REQUIRE(cpu_solver.solve(sol_cpu));
    for (int i = 0; i < n_cells; ++i) {
      for (int r = 0; r < 3; ++r) {
        const double v_soa =
            so_soa[(static_cast<std::size_t>(i) * 3U +
                    static_cast<std::size_t>(r)) *
                       B +
                   static_cast<std::size_t>(b)];
        const double v_aos =
            so_aos[(static_cast<std::size_t>(b) * N +
                    static_cast<std::size_t>(i)) *
                       3U +
                   static_cast<std::size_t>(r)];
        const double v_cpu = sol_cpu[static_cast<std::size_t>(i)](r);
        REQUIRE(v_soa == Approx(v_cpu).margin(1e-11));
        REQUIRE(v_aos == Approx(v_cpu).margin(1e-11));
      }
    }
  }
}

TEST_CASE("4-thread concurrent CUDA GPU Optical TMM stress test matches CPU",
          "[cuda][tmm][concurrency]") {
  REQUIRE(sim::oled_simulator::has_cuda_backend());

  constexpr int k_threads = 4;
  constexpr int k_iters   = 6;

  std::vector<sim::device_stack> stacks(k_threads);
  std::vector<sim::tmm_result> cpu_refs(k_threads);
  sim::optical_tmm_solver tmm;

  sim::tmm_config cfg_cpu{};
  cfg_cpu.use_gpu_if_avail = false;
  cfg_cpu.num_wavelengths  = 41;
  sim::tmm_config cfg_gpu  = cfg_cpu;
  cfg_gpu.use_gpu_if_avail = true;

  for (int t = 0; t < k_threads; ++t) {
    stacks[static_cast<std::size_t>(t)] = make_green_cavity_stack();
    stacks[static_cast<std::size_t>(t)].layers[2].thickness_nm =
        35.0 + 10.0 * static_cast<double>(t);
    cpu_refs[static_cast<std::size_t>(t)] =
        tmm.solve(stacks[static_cast<std::size_t>(t)], cfg_cpu);
    REQUIRE(cpu_refs[static_cast<std::size_t>(t)].success);
  }

  std::atomic<int> failures{0};
  std::vector<std::thread> workers;
  workers.reserve(k_threads);
  for (int t = 0; t < k_threads; ++t) {
    workers.emplace_back([&, t]() {
      sim::optical_tmm_solver local_tmm;
      const auto &st  = stacks[static_cast<std::size_t>(t)];
      const auto &ref = cpu_refs[static_cast<std::size_t>(t)];
      for (int it = 0; it < k_iters; ++it) {
        const auto r = local_tmm.solve(st, cfg_gpu);
        if (!r.success ||
            std::abs(r.outcoupling_efficiency - ref.outcoupling_efficiency) >
                1e-6 ||
            std::abs(r.mean_purcell_factor - ref.mean_purcell_factor) > 1e-6 ||
            std::abs(r.cie_x - ref.cie_x) > 1e-6 ||
            std::abs(r.cie_y - ref.cie_y) > 1e-6) {
          failures.fetch_add(1, std::memory_order_relaxed);
        }
      }
    });
  }
  for (auto &w : workers) {
    w.join();
  }
  REQUIRE(failures.load() == 0);
}

TEST_CASE("GPU device-resident vector fill, async memory<T> sync safety, "
          "managed memory, 256 MB pool byte cap, and 8-thread multi-stream TMM",
          "[cuda][memory][concurrency]") {
  REQUIRE(sim::oled_simulator::has_cuda_backend());
  auto &mm = sim::base::memory_manager::instance();

  // 1. vector(n, init_val, memory_type::device) remains device-resident.
  {
    sim::linalg::vector v_dev(512U, 3.25, sim::base::memory_type::device);
    REQUIRE(v_dev.mem().is_device_valid());
    REQUIRE(!v_dev.mem().is_host_valid());

    v_dev.fill(-7.5);
    REQUIRE(v_dev.mem().is_device_valid());
    REQUIRE(!v_dev.mem().is_host_valid());

    const double *h = v_dev.host_read();
    REQUIRE(h[0] == Approx(-7.5));
    REQUIRE(h[511] == Approx(-7.5));
  }

  // 2. Async H2D immediately followed by host_write() and reset() must
  // synchronize pending stream so DMA never observes corrupted/freed host buffer.
  {
    for (int iter = 0; iter < 8; ++iter) {
      sim::base::memory<double> buf(4096U);
      double *hw = buf.host_write();
      for (std::size_t i = 0; i < 4096U; ++i) {
        hw[i] = static_cast<double>(iter * 10000 + static_cast<int>(i));
      }
      const double *d_ptr = buf.device_read();
      REQUIRE(d_ptr != nullptr);
      REQUIRE(buf.has_async_pending());
      // Overwrite host immediately; must sync pending H2D DMA first!
      double *hw2 = buf.host_write();
      REQUIRE(!buf.has_async_pending());
      hw2[0] = -1.0;
      buf.reset();
    }
  }

  // 3. memory_type::managed unified memory round-trip.
  {
    sim::base::memory<double> mgd(128U, sim::base::memory_type::managed);
    REQUIRE(mgd.is_managed());
    REQUIRE(mgd.is_host_valid());
    REQUIRE(mgd.is_device_valid());
    mgd.host_write()[64] = 42.5;
    REQUIRE(mgd.device_read() != nullptr);
    REQUIRE(mgd.host_read()[64] == Approx(42.5));
  }

  // 4. Device scratch pool total byte cap enforcement.
  {
    const std::size_t orig_cap = mm.max_device_pool_bytes();
    mm.purge_device_pool();
    mm.set_max_device_pool_bytes(16U * 1024U); // 16 KiB cap

    std::size_t a1 = 0, a2 = 0, a3 = 0;
    void *p1 = mm.acquire_device_scratch(12U * 1024U, a1);
    void *p2 = mm.acquire_device_scratch(12U * 1024U, a2);
    void *p3 = mm.acquire_device_scratch(32U * 1024U, a3); // Exceeds cap
    mm.release_device_scratch(p1, a1);
    REQUIRE(mm.cached_device_pool_bytes() <= 16U * 1024U);
    mm.release_device_scratch(p2, a2);
    REQUIRE(mm.cached_device_pool_bytes() <= 16U * 1024U);
    mm.release_device_scratch(p3, a3);
    REQUIRE(mm.cached_device_pool_bytes() <= 16U * 1024U);

    mm.set_max_device_pool_bytes(orig_cap);
  }

  // 5. 8-thread multi-stream GPU TMM stress test (coalesced pinned H2D/D2H +
  // warp-shuffle 4-region kernel) matching CPU to < 1e-6.
  {
    constexpr int k_threads = 8;
    constexpr int k_iters   = 8;
    std::vector<sim::device_stack> stacks(k_threads);
    std::vector<sim::tmm_result> refs(k_threads);
    sim::optical_tmm_solver tmm;
    sim::tmm_config cfg_cpu{};
    cfg_cpu.use_gpu_if_avail = false;
    cfg_cpu.num_wavelengths  = 51;
    sim::tmm_config cfg_gpu  = cfg_cpu;
    cfg_gpu.use_gpu_if_avail = true;

    for (int t = 0; t < k_threads; ++t) {
      stacks[static_cast<std::size_t>(t)] = make_green_cavity_stack();
      stacks[static_cast<std::size_t>(t)].layers[0].thickness_nm =
          25.0 + 5.0 * static_cast<double>(t);
      refs[static_cast<std::size_t>(t)] =
          tmm.solve(stacks[static_cast<std::size_t>(t)], cfg_cpu);
      REQUIRE(refs[static_cast<std::size_t>(t)].success);
    }

    std::atomic<int> err_cnt{0};
    std::vector<std::thread> workers;
    workers.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
      workers.emplace_back([&, t]() {
        sim::optical_tmm_solver local_tmm;
        const auto &st  = stacks[static_cast<std::size_t>(t)];
        const auto &ref = refs[static_cast<std::size_t>(t)];
        for (int it = 0; it < k_iters; ++it) {
          const auto r = local_tmm.solve(st, cfg_gpu);
          if (!r.success ||
              std::abs(r.outcoupling_efficiency - ref.outcoupling_efficiency) >
                  1e-6 ||
              std::abs(r.mean_purcell_factor - ref.mean_purcell_factor) >
                  1e-6 ||
              std::abs(r.spp_fraction - ref.spp_fraction) > 1e-6 ||
              std::abs(r.absorption_fraction - ref.absorption_fraction) >
                  1e-6) {
            err_cnt.fetch_add(1, std::memory_order_relaxed);
          }
        }
      });
    }
    for (auto &w : workers) {
      w.join();
    }
    REQUIRE(err_cnt.load() == 0);
  }
}

TEST_CASE("Dispersive 2D CUDA Optical TMM matches CPU solver across all 5 "
          "channels, normal (0 deg) CIE, and hemispherical CIE",
          "[cuda][tmm][dispersion]") {
  REQUIRE(sim::oled_simulator::has_cuda_backend());

  auto make_linear_tbl = [](double n380, double n780, double k380,
                            double k780) {
    sim::nk_dispersion_table tbl{};
    for (int i = 0; i <= 80; ++i) {
      const double t   = static_cast<double>(i) / 80.0;
      const double lam = 380.0 + 5.0 * static_cast<double>(i);
      tbl.wavelengths_nm.push_back(lam);
      tbl.n.push_back(n380 * (1.0 - t) + n780 * t);
      tbl.k.push_back(k380 * (1.0 - t) + k780 * t);
    }
    return tbl;
  };

  auto st                     = make_green_cavity_stack();
  st.substrate_dispersion_nk  = make_linear_tbl(1.534, 1.511, 0.0, 0.0);
  st.anode_dispersion_nk      = make_linear_tbl(2.069, 1.624, 0.0145, 0.0052);
  st.cathode_dispersion_nk    = make_linear_tbl(0.437, 2.654, 4.587, 8.465);
  st.layers[0].material.dispersion_nk = make_linear_tbl(1.805, 1.648, 0.001, 0.0);
  st.layers[1].material.dispersion_nk = make_linear_tbl(1.900, 1.720, 0.0, 0.0);
  st.layers[2].material.dispersion_nk = make_linear_tbl(1.824, 1.702, 0.0, 0.0);
  st.layers[1].material.fwhm_nm       = 92.0;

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
  REQUIRE(r_gpu.substrate_fraction ==
          Approx(r_cpu.substrate_fraction).margin(1e-6));
  REQUIRE(r_gpu.waveguide_fraction ==
          Approx(r_cpu.waveguide_fraction).margin(1e-6));
  REQUIRE(r_gpu.spp_fraction == Approx(r_cpu.spp_fraction).margin(1e-6));
  REQUIRE(r_gpu.absorption_fraction ==
          Approx(r_cpu.absorption_fraction).margin(1e-6));
  REQUIRE(r_gpu.cie_x_normal == Approx(r_cpu.cie_x_normal).margin(1e-6));
  REQUIRE(r_gpu.cie_y_normal == Approx(r_cpu.cie_y_normal).margin(1e-6));
  REQUIRE(r_gpu.cie_x_hemi == Approx(r_cpu.cie_x_hemi).margin(1e-6));
  REQUIRE(r_gpu.cie_y_hemi == Approx(r_cpu.cie_y_hemi).margin(1e-6));

  const double sum_gpu = r_gpu.air_mode_fraction + r_gpu.substrate_fraction +
                         r_gpu.waveguide_fraction + r_gpu.spp_fraction +
                         r_gpu.absorption_fraction;
  REQUIRE(sum_gpu == Approx(1.0).margin(1e-9));
}
