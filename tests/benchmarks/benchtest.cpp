#include <cstdlib>
#include <string>
#include <vector>

#include "base/constants.hpp"
#include "linalg/blocktridiagonal.hpp"
#include "solver/driftdiffusion.hpp"
#include "solver/opticaltmm.hpp"
#include "solver/simulator.hpp"
#include "utils/bench.hpp"

namespace {

sim::device_stack make_bench_stack() {
  sim::device_stack st{};
  st.name                 = "bench_3layer_oled";
  st.temperature_k        = 300.0;
  st.anode_work_func_ev   = -5.30;
  st.cathode_work_func_ev = -2.90;

  sim::layer_spec htl{};
  htl.label                       = "TAPC";
  htl.role                        = sim::layer_role::htl;
  htl.thickness_nm                = 35.0;
  htl.material.homo_ev            = -5.50;
  htl.material.lumo_ev            = -2.00;
  htl.material.mu_h_m2_vs         = 1.0e-6;
  htl.material.mu_e_m2_vs         = 1.0e-12;
  htl.material.refractive_index_n = 1.70;

  sim::layer_spec eml{};
  eml.label                       = "EML";
  eml.role                        = sim::layer_role::eml;
  eml.thickness_nm                = 25.0;
  eml.is_emitting                 = true;
  eml.material.homo_ev            = -5.70;
  eml.material.lumo_ev            = -2.80;
  eml.material.mu_h_m2_vs         = 2.0e-8;
  eml.material.mu_e_m2_vs         = 2.0e-8;
  eml.material.langevin_prefactor = 0.30;
  eml.material.plqy               = 0.85;
  eml.material.lambda_em_nm       = 520.0;
  eml.material.fwhm_nm            = 60.0;
  eml.material.refractive_index_n = 1.76;

  sim::layer_spec etl{};
  etl.label                       = "PO-T2T";
  etl.role                        = sim::layer_role::etl;
  etl.thickness_nm                = 45.0;
  etl.material.homo_ev            = -7.00;
  etl.material.lumo_ev            = -3.00;
  etl.material.mu_h_m2_vs         = 1.0e-11;
  etl.material.mu_e_m2_vs         = 1.0e-7;
  etl.material.refractive_index_n = 1.76;

  st.layers                       = {htl, eml, etl};
  return st;
}

} // namespace

SIM_BENCHMARK(block_thomas_200_cells) {
  static sim::linalg::block_tridiagonal_solver solver;
  static std::vector<sim::linalg::vec3> sol;
  constexpr std::size_t n = 200;
  if (solver.size() != n) {
    solver.resize(n);
  }
  solver.clear_matrices();
  for (std::size_t i = 0; i < n; ++i) {
    solver.diag(i) << 4.5, -0.2, 0.1, -0.2, 5.0, -0.3, 0.1, -0.1, 3.8;
    if (i > 0) {
      solver.lower(i) << -0.5, 0.0, 0.0, 0.0, -0.6, 0.0, 0.0, 0.0, -0.4;
    }
    if (i + 1 < n) {
      solver.upper(i) << -0.4, 0.0, 0.0, 0.0, -0.5, 0.0, 0.0, 0.0, -0.3;
    }
    solver.rhs(i) << 1.0, -0.5, 2.0;
  }
  const bool ok = solver.solve(sol);
  SIM_BENCH_DO_NOT_OPTIMIZE(ok);
}

SIM_BENCHMARK(optical_tmm_cpu_81lam) {
  static const auto st = make_bench_stack();
  static sim::tmm_config cfg{};
  static sim::optical_tmm_solver tmm;
  cfg.use_gpu_if_avail = false;
  const auto r         = tmm.solve(st, cfg);
  SIM_BENCH_DO_NOT_OPTIMIZE(r.outcoupling_efficiency);
}

#ifdef OLED_SIM_HAS_CUDA
SIM_BENCHMARK(optical_tmm_cuda_81lam) {
  static const auto st = make_bench_stack();
  static sim::tmm_config cfg{};
  static sim::optical_tmm_solver tmm;
  cfg.use_gpu_if_avail = true;
  const auto r         = tmm.solve(st, cfg);
  SIM_BENCH_DO_NOT_OPTIMIZE(r.outcoupling_efficiency);
}
#endif

SIM_BENCHMARK(dd_equilibrium_3layer) {
  static const auto st = make_bench_stack();
  static const sim::dd_config cfg{};
  static sim::drift_diffusion_solver dd;
  const auto eq = dd.solve_equilibrium(st, cfg);
  SIM_BENCH_DO_NOT_OPTIMIZE(eq.final_residual);
}

int main(int argc, char **argv) {
  int iters = 30;
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::string(argv[i]) == "--iters") {
      iters = std::atoi(argv[i + 1]);
    }
  }
  sim::utils::run_all_benchmarks(3, iters);
  return 0;
}
