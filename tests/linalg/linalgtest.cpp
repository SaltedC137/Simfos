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
#include <vector>

#include "linalg/blocktridiagonal.hpp"
#include "linalg/operator.hpp"
#include "linalg/solvers.hpp"
#include "linalg/vector.hpp"

TEST_CASE("Block-Thomas 3x3 solver matches dense LU, is non-destructive, and "
          "falls back to band-5 LU on singular diagonal block",
          "[linalg]") {
  const std::size_t n = 25;
  sim::linalg::block_tridiagonal_solver bts;
  bts.resize(n);
  bts.clear_matrices();

  Eigen::MatrixXd dense = Eigen::MatrixXd::Zero(
      static_cast<Eigen::Index>(3 * n), static_cast<Eigen::Index>(3 * n));
  Eigen::VectorXd rhs_d =
      Eigen::VectorXd::Zero(static_cast<Eigen::Index>(3 * n));

  for (std::size_t i = 0; i < n; ++i) {
    const double scale_row1 = 1.0e-40;
    sim::linalg::mat3 d;
    d << 4.0 + 0.1 * static_cast<double>(i), -0.3, 0.2, -0.2 * scale_row1,
        5.0 * scale_row1, -0.4 * scale_row1, 0.1, -0.1, 3.5;
    bts.diag(i)                                         = d;
    dense.block<3, 3>(static_cast<Eigen::Index>(3 * i),
                      static_cast<Eigen::Index>(3 * i)) = d;

    sim::linalg::vec3 r(1.0 + 0.05 * static_cast<double>(i), -0.5 * scale_row1,
                        2.0);
    bts.rhs(i)                                         = r;
    rhs_d.segment<3>(static_cast<Eigen::Index>(3 * i)) = r;

    if (i > 0) {
      sim::linalg::mat3 l;
      l << -0.5, 0.05, 0.0, 0.0, -0.6 * scale_row1, 0.02 * scale_row1, 0.01,
          0.0, -0.4;
      bts.lower(i)                                              = l;
      dense.block<3, 3>(static_cast<Eigen::Index>(3 * i),
                        static_cast<Eigen::Index>(3 * (i - 1))) = l;
    }
    if (i + 1 < n) {
      sim::linalg::mat3 u;
      u << -0.4, 0.0, 0.03, 0.02 * scale_row1, -0.5 * scale_row1, 0.0, 0.0,
          -0.04, -0.3;
      bts.upper(i)                                              = u;
      dense.block<3, 3>(static_cast<Eigen::Index>(3 * i),
                        static_cast<Eigen::Index>(3 * (i + 1))) = u;
    }
  }

  const sim::linalg::mat3 saved_d0 = bts.diag(0);
  const sim::linalg::vec3 saved_r0 = bts.rhs(0);

  std::vector<sim::linalg::vec3> sol;
  REQUIRE(bts.solve(sol));
  REQUIRE(!bts.last_used_banded_fallback());

  // Verify non-destructive equilibration (original blocks unchanged, P1-3).
  REQUIRE((bts.diag(0) - saved_d0).norm() == Approx(0.0).margin(1e-15));
  REQUIRE((bts.rhs(0) - saved_r0).norm() == Approx(0.0).margin(1e-15));

  for (std::size_t i = 0; i < n; ++i) {
    Eigen::Vector3d ax = dense.block<3, 3>(static_cast<Eigen::Index>(3 * i),
                                           static_cast<Eigen::Index>(3 * i)) *
                         sol[i];
    if (i > 0) {
      ax += dense.block<3, 3>(static_cast<Eigen::Index>(3 * i),
                              static_cast<Eigen::Index>(3 * (i - 1))) *
            sol[i - 1];
    }
    if (i + 1 < n) {
      ax += dense.block<3, 3>(static_cast<Eigen::Index>(3 * i),
                              static_cast<Eigen::Index>(3 * (i + 1))) *
            sol[i + 1];
    }
    const Eigen::Vector3d ri =
        rhs_d.segment<3>(static_cast<Eigen::Index>(3 * i));
    REQUIRE(ax(0) == Approx(ri(0)).margin(1e-11));
    REQUIRE(ax(1) == Approx(ri(1)).margin(1e-50));
    REQUIRE(ax(2) == Approx(ri(2)).margin(1e-11));
  }

  // Now construct a globally non-singular 2-block system whose first 3x3
  // diagonal block is ZERO (singular -> Block-Thomas MUST trigger band-5 LU
  // fallback and recover exact solution!).
  sim::linalg::block_tridiagonal_solver fb;
  fb.resize(2U);
  fb.clear_matrices();
  fb.diag(0)  = sim::linalg::mat3::Zero();
  fb.upper(0) = sim::linalg::mat3::Identity();
  fb.lower(1) = sim::linalg::mat3::Identity();
  fb.diag(1)  = 2.0 * sim::linalg::mat3::Identity();
  fb.rhs(0)   = sim::linalg::vec3(1.0, 2.0, 3.0); // => x1 = (1, 2, 3)
  fb.rhs(1)   = sim::linalg::vec3(5.0, 7.0, 9.0); // => x0 = (3, 3, 3)

  std::vector<sim::linalg::vec3> sol_fb;
  REQUIRE(fb.solve(sol_fb));
  REQUIRE(fb.last_used_banded_fallback());
  REQUIRE((sol_fb[0] - sim::linalg::vec3(3.0, 3.0, 3.0)).norm() < 1e-12);
  REQUIRE((sol_fb[1] - sim::linalg::vec3(1.0, 2.0, 3.0)).norm() < 1e-12);
}

TEST_CASE("Vector, qfunction_operator, CG, and GMRES solvers",
          "[linalg][krylov]") {
  // 1. Vector BLAS-1 operations.
  sim::linalg::vector a(5U, 2.0);
  sim::linalg::vector b(5U, 3.0);
  REQUIRE(a.dot(b) == Approx(30.0));
  a.axpy(0.5, b); // a = 3.5
  REQUIRE(a.norm_linf() == Approx(3.5));

  // 2. libCEED-style qfunction_operator scaling every quadrature point by
  // qdata.
  const std::size_t nq = 16U;
  sim::linalg::vector qdata(nq);
  for (std::size_t q = 0; q < nq; ++q) {
    qdata[q] = 2.0 + 0.1 * static_cast<double>(q);
  }
  sim::linalg::qfunction_operator qop(nq, 1U, 1U, 1U, qdata,
                                      [](std::size_t /*q*/, const double *u,
                                         const double *d,
                                         double *v) { v[0] = d[0] * u[0]; });
  sim::linalg::vector rhs_q(nq, 1.0);
  sim::linalg::vector x_q(nq, 0.0);
  sim::linalg::cg_solver cg;
  const auto cg_res = cg.solve(qop, rhs_q, x_q);
  REQUIRE(cg_res.converged);
  for (std::size_t q = 0; q < nq; ++q) {
    REQUIRE(x_q[q] ==
            Approx(1.0 / (2.0 + 0.1 * static_cast<double>(q))).margin(1e-10));
  }

  // 3. Restarted GMRES on a non-symmetric 1D advection-diffusion operator.
  class adv_diff_op final : public sim::linalg::linear_operator {
  public:
    explicit adv_diff_op(std::size_t n) : linear_operator(n) {}
    void mult(const sim::linalg::vector &x,
              sim::linalg::vector &y) const override {
      y.resize(height_);
      const double *px = x.host_read();
      double *py       = y.host_write();
      for (std::size_t i = 0; i < height_; ++i) {
        double v = 3.2 * px[i];
        if (i > 0U) {
          v -= 1.4 * px[i - 1U];
        }
        if (i + 1U < height_) {
          v -= 0.8 * px[i + 1U];
        }
        py[i] = v;
      }
    }
  };

  const std::size_t m = 32U;
  adv_diff_op op(m);
  sim::linalg::vector x_true(m);
  for (std::size_t i = 0; i < m; ++i) {
    x_true[i] = std::sin(0.2 * static_cast<double>(i + 1U));
  }
  sim::linalg::vector rhs(m);
  op.mult(x_true, rhs);

  sim::linalg::vector x_gmres(m, 0.0);
  sim::linalg::gmres_solver gmres;
  gmres.restart    = 16;
  const auto g_res = gmres.solve(op, rhs, x_gmres);
  REQUIRE(g_res.converged);

  sim::linalg::vector err(m);
  err.assign_axpby(1.0, x_gmres, -1.0, x_true);
  REQUIRE(err.norm_l2() < 1e-9);
}

TEST_CASE("Scaled vector::norm_l2, relative-pivot banded_lu_solver, and "
          "DGKS restarted GMRES on ill-conditioned operator",
          "[linalg][precision]") {
  // 1. vector::norm_l2 must neither overflow at 1e200 nor underflow at 1e-200.
  {
    sim::linalg::vector big(4U, 1.0e200);
    REQUIRE(std::isfinite(big.norm_l2()));
    REQUIRE(big.norm_l2() == Approx(2.0e200).epsilon(1e-12));

    sim::linalg::vector tiny(4U, 1.0e-200);
    REQUIRE(tiny.norm_l2() == Approx(2.0e-200).epsilon(1e-12));
  }

  // 2. banded_lu_solver relative pivot threshold handles 1e-40 scaled matrix.
  {
    const std::size_t n = 12U;
    const double sc     = 1.0e-40;
    sim::linalg::banded_lu_solver lu(n, 1U, 1U);
    std::vector<double> rhs(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
      lu.set(i, i, 4.0 * sc);
      if (i > 0U) {
        lu.set(i, i - 1U, -1.0 * sc);
      }
      if (i + 1U < n) {
        lu.set(i, i + 1U, -1.0 * sc);
      }
      double sum = 4.0 * static_cast<double>(i + 1U);
      if (i > 0U) {
        sum -= static_cast<double>(i);
      }
      if (i + 1U < n) {
        sum -= static_cast<double>(i + 2U);
      }
      rhs[i] = sum * sc;
    }
    std::vector<double> x;
    REQUIRE(lu.factor_and_solve(rhs, x));
    for (std::size_t i = 0; i < n; ++i) {
      REQUIRE(x[i] == Approx(static_cast<double>(i + 1U)).epsilon(1e-11));
    }
  }

  // 3. Restarted GMRES with DGKS re-orthogonalization converges accurately on
  // an ill-conditioned non-symmetric operator requiring multiple restarts.
  {
    class stiff_nonsym_op final : public sim::linalg::linear_operator {
    public:
      explicit stiff_nonsym_op(std::size_t n) : linear_operator(n) {}
      void mult(const sim::linalg::vector &x,
                sim::linalg::vector &y) const override {
        y.resize(height_);
        const double *px = x.host_read();
        double *py       = y.host_write();
        for (std::size_t i = 0; i < height_; ++i) {
          const double d = 1.0 + 50.0 * static_cast<double>(i);
          double v       = d * px[i];
          if (i > 0U) {
            v -= 0.4 * px[i - 1U];
          }
          if (i + 1U < height_) {
            v += 0.25 * px[i + 1U];
          }
          py[i] = v;
        }
      }
    };

    const std::size_t n = 40U;
    stiff_nonsym_op op(n);
    sim::linalg::vector x_true(n);
    for (std::size_t i = 0; i < n; ++i) {
      x_true[i] = std::cos(0.3 * static_cast<double>(i + 1U));
    }
    sim::linalg::vector rhs(n);
    op.mult(x_true, rhs);

    sim::linalg::vector x(n, 0.0);
    sim::linalg::gmres_solver gmres;
    gmres.restart   = 16;
    gmres.max_iters = 400;
    gmres.rel_tol   = 1.0e-12;

    // 3a. Multi-restart unpreconditioned GMRES(16) with DGKS re-orthogonalization
    // on a stiff non-symmetric operator (kappa ~ 2000, requires multiple restarts).
    const auto res = gmres.solve(op, rhs, x);
    REQUIRE(res.converged);
    REQUIRE(res.iterations > gmres.restart);

    sim::linalg::vector diff(n);
    diff.assign_axpby(1.0, x, -1.0, x_true);
    REQUIRE(diff.norm_l2() < 1.0e-8);

    // 3b. Right-preconditioned GMRES(8) with Jacobi diagonal_operator converges
    // in a single tiny restart cycle.
    sim::linalg::vector inv_d(n);
    for (std::size_t i = 0; i < n; ++i) {
      inv_d[i] = 1.0 / (1.0 + 50.0 * static_cast<double>(i));
    }
    sim::linalg::diagonal_operator jacobi(inv_d);
    sim::linalg::vector x_pre(n, 0.0);
    gmres.restart      = 8;
    gmres.max_iters    = 64;
    const auto res_pre = gmres.solve(op, rhs, x_pre, &jacobi);
    REQUIRE(res_pre.converged);
    diff.assign_axpby(1.0, x_pre, -1.0, x_true);
    REQUIRE(diff.norm_l2() < 1.0e-10);
  }
}
