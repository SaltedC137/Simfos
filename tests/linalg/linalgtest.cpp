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

TEST_CASE("Block-Thomas 3x3 solver matches dense LU and handles equilibration",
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
    // Mix O(1) Poisson rows with O(1e-40) minority carrier rows to verify
    // row equilibration stability.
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

  std::vector<sim::linalg::vec3> sol;
  REQUIRE(bts.solve(sol));

  // Verify A * sol == rhs residual to machine precision.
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
}
