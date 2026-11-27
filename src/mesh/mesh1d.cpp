#include "mesh/mesh1d.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "base/constants.hpp"
#include "utils/check.hpp"

namespace sim::mesh {
namespace {

constexpr int k_max_cells_per_layer = 2000;

// Builds geometric-graded cell widths inside a single layer of length thick_m:
//   w_i = min(h_cap, h_left * r^i, h_right * r^(n - 1 - i))
// Because each envelope changes by at most factor r between adjacent cells,
// their pointwise minimum guarantees max(w_{i+1}/w_i, w_i/w_{i+1}) <= r
// everywhere with exact total sum == thick_m and zero center absorption jump.
std::vector<double> build_geometric_layer_widths(double thick_m, double h_left,
                                                 double h_right, double h_bulk,
                                                 double max_grading,
                                                 int min_cells) {
  const double r  = std::clamp(max_grading, 1.05, 2.0);
  const double hl = std::clamp(h_left, 1.0e-12, thick_m);
  const double hr = std::clamp(h_right, 1.0e-12, thick_m);
  const double hb = std::max(h_bulk, 1.0e-12);

  std::vector<double> scratch;
  auto sum_with_cap = [&](int n_cells, double h_cap) -> double {
    scratch.resize(static_cast<std::size_t>(n_cells));
    double cur = hl;
    for (int i = 0; i < n_cells; ++i) {
      scratch[static_cast<std::size_t>(i)] = std::min(h_cap, cur);
      cur                                  = std::min(h_cap, cur * r);
    }
    double total = 0.0;
    cur          = hr;
    for (int i = n_cells - 1; i >= 0; --i) {
      const double w = std::min(scratch[static_cast<std::size_t>(i)], cur);
      scratch[static_cast<std::size_t>(i)] = w;
      total += w;
      cur = std::min(h_cap, cur * r);
    }
    return total;
  };

  int n_cells = std::clamp(min_cells, 1, k_max_cells_per_layer);
  if (sum_with_cap(n_cells, hb) < thick_m) {
    int n_lo = n_cells;
    int n_hi = n_cells;
    while (n_hi < k_max_cells_per_layer && sum_with_cap(n_hi, hb) < thick_m) {
      n_lo = n_hi;
      n_hi = std::min(k_max_cells_per_layer, n_hi * 2);
    }
    if (sum_with_cap(n_hi, hb) < thick_m) {
      n_cells = k_max_cells_per_layer;
    } else {
      while (n_lo + 1 < n_hi) {
        const int mid = n_lo + (n_hi - n_lo) / 2;
        if (sum_with_cap(mid, hb) >= thick_m) {
          n_hi = mid;
        } else {
          n_lo = mid;
        }
      }
      n_cells = n_hi;
    }
  }

  double c_lo = 0.0;
  double c_hi = std::max(hb, thick_m / static_cast<double>(n_cells));
  while (sum_with_cap(n_cells, c_hi) < thick_m && c_hi < thick_m * 4.0) {
    c_hi *= 2.0;
  }
  for (int iter = 0; iter < 60; ++iter) {
    const double mid = 0.5 * (c_lo + c_hi);
    if (sum_with_cap(n_cells, mid) < thick_m) {
      c_lo = mid;
    } else {
      c_hi = mid;
    }
  }
  const double h_cap = 0.5 * (c_lo + c_hi);
  const double sum   = sum_with_cap(n_cells, h_cap);
  const double scale = thick_m / std::max(sum, 1.0e-30);
  for (double &w : scratch) {
    w *= scale;
  }
  return scratch;
}

void finalize_mesh_geometry(mesh_1d &m, std::size_t num_layers) {
  const std::size_t n = m.dz_m.size();
  DCHECK_GT(n, 0U) << "Mesh must contain at least one control volume";
  DCHECK_EQ(m.layer_of_cell.size(), n) << "layer_of_cell size mismatch";

  m.face_z_m.resize(n + 1U);
  m.z_m.resize(n);
  m.face_z_m[0] = 0.0;
  m.min_dz_m    = std::numeric_limits<double>::infinity();
  m.max_dz_m    = 0.0;

  for (std::size_t i = 0; i < n; ++i) {
    DCHECK_GT(m.dz_m[i], 0.0) << "Non-positive cell width at cell " << i;
    m.face_z_m[i + 1U] = m.face_z_m[i] + m.dz_m[i];
    m.z_m[i]           = 0.5 * (m.face_z_m[i] + m.face_z_m[i + 1U]);
    m.min_dz_m         = std::min(m.min_dz_m, m.dz_m[i]);
    m.max_dz_m         = std::max(m.max_dz_m, m.dz_m[i]);
  }
  m.total_length_m = m.face_z_m[n];

  m.edge_dist_m.resize(n > 1U ? n - 1U : 0U);
  m.is_interface.resize(n > 1U ? n - 1U : 0U);
  m.max_grading_ratio = 1.0;
  for (std::size_t i = 0; i + 1U < n; ++i) {
    m.edge_dist_m[i]  = m.z_m[i + 1U] - m.z_m[i];
    m.is_interface[i] = (m.layer_of_cell[i] != m.layer_of_cell[i + 1U]);
    const double gr =
        std::max(m.dz_m[i + 1U] / m.dz_m[i], m.dz_m[i] / m.dz_m[i + 1U]);
    m.max_grading_ratio = std::max(m.max_grading_ratio, gr);
  }

  m.layer_starts.assign(num_layers, 0U);
  m.layer_counts.assign(num_layers, 0U);
  for (std::size_t i = 0; i < n; ++i) {
    const auto l = static_cast<std::size_t>(m.layer_of_cell[i]);
    if (l < num_layers) {
      if (m.layer_counts[l] == 0U) {
        m.layer_starts[l] = i;
      }
      ++m.layer_counts[l];
    }
  }
}

void smooth_layer_widths(std::vector<double> &widths, double target_length_m,
                         double max_grading) {
  const double r = std::clamp(max_grading, 1.05, 2.0);
  for (int pass = 0; pass < 12; ++pass) {
    bool changed = false;
    for (std::size_t i = 0; i + 1U < widths.size(); ++i) {
      if (widths[i + 1U] > widths[i] * r) {
        widths[i + 1U] = widths[i] * r;
        changed        = true;
      }
    }
    for (std::size_t i = widths.size() - 1U; i > 0U; --i) {
      if (widths[i - 1U] > widths[i] * r) {
        widths[i - 1U] = widths[i] * r;
        changed        = true;
      }
    }
    if (!changed) {
      break;
    }
  }
  double sum = 0.0;
  for (double w : widths) {
    sum += w;
  }
  const double scale = target_length_m / std::max(sum, 1.0e-30);
  for (double &w : widths) {
    w *= scale;
  }
}

std::vector<double> build_tanh_layer_widths(double thick_m, double h_left,
                                            double h_right, double h_bulk,
                                            double max_grading, int min_cells) {
  const double r          = std::clamp(max_grading, 1.05, 2.0);
  const double h_edge_eff = std::min(h_left, h_right);
  const double h_avg      = 0.5 * (h_edge_eff + h_bulk);
  int n_cells             = std::clamp(
      static_cast<int>(std::ceil(thick_m / std::max(h_avg, 1.0e-12))),
      min_cells, k_max_cells_per_layer);

  auto gen_tanh = [&](int nc, double alpha) -> std::vector<double> {
    std::vector<double> ws;
    ws.reserve(static_cast<std::size_t>(nc));
    const double tanh_a = (alpha > 1.0e-6) ? std::tanh(alpha) : 1.0;
    double prev_xi      = 0.0;
    for (int k = 1; k <= nc; ++k) {
      double xi = static_cast<double>(k) / static_cast<double>(nc);
      if (alpha > 1.0e-6) {
        const double s = -1.0 + 2.0 * xi;
        xi             = 0.5 * (1.0 + std::tanh(alpha * s) / tanh_a);
      }
      if (k == nc) {
        xi = 1.0;
      }
      ws.push_back((xi - prev_xi) * thick_m);
      prev_xi = xi;
    }
    return ws;
  };

  auto max_adj_ratio = [](const std::vector<double> &ws) -> double {
    double mr = 1.0;
    for (std::size_t i = 0; i + 1U < ws.size(); ++i) {
      mr = std::max(mr, std::max(ws[i + 1U] / ws[i], ws[i] / ws[i + 1U]));
    }
    return mr;
  };

  std::vector<double> layer_widths;
  for (int grow = 0; grow < 25; ++grow) {
    const double uniform_h = thick_m / static_cast<double>(n_cells);
    if (uniform_h <= h_edge_eff * 1.0001) {
      layer_widths.assign(static_cast<std::size_t>(n_cells), uniform_h);
      break;
    }
    // Solve exact tanh stretching parameter alpha so first cell matches
    // h_edge_eff without under/over-clustering.
    double a_lo = 0.0;
    double a_hi = 6.0;
    for (int it = 0; it < 40; ++it) {
      const double mid = 0.5 * (a_lo + a_hi);
      const double s1  = -1.0 + 2.0 / static_cast<double>(n_cells);
      const double w0 =
          0.5 * (1.0 + std::tanh(mid * s1) / std::tanh(mid)) * thick_m;
      if (w0 > h_edge_eff) {
        a_lo = mid;
      } else {
        a_hi = mid;
      }
    }
    layer_widths = gen_tanh(n_cells, 0.5 * (a_lo + a_hi));
    const double max_w =
        *std::max_element(layer_widths.begin(), layer_widths.end());
    if (max_adj_ratio(layer_widths) <= r && max_w <= h_bulk * 1.5) {
      break;
    }
    const int n_next = std::min(
        k_max_cells_per_layer,
        std::max(n_cells + 1, static_cast<int>(std::ceil(n_cells * 1.25))));
    if (n_next == n_cells) {
      return build_geometric_layer_widths(thick_m, h_left, h_right, h_bulk, r,
                                          min_cells);
    }
    n_cells = n_next;
  }

  smooth_layer_widths(layer_widths, thick_m, r);
  return layer_widths;
}

} // namespace

std::size_t mesh_1d::locate_cell(double z_pos_m) const noexcept {
  if (z_m.empty()) {
    return 0;
  }
  if (z_pos_m <= 0.0) {
    return 0;
  }
  if (z_pos_m >= total_length_m) {
    return z_m.size() - 1U;
  }
  const auto it = std::upper_bound(face_z_m.begin(), face_z_m.end(), z_pos_m);
  if (it == face_z_m.begin()) {
    return 0;
  }
  const auto idx =
      static_cast<std::size_t>(std::distance(face_z_m.begin(), it) - 1);
  return std::min(idx, z_m.size() - 1U);
}

std::pair<std::size_t, std::size_t>
mesh_1d::layer_cell_range(std::size_t layer_idx) const {
  if (layer_idx >= layer_starts.size()) {
    throw std::out_of_range("layer_idx out of bounds");
  }
  return {layer_starts[layer_idx],
          layer_starts[layer_idx] + layer_counts[layer_idx]};
}

std::vector<double> mesh_1d::export_vtk_z_nm() const {
  std::vector<double> out(z_m.size());
  for (std::size_t i = 0; i < z_m.size(); ++i) {
    out[i] = z_m[i] / constants::nm_to_m;
  }
  return out;
}

mesh_quality_report mesh_1d::inspect_quality() const {
  mesh_quality_report rep{};
  rep.num_cells         = num_cells();
  rep.total_length_nm   = total_length_m / constants::nm_to_m;
  rep.min_dz_nm         = min_dz_m / constants::nm_to_m;
  rep.max_dz_nm         = max_dz_m / constants::nm_to_m;
  rep.max_grading_ratio = max_grading_ratio;
  rep.cells_per_layer   = layer_counts;
  for (bool iface : is_interface) {
    if (iface) {
      ++rep.num_interfaces;
    }
  }
  return rep;
}

mesh_1d build_heterojunction_mesh(const device_stack &stack,
                                  const dd_config &cfg) {
  if (stack.layers.empty()) {
    throw std::invalid_argument("device_stack must contain at least one layer");
  }

  // Collect electrically active layers (skipping optical_only layers such as
  // folded charge-generation HILs).
  std::vector<int> active_indices;
  active_indices.reserve(stack.layers.size());
  for (int i = 0; i < static_cast<int>(stack.layers.size()); ++i) {
    if (!stack.layers[static_cast<std::size_t>(i)].optical_only) {
      active_indices.push_back(i);
    }
  }
  if (active_indices.empty()) {
    throw std::invalid_argument(
        "device_stack contains no electrically active layers");
  }

  mesh_1d m{};
  const double h_min_m =
      std::max(cfg.min_mesh_step_nm, 0.05) * constants::nm_to_m;
  const double h_max_m =
      std::max(cfg.max_mesh_step_nm, cfg.min_mesh_step_nm) * constants::nm_to_m;
  const int min_cells      = std::max(cfg.min_cells_per_layer, 4);
  const double max_grading = std::clamp(cfg.max_grading_ratio, 1.1, 2.0);
  const double vt =
      constants::thermal_voltage(std::max(stack.temperature_k, 10.0));

  // Precompute synchronized target step size at each active layer boundary so
  // adjacent layers match across heterointerfaces.
  const std::size_t n_act = active_indices.size();
  std::vector<double> layer_h_edge(n_act, h_min_m);
  for (std::size_t a = 0; a < n_act; ++a) {
    const auto &layer =
        stack.layers[static_cast<std::size_t>(active_indices[a])];
    const double thick_m = layer.thickness_nm * constants::nm_to_m;
    if (thick_m <= 0.0) {
      throw std::invalid_argument("Layer thickness must be strictly positive");
    }
    double h_target = h_min_m;
    if (cfg.mesh_mode == mesh_grading_mode::debye_adaptive) {
      const double eps = std::max(layer.material.relative_permittivity, 1.0) *
                         constants::vacuum_permittivity;
      const double l_debye =
          std::sqrt((eps * vt) / (constants::elementary_charge * 1.0e24));
      h_target = std::clamp(0.25 * l_debye, h_min_m, h_max_m);
    } else if (cfg.mesh_mode == mesh_grading_mode::uniform) {
      h_target = std::min(h_max_m, thick_m / static_cast<double>(min_cells));
    }
    layer_h_edge[a] =
        std::min(h_target, thick_m / static_cast<double>(min_cells));
  }

  std::vector<std::vector<double>> per_layer_widths(n_act);
  if (cfg.mesh_mode == mesh_grading_mode::uniform) {
    // Global cross-layer uniform cell count relaxation so adjacent thin/thick
    // layers strictly obey max_grading across every heterointerface.
    std::vector<int> n_cells(n_act, min_cells);
    std::vector<double> u_w(n_act, h_max_m);
    for (std::size_t a = 0; a < n_act; ++a) {
      const double thick_m =
          stack.layers[static_cast<std::size_t>(active_indices[a])]
              .thickness_nm *
          constants::nm_to_m;
      n_cells[a] = std::clamp(
          static_cast<int>(std::ceil(thick_m / std::max(h_max_m, 1.0e-12))),
          min_cells, k_max_cells_per_layer);
      u_w[a] = thick_m / static_cast<double>(n_cells[a]);
    }
    for (std::size_t pass = 0; pass < 2U * n_act + 4U; ++pass) {
      bool changed = false;
      for (std::size_t a = 0; a + 1U < n_act; ++a) {
        const double thick_l =
            stack.layers[static_cast<std::size_t>(active_indices[a])]
                .thickness_nm *
            constants::nm_to_m;
        const double thick_r =
            stack.layers[static_cast<std::size_t>(active_indices[a + 1U])]
                .thickness_nm *
            constants::nm_to_m;
        if (u_w[a + 1U] > u_w[a] * max_grading &&
            n_cells[a + 1U] < k_max_cells_per_layer) {
          n_cells[a + 1U] = std::clamp(
              static_cast<int>(std::ceil(thick_r / (u_w[a] * max_grading))),
              min_cells, k_max_cells_per_layer);
          u_w[a + 1U] = thick_r / static_cast<double>(n_cells[a + 1U]);
          changed     = true;
        }
        if (u_w[a] > u_w[a + 1U] * max_grading &&
            n_cells[a] < k_max_cells_per_layer) {
          n_cells[a] = std::clamp(
              static_cast<int>(std::ceil(thick_l / (u_w[a + 1U] * max_grading))),
              min_cells, k_max_cells_per_layer);
          u_w[a]  = thick_l / static_cast<double>(n_cells[a]);
          changed = true;
        }
      }
      if (!changed) {
        break;
      }
    }
    for (std::size_t a = 0; a < n_act; ++a) {
      per_layer_widths[a].assign(static_cast<std::size_t>(n_cells[a]), u_w[a]);
    }
  } else {
    std::vector<double> h_if(n_act > 1U ? n_act - 1U : 0U, h_min_m);
    for (std::size_t a = 0; a + 1U < n_act; ++a) {
      h_if[a] = std::min(layer_h_edge[a], layer_h_edge[a + 1U]);
    }

    auto build_one_layer = [&](std::size_t a) -> std::vector<double> {
      const double thick_m =
          stack.layers[static_cast<std::size_t>(active_indices[a])]
              .thickness_nm *
          constants::nm_to_m;
      const double h_left  = (a > 0U) ? h_if[a - 1U] : layer_h_edge[a];
      const double h_right = (a + 1U < n_act) ? h_if[a] : layer_h_edge[a];
      if (cfg.mesh_mode == mesh_grading_mode::geometric_interface ||
          cfg.mesh_mode == mesh_grading_mode::debye_adaptive) {
        return build_geometric_layer_widths(thick_m, h_left, h_right, h_max_m,
                                            max_grading, min_cells);
      }
      return build_tanh_layer_widths(thick_m, h_left, h_right, h_max_m,
                                     max_grading, min_cells);
    };

    for (std::size_t a = 0; a < n_act; ++a) {
      per_layer_widths[a] = build_one_layer(a);
    }

    // Cross-layer interface grading enforcement for asymmetric thin/thick
    // adjacent layers (e.g. 3 nm / 60 nm / 10 nm).
    for (int pass = 0; pass < 16; ++pass) {
      bool changed = false;
      for (std::size_t a = 0; a + 1U < n_act; ++a) {
        const double w_l = per_layer_widths[a].back();
        const double w_r = per_layer_widths[a + 1U].front();
        if (w_r > w_l * max_grading) {
          h_if[a]                  = std::min(h_if[a], w_l * max_grading * 0.999);
          per_layer_widths[a + 1U] = build_one_layer(a + 1U);
          changed                  = true;
        } else if (w_l > w_r * max_grading) {
          h_if[a]             = std::min(h_if[a], w_r * max_grading * 0.999);
          per_layer_widths[a] = build_one_layer(a);
          changed             = true;
        }
      }
      if (!changed) {
        break;
      }
    }
  }

  for (std::size_t a = 0; a < n_act; ++a) {
    const int layer_idx = active_indices[a];
    for (double w : per_layer_widths[a]) {
      m.dz_m.push_back(w);
      m.layer_of_cell.push_back(layer_idx);
    }
  }

  finalize_mesh_geometry(m, stack.layers.size());
  return m;
}

mesh_1d refine_mesh_around_zone(const mesh_1d &base_mesh, double z_center_m,
                                double half_width_m, double target_step_m,
                                double max_grading) {
  if (base_mesh.num_cells() == 0U) {
    throw std::invalid_argument("Cannot refine an empty mesh");
  }
  const double step_m = std::max(target_step_m, 0.05 * constants::nm_to_m);
  const double z_lo   = z_center_m - std::max(half_width_m, 0.0);
  const double z_hi   = z_center_m + std::max(half_width_m, 0.0);
  const double r      = std::clamp(max_grading, 1.1, 1.5);

  // Refine strictly inside overlapping cells by exact sub-division (preserving
  // exact cell faces, zone center, and heterointerface boundaries), then grade
  // immediate neighboring cells outside the zone without shifting zone faces.
  const std::size_t n_base = base_mesh.num_cells();
  std::vector<int> subdiv(n_base, 1);

  for (std::size_t i = 0; i < n_base; ++i) {
    const double cell_l = base_mesh.face_z_m[i];
    const double cell_r = base_mesh.face_z_m[i + 1U];
    const double dz     = base_mesh.dz_m[i];
    const bool overlaps = (cell_r >= z_lo && cell_l <= z_hi);
    if (overlaps && dz > step_m * 1.15) {
      subdiv[i] = std::clamp(static_cast<int>(std::ceil(dz / step_m)), 2, 16);
    }
  }

  // Enforce bounded grading ratio between adjacent base cells by subdividing
  // immediate neighbors rather than shifting cell centers.
  for (int pass = 0; pass < 8; ++pass) {
    bool changed = false;
    for (std::size_t i = 0; i + 1U < n_base; ++i) {
      const double h_l = base_mesh.dz_m[i] / static_cast<double>(subdiv[i]);
      const double h_r =
          base_mesh.dz_m[i + 1U] / static_cast<double>(subdiv[i + 1U]);
      if (h_r > h_l * r && subdiv[i + 1U] < 16) {
        subdiv[i + 1U] = std::clamp(
            static_cast<int>(std::ceil(base_mesh.dz_m[i + 1U] / (h_l * r))), 1,
            16);
        changed = true;
      } else if (h_l > h_r * r && subdiv[i] < 16) {
        subdiv[i] = std::clamp(
            static_cast<int>(std::ceil(base_mesh.dz_m[i] / (h_r * r))), 1, 16);
        changed = true;
      }
    }
    if (!changed) {
      break;
    }
  }

  mesh_1d refined{};
  for (std::size_t i = 0; i < n_base; ++i) {
    const int n_sub     = subdiv[i];
    const double sub_dz = base_mesh.dz_m[i] / static_cast<double>(n_sub);
    const int l_idx     = base_mesh.layer_of_cell[i];
    for (int s = 0; s < n_sub; ++s) {
      refined.dz_m.push_back(sub_dz);
      refined.layer_of_cell.push_back(l_idx);
    }
  }

  finalize_mesh_geometry(refined, base_mesh.layer_starts.size());
  return refined;
}

} // namespace sim::mesh
