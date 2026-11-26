#include "mesh/mesh1d.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "base/constants.hpp"
#include "utils/check.hpp"

namespace sim::mesh {
namespace {

// Builds symmetric geometric-graded cell widths inside a single layer of length
// thick_m (DEVSIM / SIMsalabim style): starts at h_edge on both ends and grows
// by factor <= max_grading toward layer center up to h_bulk.
std::vector<double> build_geometric_layer_widths(double thick_m, double h_edge,
                                                 double h_bulk,
                                                 double max_grading,
                                                 int min_cells) {
  const double half_l = 0.5 * thick_m;
  const double r      = std::clamp(max_grading, 1.05, 1.5);
  const double h0     = std::clamp(h_edge, 1.0e-11, half_l);
  const double hmax   = std::max(h0, h_bulk);

  std::vector<double> half_widths;
  double acc = 0.0;
  double h   = h0;
  while (acc + h < half_l && static_cast<int>(half_widths.size()) < 100) {
    half_widths.push_back(h);
    acc += h;
    h = std::min(hmax, h * r);
  }
  const double rem = half_l - acc;
  if (half_widths.empty()) {
    half_widths.push_back(rem);
  } else if (rem > 0.65 * half_widths.back()) {
    half_widths.push_back(rem);
  } else {
    // Distribute the small remainder smoothly across the last two cells.
    if (half_widths.size() >= 2) {
      half_widths.back() += 0.6 * rem;
      half_widths[half_widths.size() - 2] += 0.4 * rem;
    } else {
      half_widths.back() += rem;
    }
  }

  // Mirror to both interfaces so left & right boundaries share identical
  // refinement.
  std::vector<double> widths;
  widths.reserve(half_widths.size() * 2);
  for (double w : half_widths) {
    widths.push_back(w);
  }
  for (auto it = half_widths.rbegin(); it != half_widths.rend(); ++it) {
    widths.push_back(*it);
  }

  // Enforce min_cells if geometric series produced fewer cells on thin layers.
  if (static_cast<int>(widths.size()) < min_cells) {
    widths.assign(static_cast<std::size_t>(min_cells),
                  thick_m / static_cast<double>(min_cells));
  }

  // Exact thickness renormalization to eliminate floating-point drift.
  double sum = 0.0;
  for (double w : widths) {
    sum += w;
  }
  const double scale = thick_m / sum;
  for (double &w : widths) {
    w *= scale;
  }
  return widths;
}

// Recomputes derived mesh quantities (centers, edges, interfaces, quality
// stats).
void finalize_mesh_geometry(mesh_1d &m, std::size_t num_layers) {
  const std::size_t n = m.dz_m.size();
  CHECK_GT(n, 0U) << "Mesh must contain at least one control volume";
  CHECK_EQ(m.layer_of_cell.size(), n) << "layer_of_cell size mismatch";

  m.face_z_m.resize(n + 1);
  m.z_m.resize(n);
  m.face_z_m[0] = 0.0;
  m.min_dz_m    = std::numeric_limits<double>::infinity();
  m.max_dz_m    = 0.0;

  for (std::size_t i = 0; i < n; ++i) {
    CHECK_GT(m.dz_m[i], 0.0) << "Non-positive cell width at cell " << i;
    m.face_z_m[i + 1] = m.face_z_m[i] + m.dz_m[i];
    m.z_m[i]          = 0.5 * (m.face_z_m[i] + m.face_z_m[i + 1]);
    m.min_dz_m        = std::min(m.min_dz_m, m.dz_m[i]);
    m.max_dz_m        = std::max(m.max_dz_m, m.dz_m[i]);
  }
  m.total_length_m = m.face_z_m[n];

  m.edge_dist_m.resize(n > 1 ? n - 1 : 0);
  m.is_interface.resize(n > 1 ? n - 1 : 0);
  m.max_grading_ratio = 1.0;
  for (std::size_t i = 0; i + 1 < n; ++i) {
    m.edge_dist_m[i]  = m.z_m[i + 1] - m.z_m[i];
    m.is_interface[i] = (m.layer_of_cell[i] != m.layer_of_cell[i + 1]);
    const double gr =
        std::max(m.dz_m[i + 1] / m.dz_m[i], m.dz_m[i] / m.dz_m[i + 1]);
    m.max_grading_ratio = std::max(m.max_grading_ratio, gr);
  }

  m.layer_starts.assign(num_layers, 0);
  m.layer_counts.assign(num_layers, 0);
  for (std::size_t i = 0; i < n; ++i) {
    const auto l = static_cast<std::size_t>(m.layer_of_cell[i]);
    if (l < num_layers) {
      if (m.layer_counts[l] == 0) {
        m.layer_starts[l] = i;
      }
      ++m.layer_counts[l];
    }
  }
}

// Smooths cell widths inside each layer independently so adjacent-cell grading
// ratio stays bounded while keeping every heterointerface face exact.
void smooth_layer_widths(std::vector<double> &widths, double target_length_m,
                         double max_grading) {
  const double r = std::clamp(max_grading, 1.05, 2.0);
  for (int pass = 0; pass < 8; ++pass) {
    bool changed = false;
    for (std::size_t i = 0; i + 1 < widths.size(); ++i) {
      if (widths[i + 1] > widths[i] * r) {
        widths[i + 1] = widths[i] * r;
        changed       = true;
      }
    }
    for (std::size_t i = widths.size() - 1; i > 0; --i) {
      if (widths[i - 1] > widths[i] * r) {
        widths[i - 1] = widths[i] * r;
        changed       = true;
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
  const double scale = target_length_m / sum;
  for (double &w : widths) {
    w *= scale;
  }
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
    return z_m.size() - 1;
  }
  const auto it = std::upper_bound(face_z_m.begin(), face_z_m.end(), z_pos_m);
  if (it == face_z_m.begin()) {
    return 0;
  }
  const auto idx =
      static_cast<std::size_t>(std::distance(face_z_m.begin(), it) - 1);
  return std::min(idx, z_m.size() - 1);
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

  mesh_1d m{};
  const double h_min_m =
      std::max(cfg.min_mesh_step_nm, 0.05) * constants::nm_to_m;
  const double h_max_m =
      std::max(cfg.max_mesh_step_nm, cfg.min_mesh_step_nm) * constants::nm_to_m;
  const int min_cells      = std::max(cfg.min_cells_per_layer, 4);
  const double max_grading = std::clamp(cfg.max_grading_ratio, 1.1, 2.0);
  const double vt =
      constants::thermal_voltage(std::max(stack.temperature_k, 10.0));

  for (int layer_idx = 0; layer_idx < static_cast<int>(stack.layers.size());
       ++layer_idx) {
    const auto &layer    = stack.layers[static_cast<std::size_t>(layer_idx)];
    const double thick_m = layer.thickness_nm * constants::nm_to_m;
    if (thick_m <= 0.0) {
      throw std::invalid_argument("Layer thickness must be strictly positive");
    }

    std::vector<double> layer_widths;

    if (cfg.mesh_mode == mesh_grading_mode::uniform) {
      const int n_cells = std::clamp(
          static_cast<int>(std::ceil(thick_m / h_max_m)), min_cells, 200);
      layer_widths.assign(static_cast<std::size_t>(n_cells),
                          thick_m / static_cast<double>(n_cells));
    } else if (cfg.mesh_mode == mesh_grading_mode::geometric_interface) {
      layer_widths = build_geometric_layer_widths(thick_m, h_min_m, h_max_m,
                                                  max_grading, min_cells);
    } else if (cfg.mesh_mode == mesh_grading_mode::debye_adaptive) {
      // Debye screening length at typical organic injection density N_ref =
      // 1e24 m^-3.
      const double eps = std::max(layer.material.relative_permittivity, 1.0) *
                         constants::vacuum_permittivity;
      const double l_debye =
          std::sqrt((eps * vt) / (constants::elementary_charge * 1.0e24));
      const double h_edge = std::clamp(0.25 * l_debye, h_min_m, h_max_m);
      layer_widths = build_geometric_layer_widths(thick_m, h_edge, h_max_m,
                                                  max_grading, min_cells);
    } else {
      // Default: tanh_interface smooth clustering with grading-ratio smoothing.
      const double h_avg = 0.5 * (h_min_m + h_max_m);
      int n_cells =
          std::max(min_cells, static_cast<int>(std::ceil(thick_m / h_avg)));
      n_cells                = std::min(n_cells, 200);

      const double uniform_h = thick_m / static_cast<double>(n_cells);
      double alpha           = 0.0;
      if (uniform_h > h_min_m * 1.15) {
        const double ratio = std::clamp(uniform_h / h_min_m, 1.0, 12.0);
        alpha              = std::clamp(std::acosh(ratio) * 0.9, 0.2, 2.8);
      }
      const double tanh_alpha = (alpha > 1.0e-6) ? std::tanh(alpha) : 1.0;

      layer_widths.reserve(static_cast<std::size_t>(n_cells));
      double prev_xi = 0.0;
      for (int k = 1; k <= n_cells; ++k) {
        double xi = static_cast<double>(k) / static_cast<double>(n_cells);
        if (alpha > 1.0e-6) {
          const double s = -1.0 + 2.0 * xi;
          xi             = 0.5 * (1.0 + std::tanh(alpha * s) / tanh_alpha);
        }
        if (k == n_cells) {
          xi = 1.0;
        }
        layer_widths.push_back((xi - prev_xi) * thick_m);
        prev_xi = xi;
      }
      smooth_layer_widths(layer_widths, thick_m, max_grading);
    }

    for (double w : layer_widths) {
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
  CHECK_GT(base_mesh.num_cells(), 0U) << "Cannot refine an empty mesh";
  const double step_m = std::max(target_step_m, 0.05 * constants::nm_to_m);
  const double z_lo   = z_center_m - std::max(half_width_m, 0.0);
  const double z_hi   = z_center_m + std::max(half_width_m, 0.0);

  mesh_1d refined{};
  for (std::size_t i = 0; i < base_mesh.num_cells(); ++i) {
    const double cell_l = base_mesh.face_z_m[i];
    const double cell_r = base_mesh.face_z_m[i + 1];
    const double dz     = base_mesh.dz_m[i];
    const int l_idx     = base_mesh.layer_of_cell[i];

    const bool overlaps = (cell_r >= z_lo && cell_l <= z_hi);
    if (overlaps && dz > step_m * 1.35) {
      const int n_sub =
          std::clamp(static_cast<int>(std::ceil(dz / step_m)), 2, 16);
      const double sub_dz = dz / static_cast<double>(n_sub);
      for (int s = 0; s < n_sub; ++s) {
        refined.dz_m.push_back(sub_dz);
        refined.layer_of_cell.push_back(l_idx);
      }
    } else {
      refined.dz_m.push_back(dz);
      refined.layer_of_cell.push_back(l_idx);
    }
  }

  // Smooth grading inside each layer independently while preserving interfaces.
  const std::size_t n_layers = base_mesh.layer_starts.size();
  std::size_t cursor         = 0;
  for (std::size_t l = 0; l < n_layers; ++l) {
    std::vector<double> lw;
    double l_sum = 0.0;
    while (cursor < refined.dz_m.size() &&
           static_cast<std::size_t>(refined.layer_of_cell[cursor]) == l) {
      lw.push_back(refined.dz_m[cursor]);
      l_sum += refined.dz_m[cursor];
      ++cursor;
    }
    if (lw.size() >= 2) {
      smooth_layer_widths(lw, l_sum, max_grading);
      const std::size_t start = cursor - lw.size();
      for (std::size_t k = 0; k < lw.size(); ++k) {
        refined.dz_m[start + k] = lw[k];
      }
    }
  }

  finalize_mesh_geometry(refined, n_layers);
  return refined;
}

} // namespace sim::mesh
