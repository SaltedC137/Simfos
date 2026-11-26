#pragma once

#include <cstddef>
#include <utility>
#include <vector>

#include "base/types.hpp"

namespace sim::mesh {

struct mesh_quality_report {
  std::size_t num_cells      = 0;
  std::size_t num_interfaces = 0;
  double total_length_nm     = 0.0;
  double min_dz_nm           = 0.0;
  double max_dz_nm           = 0.0;
  double max_grading_ratio   = 1.0;
  std::vector<std::size_t> cells_per_layer;
};

// 1D boundary-conforming cell-centered FVM / Voronoi mesh aligned strictly with
// heterointerfaces. Supports uniform, tanh clustering, DEVSIM-style geometric
// grading, and Debye-length adaptive interface refinement with Selberherr
// grading-ratio smoothing (h_{i+1}/h_i <= r_max).
struct mesh_1d {
  std::vector<double> z_m;               // Cell centers [m]
  std::vector<double> dz_m;              // Control-volume widths [m]
  std::vector<double> face_z_m;          // N+1 face positions [m]
  std::vector<double> edge_dist_m;       // N-1 center-to-center distances [m]
  std::vector<int> layer_of_cell;        // Owning material layer index
  std::vector<bool> is_interface;        // N-1 heterointerface flags
  std::vector<std::size_t> layer_starts; // Start cell index per layer
  std::vector<std::size_t> layer_counts; // Number of cells per layer
  double total_length_m    = 0.0;
  double min_dz_m          = 0.0;
  double max_dz_m          = 0.0;
  double max_grading_ratio = 1.0;

  [[nodiscard]] std::size_t num_cells() const noexcept { return z_m.size(); }

  [[nodiscard]] double aspect_ratio() const noexcept {
    return (min_dz_m > 0.0) ? (max_dz_m / min_dz_m) : 1.0;
  }

  [[nodiscard]] std::size_t locate_cell(double z_pos_m) const noexcept;

  [[nodiscard]] std::pair<std::size_t, std::size_t>
  layer_cell_range(std::size_t layer_idx) const;

  [[nodiscard]] std::vector<double> export_vtk_z_nm() const;

  [[nodiscard]] mesh_quality_report inspect_quality() const;
};

[[nodiscard]] mesh_1d build_heterojunction_mesh(const device_stack &stack,
                                                const dd_config &cfg);

// Adaptively refines an existing 1D mesh around a target spatial zone (e.g.,
// around the peak electrical recombination zone R(z) inside the EML) while
// preserving every heterointerface face position and smooth grading.
[[nodiscard]] mesh_1d refine_mesh_around_zone(const mesh_1d &base_mesh,
                                              double z_center_m,
                                              double half_width_m,
                                              double target_step_m,
                                              double max_grading = 1.35);

} // namespace sim::mesh
