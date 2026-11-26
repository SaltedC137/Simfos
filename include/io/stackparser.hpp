#pragma once

#include <string>
#include <unordered_map>

#include "io/dataprovider.hpp"
#include "io/materialdb.hpp"

namespace sim::io {

// Parses an OLED device stack string into a simulation-ready device_stack
// while preserving chemical ligand groups (Ir(MDQ)2(acac), Ir(ppy)3),
// recognizing electrically doped ETL/HTL layers (Bphen:LiH) and polymer HILs
// (PEDOT:PSS), retaining optical-only HILs, and applying ICT Fermi pinning.
[[nodiscard]] assembled_device_bundle parse_device_stack(
    const std::string &stack_str, const std::string &device_label,
    const prior_material_library &prior_lib,
    const std::unordered_map<std::string, material_params> &lit_materials = {});

} // namespace sim::io
