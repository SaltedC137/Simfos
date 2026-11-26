#pragma once

#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "io/dataprovider.hpp"
#include "io/materialdb.hpp"

namespace sim {

// Concrete data_provider backed by NERRE extraction JSON files (runs/*.json or
// exports/*.json) combined with a prior_material_library.
class json_literature_provider final : public data_provider {
public:
  json_literature_provider(std::string literature_json_path,
                           prior_material_library prior_lib,
                           std::string calibration_output_dir = "");

  [[nodiscard]] std::vector<std::string> list_device_labels() const override;

  [[nodiscard]] std::optional<assembled_device_bundle>
  load_device(const std::string &device_label) const override;

  bool save_calibration_result(const std::string &device_label,
                               const inversion_result &result,
                               std::string *err_out = nullptr) override;

  [[nodiscard]] static assembled_device_bundle parse_stack_string(
      const std::string &stack_str, const std::string &device_label,
      const prior_material_library &prior_lib,
      const std::unordered_map<std::string, material_params> &lit_materials =
          {});

private:
  std::string literature_json_path_;
  prior_material_library prior_lib_;
  std::string calibration_output_dir_;
};

} // namespace sim
