#pragma once

#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "base/types.hpp"

namespace sim {

// Built-in / file-backed prior material library for electrodes and standard
// transport layers (ITO, Al, HAT-CN, TAPC, NPB, PO-T2T, TPBi, Liq, LiF, etc.).
class prior_material_library {
public:
  prior_material_library() = default;

  bool load_from_file(const std::string &json_path,
                      std::string *err_out = nullptr);
  bool load_from_json_string(const std::string &json_text,
                             std::string *err_out = nullptr);

  [[nodiscard]] std::optional<material_params>
  lookup(const std::string &raw_name) const;

  [[nodiscard]] std::size_t size() const noexcept { return materials_.size(); }

  [[nodiscard]] static std::string normalize_key(const std::string &name);

private:
  std::vector<material_params> materials_;
  std::unordered_map<std::string, std::size_t> name_index_;
};

// Parsed output from a literature record + prior library merge.
struct assembled_device_bundle {
  device_stack stack;
  experimental_target target;
  std::vector<std::string> imputed_fields;
  std::vector<std::string> warnings;
};

// Abstract real-data access interface.
// Allows swapping between JSON exports, SQLite bridge, PostgreSQL, or REST API
// without coupling the physics solvers to any specific storage backend.
class data_provider {
public:
  virtual ~data_provider() = default;

  [[nodiscard]] virtual std::vector<std::string> list_device_labels() const = 0;

  [[nodiscard]] virtual std::optional<assembled_device_bundle>
  load_device(const std::string &device_label) const                   = 0;

  virtual bool save_calibration_result(const std::string &device_label,
                                       const inversion_result &result,
                                       std::string *err_out = nullptr) = 0;
};

// Concrete provider backed by NERRE extraction JSON files (e.g. runs/*.json or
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

  // Helper: parses an OLED stack string such as
  // "ITO/HAT-CN (10 nm)/TAPC (30 nm)/DEX:PO-T2T (20 nm)/PO-T2T (45 nm)/Liq (2
  // nm)/Al (120 nm)" into a simulation-ready device_stack.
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

// JSON serialization helpers for CLI / Python / Qt6 IPC.
[[nodiscard]] std::string to_json_string(const simulation_result &res,
                                         int indent = 2);
[[nodiscard]] std::string to_json_string(const inversion_result &res,
                                         int indent = 2);
[[nodiscard]] std::string to_json_string(const device_stack &stack,
                                         int indent = 2);

} // namespace sim
