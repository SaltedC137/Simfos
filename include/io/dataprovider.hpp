#pragma once

#include <optional>
#include <string>
#include <vector>

#include "base/types.hpp"

namespace sim {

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

} // namespace sim
