#pragma once

#include <string>

#include "base/types.hpp"

namespace sim {

// Complete JSON serialization helpers for CLI / Python / Qt6 IPC.
[[nodiscard]] std::string to_json_string(const simulation_result &res,
                                         int indent = 2);
[[nodiscard]] std::string to_json_string(const inversion_result &res,
                                         int indent = 2);
[[nodiscard]] std::string to_json_string(const device_stack &stack,
                                         int indent = 2);

} // namespace sim
