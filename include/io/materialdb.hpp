#pragma once

#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "base/types.hpp"

namespace sim {

namespace io {

[[nodiscard]] std::string to_lower_ascii(std::string s);
[[nodiscard]] std::string trim_ws(const std::string &s);
[[nodiscard]] std::string normalize_unicode_chem(const std::string &input);
[[nodiscard]] std::optional<double>
try_parse_double(const std::string &s) noexcept;
[[nodiscard]] layer_role parse_role(const std::string &r);
[[nodiscard]] emitter_type parse_emitter_type(const std::string &s);
[[nodiscard]] std::string role_to_string(layer_role r);
[[nodiscard]] std::string emitter_type_to_string(emitter_type e);

} // namespace io

// Curated file-backed prior material library for electrodes, charge-generation
// modifiers, and standard OLED transport/emitter layers.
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

} // namespace sim
