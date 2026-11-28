#include "io/materialdb.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <sstream>

#include "base/constants.hpp"

namespace sim {

namespace io {

std::string to_lower_ascii(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return s;
}

std::string trim_ws(const std::string &s) {
  const auto first = s.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) {
    return "";
  }
  const auto last = s.find_last_not_of(" \t\r\n");
  return s.substr(first, last - first + 1U);
}

std::optional<double> try_parse_double(const std::string &s) noexcept {
  char *end      = nullptr;
  const double v = std::strtod(s.c_str(), &end);
  if (end == s.c_str() || !std::isfinite(v)) {
    return std::nullopt;
  }
  return v;
}

std::string normalize_unicode_chem(const std::string &input) {
  std::string out;
  out.reserve(input.size());
  for (std::size_t i = 0; i < input.size();) {
    const auto b0 = static_cast<unsigned char>(input[i]);
    if (b0 == 0xE2U && i + 2U < input.size()) {
      const auto b1 = static_cast<unsigned char>(input[i + 1U]);
      const auto b2 = static_cast<unsigned char>(input[i + 2U]);
      if (b1 == 0x82U && b2 >= 0x80U && b2 <= 0x89U) {
        out.push_back(static_cast<char>('0' + (b2 - 0x80U)));
        i += 3U;
        continue;
      }
      if (b1 == 0x88U && b2 == 0x92U) { // U+2212 minus sign
        out.push_back('-');
        i += 3U;
        continue;
      }
      if (b1 == 0x89U && b2 == 0x88U) { // U+2248 '≈'
        out.push_back('~');
        i += 3U;
        continue;
      }
      if (b1 == 0x80U && (b2 == 0x93U || b2 == 0x94U)) { // en/em dash
        out.push_back('-');
        i += 3U;
        continue;
      }
      if (b1 == 0x84U && b2 == 0xABU) { // U+212B 'Å' Angstrom sign
        out.push_back('A');
        i += 3U;
        continue;
      }
    }
    if (b0 == 0xC2U && i + 1U < input.size()) {
      const auto b1 = static_cast<unsigned char>(input[i + 1U]);
      if (b1 == 0xB1U) { // U+00B1 '±'
        out += "+/-";
        i += 2U;
        continue;
      }
    }
    if (b0 == 0xC3U && i + 1U < input.size() &&
        static_cast<unsigned char>(input[i + 1U]) == 0x85U) { // 'Å'
      out.push_back('A');
      i += 2U;
      continue;
    }
    out.push_back(input[i]);
    ++i;
  }
  return out;
}

layer_role parse_role(const std::string &r) {
  const std::string low = to_lower_ascii(r);
  if (low == "anode") {
    return layer_role::anode;
  }
  if (low == "hil") {
    return layer_role::hil;
  }
  if (low == "htl") {
    return layer_role::htl;
  }
  if (low == "ebl") {
    return layer_role::ebl;
  }
  if (low == "eml" || low == "emitter") {
    return layer_role::eml;
  }
  if (low == "host") {
    return layer_role::host;
  }
  if (low == "hbl") {
    return layer_role::hbl;
  }
  if (low == "etl") {
    return layer_role::etl;
  }
  if (low == "eil") {
    return layer_role::eil;
  }
  if (low == "cathode") {
    return layer_role::cathode;
  }
  return layer_role::unknown;
}

emitter_type parse_emitter_type(const std::string &s) {
  const std::string low = to_lower_ascii(s);
  if (low == "phosphorescence" || low == "phosphorescent" || low == "pholed") {
    return emitter_type::phosphorescence;
  }
  if (low == "fluorescence" || low == "fluorescent") {
    return emitter_type::fluorescence;
  }
  return emitter_type::tadf;
}

std::string role_to_string(layer_role r) {
  switch (r) {
  case layer_role::anode:
    return "anode";
  case layer_role::hil:
    return "hil";
  case layer_role::htl:
    return "htl";
  case layer_role::ebl:
    return "ebl";
  case layer_role::eml:
    return "eml";
  case layer_role::hbl:
    return "hbl";
  case layer_role::etl:
    return "etl";
  case layer_role::eil:
    return "eil";
  case layer_role::cathode:
    return "cathode";
  case layer_role::host:
    return "host";
  default:
    return "unknown";
  }
}

std::string emitter_type_to_string(emitter_type e) {
  switch (e) {
  case emitter_type::fluorescence:
    return "fluorescence";
  case emitter_type::phosphorescence:
    return "phosphorescence";
  default:
    return "tadf";
  }
}

} // namespace io

std::string prior_material_library::normalize_key(const std::string &name) {
  const std::string ascii = io::normalize_unicode_chem(name);
  std::string out;
  out.reserve(ascii.size());
  for (unsigned char c : ascii) {
    if (std::isalnum(c)) {
      out.push_back(static_cast<char>(std::tolower(c)));
    }
  }
  return out;
}

bool prior_material_library::load_from_file(const std::string &json_path,
                                            std::string *err_out) {
  std::ifstream ifs(json_path);
  if (!ifs.is_open()) {
    if (err_out != nullptr) {
      *err_out = "Unable to open prior material file: " + json_path;
    }
    return false;
  }
  std::stringstream ss;
  ss << ifs.rdbuf();
  if (!load_from_json_string(ss.str(), err_out)) {
    return false;
  }

  // Automatically attach sibling optical_dispersion.json when present alongside
  // prior_materials.json (preserving 100% backward compatibility when absent).
  std::error_code ec;
  const std::filesystem::path disp_path =
      std::filesystem::path(json_path).parent_path() / "optical_dispersion.json";
  if (std::filesystem::is_regular_file(disp_path, ec)) {
    (void)load_dispersion_from_file(disp_path.string(), nullptr);
  }
  return true;
}

bool prior_material_library::load_from_json_string(const std::string &json_text,
                                                   std::string *err_out) {
  using json = nlohmann::json;
  try {
    const json doc = json::parse(json_text);
    if (!doc.contains("materials") || !doc["materials"].is_array()) {
      if (err_out != nullptr) {
        *err_out = "Prior library JSON missing 'materials' array";
      }
      return false;
    }
    materials_.clear();
    name_index_.clear();

    auto parse_inline_dispersion =
        [](const json &obj) -> nk_dispersion_table {
      nk_dispersion_table tbl{};
      if (!obj.is_object() || !obj.contains("wavelengths_nm") ||
          !obj.contains("n") || !obj.contains("k")) {
        return tbl;
      }
      if (!obj["wavelengths_nm"].is_array() || !obj["n"].is_array() ||
          !obj["k"].is_array()) {
        return tbl;
      }
      const auto &ws = obj["wavelengths_nm"];
      const auto &ns = obj["n"];
      const auto &ks = obj["k"];
      if (ws.size() < 2U || ns.size() != ws.size() || ks.size() != ws.size()) {
        return tbl;
      }
      tbl.wavelengths_nm.reserve(ws.size());
      tbl.n.reserve(ws.size());
      tbl.k.reserve(ws.size());
      for (std::size_t i = 0; i < ws.size(); ++i) {
        if (!ws[i].is_number() || !ns[i].is_number() || !ks[i].is_number()) {
          return nk_dispersion_table{};
        }
        const double w = ws[i].get<double>();
        if (i > 0U && w <= tbl.wavelengths_nm.back()) {
          return nk_dispersion_table{};
        }
        tbl.wavelengths_nm.push_back(w);
        tbl.n.push_back(std::max(ns[i].get<double>(), 1.0e-4));
        tbl.k.push_back(std::max(ks[i].get<double>(), 0.0));
      }
      return tbl;
    };

    for (const auto &entry : doc["materials"]) {
      material_params mat{};
      mat.name = entry.value("name", "");
      mat.role = io::parse_role(entry.value("role", "unknown"));
      mat.emitter_kind =
          io::parse_emitter_type(entry.value("emitter_type", "tadf"));
      mat.homo_ev          = entry.value("homo_ev", -5.6);
      mat.lumo_ev          = entry.value("lumo_ev", -2.4);
      mat.work_function_ev = entry.value("work_function_ev", 0.0);
      mat.mu_h_m2_vs =
          entry.value("mu_h_cm2_vs", 1.0e-4) * constants::cm2_to_m2;
      mat.mu_e_m2_vs =
          entry.value("mu_e_cm2_vs", 1.0e-4) * constants::cm2_to_m2;
      mat.pf_beta_h             = entry.value("pf_beta_h", 0.0);
      mat.pf_beta_e             = entry.value("pf_beta_e", 0.0);
      mat.relative_permittivity = entry.value("relative_permittivity", 3.2);
      mat.dos_sites_m3          = entry.value("dos_sites_m3", 1.0e27);
      mat.dos_sigma_ev          = entry.value("dos_sigma_ev", 0.08);
      mat.refractive_index_n    = entry.value("refractive_index_n", 1.75);
      mat.extinction_coeff_k    = entry.value("extinction_coeff_k", 0.0);
      if (entry.contains("dispersion_nk")) {
        mat.dispersion_nk = parse_inline_dispersion(entry["dispersion_nk"]);
      }
      mat.dipole_horizontal_ratio =
          entry.value("dipole_horizontal_ratio", 0.67);
      mat.plqy              = entry.value("plqy", 0.80);
      mat.lambda_em_nm      = entry.value("lambda_em_nm", 520.0);
      mat.fwhm_nm           = entry.value("fwhm_nm", 60.0);
      mat.t1_ev             = entry.value("t1_ev", 2.40);
      mat.delta_est_ev      = entry.value("delta_est_ev", 0.05);
      mat.provenance        = "prior_db:" + entry.value("source", "builtin");

      const std::size_t idx = materials_.size();
      materials_.push_back(mat);
      if (!mat.name.empty()) {
        name_index_[normalize_key(mat.name)] = idx;
      }
      if (entry.contains("aliases") && entry["aliases"].is_array()) {
        for (const auto &al : entry["aliases"]) {
          if (al.is_string()) {
            name_index_[normalize_key(al.get<std::string>())] = idx;
          }
        }
      }
    }
    if (!dispersions_.empty()) {
      attach_dispersions_to_materials();
    }
    return true;
  } catch (const std::exception &exc) {
    if (err_out != nullptr) {
      *err_out = exc.what();
    }
    return false;
  }
}

bool prior_material_library::load_dispersion_from_file(
    const std::string &json_path, std::string *err_out) {
  std::ifstream ifs(json_path);
  if (!ifs.is_open()) {
    if (err_out != nullptr) {
      *err_out = "Unable to open optical dispersion file: " + json_path;
    }
    return false;
  }
  std::stringstream ss;
  ss << ifs.rdbuf();
  return load_dispersion_from_json_string(ss.str(), err_out);
}

bool prior_material_library::load_dispersion_from_json_string(
    const std::string &json_text, std::string *err_out) {
  using json = nlohmann::json;
  try {
    const json doc = json::parse(json_text);
    if (!doc.contains("materials") || !doc["materials"].is_array()) {
      if (err_out != nullptr) {
        *err_out = "Optical dispersion JSON missing 'materials' array";
      }
      return false;
    }

    std::vector<double> global_wl;
    if (doc.contains("wavelengths_nm") && doc["wavelengths_nm"].is_array()) {
      global_wl.reserve(doc["wavelengths_nm"].size());
      for (const auto &v : doc["wavelengths_nm"]) {
        if (!v.is_number()) {
          if (err_out != nullptr) {
            *err_out = "Non-numeric entry in dispersion 'wavelengths_nm'";
          }
          return false;
        }
        const double w = v.get<double>();
        if (!global_wl.empty() && w <= global_wl.back()) {
          if (err_out != nullptr) {
            *err_out = "Dispersion 'wavelengths_nm' must be strictly ascending";
          }
          return false;
        }
        global_wl.push_back(w);
      }
    }

    dispersions_.clear();
    dispersion_index_.clear();

    for (const auto &entry : doc["materials"]) {
      if (!entry.is_object()) {
        continue;
      }
      const std::string name = entry.value("name", "");
      if (name.empty() || !entry.contains("n") || !entry["n"].is_array() ||
          !entry.contains("k") || !entry["k"].is_array()) {
        continue;
      }

      std::vector<double> wl = global_wl;
      if (entry.contains("wavelengths_nm") &&
          entry["wavelengths_nm"].is_array()) {
        wl.clear();
        wl.reserve(entry["wavelengths_nm"].size());
        bool valid_wl = true;
        for (const auto &v : entry["wavelengths_nm"]) {
          if (!v.is_number()) {
            valid_wl = false;
            break;
          }
          const double w = v.get<double>();
          if (!wl.empty() && w <= wl.back()) {
            valid_wl = false;
            break;
          }
          wl.push_back(w);
        }
        if (!valid_wl) {
          continue;
        }
      }

      const auto &n_arr = entry["n"];
      const auto &k_arr = entry["k"];
      if (wl.size() < 2U || n_arr.size() != wl.size() ||
          k_arr.size() != wl.size()) {
        continue;
      }

      nk_dispersion_table tbl{};
      tbl.wavelengths_nm = std::move(wl);
      tbl.n.reserve(n_arr.size());
      tbl.k.reserve(k_arr.size());
      bool valid = true;
      for (std::size_t i = 0; i < n_arr.size(); ++i) {
        if (!n_arr[i].is_number() || !k_arr[i].is_number()) {
          valid = false;
          break;
        }
        tbl.n.push_back(std::max(n_arr[i].get<double>(), 1.0e-4));
        tbl.k.push_back(std::max(k_arr[i].get<double>(), 0.0));
      }
      if (!valid) {
        continue;
      }

      const std::size_t idx = dispersions_.size();
      dispersions_.push_back(std::move(tbl));
      dispersion_index_[normalize_key(name)] = idx;
      if (entry.contains("aliases") && entry["aliases"].is_array()) {
        for (const auto &al : entry["aliases"]) {
          if (al.is_string()) {
            dispersion_index_[normalize_key(al.get<std::string>())] = idx;
          }
        }
      }
    }

    attach_dispersions_to_materials();
    return true;
  } catch (const std::exception &exc) {
    if (err_out != nullptr) {
      *err_out = exc.what();
    }
    return false;
  }
}

void prior_material_library::attach_dispersions_to_materials() {
  for (std::size_t i = 0; i < materials_.size(); ++i) {
    auto &mat = materials_[i];
    if (!mat.dispersion_nk.empty()) {
      continue;
    }
    const auto it = dispersion_index_.find(normalize_key(mat.name));
    if (it != dispersion_index_.end()) {
      mat.dispersion_nk = dispersions_[it->second];
      continue;
    }
    for (const auto &kv : name_index_) {
      if (kv.second == i) {
        const auto dit = dispersion_index_.find(kv.first);
        if (dit != dispersion_index_.end()) {
          mat.dispersion_nk = dispersions_[dit->second];
          break;
        }
      }
    }
  }
}

std::optional<material_params>
prior_material_library::lookup(const std::string &raw_name) const {
  const std::string key = normalize_key(raw_name);
  const auto it         = name_index_.find(key);
  if (it == name_index_.end()) {
    return std::nullopt;
  }
  return materials_[it->second];
}

std::optional<nk_dispersion_table>
prior_material_library::lookup_dispersion(const std::string &raw_name) const {
  const std::string key = normalize_key(raw_name);
  const auto it         = dispersion_index_.find(key);
  if (it == dispersion_index_.end()) {
    return std::nullopt;
  }
  return dispersions_[it->second];
}

} // namespace sim
