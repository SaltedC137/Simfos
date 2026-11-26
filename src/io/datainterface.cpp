#include "io/datainterface.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <optional>
#include <regex>
#include <sstream>

#include "base/constants.hpp"
#include "utils/log.hpp"

namespace sim {
namespace {

using json = nlohmann::json;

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

// Normalizes UTF-8 chemical subscripts (U+2080..U+2089 -> '0'..'9') and
// typographical minus / approximation signs into clean ASCII.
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
      if (b1 == 0x89U && b2 == 0x88U) { // U+2248 almost equal '≈'
        out.push_back('~');
        i += 3U;
        continue;
      }
      if (b1 == 0x80U && (b2 == 0x93U || b2 == 0x94U)) { // en/em dash
        out.push_back('-');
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
      if (b1 == 0xC5U) {
        out.push_back('A');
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
  if (low == "eml" || low == "emitter" || low == "host") {
    return layer_role::eml;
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

// Parses numeric JSON values OR strings such as "≈0.01", "~0.05", "<0.02",
// "36±3", "2.5-3.5" (returns midpoint for ranges, central value for ±) (P0-11).
std::optional<double> parse_numeric_value(const json &val) {
  if (val.is_number()) {
    const double v = val.get<double>();
    return std::isfinite(v) ? std::optional<double>(v) : std::nullopt;
  }
  if (!val.is_string()) {
    return std::nullopt;
  }
  const std::string norm =
      normalize_unicode_chem(trim_ws(val.get<std::string>()));
  if (norm.empty()) {
    return std::nullopt;
  }
  // Check for "a +/- b" uncertainty -> extract central value a.
  const auto pm_pos = norm.find("+/-");
  if (pm_pos != std::string::npos) {
    const std::string head = trim_ws(norm.substr(0, pm_pos));
    static const std::regex k_num_re(R"([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)");
    std::smatch m;
    if (std::regex_search(head, m, k_num_re)) {
      try {
        return std::stod(m[0].str());
      } catch (...) {
        return std::nullopt;
      }
    }
  }
  // Check for positive range "a - b" (e.g. "2.5-3.5") -> midpoint.
  static const std::regex k_range_re(
      R"(^\s*[~<>=\s]*(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s*$)");
  std::smatch rm;
  if (std::regex_match(norm, rm, k_range_re)) {
    try {
      return 0.5 * (std::stod(rm[1].str()) + std::stod(rm[2].str()));
    } catch (...) {
      return std::nullopt;
    }
  }
  static const std::regex k_num_re(R"([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)");
  std::smatch m;
  if (std::regex_search(norm, m, k_num_re)) {
    try {
      return std::stod(m[0].str());
    } catch (...) {
      return std::nullopt;
    }
  }
  return std::nullopt;
}

struct parsed_obs {
  double value = 0.0;
  std::string unit;
  std::string conditions;
};

// Picks preferred experimental observation from an OLED observation array.
// Correctly recognizes "calculated from UPS" / "CV" / "PESA" as experimental
// while deprioritizing DFT / B3LYP / theoretical computations (P0-11, P1-9).
std::optional<parsed_obs> pick_preferred_observation(const json &obs_array) {
  if (!obs_array.is_array() || obs_array.empty()) {
    return std::nullopt;
  }
  std::optional<parsed_obs> fallback;
  for (const auto &item : obs_array) {
    if (!item.is_object() || !item.contains("value")) {
      continue;
    }
    const auto num = parse_numeric_value(item["value"]);
    if (!num.has_value()) {
      continue;
    }
    parsed_obs obs{*num, item.value("unit", ""), item.value("conditions", "")};
    if (!fallback.has_value()) {
      fallback = obs;
    }
    const std::string low = to_lower_ascii(obs.conditions);
    const bool is_exp_method =
        (low.find("ups") != std::string::npos ||
         low.find("pesa") != std::string::npos ||
         low.find("cv") != std::string::npos ||
         low.find("cyclic voltammetry") != std::string::npos ||
         low.find("table") != std::string::npos ||
         low.find("measured") != std::string::npos ||
         low.find("experiment") != std::string::npos);
    const bool is_dft =
        !is_exp_method && (low.find("dft") != std::string::npos ||
                           low.find("b3lyp") != std::string::npos ||
                           low.find("pbe0") != std::string::npos ||
                           low.find("gaussian") != std::string::npos ||
                           low.find("theoretical") != std::string::npos ||
                           low.find("ab initio") != std::string::npos);
    if (!is_dft) {
      return obs;
    }
  }
  return fallback;
}

double normalize_energy_ev(const parsed_obs &obs) noexcept {
  const std::string u = to_lower_ascii(obs.unit);
  if (u.find("mev") != std::string::npos) {
    return obs.value * 1.0e-3;
  }
  return obs.value;
}

double normalize_mobility_m2_vs(const parsed_obs &obs) noexcept {
  const std::string u = to_lower_ascii(obs.unit);
  if (u.find("m2") != std::string::npos || u.find("m^2") != std::string::npos) {
    if (u.find("cm") == std::string::npos) {
      return obs.value; // Already SI m^2/(V*s)
    }
  }
  return obs.value * constants::cm2_to_m2;
}

double normalize_wavelength_nm(const parsed_obs &obs) noexcept {
  const std::string u = to_lower_ascii(obs.unit);
  if (u.find("um") != std::string::npos || u.find("µm") != std::string::npos) {
    return obs.value * 1000.0;
  }
  return obs.value;
}

// Splits stack string by '/' ONLY outside parentheses (P2).
std::vector<std::string> split_stack_tokens(const std::string &stack_str) {
  std::vector<std::string> tokens;
  std::string current;
  int depth = 0;
  for (char c : stack_str) {
    if (c == '(' || c == '[') {
      ++depth;
      current.push_back(c);
    } else if (c == ')' || c == ']') {
      if (depth > 0) {
        --depth;
      }
      current.push_back(c);
    } else if (c == '/' && depth == 0) {
      const std::string t = trim_ws(current);
      if (!t.empty()) {
        tokens.push_back(t);
      }
      current.clear();
    } else {
      current.push_back(c);
    }
  }
  const std::string tail = trim_ws(current);
  if (!tail.empty()) {
    tokens.push_back(tail);
  }
  return tokens;
}

// Strips ONLY modifier parentheses (thickness nm/A, wt%, vol%, ratios 1:1, or
// trailing labels), strictly preserving chemical ligand groups such as
// Ir(MDQ)2(acac) and Ir(ppy)3 (P0-9)!
std::string strip_modifier_parens(const std::string &raw, double &wt_pct_out) {
  static const std::regex k_wt_re(R"(([\d\.]+)\s*wt\s*%)", std::regex::icase);
  std::smatch wm;
  if (std::regex_search(raw, wm, k_wt_re)) {
    try {
      wt_pct_out = std::stod(wm[1].str());
    } catch (...) {
    }
  }

  std::string out;
  out.reserve(raw.size());
  for (std::size_t i = 0; i < raw.size();) {
    if (raw[i] == '(') {
      const auto close = raw.find(')', i + 1U);
      if (close != std::string::npos) {
        const std::string inner = raw.substr(i + 1U, close - i - 1U);
        const std::string low   = to_lower_ascii(inner);
        const bool is_modifier =
            (low.find("nm") != std::string::npos ||
             low.find("wt%") != std::string::npos ||
             low.find("wt %") != std::string::npos ||
             low.find("vol%") != std::string::npos ||
             low.find('%') != std::string::npos ||
             low.find(':') != std::string::npos ||
             low.find("ratio") != std::string::npos ||
             low.find("angstrom") != std::string::npos ||
             low.find("x=") != std::string::npos ||
             std::regex_search(low,
                               std::regex(R"(^\s*[\d\.]+\s*(a|nm|um)?\s*$)")));
        if (is_modifier) {
          i = close + 1U;
          continue;
        }
      }
    }
    out.push_back(raw[i]);
    ++i;
  }
  return trim_ws(out);
}

// Extracts thickness in nm (handling nm and Angstrom units).
std::optional<double> parse_thickness_nm(const std::string &raw) {
  static const std::regex k_nm_re(R"(([\d\.]+)\s*nm)", std::regex::icase);
  std::smatch m;
  if (std::regex_search(raw, m, k_nm_re)) {
    try {
      return std::stod(m[1].str());
    } catch (...) {
    }
  }
  static const std::regex k_ang_re(R"(([\d\.]+)\s*(?:A|angstrom)\b)");
  if (std::regex_search(raw, m, k_ang_re)) {
    try {
      return std::stod(m[1].str()) * 0.1;
    } catch (...) {
    }
  }
  return std::nullopt;
}

// Strips leading concentration prefix like "0.1wt% LiH" -> ("LiH", 0.1).
std::string strip_leading_conc_prefix(const std::string &comp,
                                      double &wt_pct_out) {
  static const std::regex k_prefix_re(
      R"(^\s*([\d\.]+)\s*(?:wt|vol|mol)?\s*%\s*(.+)$)", std::regex::icase);
  std::smatch m;
  if (std::regex_match(comp, m, k_prefix_re)) {
    try {
      wt_pct_out = std::stod(m[1].str());
    } catch (...) {
    }
    return trim_ws(m[2].str());
  }
  return trim_ws(comp);
}

bool is_n_dopant_name(const std::string &low_norm) {
  return low_norm == "lih" || low_norm == "liq" || low_norm == "lif" ||
         low_norm == "cs2co3" || low_norm == "csf" || low_norm == "cs" ||
         low_norm == "li" || low_norm == "csn3" || low_norm == "ndn1";
}

bool is_p_dopant_name(const std::string &low_norm) {
  return low_norm == "moo3" || low_norm == "moox" || low_norm == "f4tcnq" ||
         low_norm == "hatcn" || low_norm == "wo3" || low_norm == "reo3" ||
         low_norm == "ndp9";
}

// Explicit optional-field overlay so struct defaults (520 nm, 0.05 eV) NEVER
// masquerade as literature observations (P0-11).
struct lit_material_overlay {
  std::string sample_id;
  std::string sample_name;
  std::optional<double> homo_ev;
  std::optional<double> lumo_ev;
  std::optional<double> t1_ev;
  std::optional<double> delta_est_ev;
  std::optional<double> lambda_em_nm;
  std::optional<double> fwhm_nm;
  std::optional<double> plqy;
  std::optional<double> mu_e_m2_vs;
  std::optional<double> mu_h_m2_vs;
};

void apply_lit_overlay(const lit_material_overlay &ov, material_params &mat) {
  bool any = false;
  if (ov.homo_ev.has_value()) {
    mat.homo_ev = *ov.homo_ev;
    any         = true;
  }
  if (ov.lumo_ev.has_value()) {
    mat.lumo_ev = *ov.lumo_ev;
    any         = true;
  }
  if (ov.t1_ev.has_value()) {
    mat.t1_ev = *ov.t1_ev;
    any       = true;
  }
  if (ov.delta_est_ev.has_value()) {
    mat.delta_est_ev = *ov.delta_est_ev;
    any              = true;
  }
  if (ov.lambda_em_nm.has_value()) {
    mat.lambda_em_nm = *ov.lambda_em_nm;
    any              = true;
  }
  if (ov.fwhm_nm.has_value()) {
    mat.fwhm_nm = *ov.fwhm_nm;
    any         = true;
  }
  if (ov.plqy.has_value()) {
    mat.plqy = *ov.plqy;
    any      = true;
  }
  if (ov.mu_e_m2_vs.has_value()) {
    mat.mu_e_m2_vs = *ov.mu_e_m2_vs;
    any            = true;
  }
  if (ov.mu_h_m2_vs.has_value()) {
    mat.mu_h_m2_vs = *ov.mu_h_m2_vs;
    any            = true;
  }
  if (any && mat.provenance.find("literature") == std::string::npos) {
    mat.provenance = "literature+" + mat.provenance;
  }
}

std::string sanitize_filename(const std::string &label) {
  std::string safe;
  safe.reserve(label.size());
  for (unsigned char c : label) {
    if (std::isalnum(c) || c == '.' || c == '_' || c == '-') {
      safe.push_back(static_cast<char>(c));
    } else {
      safe.push_back('_');
    }
  }
  while (!safe.empty() && safe.front() == '.') {
    safe.erase(safe.begin());
  }
  return safe.empty() ? "device" : safe;
}

} // namespace

std::string prior_material_library::normalize_key(const std::string &name) {
  const std::string ascii = normalize_unicode_chem(name);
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
  return load_from_json_string(ss.str(), err_out);
}

bool prior_material_library::load_from_json_string(const std::string &json_text,
                                                   std::string *err_out) {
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

    for (const auto &entry : doc["materials"]) {
      material_params mat{};
      mat.name = entry.value("name", "");
      mat.role = parse_role(entry.value("role", "unknown"));
      mat.emitter_kind =
          parse_emitter_type(entry.value("emitter_type", "tadf"));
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
    return true;
  } catch (const std::exception &exc) {
    if (err_out != nullptr) {
      *err_out = exc.what();
    }
    return false;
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

json_literature_provider::json_literature_provider(
    std::string literature_json_path, prior_material_library prior_lib,
    std::string calibration_output_dir)
    : literature_json_path_(std::move(literature_json_path)),
      prior_lib_(std::move(prior_lib)),
      calibration_output_dir_(std::move(calibration_output_dir)) {}

std::vector<std::string> json_literature_provider::list_device_labels() const {
  std::vector<std::string> labels;
  std::ifstream ifs(literature_json_path_);
  if (!ifs.is_open()) {
    return labels;
  }
  try {
    const json doc  = json::parse(ifs);
    const json data = doc.contains("data") ? doc["data"] : doc;
    if (data.contains("devices") && data["devices"].is_array()) {
      for (const auto &d : data["devices"]) {
        if (d.contains("label") && d["label"].is_string()) {
          labels.push_back(d["label"].get<std::string>());
        }
      }
    }
  } catch (const std::exception &exc) {
    LOG(WARNING) << "Failed to parse device labels from "
                 << literature_json_path_ << ": " << exc.what();
  }
  return labels;
}

assembled_device_bundle json_literature_provider::parse_stack_string(
    const std::string &stack_str, const std::string &device_label,
    const prior_material_library &prior_lib,
    const std::unordered_map<std::string, material_params> &lit_materials) {
  assembled_device_bundle bundle{};
  bundle.stack.name                     = device_label;
  bundle.target.device_label            = device_label;

  const std::string norm_stack          = normalize_unicode_chem(stack_str);
  const std::vector<std::string> tokens = split_stack_tokens(norm_stack);
  bool has_eil_modifier                 = false;

  auto find_mat =
      [&](const std::string &name) -> std::optional<material_params> {
    const std::string norm = prior_material_library::normalize_key(name);
    for (const auto &kv : lit_materials) {
      if (prior_material_library::normalize_key(kv.first) == norm) {
        return kv.second;
      }
    }
    return prior_lib.lookup(name);
  };

  for (std::size_t idx = 0; idx < tokens.size(); ++idx) {
    const std::string &raw     = tokens[idx];
    const auto thick_opt       = parse_thickness_nm(raw);
    const double thick_nm      = thick_opt.value_or(20.0);
    double wt_pct              = 0.0;
    const std::string mat_name = strip_modifier_parens(raw, wt_pct);
    const std::string low_name = to_lower_ascii(mat_name);
    const std::string norm_key =
        prior_material_library::normalize_key(mat_name);

    // 1. Anode detection (uses work_function_ev when set in prior_lib).
    if (idx == 0U &&
        (low_name == "ito" || low_name.find("ito") != std::string::npos)) {
      if (auto p = prior_lib.lookup("ITO")) {
        bundle.stack.anode_work_func_ev =
            (p->work_function_ev != 0.0) ? p->work_function_ev : p->homo_ev;
        bundle.stack.anode_n = p->refractive_index_n;
        bundle.stack.anode_k = p->extinction_coeff_k;
      }
      if (thick_opt.has_value()) {
        bundle.stack.anode_thickness_nm = *thick_opt;
      }
      continue;
    }

    // 2. Cathode detection (Al / Ag / Au).
    if (idx + 1U == tokens.size() &&
        (low_name == "al" || low_name == "ag" || low_name == "au")) {
      if (auto p = prior_lib.lookup(mat_name)) {
        if (!has_eil_modifier) {
          bundle.stack.cathode_work_func_ev =
              (p->work_function_ev != 0.0) ? p->work_function_ev : p->homo_ev;
        }
        bundle.stack.cathode_n = p->refractive_index_n;
        bundle.stack.cathode_k = p->extinction_coeff_k;
      }
      if (thick_opt.has_value()) {
        bundle.stack.cathode_thickness_nm = *thick_opt;
      }
      continue;
    }

    // 3. Ultrathin tunneling EIL (Liq / LiF <= 3.5 nm): fold electrically into
    //    cathode effective work function (negligible optical path <= 2 nm).
    if ((norm_key == "liq" || norm_key == "lif" || norm_key == "cs2co3") &&
        thick_nm <= 3.5) {
      double wf = -2.90;
      if (auto p = prior_lib.lookup(mat_name)) {
        if (p->work_function_ev != 0.0) {
          wf = p->work_function_ev;
        }
      }
      bundle.stack.cathode_work_func_ev = wf;
      has_eil_modifier                  = true;
      bundle.warnings.push_back("Folded ultrathin EIL '" + mat_name + "' (" +
                                std::to_string(thick_nm) +
                                " nm) into cathode effective work function (" +
                                std::to_string(wf) + " eV)");
      continue;
    }

    // 4. Charge-generation HIL (HAT-CN, MoO3): fold electrically into anode
    //    work function, BUT keep as optical_only layer in TMM so 10 nm high-n
    //    optical cavity thickness is preserved (P1-9)!
    if (norm_key == "hatcn" || norm_key == "moo3" || norm_key == "moox") {
      auto p    = prior_lib.lookup(mat_name);
      double wf = (norm_key == "hatcn") ? -5.35 : -5.50;
      if (p.has_value() && p->work_function_ev != 0.0) {
        wf = p->work_function_ev;
      }
      bundle.stack.anode_work_func_ev = wf;
      layer_spec opt_l{};
      opt_l.label        = mat_name;
      opt_l.role         = layer_role::hil;
      opt_l.thickness_nm = thick_nm;
      opt_l.optical_only = true;
      if (p.has_value()) {
        opt_l.material = *p;
      }
      bundle.stack.layers.push_back(std::move(opt_l));
      bundle.warnings.push_back("Folded charge-generation HIL '" + mat_name +
                                "' (" + std::to_string(thick_nm) +
                                " nm) into anode injection level while "
                                "preserving optical cavity layer");
      continue;
    }

    layer_spec layer{};
    layer.label                      = mat_name;
    layer.thickness_nm               = thick_nm;
    layer.material.doping_wt_percent = wt_pct;

    // 5. Look up the FULL mat_name in prior_lib BEFORE splitting on ':' so
    //    known single compounds like PEDOT:PSS resolve accurately as HIL, while
    //    composite blends listed in lit_materials (e.g. "TSBPA:PO-T2T") still
    //    proceed to effective-medium donor/acceptor assembly!
    const bool has_colon = (mat_name.find(':') != std::string::npos);
    if (auto direct =
            has_colon ? prior_lib.lookup(mat_name) : find_mat(mat_name)) {
      layer.material = *direct;
      layer.role     = direct->role;
      if (layer.role == layer_role::hil && direct->work_function_ev != 0.0) {
        bundle.stack.anode_work_func_ev = direct->work_function_ev;
      }
      bundle.stack.layers.push_back(std::move(layer));
      continue;
    }

    // 6. Composite / blend / doped layer (contains ':').
    if (mat_name.find(':') != std::string::npos) {
      std::vector<std::string> comps;
      std::stringstream cs(mat_name);
      std::string cpart;
      while (std::getline(cs, cpart, ':')) {
        const std::string ct = trim_ws(cpart);
        if (!ct.empty()) {
          comps.push_back(ct);
        }
      }

      // Check for electrically n-doped ETL (e.g. "Bphen:0.1wt% LiH") or
      // p-doped HTL (e.g. "TAPC:MoO3") BEFORE treating as an EML (P0-10)!
      bool handled_doped_transport = false;
      if (comps.size() == 2U) {
        double c_wt          = wt_pct;
        const std::string c0 = strip_leading_conc_prefix(comps[0], c_wt);
        const std::string c1 = strip_leading_conc_prefix(comps[1], c_wt);
        const std::string k0 = prior_material_library::normalize_key(c0);
        const std::string k1 = prior_material_library::normalize_key(c1);
        const bool c1_ndop   = is_n_dopant_name(k1);
        const bool c0_ndop   = is_n_dopant_name(k0);
        const bool c1_pdop   = is_p_dopant_name(k1);
        const bool c0_pdop   = is_p_dopant_name(k0);

        if (c1_ndop || c0_ndop || c1_pdop || c0_pdop) {
          const std::string &host_name = (c1_ndop || c1_pdop) ? c0 : c1;
          auto host_m                  = find_mat(host_name);
          material_params eff          = host_m.value_or(material_params{});
          eff.name                     = mat_name;
          eff.doping_wt_percent        = c_wt;
          if (c1_ndop || c0_ndop) {
            eff.role          = layer_role::etl;
            eff.doping_net_m3 = +1.0e24; // n-type electrical doping
            eff.provenance    = "n_doped_etl";
            // n-doped ETL forms an ohmic electron-injecting contact with Al/Ag.
            bundle.stack.cathode_work_func_ev = eff.lumo_ev - 0.05;
            has_eil_modifier                  = true;
          } else {
            eff.role          = layer_role::htl;
            eff.doping_net_m3 = -1.0e24; // p-type electrical doping
            eff.provenance    = "p_doped_htl";
            bundle.stack.anode_work_func_ev = eff.homo_ev + 0.05;
          }
          if (!host_m.has_value()) {
            bundle.imputed_fields.push_back(mat_name + ":host_default");
          }
          layer.material          = eff;
          layer.role              = eff.role;
          layer.is_emitting       = false;
          handled_doped_transport = true;
        }
      }

      if (!handled_doped_transport) {
        material_params eff{};
        eff.name              = mat_name;
        eff.role              = layer_role::eml;
        eff.doping_wt_percent = wt_pct;
        eff.provenance        = "blend_effective_medium";

        double comp_wt        = wt_pct;
        std::optional<material_params> m0;
        std::optional<material_params> m1;
        std::optional<material_params> dopant_m;
        if (!comps.empty()) {
          m0 = find_mat(strip_leading_conc_prefix(comps[0], comp_wt));
        }
        if (comps.size() >= 2U) {
          m1 = find_mat(strip_leading_conc_prefix(comps[1], comp_wt));
        }
        if (comps.size() >= 3U) {
          const std::string dop_name =
              strip_leading_conc_prefix(comps[2], comp_wt);
          dopant_m = find_mat(dop_name);
          if (!dopant_m.has_value()) {
            bundle.warnings.push_back(
                "Emitter dopant '" + dop_name + "' in '" + mat_name +
                "' not found in prior or literature library");
            bundle.imputed_fields.push_back(dop_name + ":dopant_missing");
          }
        }
        eff.doping_wt_percent = comp_wt;

        // Identify donor (higher HOMO) and acceptor (deeper LUMO) by energy
        // levels rather than component ordering (P1-9, P2).
        if (m0 && m1) {
          const auto &donor_m       = (m0->homo_ev >= m1->homo_ev) ? *m0 : *m1;
          const auto &acceptor_m    = (m0->lumo_ev <= m1->lumo_ev) ? *m0 : *m1;
          eff.homo_ev               = donor_m.homo_ev;
          eff.lumo_ev               = acceptor_m.lumo_ev;
          eff.mu_h_m2_vs            = 0.5 * donor_m.mu_h_m2_vs;
          eff.mu_e_m2_vs            = 0.5 * acceptor_m.mu_e_m2_vs;
          eff.pf_beta_h             = donor_m.pf_beta_h;
          eff.pf_beta_e             = acceptor_m.pf_beta_e;
          eff.relative_permittivity = 0.5 * (donor_m.relative_permittivity +
                                             acceptor_m.relative_permittivity);
          eff.refractive_index_n    = 0.5 * (donor_m.refractive_index_n +
                                          acceptor_m.refractive_index_n);
          eff.langevin_prefactor    = 0.20;
          eff.delta_est_ev          = 0.03;
          eff.emitter_kind          = emitter_type::tadf;
          // Physical exciplex charge-transfer emission energy estimate when no
          // dopant or explicit literature lambda_em overrides it:
          //   E_ex ~ (LUMO_A - HOMO_D) - E_bind (~0.15 eV).
          const double e_ex =
              std::clamp((eff.lumo_ev - eff.homo_ev) - 0.15, 1.65, 2.95);
          eff.lambda_em_nm = 1239.841984 / e_ex;
          eff.t1_ev        = std::min(donor_m.t1_ev, acceptor_m.t1_ev);
        } else if (m0) {
          eff      = *m0;
          eff.name = mat_name;
          bundle.imputed_fields.push_back(mat_name + ":acceptor_fallback");
        } else if (m1) {
          eff      = *m1;
          eff.name = mat_name;
          bundle.imputed_fields.push_back(mat_name + ":donor_fallback");
        } else {
          bundle.imputed_fields.push_back(mat_name + ":full_default_baseline");
        }

        if (dopant_m) {
          eff.lambda_em_nm            = dopant_m->lambda_em_nm;
          eff.fwhm_nm                 = dopant_m->fwhm_nm;
          eff.plqy                    = dopant_m->plqy;
          eff.t1_ev                   = dopant_m->t1_ev;
          eff.delta_est_ev            = dopant_m->delta_est_ev;
          eff.emitter_kind            = dopant_m->emitter_kind;
          eff.dipole_horizontal_ratio = dopant_m->dipole_horizontal_ratio;
        }

        // Overlay any direct literature material match from lit_materials map.
        const std::string norm_blend =
            prior_material_library::normalize_key(mat_name);
        for (const auto &kv : lit_materials) {
          const std::string norm_kv =
              prior_material_library::normalize_key(kv.first);
          if (norm_kv == norm_blend ||
              norm_kv.find(norm_blend) != std::string::npos) {
            if (kv.second.provenance.find("lit_lambda") != std::string::npos) {
              eff.lambda_em_nm = kv.second.lambda_em_nm;
            }
            if (kv.second.provenance.find("lit_t1") != std::string::npos) {
              eff.t1_ev = kv.second.t1_ev;
            }
            if (kv.second.provenance.find("lit_dest") != std::string::npos) {
              eff.delta_est_ev = kv.second.delta_est_ev;
            }
            if (kv.second.provenance.find("lit_plqy") != std::string::npos) {
              eff.plqy = kv.second.plqy;
            }
            if (kv.second.provenance.find("lit_fwhm") != std::string::npos) {
              eff.fwhm_nm = kv.second.fwhm_nm;
            }
            eff.provenance = "literature+effective_medium";
          }
        }

        layer.material    = eff;
        layer.role        = layer_role::eml;
        layer.is_emitting = true;
      }
    } else {
      // Single-component organic layer not found in prior_lib or lit_materials.
      layer.material.name       = mat_name;
      layer.material.provenance = "imputed_default";
      bundle.imputed_fields.push_back(mat_name + ":all_params");
    }

    bundle.stack.layers.push_back(std::move(layer));
  }

  // Ensure at least one electrically active layer is marked emitting.
  bool any_eml = false;
  for (const auto &l : bundle.stack.layers) {
    if (l.is_emitting && !l.optical_only) {
      any_eml = true;
      break;
    }
  }
  if (!any_eml && !bundle.stack.layers.empty()) {
    std::vector<std::size_t> active_ids;
    for (std::size_t i = 0; i < bundle.stack.layers.size(); ++i) {
      if (!bundle.stack.layers[i].optical_only) {
        active_ids.push_back(i);
      }
    }
    if (!active_ids.empty()) {
      const std::size_t mid                = active_ids[active_ids.size() / 2U];
      bundle.stack.layers[mid].is_emitting = true;
      bundle.stack.layers[mid].role        = layer_role::eml;
    }
  }

  // Integer Charge Transfer (ICT) Fermi-level pinning at active electrical
  // boundaries (ignoring optical_only layers).
  const layer_spec *first_active = nullptr;
  const layer_spec *last_active  = nullptr;
  for (const auto &l : bundle.stack.layers) {
    if (!l.optical_only) {
      if (first_active == nullptr) {
        first_active = &l;
      }
      last_active = &l;
    }
  }
  if (first_active != nullptr && last_active != nullptr) {
    if (bundle.stack.anode_work_func_ev <
        first_active->material.homo_ev + 0.05) {
      bundle.stack.anode_work_func_ev = first_active->material.homo_ev + 0.05;
    }
    if (bundle.stack.cathode_work_func_ev >
        last_active->material.lumo_ev - 0.05) {
      bundle.stack.cathode_work_func_ev = last_active->material.lumo_ev - 0.05;
    }
  }

  return bundle;
}

std::optional<assembled_device_bundle>
json_literature_provider::load_device(const std::string &device_label) const {
  std::ifstream ifs(literature_json_path_);
  if (!ifs.is_open()) {
    return std::nullopt;
  }
  try {
    const json doc  = json::parse(ifs);
    const json data = doc.contains("data") ? doc["data"] : doc;
    if (!data.contains("devices") || !data["devices"].is_array()) {
      return std::nullopt;
    }

    // Parse literature materials with explicit optional presence flags (P0-11).
    std::unordered_map<std::string, material_params> lit_materials;
    std::unordered_map<std::string, lit_material_overlay> overlays_by_id;
    std::vector<lit_material_overlay> all_overlays;

    if (data.contains("materials") && data["materials"].is_array()) {
      for (const auto &m : data["materials"]) {
        const std::string sname = m.value("sample_name", "");
        const std::string sid   = m.value("sample_id", "");
        if (sname.empty()) {
          continue;
        }

        lit_material_overlay ov{};
        ov.sample_id   = sid;
        ov.sample_name = sname;

        material_params mp =
            prior_lib_.lookup(sname).value_or(material_params{});
        mp.name       = sname;
        mp.provenance = "literature";

        if (m.contains("properties") && m["properties"].is_object()) {
          const auto &props = m["properties"];
          if (auto obs = pick_preferred_observation(
                  props.value("HOMO", json::array()))) {
            const double ev = normalize_energy_ev(*obs);
            ov.homo_ev      = (ev > 0.0) ? -ev : ev;
            mp.homo_ev      = *ov.homo_ev;
            mp.provenance += "+lit_homo";
          }
          if (auto obs = pick_preferred_observation(
                  props.value("LUMO", json::array()))) {
            const double ev = normalize_energy_ev(*obs);
            ov.lumo_ev      = (ev > 0.0) ? -ev : ev;
            mp.lumo_ev      = *ov.lumo_ev;
            mp.provenance += "+lit_lumo";
          }
          if (auto obs = pick_preferred_observation(
                  props.value("T1", json::array()))) {
            ov.t1_ev = normalize_energy_ev(*obs);
            mp.t1_ev = *ov.t1_ev;
            mp.provenance += "+lit_t1";
          }
          if (auto obs = pick_preferred_observation(
                  props.value("deltaEST", json::array()))) {
            ov.delta_est_ev = normalize_energy_ev(*obs);
            mp.delta_est_ev = *ov.delta_est_ev;
            mp.provenance += "+lit_dest";
          }
          if (auto obs = pick_preferred_observation(
                  props.value("lambda_em", json::array()))) {
            ov.lambda_em_nm = normalize_wavelength_nm(*obs);
            mp.lambda_em_nm = *ov.lambda_em_nm;
            mp.provenance += "+lit_lambda";
          }
          if (auto obs = pick_preferred_observation(
                  props.value("FWHM", json::array()))) {
            ov.fwhm_nm = normalize_wavelength_nm(*obs);
            mp.fwhm_nm = *ov.fwhm_nm;
            mp.provenance += "+lit_fwhm";
          }
          if (auto obs = pick_preferred_observation(
                  props.value("PLQY", json::array()))) {
            const std::string u = to_lower_ascii(obs->unit);
            const bool is_pct =
                (u.find('%') != std::string::npos || obs->value > 1.0);
            ov.plqy = is_pct ? (obs->value / 100.0) : obs->value;
            mp.plqy = *ov.plqy;
            mp.provenance += "+lit_plqy";
          }
          if (auto obs = pick_preferred_observation(
                  props.value("mu_e", json::array()))) {
            ov.mu_e_m2_vs = normalize_mobility_m2_vs(*obs);
            mp.mu_e_m2_vs = *ov.mu_e_m2_vs;
            mp.provenance += "+lit_mue";
          }
          if (auto obs = pick_preferred_observation(
                  props.value("mu_h", json::array()))) {
            ov.mu_h_m2_vs = normalize_mobility_m2_vs(*obs);
            mp.mu_h_m2_vs = *ov.mu_h_m2_vs;
            mp.provenance += "+lit_muh";
          }
        }
        lit_materials[sname] = mp;
        if (!sid.empty()) {
          overlays_by_id[sid] = ov;
        }
        all_overlays.push_back(ov);
      }
    }

    for (const auto &dev : data["devices"]) {
      if (dev.value("label", "") != device_label) {
        continue;
      }
      std::string stack_str;
      if (dev.contains("stack") && dev["stack"].is_array() &&
          !dev["stack"].empty()) {
        stack_str = dev["stack"][0].value("value", "");
      }
      if (stack_str.empty()) {
        return std::nullopt;
      }

      assembled_device_bundle bundle = parse_stack_string(
          stack_str, device_label, prior_lib_, lit_materials);

      // Apply exact sample_ids linked literature overlays to the EML (P0-11)!
      if (dev.contains("sample_ids") && dev["sample_ids"].is_array()) {
        for (const auto &sid_j : dev["sample_ids"]) {
          if (!sid_j.is_string()) {
            continue;
          }
          const auto it = overlays_by_id.find(sid_j.get<std::string>());
          if (it == overlays_by_id.end()) {
            continue;
          }
          for (auto &l : bundle.stack.layers) {
            if (l.is_emitting) {
              apply_lit_overlay(it->second, l.material);
              break;
            }
          }
        }
      }

      // If device CIE evidence mentions an explicit EL peak wavelength (e.g.
      // "EL spectra peaking at 465 nm") and the EML has no literature lambda_em
      // yet, extract it cleanly rather than falling back to 520 nm.
      if (dev.contains("CIE") && dev["CIE"].is_array() && !dev["CIE"].empty()) {
        const std::string ev_txt = dev["CIE"][0].value("evidence", "");
        static const std::regex k_el_peak_re(
            R"((?:peak(?:ing)?|emission|maximum)\s*(?:at|of)?\s*(\d{3}(?:\.\d+)?)\s*nm)",
            std::regex::icase);
        std::smatch pm;
        if (std::regex_search(ev_txt, pm, k_el_peak_re)) {
          const double peak_nm = std::stod(pm[1].str());
          if (peak_nm >= 380.0 && peak_nm <= 760.0) {
            for (auto &l : bundle.stack.layers) {
              if (l.is_emitting && l.material.provenance.find("lit_lambda") ==
                                       std::string::npos) {
                l.material.lambda_em_nm = peak_nm;
                l.material.provenance += "+lit_el_peak";
                break;
              }
            }
          }
        }
      }

      // Extract experimental ground-truth targets for inversion / verification.
      if (auto obs =
              pick_preferred_observation(dev.value("Von", json::array()))) {
        bundle.target.von_exp_v = obs->value;
      }

      // Word-boundary EQE classification & unit normalization (P0-12).
      if (dev.contains("EQE") && dev["EQE"].is_array()) {
        static const std::regex k_max_re(R"(\b(?:max|maximum|peak)\b)",
                                         std::regex::icase);
        static const std::regex k_1000_re(R"(\b1000\b)");
        static const std::regex k_100_re(R"(\b100\b)");
        static const std::regex k_10000_re(R"(\b10000\b)");

        double explicit_max = -1.0;
        double overall_max  = -1.0;
        for (const auto &obs : dev["EQE"]) {
          if (!obs.is_object() || !obs.contains("value")) {
            continue;
          }
          const auto num = parse_numeric_value(obs["value"]);
          if (!num.has_value()) {
            continue;
          }
          double val          = *num;
          const std::string u = to_lower_ascii(obs.value("unit", ""));
          if (u.find('%') == std::string::npos && val > 0.0 && val <= 1.0) {
            val *= 100.0;
          }
          overall_max            = std::max(overall_max, val);
          const std::string cond = obs.value("conditions", "");

          if (std::regex_search(cond, k_max_re)) {
            explicit_max = std::max(explicit_max, val);
          } else if (std::regex_search(cond, k_1000_re) &&
                     !std::regex_search(cond, k_10000_re)) {
            bundle.target.eqe_1000_exp_pct = val;
          } else if (std::regex_search(cond, k_100_re)) {
            // Recorded as lower-bound observation unless max is absent.
          }
        }
        if (explicit_max > 0.0) {
          bundle.target.eqe_max_exp_pct = explicit_max;
        } else if (overall_max > 0.0) {
          bundle.target.eqe_max_exp_pct = overall_max;
        }
        // Physical consistency guard: EQE_max >= EQE@1000.
        if (bundle.target.eqe_1000_exp_pct > 0.0 &&
            bundle.target.eqe_max_exp_pct < bundle.target.eqe_1000_exp_pct) {
          bundle.target.eqe_max_exp_pct = bundle.target.eqe_1000_exp_pct;
        }
      }

      if (dev.contains("CIE") && dev["CIE"].is_array() && !dev["CIE"].empty()) {
        const auto &val = dev["CIE"][0]["value"];
        if (val.is_array() && val.size() == 2U && val[0].is_number() &&
            val[1].is_number()) {
          bundle.target.cie_x_exp = val[0].get<double>();
          bundle.target.cie_y_exp = val[1].get<double>();
        }
      }

      return bundle;
    }
  } catch (const std::exception &exc) {
    LOG(WARNING) << "Failed to load device '" << device_label << "' from "
                 << literature_json_path_ << ": " << exc.what();
    return std::nullopt;
  }
  return std::nullopt;
}

bool json_literature_provider::save_calibration_result(
    const std::string &device_label, const inversion_result &result,
    std::string *err_out) {
  if (calibration_output_dir_.empty()) {
    if (err_out != nullptr) {
      *err_out = "calibration_output_dir is not configured";
    }
    return false;
  }
  try {
    std::filesystem::create_directories(calibration_output_dir_);
    const std::filesystem::path out_path =
        std::filesystem::path(calibration_output_dir_) /
        (sanitize_filename(device_label) + "_calibration.json");
    std::ofstream ofs(out_path);
    if (!ofs.is_open()) {
      if (err_out != nullptr) {
        *err_out = "Failed to open output file: " + out_path.string();
      }
      return false;
    }
    ofs << to_json_string(result, 2) << "\n";
    return true;
  } catch (const std::exception &exc) {
    if (err_out != nullptr) {
      *err_out = exc.what();
    }
    return false;
  }
}

std::string to_json_string(const device_stack &stack, int indent) {
  json j;
  j["name"]                 = stack.name;
  j["temperature_k"]        = stack.temperature_k;
  j["anode_work_func_ev"]   = stack.anode_work_func_ev;
  j["cathode_work_func_ev"] = stack.cathode_work_func_ev;
  j["substrate_n"]          = stack.substrate_n;
  j["anode_n"]              = stack.anode_n;
  j["anode_k"]              = stack.anode_k;
  j["anode_thickness_nm"]   = stack.anode_thickness_nm;
  j["cathode_n"]            = stack.cathode_n;
  j["cathode_k"]            = stack.cathode_k;
  j["cathode_thickness_nm"] = stack.cathode_thickness_nm;
  j["layers"]               = json::array();
  for (const auto &l : stack.layers) {
    j["layers"].push_back({
        {"label", l.label},
        {"role", role_to_string(l.role)},
        {"emitter_type", emitter_type_to_string(l.material.emitter_kind)},
        {"thickness_nm", l.thickness_nm},
        {"is_emitting", l.is_emitting},
        {"optical_only", l.optical_only},
        {"homo_ev", l.material.homo_ev},
        {"lumo_ev", l.material.lumo_ev},
        {"work_function_ev", l.material.work_function_ev},
        {"mu_h_cm2_vs", l.material.mu_h_m2_vs / constants::cm2_to_m2},
        {"mu_e_cm2_vs", l.material.mu_e_m2_vs / constants::cm2_to_m2},
        {"pf_beta_h", l.material.pf_beta_h},
        {"pf_beta_e", l.material.pf_beta_e},
        {"relative_permittivity", l.material.relative_permittivity},
        {"dos_sites_m3", l.material.dos_sites_m3},
        {"dos_sigma_ev", l.material.dos_sigma_ev},
        {"doping_net_m3", l.material.doping_net_m3},
        {"doping_wt_percent", l.material.doping_wt_percent},
        {"langevin_prefactor", l.material.langevin_prefactor},
        {"refractive_index_n", l.material.refractive_index_n},
        {"extinction_coeff_k", l.material.extinction_coeff_k},
        {"dipole_horizontal_ratio", l.material.dipole_horizontal_ratio},
        {"plqy", l.material.plqy},
        {"lambda_em_nm", l.material.lambda_em_nm},
        {"fwhm_nm", l.material.fwhm_nm},
        {"t1_ev", l.material.t1_ev},
        {"delta_est_ev", l.material.delta_est_ev},
        {"provenance", l.material.provenance},
    });
  }
  return j.dump(indent);
}

std::string to_json_string(const simulation_result &res, int indent) {
  json j;
  j["success"]         = res.success;
  j["device_name"]     = res.device_name;
  j["eqe_max_percent"] = res.eqe_max_percent;
  j["von_v"]           = res.von_v;
  j["cie_x"]           = res.cie_x;
  j["cie_y"]           = res.cie_y;

  j["electrical"]      = {
      {"status", static_cast<int>(res.electrical.status)},
      {"message", res.electrical.message},
      {"built_in_voltage_v", res.electrical.built_in_voltage_v},
      {"von_v", res.electrical.von_v},
      {"elapsed_ms", res.electrical.elapsed_ms},
      {"j_conservation_err", res.electrical.final_state.j_conservation_err},
      {"recomb_center_nm", res.electrical.final_state.recomb_center_nm},
      {"eml_recomb_width_nm",
            res.electrical.final_state.eml_recomb_width_m / constants::nm_to_m},
      {"charge_balance_gamma", res.electrical.final_state.charge_balance_gamma},
  };
  j["electrical"]["iv_curve"] = json::array();
  for (const auto &pt : res.electrical.iv_curve) {
    j["electrical"]["iv_curve"].push_back({
        {"voltage_v", pt.voltage_v},
        {"j_ma_cm2", pt.j_total_ma_cm2},
        {"gamma", pt.charge_balance_gamma},
        {"luminance_cd_m2", pt.luminance_cd_m2},
        {"current_efficiency_cd_a", pt.current_efficiency_cd_a},
        {"recomb_center_nm", pt.recomb_center_nm},
    });
  }

  j["optical"] = {
      {"success", res.optical.success},
      {"mean_purcell_factor", res.optical.mean_purcell_factor},
      {"cavity_plqy", res.optical.cavity_plqy},
      {"outcoupling_efficiency", res.optical.outcoupling_efficiency},
      {"air_mode_fraction", res.optical.air_mode_fraction},
      {"substrate_fraction", res.optical.substrate_fraction},
      {"waveguide_fraction", res.optical.waveguide_fraction},
      {"spp_fraction", res.optical.spp_fraction},
      {"absorption_fraction", res.optical.absorption_fraction},
      {"luminous_efficacy_lm_w", res.optical.luminous_efficacy_lm_w},
      {"mean_photon_energy_ev", res.optical.mean_photon_energy_ev},
      {"cie_x", res.optical.cie_x},
      {"cie_y", res.optical.cie_y},
      {"elapsed_ms", res.optical.elapsed_ms},
  };

  j["exciton"] = {
      {"success", res.exciton.success},
      {"k_risc_inv_s", res.exciton.k_risc_inv_s},
      {"eqe_max_percent", res.exciton.eqe_max * 100.0},
      {"eqe_at_1000_percent", res.exciton.eqe_at_1000 * 100.0},
      {"j50_ma_cm2", res.exciton.j50_ma_cm2},
      {"lt50_index_rel", res.exciton.lt50_index_rel},
  };

  j["imputed_fields"] = res.imputed_fields;
  j["warnings"]       = res.warnings;
  return j.dump(indent);
}

std::string to_json_string(const inversion_result &res, int indent) {
  json j;
  j["success"]             = res.success;
  j["message"]             = res.message;
  j["initial_loss"]        = res.initial_loss;
  j["best_loss"]           = res.best_loss;
  j["evaluations"]         = res.evaluations;
  j["elapsed_ms"]          = res.elapsed_ms;
  j["fitted_mu_h_cm2_vs"]  = res.fitted_mu_h_m2_vs / constants::cm2_to_m2;
  j["fitted_mu_e_cm2_vs"]  = res.fitted_mu_e_m2_vs / constants::cm2_to_m2;
  j["fitted_langevin_eta"] = res.fitted_langevin_eta;
  j["fitted_k_tta_m3_s"]   = res.fitted_k_tta_m3_s;
  j["fitted_plqy"]         = res.fitted_plqy;
  j["calibrated_stack"]    = json::parse(to_json_string(res.calibrated_stack));
  j["calibrated_sim"]      = json::parse(to_json_string(res.calibrated_sim));
  return j.dump(indent);
}

} // namespace sim
