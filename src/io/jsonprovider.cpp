#include "io/jsonprovider.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <optional>
#include <regex>
#include <sstream>
#include <unordered_map>
#include <utility>
#include <vector>

#include "base/constants.hpp"
#include "io/jsonserializer.hpp"
#include "io/stackparser.hpp"
#include "utils/log.hpp"

namespace sim {
namespace {

using json = nlohmann::json;

// Null-safe JSON helpers preventing nlohmann::json::type_error.302 when LLM
// extraction emits explicit JSON null values for optional fields.
std::string safe_get_string(const json &obj, const char *key,
                            const std::string &fallback = "") {
  if (!obj.is_object()) {
    return fallback;
  }
  const auto it = obj.find(key);
  if (it == obj.end() || !it->is_string()) {
    return fallback;
  }
  return it->get<std::string>();
}

const json *find_array_field(const json &obj, const char *key) noexcept {
  if (!obj.is_object()) {
    return nullptr;
  }
  const auto it = obj.find(key);
  if (it == obj.end() || !it->is_array()) {
    return nullptr;
  }
  return &(*it);
}

// Parses numeric JSON values OR strings such as "≈0.01", "~0.05", "<0.02",
// "36±3", "2.5-3.5".
std::optional<double> parse_numeric_value(const json &val) {
  if (val.is_number()) {
    const double v = val.get<double>();
    return std::isfinite(v) ? std::optional<double>(v) : std::nullopt;
  }
  if (!val.is_string()) {
    return std::nullopt;
  }
  const std::string norm =
      io::normalize_unicode_chem(io::trim_ws(val.get<std::string>()));
  if (norm.empty()) {
    return std::nullopt;
  }
  static const std::regex k_num_re(R"([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)");
  const auto pm_pos = norm.find("+/-");
  if (pm_pos != std::string::npos) {
    const std::string head = io::trim_ws(norm.substr(0, pm_pos));
    std::smatch m;
    if (std::regex_search(head, m, k_num_re)) {
      return io::try_parse_double(m[0].str());
    }
  }
  static const std::regex k_range_re(
      R"(^\s*[~<>=\s]*(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s*$)");
  std::smatch rm;
  if (std::regex_match(norm, rm, k_range_re)) {
    const auto a = io::try_parse_double(rm[1].str());
    const auto b = io::try_parse_double(rm[2].str());
    if (a.has_value() && b.has_value()) {
      return 0.5 * (*a + *b);
    }
  }
  std::smatch m;
  if (std::regex_search(norm, m, k_num_re)) {
    return io::try_parse_double(m[0].str());
  }
  return std::nullopt;
}

struct parsed_obs {
  double value = 0.0;
  std::string unit;
  std::string conditions;
  std::string evidence;
};

std::optional<parsed_obs> pick_preferred_observation(const json *obs_array) {
  if (obs_array == nullptr || !obs_array->is_array() || obs_array->empty()) {
    return std::nullopt;
  }
  std::optional<parsed_obs> fallback;
  for (const auto &item : *obs_array) {
    if (!item.is_object()) {
      continue;
    }
    const auto val_it = item.find("value");
    if (val_it == item.end()) {
      continue;
    }
    const auto num = parse_numeric_value(*val_it);
    if (!num.has_value()) {
      continue;
    }
    parsed_obs obs{*num, safe_get_string(item, "unit"),
                   safe_get_string(item, "conditions"),
                   safe_get_string(item, "evidence")};
    if (!fallback.has_value()) {
      fallback = obs;
    }
    const std::string low = io::to_lower_ascii(obs.conditions);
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
  const std::string u = io::to_lower_ascii(obs.unit);
  if (u.find("mev") != std::string::npos) {
    return obs.value * 1.0e-3;
  }
  return obs.value;
}

double normalize_mobility_m2_vs(const parsed_obs &obs) noexcept {
  const std::string u = io::to_lower_ascii(obs.unit);
  if ((u.find("m2") != std::string::npos ||
       u.find("m^2") != std::string::npos) &&
      u.find("cm") == std::string::npos) {
    return obs.value;
  }
  return obs.value * constants::cm2_to_m2;
}

double normalize_wavelength_nm(const parsed_obs &obs) noexcept {
  const std::string u = io::to_lower_ascii(obs.unit);
  if (u.find("um") != std::string::npos ||
      u.find("\xC2\xB5m") != std::string::npos ||
      u.find("\xCE\xBCm") != std::string::npos) {
    return obs.value * 1000.0;
  }
  return obs.value;
}

std::optional<double> normalize_fwhm_nm(const parsed_obs &obs,
                                        std::optional<double> lambda_em_nm,
                                        const std::string &sample_name,
                                        std::string *warning_out = nullptr) {
  const std::string u = io::to_lower_ascii(io::trim_ws(obs.unit));
  const bool is_mev   = (u.find("mev") != std::string::npos);
  const bool is_ev =
      (!is_mev && (u == "ev" || u.find("ev") != std::string::npos));
  if (is_mev || is_ev) {
    const double de_ev = is_mev ? (obs.value * 1.0e-3) : obs.value;
    if (de_ev <= 0.0 || !lambda_em_nm.has_value() || *lambda_em_nm <= 0.0) {
      std::string msg = "Skipped energy-unit FWHM (";
      msg += std::to_string(obs.value);
      msg += " ";
      msg += obs.unit;
      msg += ") for '";
      msg += sample_name;
      msg += "' because lambda_em_nm is unknown";
      LOG(WARNING) << msg;
      if (warning_out != nullptr) {
        *warning_out = std::move(msg);
      }
      return std::nullopt;
    }
    return (de_ev * (*lambda_em_nm) * (*lambda_em_nm)) /
           constants::hc_over_q_nm_ev;
  }
  if (obs.value <= 0.0) {
    return std::nullopt;
  }
  return normalize_wavelength_nm(obs);
}

bool is_non_emitting_role(layer_role r) noexcept {
  return r == layer_role::anode || r == layer_role::hil ||
         r == layer_role::htl || r == layer_role::ebl ||
         r == layer_role::host || r == layer_role::hbl ||
         r == layer_role::etl || r == layer_role::eil ||
         r == layer_role::cathode;
}

std::vector<std::string> split_layer_components_norm(const std::string &label) {
  static const std::regex k_prefix_re(
      R"(^\s*[\d\.]+\s*(?:wt|vol|mol)?\s*%\s*(.+)$)", std::regex::icase);
  std::vector<std::string> keys;
  std::stringstream ss(label);
  std::string part;
  while (std::getline(ss, part, ':')) {
    std::string t = io::trim_ws(part);
    std::smatch m;
    if (std::regex_match(t, m, k_prefix_re)) {
      t = io::trim_ws(m[1].str());
    }
    const std::string nk = prior_material_library::normalize_key(t);
    if (!nk.empty()) {
      keys.push_back(nk);
    }
  }
  return keys;
}

struct lit_material_overlay {
  std::string sample_id;
  std::string sample_name;
  layer_role resolved_role = layer_role::unknown;
  std::optional<double> homo_ev;
  std::optional<double> lumo_ev;
  std::optional<double> t1_ev;
  std::optional<double> delta_est_ev;
  std::optional<double> lambda_em_nm;
  std::optional<double> fwhm_nm;
  std::optional<double> plqy;
  std::optional<double> mu_e_m2_vs;
  std::optional<double> mu_h_m2_vs;
  std::string fwhm_warning;
};

void apply_lit_overlay(const lit_material_overlay &ov, material_params &mat,
                       bool apply_electronic, bool apply_emission) {
  bool any = false;
  if (apply_electronic) {
    if (ov.homo_ev.has_value()) {
      mat.homo_ev = *ov.homo_ev;
      any         = true;
    }
    if (ov.lumo_ev.has_value()) {
      mat.lumo_ev = *ov.lumo_ev;
      any         = true;
    }
    if (ov.mu_e_m2_vs.has_value()) {
      mat.mu_e_m2_vs = *ov.mu_e_m2_vs;
      any            = true;
    }
    if (ov.mu_h_m2_vs.has_value()) {
      mat.mu_h_m2_vs = *ov.mu_h_m2_vs;
      any            = true;
    }
  }
  if (apply_emission) {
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
      if (mat.provenance.find("lit_lambda") == std::string::npos) {
        mat.provenance += "+lit_lambda";
      }
    }
    if (ov.fwhm_nm.has_value()) {
      mat.fwhm_nm = *ov.fwhm_nm;
      any         = true;
    }
    if (ov.plqy.has_value()) {
      mat.plqy = *ov.plqy;
      any      = true;
    }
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
    const json &data =
        (doc.is_object() && doc.contains("data") && doc["data"].is_object())
            ? doc["data"]
            : doc;
    if (const json *devices = find_array_field(data, "devices")) {
      for (const auto &d : *devices) {
        const std::string lbl = safe_get_string(d, "label");
        if (!lbl.empty()) {
          labels.push_back(lbl);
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
  return io::parse_device_stack(stack_str, device_label, prior_lib,
                                lit_materials);
}

std::optional<assembled_device_bundle>
json_literature_provider::load_device(const std::string &device_label) const {
  std::ifstream ifs(literature_json_path_);
  if (!ifs.is_open()) {
    return std::nullopt;
  }
  try {
    const json doc   = json::parse(ifs);
    const json &data =
        (doc.is_object() && doc.contains("data") && doc["data"].is_object())
            ? doc["data"]
            : doc;
    const json *devices = find_array_field(data, "devices");
    if (devices == nullptr) {
      return std::nullopt;
    }

    std::unordered_map<std::string, material_params> lit_materials;
    std::unordered_map<std::string, lit_material_overlay> overlays_by_id;

    if (const json *materials = find_array_field(data, "materials")) {
      for (const auto &m : *materials) {
        if (!m.is_object()) {
          continue;
        }
        const std::string sname = safe_get_string(m, "sample_name");
        const std::string sid   = safe_get_string(m, "sample_id");
        if (sname.empty()) {
          continue;
        }

        const auto prior_opt = prior_lib_.lookup(sname);
        lit_material_overlay ov{};
        ov.sample_id     = sid;
        ov.sample_name   = sname;
        ov.resolved_role = prior_opt.has_value() ? prior_opt->role
                                                 : layer_role::unknown;

        material_params mp = prior_opt.value_or(material_params{});
        mp.name            = sname;
        mp.provenance      = "literature";

        const auto props_it = m.find("properties");
        if (props_it != m.end() && props_it->is_object()) {
          const auto &props = *props_it;
          if (auto obs =
                  pick_preferred_observation(find_array_field(props, "HOMO"))) {
            const double ev = normalize_energy_ev(*obs);
            ov.homo_ev      = (ev > 0.0) ? -ev : ev;
            mp.homo_ev      = *ov.homo_ev;
            mp.provenance += "+lit_homo";
          }
          if (auto obs =
                  pick_preferred_observation(find_array_field(props, "LUMO"))) {
            const double ev = normalize_energy_ev(*obs);
            ov.lumo_ev      = (ev > 0.0) ? -ev : ev;
            mp.lumo_ev      = *ov.lumo_ev;
            mp.provenance += "+lit_lumo";
          }
          if (auto obs =
                  pick_preferred_observation(find_array_field(props, "T1"))) {
            ov.t1_ev = normalize_energy_ev(*obs);
            mp.t1_ev = *ov.t1_ev;
            mp.provenance += "+lit_t1";
          }
          if (auto obs = pick_preferred_observation(
                  find_array_field(props, "deltaEST"))) {
            ov.delta_est_ev = normalize_energy_ev(*obs);
            mp.delta_est_ev = *ov.delta_est_ev;
            mp.provenance += "+lit_dest";
          }
          if (auto obs = pick_preferred_observation(
                  find_array_field(props, "lambda_em"))) {
            ov.lambda_em_nm = normalize_wavelength_nm(*obs);
            mp.lambda_em_nm = *ov.lambda_em_nm;
            mp.provenance += "+lit_lambda";
          }
          if (auto obs =
                  pick_preferred_observation(find_array_field(props, "FWHM"))) {
            std::optional<double> known_lambda = ov.lambda_em_nm;
            if (!known_lambda.has_value() && prior_opt.has_value() &&
                prior_opt->role == layer_role::eml &&
                prior_opt->lambda_em_nm > 0.0) {
              known_lambda = prior_opt->lambda_em_nm;
            }
            if (auto fwhm_nm = normalize_fwhm_nm(*obs, known_lambda, sname,
                                                 &ov.fwhm_warning)) {
              ov.fwhm_nm = *fwhm_nm;
              mp.fwhm_nm = *ov.fwhm_nm;
              mp.provenance += "+lit_fwhm";
            }
          }
          if (auto obs =
                  pick_preferred_observation(find_array_field(props, "PLQY"))) {
            const std::string u = io::to_lower_ascii(obs->unit);
            const bool is_pct =
                (u.find('%') != std::string::npos || obs->value > 1.0);
            ov.plqy = is_pct ? (obs->value / 100.0) : obs->value;
            mp.plqy = *ov.plqy;
            mp.provenance += "+lit_plqy";
          }
          if (auto obs =
                  pick_preferred_observation(find_array_field(props, "mu_e"))) {
            ov.mu_e_m2_vs = normalize_mobility_m2_vs(*obs);
            mp.mu_e_m2_vs = *ov.mu_e_m2_vs;
            mp.provenance += "+lit_mue";
          }
          if (auto obs =
                  pick_preferred_observation(find_array_field(props, "mu_h"))) {
            ov.mu_h_m2_vs = normalize_mobility_m2_vs(*obs);
            mp.mu_h_m2_vs = *ov.mu_h_m2_vs;
            mp.provenance += "+lit_muh";
          }
        }
        lit_materials[sname] = mp;
        if (!sid.empty()) {
          overlays_by_id[sid] = ov;
        }
      }
    }

    for (const auto &dev : *devices) {
      if (!dev.is_object() || safe_get_string(dev, "label") != device_label) {
        continue;
      }
      std::string stack_str;
      if (const json *stack_arr = find_array_field(dev, "stack");
          stack_arr != nullptr && !stack_arr->empty()) {
        stack_str = safe_get_string((*stack_arr)[0], "value");
      }
      if (stack_str.empty()) {
        return std::nullopt;
      }

      assembled_device_bundle bundle = io::parse_device_stack(
          stack_str, device_label, prior_lib_, lit_materials);

      // Apply sample_ids linked literature overlays ONLY to matching layer(s),
      // and NEVER allow pure HTL/ETL/host samples to overwrite EML emission
      // properties.
      if (const json *sample_ids = find_array_field(dev, "sample_ids")) {
        for (const auto &sid_j : *sample_ids) {
          if (!sid_j.is_string()) {
            continue;
          }
          const auto it = overlays_by_id.find(sid_j.get<std::string>());
          if (it == overlays_by_id.end()) {
            continue;
          }
          const auto &ov = it->second;
          if (!ov.fwhm_warning.empty()) {
            bundle.warnings.push_back(ov.fwhm_warning);
          }
          const std::string norm_s =
              prior_material_library::normalize_key(ov.sample_name);
          if (norm_s.empty()) {
            continue;
          }
          const bool sample_non_emitting =
              is_non_emitting_role(ov.resolved_role);

          for (auto &l : bundle.stack.layers) {
            const std::string norm_l =
                prior_material_library::normalize_key(l.label);
            const bool exact_layer =
                (norm_s == norm_l) ||
                (l.is_emitting && norm_l.size() >= 4U &&
                 norm_s.find(norm_l) != std::string::npos);
            if (exact_layer) {
              const bool apply_em = l.is_emitting && !sample_non_emitting;
              apply_lit_overlay(ov, l.material, true, apply_em);
              continue;
            }
            if (l.is_emitting && l.label.find(':') != std::string::npos) {
              const auto comp_keys = split_layer_components_norm(l.label);
              const bool comp_match =
                  std::find(comp_keys.begin(), comp_keys.end(), norm_s) !=
                  comp_keys.end();
              if (comp_match && !sample_non_emitting) {
                // Emitting guest component matched inside a host:guest blend:
                // apply emission properties without overwriting host matrix
                // HOMO/LUMO/mobility.
                apply_lit_overlay(ov, l.material, false, true);
              }
            }
          }
        }
      }

      if (const json *cie_arr = find_array_field(dev, "CIE");
          cie_arr != nullptr && !cie_arr->empty()) {
        const std::string ev_txt = safe_get_string((*cie_arr)[0], "evidence");
        static const std::regex k_el_peak_re(
            R"((?:peak(?:ing)?|emission|maximum)\s*(?:at|of)?\s*(\d{3}(?:\.\d+)?)\s*nm)",
            std::regex::icase);
        std::smatch pm;
        if (std::regex_search(ev_txt, pm, k_el_peak_re)) {
          if (auto peak_nm = io::try_parse_double(pm[1].str())) {
            if (*peak_nm >= 380.0 && *peak_nm <= 760.0) {
              for (auto &l : bundle.stack.layers) {
                if (l.is_emitting && l.material.provenance.find("lit_lambda") ==
                                         std::string::npos) {
                  l.material.lambda_em_nm = *peak_nm;
                  l.material.provenance += "+lit_el_peak";
                  break;
                }
              }
            }
          }
        }

        if ((*cie_arr)[0].is_object()) {
          const auto val_it = (*cie_arr)[0].find("value");
          if (val_it != (*cie_arr)[0].end() && val_it->is_array() &&
              val_it->size() == 2U && (*val_it)[0].is_number() &&
              (*val_it)[1].is_number()) {
            bundle.target.cie_x_exp = (*val_it)[0].get<double>();
            bundle.target.cie_y_exp = (*val_it)[1].get<double>();
          }
        }
      }

      if (auto obs =
              pick_preferred_observation(find_array_field(dev, "Von"))) {
        bundle.target.von_exp_v = obs->value;
        // Parse literature turn-on criterion from conditions (falling back to
        // evidence), distinguishing luminance [cd/m^2] from current density
        // [mA/cm^2] (e.g., "voltage at 0.2 mA cm-2" in Tian 2020).
        auto parse_von_criterion = [&](const std::string &txt) -> bool {
          if (txt.empty()) {
            return false;
          }
          const std::string norm = io::normalize_unicode_chem(txt);
          static const std::regex k_von_curr_re(
              R"((\d+(?:\.\d+)?)\s*(m|u|\xC2\xB5|\xCE\xBC)?a\s*(?:/|\s*)\s*(c?m)\s*\^?\s*-?\s*2)",
              std::regex::icase);
          static const std::regex k_von_lum_re(
              R"((\d+(?:\.\d+)?)\s*(?:cd\s*(?:/|\s*|\xC2\xB7|\*)\s*m\s*\^?\s*-?\s*2|nits?\b))",
              std::regex::icase);
          std::smatch m;
          if (std::regex_search(norm, m, k_von_curr_re)) {
            if (auto val = io::try_parse_double(m[1].str());
                val.has_value() && *val > 0.0) {
              const std::string pfx  = io::to_lower_ascii(m[2].str());
              const std::string area = io::to_lower_ascii(m[3].str());
              double ma_cm2          = *val;
              if (area == "cm") {
                if (pfx == "u" || pfx == "\xC2\xB5" || pfx == "\xCE\xBC") {
                  ma_cm2 = (*val) * 1.0e-3;
                } else if (pfx.empty()) {
                  ma_cm2 = (*val) * 1.0e3;
                }
              } else { // A/m^2, mA/m^2, uA/m^2
                if (pfx == "m") {
                  ma_cm2 = (*val) * 1.0e-4;
                } else if (pfx == "u" || pfx == "\xC2\xB5" ||
                           pfx == "\xCE\xBC") {
                  ma_cm2 = (*val) * 1.0e-7;
                } else {
                  ma_cm2 = (*val) * constants::a_m2_to_ma_cm2;
                }
              }
              bundle.target.von_mode      = von_criterion::current_ma_cm2;
              bundle.target.von_threshold = ma_cm2;
              return true;
            }
          }
          if (std::regex_search(norm, m, k_von_lum_re)) {
            if (auto val = io::try_parse_double(m[1].str());
                val.has_value() && *val > 0.0) {
              bundle.target.von_mode      = von_criterion::luminance_cd_m2;
              bundle.target.von_threshold = *val;
              return true;
            }
          }
          return false;
        };
        if (!parse_von_criterion(obs->conditions)) {
          (void)parse_von_criterion(obs->evidence);
        }
      }

      if (const json *eqe_arr = find_array_field(dev, "EQE")) {
        static const std::regex k_max_re(R"(\b(?:max|maximum|peak)\b)",
                                         std::regex::icase);
        static const std::regex k_1000_re(R"((?:^|[^\d,])1,?000(?![\d,]))");
        static const std::regex k_1000_lum_re(
            R"((?:^|[^\d,])1,?000(?![\d,])\s*(?:cd\s*(?:/|\s*|\xC2\xB7|\*)\s*m|nits?\b))",
            std::regex::icase);
        static const std::regex k_lum_re(
            R"(\b(?:cd\s*(?:/|\s*|\xC2\xB7|\*)\s*m|nits?\b|luminance\b|brightness\b))",
            std::regex::icase);
        static const std::regex k_1000_curr_re(
            R"((?:^|[^\d,])1,?000(?![\d,])\s*(?:(?:m|u|\xC2\xB5|\xCE\xBC)?a\s*(?:/|\s*)\s*c?m))",
            std::regex::icase);
        static const std::regex k_curr_re(
            R"(\b(?:(?:m|u|\xC2\xB5|\xCE\xBC)?a\s*/\s*c?m|(?:m|u|\xC2\xB5|\xCE\xBC)a\s*c?m\s*\^?\s*-?\s*2|a\s+c?m\s*\^?\s*-\s*2|current\s+density\b))",
            std::regex::icase);

        double explicit_max = -1.0;
        double overall_max  = -1.0;
        for (const auto &obs : *eqe_arr) {
          if (!obs.is_object()) {
            continue;
          }
          const auto val_it = obs.find("value");
          if (val_it == obs.end()) {
            continue;
          }
          const auto num = parse_numeric_value(*val_it);
          if (!num.has_value()) {
            continue;
          }
          double val = *num;
          const std::string u =
              io::to_lower_ascii(safe_get_string(obs, "unit"));
          if (u.find('%') == std::string::npos && val > 0.0 && val <= 1.0) {
            val *= 100.0;
          }
          overall_max = std::max(overall_max, val);
          const std::string cond =
              io::normalize_unicode_chem(safe_get_string(obs, "conditions"));
          if (std::regex_search(cond, k_max_re)) {
            explicit_max = std::max(explicit_max, val);
          } else if (std::regex_search(cond, k_1000_lum_re) ||
                     (std::regex_search(cond, k_1000_re) &&
                      std::regex_search(cond, k_lum_re) &&
                      !std::regex_search(cond, k_1000_curr_re) &&
                      !std::regex_search(cond, k_curr_re))) {
            bundle.target.eqe_1000_exp_pct = val;
          }
        }
        if (explicit_max > 0.0) {
          bundle.target.eqe_max_exp_pct = explicit_max;
        } else if (overall_max > 0.0) {
          bundle.target.eqe_max_exp_pct = overall_max;
        }
        if (bundle.target.eqe_1000_exp_pct > 0.0 &&
            bundle.target.eqe_max_exp_pct < bundle.target.eqe_1000_exp_pct) {
          bundle.target.eqe_max_exp_pct = bundle.target.eqe_1000_exp_pct;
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

} // namespace sim
