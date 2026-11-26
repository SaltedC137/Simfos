#include "io/jsonprovider.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <optional>
#include <regex>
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
};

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
  if (u.find("um") != std::string::npos || u.find("µm") != std::string::npos) {
    return obs.value * 1000.0;
  }
  return obs.value;
}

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
    const json doc  = json::parse(ifs);
    const json data = doc.contains("data") ? doc["data"] : doc;
    if (!data.contains("devices") || !data["devices"].is_array()) {
      return std::nullopt;
    }

    std::unordered_map<std::string, material_params> lit_materials;
    std::unordered_map<std::string, lit_material_overlay> overlays_by_id;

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
            const std::string u = io::to_lower_ascii(obs->unit);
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

      assembled_device_bundle bundle = io::parse_device_stack(
          stack_str, device_label, prior_lib_, lit_materials);

      // Apply exact sample_ids linked literature overlays to the EML.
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

      if (dev.contains("CIE") && dev["CIE"].is_array() && !dev["CIE"].empty()) {
        const std::string ev_txt = dev["CIE"][0].value("evidence", "");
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
      }

      if (auto obs =
              pick_preferred_observation(dev.value("Von", json::array()))) {
        bundle.target.von_exp_v = obs->value;
      }

      if (dev.contains("EQE") && dev["EQE"].is_array()) {
        static const std::regex k_max_re(R"(\b(?:max|maximum|peak)\b)",
                                         std::regex::icase);
        static const std::regex k_1000_re(R"(\b1000\b)");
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
          const std::string u = io::to_lower_ascii(obs.value("unit", ""));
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

} // namespace sim
