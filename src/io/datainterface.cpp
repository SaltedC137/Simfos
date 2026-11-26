#include "io/datainterface.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <regex>
#include <sstream>

#include "base/constants.hpp"
#include "utils/check.hpp"

namespace sim {
namespace {

using json = nlohmann::json;

layer_role parse_role(const std::string &r) {
  std::string low = r;
  std::transform(low.begin(), low.end(), low.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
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

std::string trim_ws(const std::string &s) {
  const auto first = s.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) {
    return "";
  }
  const auto last = s.find_last_not_of(" \t\r\n");
  return s.substr(first, last - first + 1);
}

// Picks preferred experimental numeric value from an OLED observation array:
// prefers experimental (UPS/CV/PESA/Table) over DFT calculations.
std::optional<double> pick_preferred_numeric(const json &obs_array) {
  if (!obs_array.is_array() || obs_array.empty()) {
    return std::nullopt;
  }
  std::optional<double> fallback;
  for (const auto &item : obs_array) {
    if (!item.is_object() || !item.contains("value") ||
        !item["value"].is_number()) {
      continue;
    }
    const double val = item["value"].get<double>();
    if (!fallback.has_value()) {
      fallback = val;
    }
    const std::string cond = item.value("conditions", "");
    std::string low        = cond;
    std::transform(low.begin(), low.end(), low.begin(), [](unsigned char c) {
      return static_cast<char>(std::tolower(c));
    });
    const bool is_dft = (low.find("dft") != std::string::npos ||
                         low.find("b3lyp") != std::string::npos ||
                         low.find("calculated") != std::string::npos);
    if (!is_dft) {
      return val;
    }
  }
  return fallback;
}

} // namespace

std::string prior_material_library::normalize_key(const std::string &name) {
  std::string out;
  out.reserve(name.size());
  for (unsigned char c : name) {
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
      mat.name    = entry.value("name", "");
      mat.role    = parse_role(entry.value("role", "unknown"));
      mat.homo_ev = entry.value("homo_ev", -5.6);
      mat.lumo_ev = entry.value("lumo_ev", -2.4);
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
  bundle.stack.name          = device_label;
  bundle.target.device_label = device_label;

  // Split by '/'
  std::vector<std::string> tokens;
  std::stringstream ss(stack_str);
  std::string tok;
  while (std::getline(ss, tok, '/')) {
    const std::string t = trim_ws(tok);
    if (!t.empty()) {
      tokens.push_back(t);
    }
  }

  const std::regex thick_re(R"(([\d\.]+)\s*nm)", std::regex::icase);
  const std::regex parens_re(R"(\([^)]*\))");
  bool has_eil_modifier = false;

  auto find_mat =
      [&](const std::string &name) -> std::optional<material_params> {
    // 1. Literature materials take precedence.
    std::string norm;
    for (unsigned char c : name) {
      if (std::isalnum(c)) {
        norm.push_back(static_cast<char>(std::tolower(c)));
      }
    }
    for (const auto &kv : lit_materials) {
      std::string kn;
      for (unsigned char c : kv.first) {
        if (std::isalnum(c)) {
          kn.push_back(static_cast<char>(std::tolower(c)));
        }
      }
      if (kn == norm) {
        return kv.second;
      }
    }
    // 2. Fall back to prior library.
    return prior_lib.lookup(name);
  };

  for (std::size_t idx = 0; idx < tokens.size(); ++idx) {
    const std::string &raw = tokens[idx];
    double thick_nm        = 20.0;
    std::smatch m;
    if (std::regex_search(raw, m, thick_re)) {
      thick_nm = std::stod(m[1].str());
    }

    const std::string mat_name =
        trim_ws(std::regex_replace(raw, parens_re, ""));
    std::string low_name = mat_name;
    std::transform(
        low_name.begin(), low_name.end(), low_name.begin(),
        [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

    // Anode detection
    if (idx == 0 &&
        (low_name == "ito" || low_name.find("ito") != std::string::npos)) {
      if (auto p = prior_lib.lookup("ITO")) {
        bundle.stack.anode_work_func_ev = p->homo_ev;
        bundle.stack.anode_n            = p->refractive_index_n;
        bundle.stack.anode_k            = p->extinction_coeff_k;
      }
      if (std::regex_search(raw, m, thick_re)) {
        bundle.stack.anode_thickness_nm = thick_nm;
      }
      continue;
    }

    // Cathode detection
    if (idx + 1 == tokens.size() &&
        (low_name == "al" || low_name == "ag" || low_name == "au")) {
      if (auto p = prior_lib.lookup(mat_name)) {
        if (!has_eil_modifier) {
          bundle.stack.cathode_work_func_ev = p->homo_ev;
        }
        bundle.stack.cathode_n = p->refractive_index_n;
        bundle.stack.cathode_k = p->extinction_coeff_k;
      }
      if (std::regex_search(raw, m, thick_re)) {
        bundle.stack.cathode_thickness_nm = thick_nm;
      }
      continue;
    }

    // Effective work-function modifiers (thin Liq / LiF EIL <= 3 nm):
    // adjust cathode effective work function for electron injection and skip
    // creating a numerically stiff 1-2 nm insulator in 1D continuum DD.
    if ((low_name == "liq" || low_name == "lif") && thick_nm <= 3.5) {
      bundle.stack.cathode_work_func_ev = -2.90;
      has_eil_modifier                  = true;
      bundle.warnings.push_back(
          "Folded ultrathin EIL '" + mat_name + "' (" +
          std::to_string(thick_nm) +
          " nm) into cathode effective work function (-2.90 eV)");
      continue;
    }
    // Thin HAT-CN HIL acts as charge-generation contact modifier improving hole
    // injection.
    if (low_name == "hat-cn" || low_name == "hatcn") {
      bundle.stack.anode_work_func_ev = -5.35;
      bundle.warnings.emplace_back(
          "Folded charge-generation HIL 'HAT-CN' into "
          "effective anode injection level (-5.35 eV)");
      continue;
    }

    layer_spec layer{};
    layer.label        = mat_name;
    layer.thickness_nm = thick_nm;

    // Check if blend / exciplex / doped EML (contains ':').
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

      // Start from direct blend match in literature if available (e.g.
      // "DEX:PO-T2T exciplex").
      material_params eff{};
      eff.name       = mat_name;
      eff.role       = layer_role::eml;
      eff.provenance = "blend_effective_medium";

      std::optional<material_params> donor_m;
      std::optional<material_params> acceptor_m;
      std::optional<material_params> dopant_m;
      if (!comps.empty()) {
        donor_m = find_mat(comps[0]);
      }
      if (comps.size() >= 2) {
        acceptor_m = find_mat(comps[1]);
      }
      if (comps.size() >= 3) {
        dopant_m = find_mat(comps[2]);
      }

      // Exciplex / bipolar host effective-medium rule:
      // Hole channel follows highest HOMO (donor), electron channel follows
      // deepest LUMO (acceptor).
      if (donor_m && acceptor_m) {
        eff.homo_ev    = std::max(donor_m->homo_ev, acceptor_m->homo_ev);
        eff.lumo_ev    = std::min(donor_m->lumo_ev, acceptor_m->lumo_ev);
        eff.mu_h_m2_vs = 0.5 * donor_m->mu_h_m2_vs;
        eff.mu_e_m2_vs = 0.5 * acceptor_m->mu_e_m2_vs;
        eff.pf_beta_h  = donor_m->pf_beta_h;
        eff.pf_beta_e  = acceptor_m->pf_beta_e;
        eff.relative_permittivity = 0.5 * (donor_m->relative_permittivity +
                                           acceptor_m->relative_permittivity);
        eff.refractive_index_n    = 0.5 * (donor_m->refractive_index_n +
                                        acceptor_m->refractive_index_n);
        eff.langevin_prefactor =
            0.20;                // Typical reduced Langevin for exciplex blends
        eff.delta_est_ev = 0.02; // Exciplex small Delta E_ST
      } else if (donor_m) {
        eff      = *donor_m;
        eff.name = mat_name;
        bundle.imputed_fields.push_back(mat_name + ":partial_blend_fallback");
      } else {
        bundle.imputed_fields.push_back(mat_name + ":full_default_baseline");
      }

      if (dopant_m) {
        eff.lambda_em_nm = dopant_m->lambda_em_nm;
        eff.fwhm_nm      = dopant_m->fwhm_nm;
        eff.plqy         = dopant_m->plqy;
        eff.t1_ev        = dopant_m->t1_ev;
        eff.delta_est_ev = dopant_m->delta_est_ev;
      }

      // Overlay any direct literature observation for the blend itself (e.g.
      // T1, lambda_em).
      for (const auto &kv : lit_materials) {
        std::string lk = kv.first;
        std::transform(lk.begin(), lk.end(), lk.begin(), [](unsigned char c) {
          return static_cast<char>(std::tolower(c));
        });
        if (lk.find(low_name) != std::string::npos) {
          if (kv.second.lambda_em_nm > 380.0) {
            eff.lambda_em_nm = kv.second.lambda_em_nm;
          }
          if (kv.second.t1_ev > 0.5) {
            eff.t1_ev = kv.second.t1_ev;
          }
          if (kv.second.plqy > 0.0 &&
              kv.second.provenance.find("lit_plqy") != std::string::npos) {
            eff.plqy = kv.second.plqy;
          }
          eff.provenance = "literature+effective_medium";
        }
      }

      layer.material    = eff;
      layer.role        = layer_role::eml;
      layer.is_emitting = true;
    } else {
      if (auto found = find_mat(mat_name)) {
        layer.material = *found;
        layer.role     = found->role;
      } else {
        layer.material.name       = mat_name;
        layer.material.provenance = "imputed_default";
        bundle.imputed_fields.push_back(mat_name + ":all_params");
      }
    }

    bundle.stack.layers.push_back(std::move(layer));
  }

  // Ensure at least one layer is marked emitting.
  bool any_eml = false;
  for (const auto &l : bundle.stack.layers) {
    if (l.is_emitting) {
      any_eml = true;
      break;
    }
  }
  if (!any_eml && !bundle.stack.layers.empty()) {
    bundle.stack.layers[bundle.stack.layers.size() / 2].is_emitting = true;
    bundle.stack.layers[bundle.stack.layers.size() / 2].role = layer_role::eml;
  }

  // Apply physical Integer Charge Transfer (ICT) Fermi-level pinning at
  // metal/organic contacts (Braun, Salaneck & Fahlman, Adv. Mater. 2009):
  // the electrode Fermi level pins near the adjacent organic transport level
  // rather than exceeding the band edge by > 0.5 eV.
  if (!bundle.stack.layers.empty()) {
    const double first_homo = bundle.stack.layers.front().material.homo_ev;
    if (bundle.stack.anode_work_func_ev < first_homo + 0.05) {
      bundle.stack.anode_work_func_ev = first_homo + 0.05;
    }
    const double last_lumo = bundle.stack.layers.back().material.lumo_ev;
    if (bundle.stack.cathode_work_func_ev > last_lumo - 0.05) {
      bundle.stack.cathode_work_func_ev = last_lumo - 0.05;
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

    // Build lookup map of literature-extracted materials merged over prior
    // defaults.
    std::unordered_map<std::string, material_params> lit_materials;
    if (data.contains("materials") && data["materials"].is_array()) {
      for (const auto &m : data["materials"]) {
        const std::string sname = m.value("sample_name", "");
        if (sname.empty()) {
          continue;
        }

        material_params mp =
            prior_lib_.lookup(sname).value_or(material_params{});
        mp.name       = sname;
        mp.provenance = "literature";

        if (m.contains("properties") && m["properties"].is_object()) {
          const auto &props = m["properties"];
          if (auto v =
                  pick_preferred_numeric(props.value("HOMO", json::array()))) {
            mp.homo_ev = (*v > 0.0) ? -(*v) : *v;
          }
          if (auto v =
                  pick_preferred_numeric(props.value("LUMO", json::array()))) {
            mp.lumo_ev = (*v > 0.0) ? -(*v) : *v;
          }
          if (auto v =
                  pick_preferred_numeric(props.value("T1", json::array()))) {
            mp.t1_ev = *v;
          }
          if (auto v = pick_preferred_numeric(
                  props.value("deltaEST", json::array()))) {
            mp.delta_est_ev = *v;
          }
          if (auto v = pick_preferred_numeric(
                  props.value("lambda_em", json::array()))) {
            mp.lambda_em_nm = *v;
          }
          if (auto v =
                  pick_preferred_numeric(props.value("FWHM", json::array()))) {
            mp.fwhm_nm = *v;
          }
          if (auto v =
                  pick_preferred_numeric(props.value("PLQY", json::array()))) {
            mp.plqy = (*v > 1.0) ? (*v / 100.0) : *v;
            mp.provenance += "+lit_plqy";
          }
          if (auto v =
                  pick_preferred_numeric(props.value("mu_e", json::array()))) {
            mp.mu_e_m2_vs = (*v) * constants::cm2_to_m2;
          }
          if (auto v =
                  pick_preferred_numeric(props.value("mu_h", json::array()))) {
            mp.mu_h_m2_vs = (*v) * constants::cm2_to_m2;
          }
        }
        lit_materials[sname] = mp;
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

      // Extract experimental ground-truth targets for inversion / verification.
      if (auto v = pick_preferred_numeric(dev.value("Von", json::array()))) {
        bundle.target.von_exp_v = *v;
      }
      if (dev.contains("EQE") && dev["EQE"].is_array()) {
        for (const auto &obs : dev["EQE"]) {
          if (!obs.contains("value") || !obs["value"].is_number()) {
            continue;
          }
          const double val       = obs["value"].get<double>();
          const std::string cond = obs.value("conditions", "");
          if (cond.find("1000") != std::string::npos) {
            bundle.target.eqe_1000_exp_pct = val;
          } else if (val > bundle.target.eqe_max_exp_pct) {
            bundle.target.eqe_max_exp_pct = val;
          }
        }
      }
      if (dev.contains("CIE") && dev["CIE"].is_array() && !dev["CIE"].empty()) {
        const auto &val = dev["CIE"][0]["value"];
        if (val.is_array() && val.size() == 2 && val[0].is_number() &&
            val[1].is_number()) {
          bundle.target.cie_x_exp = val[0].get<double>();
          bundle.target.cie_y_exp = val[1].get<double>();
        }
      }

      return bundle;
    }
  } catch (...) {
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
        (device_label + "_calibration.json");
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
  j["layers"]               = json::array();
  for (const auto &l : stack.layers) {
    j["layers"].push_back({
        {"label", l.label},
        {"role", role_to_string(l.role)},
        {"thickness_nm", l.thickness_nm},
        {"is_emitting", l.is_emitting},
        {"homo_ev", l.material.homo_ev},
        {"lumo_ev", l.material.lumo_ev},
        {"mu_h_cm2_vs", l.material.mu_h_m2_vs / constants::cm2_to_m2},
        {"mu_e_cm2_vs", l.material.mu_e_m2_vs / constants::cm2_to_m2},
        {"langevin_prefactor", l.material.langevin_prefactor},
        {"plqy", l.material.plqy},
        {"lambda_em_nm", l.material.lambda_em_nm},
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
      {"charge_balance_gamma", res.electrical.final_state.charge_balance_gamma},
  };
  j["electrical"]["iv_curve"] = json::array();
  for (const auto &pt : res.electrical.iv_curve) {
    j["electrical"]["iv_curve"].push_back({
        {"voltage_v", pt.voltage_v},
        {"j_ma_cm2", pt.j_total_ma_cm2},
        {"gamma", pt.charge_balance_gamma},
        {"luminance_cd_m2", pt.luminance_cd_m2},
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
  j["calibrated_stack"] = json::parse(to_json_string(res.calibrated_stack, -1));
  j["calibrated_sim"]   = json::parse(to_json_string(res.calibrated_sim, -1));
  return j.dump(indent);
}

} // namespace sim
