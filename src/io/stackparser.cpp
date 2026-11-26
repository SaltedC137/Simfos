#include "io/stackparser.hpp"

#include <algorithm>
#include <optional>
#include <regex>
#include <sstream>
#include <utility>
#include <vector>

namespace sim::io {
namespace {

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

// Strips ONLY modifier parentheses (thickness nm/A, wt%, vol%, ratios 1:1),
// strictly preserving chemical ligand groups like Ir(MDQ)2(acac) and Ir(ppy)3.
std::string strip_modifier_parens(const std::string &raw, double &wt_pct_out) {
  static const std::regex k_wt_re(R"(([\d\.]+)\s*wt\s*%)", std::regex::icase);
  static const std::regex k_num_unit_re(R"(^\s*[\d\.]+\s*(a|nm|um)?\s*$)");
  std::smatch wm;
  if (std::regex_search(raw, wm, k_wt_re)) {
    if (auto v = try_parse_double(wm[1].str())) {
      wt_pct_out = *v;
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
        const bool is_modifier  = (low.find("nm") != std::string::npos ||
                                  low.find("wt%") != std::string::npos ||
                                  low.find("wt %") != std::string::npos ||
                                  low.find("vol%") != std::string::npos ||
                                  low.find('%') != std::string::npos ||
                                  low.find(':') != std::string::npos ||
                                  low.find("ratio") != std::string::npos ||
                                  low.find("angstrom") != std::string::npos ||
                                  low.find("x=") != std::string::npos ||
                                  std::regex_search(low, k_num_unit_re));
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

std::optional<double> parse_thickness_nm(const std::string &raw) {
  static const std::regex k_nm_re(R"(([\d\.]+)\s*nm)", std::regex::icase);
  std::smatch m;
  if (std::regex_search(raw, m, k_nm_re)) {
    if (auto v = try_parse_double(m[1].str())) {
      return v;
    }
  }
  static const std::regex k_ang_re(R"(([\d\.]+)\s*(?:A|angstrom)\b)");
  if (std::regex_search(raw, m, k_ang_re)) {
    if (auto v = try_parse_double(m[1].str())) {
      return (*v) * 0.1;
    }
  }
  return std::nullopt;
}

std::string strip_leading_conc_prefix(const std::string &comp,
                                      double &wt_pct_out) {
  static const std::regex k_prefix_re(
      R"(^\s*([\d\.]+)\s*(?:wt|vol|mol)?\s*%\s*(.+)$)", std::regex::icase);
  std::smatch m;
  if (std::regex_match(comp, m, k_prefix_re)) {
    if (auto v = try_parse_double(m[1].str())) {
      wt_pct_out = *v;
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

} // namespace

assembled_device_bundle parse_device_stack(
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

    // 1. Anode detection.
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

    // 2. Cathode detection.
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

    // 3. Ultrathin tunneling EIL (Liq / LiF <= 3.5 nm).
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
      std::string msg                   = "Folded ultrathin EIL '";
      msg += mat_name;
      msg += "' into cathode effective work function";
      bundle.warnings.push_back(std::move(msg));
      continue;
    }

    // 4. Charge-generation HIL (HAT-CN, MoO3): fold electrically into anode
    //    injection level, keep as optical_only layer in TMM cavity.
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
      std::string msg = "Folded charge-generation HIL '";
      msg += mat_name;
      msg += "' into anode injection level while preserving optical layer";
      bundle.warnings.push_back(std::move(msg));
      continue;
    }

    layer_spec layer{};
    layer.label                      = mat_name;
    layer.thickness_nm               = thick_nm;
    layer.material.doping_wt_percent = wt_pct;

    // 5. Look up FULL mat_name in prior_lib before splitting on ':' so known
    //    compounds like PEDOT:PSS resolve as HIL while blends still merge.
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

    // 6. Composite / blend / electrically doped layer (contains ':').
    if (has_colon) {
      std::vector<std::string> comps;
      std::stringstream cs(mat_name);
      std::string cpart;
      while (std::getline(cs, cpart, ':')) {
        const std::string ct = trim_ws(cpart);
        if (!ct.empty()) {
          comps.push_back(ct);
        }
      }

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
            eff.role                          = layer_role::etl;
            eff.doping_net_m3                 = +5.0e22;
            eff.provenance                    = "n_doped_etl";
            bundle.stack.cathode_work_func_ev = eff.lumo_ev - 0.05;
            has_eil_modifier                  = true;
          } else {
            eff.role                        = layer_role::htl;
            eff.doping_net_m3               = -5.0e22;
            eff.provenance                  = "p_doped_htl";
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
            std::string msg = "Emitter dopant '";
            msg += dop_name;
            msg += "' in '";
            msg += mat_name;
            msg += "' not found in prior or literature library";
            bundle.warnings.push_back(std::move(msg));
            bundle.imputed_fields.push_back(dop_name + ":dopant_missing");
          }
        }
        eff.doping_wt_percent = comp_wt;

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
          const double e_ex =
              std::clamp((eff.lumo_ev - eff.homo_ev) + 0.05, 1.85, 2.95);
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

} // namespace sim::io
