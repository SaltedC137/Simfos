#include "io/stackparser.hpp"

#include <algorithm>
#include <cctype>
#include <optional>
#include <regex>
#include <sstream>
#include <utility>
#include <vector>

#include "base/constants.hpp"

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

// Strips ONLY modifier parentheses (thickness nm/A, wt%, vol%, ratios 1:1)
// using parenthesis nesting depth matching, strictly preserving chemical
// ligand groups like Ir(MDQ)2(acac) and Ir(ppy)3.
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
      std::size_t close = std::string::npos;
      int depth         = 1;
      for (std::size_t j = i + 1U; j < raw.size(); ++j) {
        if (raw[j] == '(') {
          ++depth;
        } else if (raw[j] == ')') {
          --depth;
          if (depth == 0) {
            close = j;
            break;
          }
        }
      }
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

bool has_ascii_word(const std::string &haystack, const std::string &word) {
  std::size_t pos = haystack.find(word);
  while (pos != std::string::npos) {
    const bool left_ok =
        (pos == 0U ||
         !std::isalnum(static_cast<unsigned char>(haystack[pos - 1U])));
    const std::size_t end = pos + word.size();
    const bool right_ok =
        (end >= haystack.size() ||
         !std::isalnum(static_cast<unsigned char>(haystack[end])));
    if (left_ok && right_ok) {
      return true;
    }
    pos = haystack.find(word, pos + 1U);
  }
  return false;
}

struct electrode_defaults {
  const char *canonical_name;
  double work_function_ev;
  double n;
  double k;
};

std::optional<electrode_defaults> detect_anode(const std::string &low_name,
                                               const std::string &norm_key) {
  if (norm_key == "ito" || has_ascii_word(low_name, "ito")) {
    return electrode_defaults{"ITO", -4.80, 1.85, 0.008};
  }
  if (norm_key == "fto" || has_ascii_word(low_name, "fto")) {
    return electrode_defaults{"FTO", -4.70, 1.95, 0.008};
  }
  if (norm_key == "izo" || has_ascii_word(low_name, "izo")) {
    return electrode_defaults{"IZO", -4.90, 2.00, 0.010};
  }
  return std::nullopt;
}

std::optional<electrode_defaults> detect_cathode(const std::string &mat_name,
                                                 const std::string &norm_key) {
  if (norm_key == "al" || norm_key == "aluminum" || norm_key == "aluminium") {
    return electrode_defaults{"Al", -4.25, 0.85, 6.20};
  }
  if (norm_key == "ag" || norm_key == "silver") {
    return electrode_defaults{"Ag", -4.30, 0.13, 3.10};
  }
  if (norm_key == "au" || norm_key == "gold") {
    return electrode_defaults{"Au", -5.10, 0.62, 2.08};
  }
  if (norm_key == "mgag" || norm_key == "agmg") {
    return electrode_defaults{"Mg:Ag", -3.70, 0.35, 4.50};
  }
  if (norm_key == "mg" || norm_key == "magnesium") {
    return electrode_defaults{"Mg", -3.66, 0.40, 4.80};
  }
  if (norm_key == "ca" || norm_key == "calcium") {
    return electrode_defaults{"Ca", -2.90, 0.35, 2.30};
  }
  if (norm_key == "ba" || norm_key == "barium") {
    return electrode_defaults{"Ba", -2.70, 0.90, 2.10};
  }
  if (norm_key == "yb" || norm_key == "ytterbium") {
    return electrode_defaults{"Yb", -2.60, 1.15, 2.40};
  }
  // Composite alloy cathode with concentration prefix (e.g. "Mg:10% Ag").
  if (mat_name.find(':') != std::string::npos) {
    std::vector<std::string> parts;
    std::stringstream cs(mat_name);
    std::string part;
    while (std::getline(cs, part, ':')) {
      double dummy          = 0.0;
      const std::string cln = strip_leading_conc_prefix(part, dummy);
      if (!cln.empty()) {
        parts.push_back(prior_material_library::normalize_key(cln));
      }
    }
    if (parts.size() == 2U && ((parts[0] == "mg" && parts[1] == "ag") ||
                               (parts[0] == "ag" && parts[1] == "mg"))) {
      return electrode_defaults{"Mg:Ag", -3.70, 0.35, 4.50};
    }
  }
  return std::nullopt;
}

bool is_low_wf_cathode_interlayer(const std::string &norm_key) {
  return norm_key == "ca" || norm_key == "ba" || norm_key == "yb";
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

bool is_emitting_guest_material(const material_params &m) noexcept {
  if (m.role == layer_role::eml) {
    return true;
  }
  if (m.role == layer_role::unknown) {
    return m.provenance.find("lit_lambda") != std::string::npos ||
           m.provenance.find("lit_plqy") != std::string::npos ||
           m.provenance.find("lit_dest") != std::string::npos;
  }
  return false;
}

bool is_non_emitting_role(layer_role r) noexcept {
  return r == layer_role::anode || r == layer_role::hil ||
         r == layer_role::htl || r == layer_role::ebl ||
         r == layer_role::host || r == layer_role::hbl ||
         r == layer_role::etl || r == layer_role::eil ||
         r == layer_role::cathode;
}

// Effective-medium blend of two optional dispersion tables. Returns an empty
// table when neither component carries dispersion data (100% scalar fallback).
nk_dispersion_table blend_dispersion_tables(const material_params &a,
                                            const material_params &b,
                                            double weight_a) {
  if (a.dispersion_nk.empty() && b.dispersion_nk.empty()) {
    return {};
  }
  const auto &grid = !a.dispersion_nk.empty() ? a.dispersion_nk.wavelengths_nm
                                              : b.dispersion_nk.wavelengths_nm;
  nk_dispersion_table out{};
  out.wavelengths_nm = grid;
  out.n.resize(grid.size());
  out.k.resize(grid.size());
  const double wb = 1.0 - weight_a;
  for (std::size_t i = 0; i < grid.size(); ++i) {
    double na = 0.0, ka = 0.0, nb = 0.0, kb = 0.0;
    a.dispersion_nk.evaluate(grid[i], a.refractive_index_n,
                             a.extinction_coeff_k, na, ka);
    b.dispersion_nk.evaluate(grid[i], b.refractive_index_n,
                             b.extinction_coeff_k, nb, kb);
    out.n[i] = weight_a * na + wb * nb;
    out.k[i] = weight_a * ka + wb * kb;
  }
  return out;
}

} // namespace

assembled_device_bundle parse_device_stack(
    const std::string &stack_str, const std::string &device_label,
    const prior_material_library &prior_lib,
    const std::unordered_map<std::string, material_params> &lit_materials) {
  assembled_device_bundle bundle{};
  bundle.stack.name          = device_label;
  bundle.target.device_label = device_label;
  if (auto sub_disp = prior_lib.lookup_dispersion("N-BK7")) {
    bundle.stack.substrate_dispersion_nk = std::move(*sub_disp);
  } else if (auto sub_disp = prior_lib.lookup_dispersion("glass")) {
    bundle.stack.substrate_dispersion_nk = std::move(*sub_disp);
  }

  const std::string norm_stack          = normalize_unicode_chem(stack_str);
  const std::vector<std::string> tokens = split_stack_tokens(norm_stack);
  bool has_eil_modifier                 = false;

  // Deterministic sorted view over lit_materials to avoid unordered_map order
  // ambiguity across platforms and runs.
  struct lit_entry {
    std::string norm_key;
    std::string raw_key;
    const material_params *params = nullptr;
  };
  std::vector<lit_entry> sorted_lit;
  sorted_lit.reserve(lit_materials.size());
  for (const auto &kv : lit_materials) {
    sorted_lit.push_back({prior_material_library::normalize_key(kv.first),
                          kv.first, &kv.second});
  }
  std::sort(sorted_lit.begin(), sorted_lit.end(),
            [](const lit_entry &a, const lit_entry &b) {
              if (a.norm_key != b.norm_key) {
                return a.norm_key < b.norm_key;
              }
              return a.raw_key < b.raw_key;
            });

  auto find_lit_exact =
      [&](const std::string &name) -> std::optional<material_params> {
    const std::string norm = prior_material_library::normalize_key(name);
    for (const auto &entry : sorted_lit) {
      if (entry.norm_key == norm) {
        return *entry.params;
      }
    }
    return std::nullopt;
  };

  auto find_mat =
      [&](const std::string &name) -> std::optional<material_params> {
    if (auto lit = find_lit_exact(name)) {
      if (lit->dispersion_nk.empty()) {
        if (auto disp = prior_lib.lookup_dispersion(name)) {
          lit->dispersion_nk = std::move(*disp);
        }
      }
      return lit;
    }
    return prior_lib.lookup(name);
  };

  for (std::size_t idx = 0; idx < tokens.size(); ++idx) {
    const std::string &raw      = tokens[idx];
    const auto thick_opt        = parse_thickness_nm(raw);
    const double thick_nm       = thick_opt.value_or(20.0);
    double wt_pct               = 0.0;
    const std::string stripped  = strip_modifier_parens(raw, wt_pct);
    const std::string mat_name  = strip_leading_conc_prefix(stripped, wt_pct);
    const std::string low_name  = to_lower_ascii(mat_name);
    const std::string norm_key  =
        prior_material_library::normalize_key(mat_name);

    // 1. Anode detection (ITO, FTO, IZO).
    if (idx == 0U) {
      if (auto anode = detect_anode(low_name, norm_key)) {
        if (auto p = prior_lib.lookup(anode->canonical_name)) {
          bundle.stack.anode_work_func_ev =
              (p->work_function_ev != 0.0) ? p->work_function_ev : p->homo_ev;
          bundle.stack.anode_n             = p->refractive_index_n;
          bundle.stack.anode_k             = p->extinction_coeff_k;
          bundle.stack.anode_dispersion_nk = p->dispersion_nk;
        } else {
          bundle.stack.anode_work_func_ev = anode->work_function_ev;
          bundle.stack.anode_n            = anode->n;
          bundle.stack.anode_k            = anode->k;
        }
        if (bundle.stack.anode_dispersion_nk.empty()) {
          if (auto disp = prior_lib.lookup_dispersion(anode->canonical_name)) {
            bundle.stack.anode_dispersion_nk = std::move(*disp);
          }
        }
        if (thick_opt.has_value()) {
          bundle.stack.anode_thickness_nm = *thick_opt;
        }
        continue;
      }
    }

    // 2. Terminal cathode detection (Al, Ag, Au, Mg:Ag, Ca, Ba, Yb, Mg).
    if (idx + 1U == tokens.size()) {
      if (auto cath = detect_cathode(mat_name, norm_key)) {
        auto p = prior_lib.lookup(cath->canonical_name);
        if (!p.has_value()) {
          p = prior_lib.lookup(mat_name);
        }
        if (p.has_value()) {
          if (!has_eil_modifier) {
            bundle.stack.cathode_work_func_ev =
                (p->work_function_ev != 0.0) ? p->work_function_ev : p->homo_ev;
          }
          bundle.stack.cathode_n             = p->refractive_index_n;
          bundle.stack.cathode_k             = p->extinction_coeff_k;
          bundle.stack.cathode_dispersion_nk = p->dispersion_nk;
        } else {
          if (!has_eil_modifier) {
            bundle.stack.cathode_work_func_ev = cath->work_function_ev;
          }
          bundle.stack.cathode_n = cath->n;
          bundle.stack.cathode_k = cath->k;
        }
        if (bundle.stack.cathode_dispersion_nk.empty()) {
          if (auto disp = prior_lib.lookup_dispersion(cath->canonical_name)) {
            bundle.stack.cathode_dispersion_nk = std::move(*disp);
          }
        }
        if (thick_opt.has_value()) {
          bundle.stack.cathode_thickness_nm = *thick_opt;
        }
        continue;
      }
    }

    // 2b. Low-WF metallic cathode interlayer immediately preceding a terminal
    //     cathode (e.g. Ca (5 nm)/Al (100 nm) or Yb (2 nm)/Ag (100 nm)).
    if (idx + 2U == tokens.size() && is_low_wf_cathode_interlayer(norm_key)) {
      double next_wt = 0.0;
      const std::string next_name = strip_leading_conc_prefix(
          strip_modifier_parens(tokens[idx + 1U], next_wt), next_wt);
      const std::string next_norm =
          prior_material_library::normalize_key(next_name);
      if (detect_cathode(next_name, next_norm).has_value()) {
        const auto cath = detect_cathode(mat_name, norm_key);
        double wf       = cath->work_function_ev;
        if (auto p = prior_lib.lookup(cath->canonical_name)) {
          if (p->work_function_ev != 0.0) {
            wf = p->work_function_ev;
          }
        }
        bundle.stack.cathode_work_func_ev = wf;
        has_eil_modifier                  = true;
        std::string msg = "Folded low-work-function cathode interlayer '";
        msg += mat_name;
        msg += "' into cathode effective work function";
        bundle.warnings.push_back(std::move(msg));
        continue;
      }
    }

    // 3. Ultrathin tunneling EIL (Liq / LiF / Cs2CO3 <= 3.5 nm).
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

    // 5. Direct material lookup before splitting on ':' so known colon-named
    //    compounds like PEDOT:PSS resolve directly (honoring lit_materials
    //    overrides first), while genuine blends still enter effective-medium
    //    assembly below.
    const bool has_colon = (mat_name.find(':') != std::string::npos);
    std::optional<material_params> direct;
    if (!has_colon) {
      direct = find_mat(mat_name);
    } else if (auto prior_direct = prior_lib.lookup(mat_name)) {
      if (auto lit_direct = find_lit_exact(mat_name)) {
        direct = *lit_direct;
        if (direct->role == layer_role::unknown) {
          direct->role = prior_direct->role;
        }
        if (direct->work_function_ev == 0.0) {
          direct->work_function_ev = prior_direct->work_function_ev;
        }
      } else {
        direct = *prior_direct;
      }
    } else if (auto lit_direct = find_lit_exact(mat_name);
               lit_direct.has_value() &&
               lit_direct->role != layer_role::unknown &&
               lit_direct->role != layer_role::eml &&
               lit_direct->role != layer_role::host) {
      direct = *lit_direct;
    }

    if (direct.has_value()) {
      layer.material = *direct;
      if (wt_pct > 0.0) {
        layer.material.doping_wt_percent = wt_pct;
      }
      layer.role = direct->role;
      if (layer.role == layer_role::eml) {
        layer.is_emitting = true;
      }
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
            // Flat-band Fermi offset consistent with N_D = 5e22 m^-3 in a
            // Gaussian DOS (sigma ~ 0.08 eV) without over-filling contact sites.
            bundle.stack.cathode_work_func_ev = eff.lumo_ev - 0.15;
            has_eil_modifier                  = true;
          } else {
            eff.role                        = layer_role::htl;
            eff.doping_net_m3               = -5.0e22;
            eff.provenance                  = "p_doped_htl";
            bundle.stack.anode_work_func_ev = eff.homo_ev + 0.15;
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

        double comp_wt = wt_pct;
        std::vector<std::string> clean_comps;
        std::vector<std::string> comp_keys;
        clean_comps.reserve(comps.size());
        comp_keys.reserve(comps.size());
        for (const auto &c : comps) {
          const std::string cln = strip_leading_conc_prefix(c, comp_wt);
          clean_comps.push_back(cln);
          comp_keys.push_back(prior_material_library::normalize_key(cln));
        }

        std::optional<material_params> m0;
        std::optional<material_params> m1;
        std::optional<material_params> dopant_m;
        if (!clean_comps.empty()) {
          m0 = find_mat(clean_comps[0]);
        }
        if (clean_comps.size() >= 2U) {
          m1 = find_mat(clean_comps[1]);
        }
        if (clean_comps.size() >= 3U) {
          dopant_m = find_mat(clean_comps[2]);
          if (!dopant_m.has_value()) {
            std::string msg = "Emitter dopant '";
            msg += clean_comps[2];
            msg += "' in '";
            msg += mat_name;
            msg += "' not found in prior or literature library";
            bundle.warnings.push_back(std::move(msg));
            bundle.imputed_fields.push_back(clean_comps[2] + ":dopant_missing");
          }
        }
        eff.doping_wt_percent = comp_wt;

        std::string guest_key;
        if (comp_keys.size() >= 3U) {
          guest_key = comp_keys[2];
        }

        if (m0 && m1) {
          const bool m0_em = is_emitting_guest_material(*m0);
          const bool m1_em = is_emitting_guest_material(*m1);
          if (clean_comps.size() == 2U && (m0_em || m1_em)) {
            // Standard 2-component Host:Guest emitting layer: preserve host
            // transport/electronic matrix and guest photophysics (never force
            // the bimolecular TADF exciplex gap formula).
            const material_params &host_m  = m1_em ? *m0 : *m1;
            const material_params &guest_m = m1_em ? *m1 : *m0;
            guest_key                      = m1_em ? comp_keys[1] : comp_keys[0];

            eff                         = host_m;
            eff.name                    = mat_name;
            eff.role                    = layer_role::eml;
            eff.doping_wt_percent       = comp_wt;
            eff.emitter_kind            = guest_m.emitter_kind;
            eff.lambda_em_nm            = guest_m.lambda_em_nm;
            eff.fwhm_nm                 = guest_m.fwhm_nm;
            eff.plqy                    = guest_m.plqy;
            eff.t1_ev                   = guest_m.t1_ev;
            eff.delta_est_ev            = guest_m.delta_est_ev;
            eff.dipole_horizontal_ratio = guest_m.dipole_horizontal_ratio;
            eff.provenance              = "host_guest_effective_medium";
          } else {
            // Bimolecular donor:acceptor exciplex blend (or co-host exciplex
            // matrix for a 3-component doped EML).
            const auto &donor_m    = (m0->homo_ev >= m1->homo_ev) ? *m0 : *m1;
            const auto &acceptor_m = (m0->lumo_ev <= m1->lumo_ev) ? *m0 : *m1;
            eff.homo_ev            = donor_m.homo_ev;
            eff.lumo_ev            = acceptor_m.lumo_ev;
            eff.mu_h_m2_vs         = 0.5 * donor_m.mu_h_m2_vs;
            eff.mu_e_m2_vs         = 0.5 * acceptor_m.mu_e_m2_vs;
            eff.pf_beta_h          = donor_m.pf_beta_h;
            eff.pf_beta_e          = acceptor_m.pf_beta_e;
            eff.relative_permittivity = 0.5 * (donor_m.relative_permittivity +
                                               acceptor_m.relative_permittivity);
            eff.refractive_index_n    = 0.5 * (donor_m.refractive_index_n +
                                            acceptor_m.refractive_index_n);
            eff.extinction_coeff_k    = 0.5 * (donor_m.extinction_coeff_k +
                                            acceptor_m.extinction_coeff_k);
            eff.dispersion_nk =
                blend_dispersion_tables(donor_m, acceptor_m, 0.5);
            eff.langevin_prefactor = 0.20;
            eff.delta_est_ev       = 0.03;
            eff.emitter_kind       = emitter_type::tadf;
            // Charge-transfer exciplex emission is intrinsically broadband
            // (~85-100 nm FWHM); literature FWHM overrides when available.
            eff.fwhm_nm = 92.0;
            // Weller / solid-state exciplex emission energy:
            //   E_ex = (E_LUMO,acceptor - E_HOMO,donor) - E_Coulomb
            //   E_Coulomb = q / (4*pi*eps_0*eps_r*r_CT), r_CT ~ 0.90 nm.
            constexpr double k_r_ct_m = 0.90 * constants::nm_to_m;
            const double e_coulomb_ev =
                constants::elementary_charge /
                (4.0 * constants::pi * constants::vacuum_permittivity *
                 std::max(eff.relative_permittivity, 1.0) * k_r_ct_m);
            const double e_ex = std::clamp(
                (eff.lumo_ev - eff.homo_ev) - e_coulomb_ev, 1.75, 2.95);
            eff.lambda_em_nm = constants::hc_over_q_nm_ev / e_ex;
            eff.t1_ev        = std::min(donor_m.t1_ev, acceptor_m.t1_ev);
          }
        } else if (m0) {
          eff                   = *m0;
          eff.name              = mat_name;
          eff.doping_wt_percent = comp_wt;
          if (guest_key.empty() && is_emitting_guest_material(*m0)) {
            guest_key = comp_keys[0];
          }
          bundle.imputed_fields.push_back(mat_name + ":acceptor_fallback");
        } else if (m1) {
          eff                   = *m1;
          eff.name              = mat_name;
          eff.doping_wt_percent = comp_wt;
          if (guest_key.empty() && is_emitting_guest_material(*m1)) {
            guest_key = comp_keys[1];
          }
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

        // Deterministic prioritized literature overlay:
        //   Tier 1: exact full blend key (norm_kv == norm_blend)
        //   Tier 2: full blend + descriptor (e.g. "DEX:PO-T2T exciplex")
        //   Tier 3: exact emitting guest component key (e.g. "Ir(ppy)3")
        //   Tier 4: other non-host/non-transport component key (only if no
        //           explicit emitting guest is present)
        const std::string norm_blend =
            prior_material_library::normalize_key(mat_name);
        bool set_lambda = false;
        bool set_t1     = false;
        bool set_dest   = false;
        bool set_plqy   = false;
        bool set_fwhm   = false;
        bool set_homo   = false;
        bool set_lumo   = false;
        bool set_muh    = false;
        bool set_mue    = false;
        bool any_lit    = false;
        std::string lit_tags;

        auto apply_lit_entry = [&](const material_params &src,
                                   bool allow_electronic) {
          const auto &prov = src.provenance;
          if (allow_electronic) {
            if (!set_homo && prov.find("lit_homo") != std::string::npos) {
              eff.homo_ev = src.homo_ev;
              set_homo    = true;
              any_lit     = true;
              lit_tags += "+lit_homo";
            }
            if (!set_lumo && prov.find("lit_lumo") != std::string::npos) {
              eff.lumo_ev = src.lumo_ev;
              set_lumo    = true;
              any_lit     = true;
              lit_tags += "+lit_lumo";
            }
            if (!set_muh && prov.find("lit_muh") != std::string::npos) {
              eff.mu_h_m2_vs = src.mu_h_m2_vs;
              set_muh        = true;
              any_lit        = true;
              lit_tags += "+lit_muh";
            }
            if (!set_mue && prov.find("lit_mue") != std::string::npos) {
              eff.mu_e_m2_vs = src.mu_e_m2_vs;
              set_mue        = true;
              any_lit        = true;
              lit_tags += "+lit_mue";
            }
          }
          if (!set_lambda && prov.find("lit_lambda") != std::string::npos) {
            eff.lambda_em_nm = src.lambda_em_nm;
            set_lambda       = true;
            any_lit          = true;
            lit_tags += "+lit_lambda";
          }
          if (!set_t1 && prov.find("lit_t1") != std::string::npos) {
            eff.t1_ev = src.t1_ev;
            set_t1    = true;
            any_lit   = true;
            lit_tags += "+lit_t1";
          }
          if (!set_dest && prov.find("lit_dest") != std::string::npos) {
            eff.delta_est_ev = src.delta_est_ev;
            set_dest         = true;
            any_lit          = true;
            lit_tags += "+lit_dest";
          }
          if (!set_plqy && prov.find("lit_plqy") != std::string::npos) {
            eff.plqy = src.plqy;
            set_plqy = true;
            any_lit  = true;
            lit_tags += "+lit_plqy";
          }
          if (!set_fwhm && prov.find("lit_fwhm") != std::string::npos) {
            eff.fwhm_nm = src.fwhm_nm;
            set_fwhm    = true;
            any_lit     = true;
            lit_tags += "+lit_fwhm";
          }
        };

        // Tier 1: exact full blend
        for (const auto &entry : sorted_lit) {
          if (entry.norm_key == norm_blend) {
            apply_lit_entry(*entry.params, true);
          }
        }
        // Tier 2: full blend + descriptor suffix/prefix
        if (norm_blend.size() >= 4U) {
          for (const auto &entry : sorted_lit) {
            if (entry.norm_key != norm_blend &&
                entry.norm_key.find(norm_blend) != std::string::npos) {
              apply_lit_entry(*entry.params, false);
            }
          }
        }
        // Tier 3: exact emitting guest component
        if (!guest_key.empty()) {
          for (const auto &entry : sorted_lit) {
            if (entry.norm_key == guest_key) {
              apply_lit_entry(*entry.params, false);
            }
          }
        } else {
          // Tier 4: other non-host/non-transport component exact match
          for (const auto &ck : comp_keys) {
            if (ck.empty()) {
              continue;
            }
            for (const auto &entry : sorted_lit) {
              if (entry.norm_key == ck &&
                  !is_non_emitting_role(entry.params->role)) {
                apply_lit_entry(*entry.params, false);
              }
            }
          }
        }

        if (any_lit) {
          eff.provenance = "literature+effective_medium" + lit_tags;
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
  // Prioritize active layers with role == layer_role::eml before falling back
  // to the middle active layer.
  bool any_eml = false;
  for (const auto &l : bundle.stack.layers) {
    if (l.is_emitting && !l.optical_only) {
      any_eml = true;
      break;
    }
  }
  if (!any_eml && !bundle.stack.layers.empty()) {
    std::optional<std::size_t> eml_role_idx;
    std::vector<std::size_t> active_ids;
    for (std::size_t i = 0; i < bundle.stack.layers.size(); ++i) {
      const auto &l = bundle.stack.layers[i];
      if (!l.optical_only) {
        active_ids.push_back(i);
        if (!eml_role_idx.has_value() && l.role == layer_role::eml) {
          eml_role_idx = i;
        }
      }
    }
    if (eml_role_idx.has_value()) {
      bundle.stack.layers[*eml_role_idx].is_emitting = true;
    } else if (!active_ids.empty()) {
      const std::size_t mid                = active_ids[active_ids.size() / 2U];
      bundle.stack.layers[mid].is_emitting = true;
      bundle.stack.layers[mid].role        = layer_role::eml;
    }
  }

  // Integer Charge Transfer (ICT) Fermi-level pinning at active electrical
  // boundaries (Braun, Salaneck & Fahlman, Adv. Mater. 21, 1450, 2009:
  // polaronic ICT pinning sits ~0.15 eV inside the transport gap rather than
  // flooding Gaussian DOS tails at 0.05 eV).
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
    constexpr double k_ict_pin_ev = 0.15;
    if (bundle.stack.anode_work_func_ev <
        first_active->material.homo_ev + k_ict_pin_ev) {
      bundle.stack.anode_work_func_ev =
          first_active->material.homo_ev + k_ict_pin_ev;
    }
    if (bundle.stack.cathode_work_func_ev >
        last_active->material.lumo_ev - k_ict_pin_ev) {
      bundle.stack.cathode_work_func_ev =
          last_active->material.lumo_ev - k_ict_pin_ev;
    }
  }

  return bundle;
}

} // namespace sim::io
