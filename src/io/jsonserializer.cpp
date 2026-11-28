#include "io/jsonserializer.hpp"

#include <nlohmann/json.hpp>

#include "base/constants.hpp"
#include "io/materialdb.hpp"

namespace sim {

using json = nlohmann::json;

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
  j["cathode_n"]               = stack.cathode_n;
  j["cathode_k"]               = stack.cathode_k;
  j["cathode_thickness_nm"]    = stack.cathode_thickness_nm;
  j["has_substrate_dispersion"] = !stack.substrate_dispersion_nk.empty();
  j["has_anode_dispersion"]     = !stack.anode_dispersion_nk.empty();
  j["has_cathode_dispersion"]   = !stack.cathode_dispersion_nk.empty();
  j["layers"]                   = json::array();
  for (const auto &l : stack.layers) {
    j["layers"].push_back({
        {"label", l.label},
        {"role", io::role_to_string(l.role)},
        {"emitter_type", io::emitter_type_to_string(l.material.emitter_kind)},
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
        {"has_dispersion_nk", !l.material.dispersion_nk.empty()},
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
  j["cie_x_normal"]    = res.cie_x_normal;
  j["cie_y_normal"]    = res.cie_y_normal;
  j["cie_x_hemi"]      = res.cie_x_hemi;
  j["cie_y_hemi"]      = res.cie_y_hemi;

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
      {"cie_x_normal", res.optical.cie_x_normal},
      {"cie_y_normal", res.optical.cie_y_normal},
      {"cie_x_hemi", res.optical.cie_x_hemi},
      {"cie_y_hemi", res.optical.cie_y_hemi},
      {"elapsed_ms", res.optical.elapsed_ms},
  };

  j["exciton"] = {
      {"success", res.exciton.success},
      {"reached_1000_cd_m2", res.exciton.reached_1000_cd_m2},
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
