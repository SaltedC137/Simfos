#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace sim {

enum class layer_role : std::uint8_t {
  anode   = 0,
  hil     = 1,
  htl     = 2,
  ebl     = 3,
  eml     = 4,
  hbl     = 5,
  etl     = 6,
  eil     = 7,
  cathode = 8,
  unknown = 9,
  host    = 10
};

enum class emitter_type : std::uint8_t {
  fluorescence    = 0,
  tadf            = 1,
  phosphorescence = 2,
  auto_detect     = 3
};

enum class mobility_model : std::uint8_t {
  constant      = 0,
  poole_frenkel = 1,
  pasveer_egdm  = 2
};

enum class statistics_model : std::uint8_t { boltzmann = 0, gauss_fermi = 1 };

enum class mesh_grading_mode : std::uint8_t {
  uniform             = 0,
  tanh_interface      = 1,
  geometric_interface = 2,
  debye_adaptive      = 3
};

enum class solver_status : std::uint8_t {
  converged      = 0,
  max_iterations = 1,
  diverged       = 2,
  cancelled      = 3,
  invalid_input  = 4
};

enum class von_criterion : std::uint8_t {
  luminance_cd_m2 = 0, // Luminance crossing L(V) == threshold [cd/m^2]
  current_ma_cm2  = 1  // Current density crossing J(V) == threshold [mA/cm^2]
};

// MFEM TableCoefficient-style tabulated complex refractive index n(lambda),
// k(lambda). When empty, optical TMM falls back seamlessly to scalar (n, k).
struct nk_dispersion_table {
  std::vector<double> wavelengths_nm; // Strictly ascending [nm]
  std::vector<double> n;              // Real refractive index n(lambda)
  std::vector<double> k;              // Extinction coefficient k(lambda) >= 0

  [[nodiscard]] bool empty() const noexcept {
    return wavelengths_nm.size() < 2U || n.size() != wavelengths_nm.size() ||
           k.size() != wavelengths_nm.size();
  }

  void evaluate(double lambda_nm, double n_fallback, double k_fallback,
                double &n_out, double &k_out) const noexcept {
    if (empty()) {
      n_out = n_fallback;
      k_out = k_fallback;
      return;
    }
    if (lambda_nm <= wavelengths_nm.front()) {
      n_out = n.front();
      k_out = k.front();
      return;
    }
    if (lambda_nm >= wavelengths_nm.back()) {
      n_out = n.back();
      k_out = k.back();
      return;
    }
    const auto it = std::lower_bound(wavelengths_nm.begin(),
                                     wavelengths_nm.end(), lambda_nm);
    const std::size_t hi =
        static_cast<std::size_t>(it - wavelengths_nm.begin());
    if (hi == 0U) {
      n_out = n.front();
      k_out = k.front();
      return;
    }
    const std::size_t lo = hi - 1U;
    const double dlam    = wavelengths_nm[hi] - wavelengths_nm[lo];
    const double t =
        (dlam > 0.0) ? ((lambda_nm - wavelengths_nm[lo]) / dlam) : 0.0;
    n_out = n[lo] * (1.0 - t) + n[hi] * t;
    k_out = k[lo] * (1.0 - t) + k[hi] * t;
  }
};

struct material_params {
  std::string name;
  layer_role role           = layer_role::unknown;
  emitter_type emitter_kind = emitter_type::tadf;

  // Electronic levels relative to vacuum [eV] (negative values, e.g. -5.6 eV).
  double homo_ev = -5.60;
  double lumo_ev = -2.40;
  double work_function_ev =
      0.0; // Non-zero for electrodes / HIL / EIL modifiers

  // Zero-field mobilities in SI [m^2 / (V*s)] (1 cm^2/Vs = 1e-4 m^2/Vs).
  double mu_h_m2_vs = 1.0e-8;
  double mu_e_m2_vs = 1.0e-8;

  // Poole-Frenkel field activation coefficient beta [sqrt(m/V)].
  double pf_beta_h = 0.0;
  double pf_beta_e = 0.0;

  // Disordered organic DOS & dielectric properties.
  double relative_permittivity = 3.2;
  double dos_sites_m3  = 1.0e27;  // Effective molecular site density N0 [m^-3]
  double dos_sigma_ev  = 0.08;    // Gaussian DOS width sigma [eV]
  double doping_net_m3 = 0.0;     // N_D^+ - N_A^- [m^-3]
  double doping_wt_percent = 0.0; // Dopant mass fraction metadata [wt%]

  // Reduced Langevin recombination prefactor eta_pre in [1e-4, 1.0].
  double langevin_prefactor = 1.0;

  // Optical properties (constant effective values; wavelength table optional).
  double refractive_index_n      = 1.75;
  double extinction_coeff_k      = 0.0;
  nk_dispersion_table dispersion_nk;
  double dipole_horizontal_ratio = 0.67; // 2/3 isotropic, >0.67 horizontal

  // Emitter photophysical properties (relevant for EML).
  double plqy         = 0.80;  // Free-space PLQY in [0, 1]
  double lambda_em_nm = 520.0; // Peak emission wavelength [nm]
  double fwhm_nm      = 60.0;  // PL spectral FWHM [nm]
  double t1_ev        = 2.40;  // Lowest triplet energy [eV]
  double delta_est_ev = 0.05;  // Singlet-triplet splitting [eV]

  // Provenance / audit tag (e.g. "literature", "prior_db", "imputed").
  std::string provenance = "default";
};

struct layer_spec {
  std::string label;
  layer_role role     = layer_role::unknown;
  double thickness_nm = 20.0;
  material_params material;
  bool is_emitting = false;
  bool optical_only =
      false; // Included in optical TMM, folded electrically in DD
};

struct device_stack {
  std::string name            = "oled_device";
  double temperature_k        = 300.0;
  double anode_work_func_ev   = -5.10; // Relative to vacuum [eV]
  double cathode_work_func_ev = -2.90; // Relative to vacuum [eV]
  double substrate_n          = 1.52;  // Glass substrate n
  double anode_n              = 1.85;
  double anode_k              = 0.008;
  double anode_thickness_nm   = 100.0;
  double cathode_n            = 0.85;
  double cathode_k            = 6.20;
  double cathode_thickness_nm = 120.0;
  nk_dispersion_table substrate_dispersion_nk;
  nk_dispersion_table anode_dispersion_nk;
  nk_dispersion_table cathode_dispersion_nk;
  std::vector<layer_spec> layers; // Layers ordered anode -> cathode
};

struct dd_config {
  mobility_model mobility_mode  = mobility_model::poole_frenkel;
  statistics_model stats_mode   = statistics_model::gauss_fermi;
  mesh_grading_mode mesh_mode   = mesh_grading_mode::tanh_interface;
  bool enable_bipolar           = true;
  bool enable_recomb            = true;
  bool enable_schottky_lowering = true;
  bool use_analytic_jacobian    = true;
  double min_mesh_step_nm       = 0.35;
  double max_mesh_step_nm       = 2.0;
  double max_grading_ratio      = 1.35; // Selberherr FVM stability guard
  int min_cells_per_layer       = 12;
  int max_newton_iters          = 60;
  double newton_rel_tol         = 1.0e-8;
  double newton_abs_tol         = 1.0e-10;
  double max_dpsi_vt            = 2.0; // Max potential step per iter [V_T]
  double max_dlog_carrier       = 3.0; // Max ln(n), ln(p) step per iter
  double v_start_v              = 0.0;
  double v_end_v                = 6.0;
  double v_step_v               = 0.2;
  double min_v_step_v           = 0.01;
  double luminous_efficacy_lm_w = 500.0; // Fallback LER when DD runs standalone
  von_criterion von_mode        = von_criterion::luminance_cd_m2;
  double von_luminance_cd_m2    = 1.0;   // Turn-on criterion [cd/m^2]
  double von_current_ma_cm2     = 0.2;   // Turn-on criterion [mA/cm^2]
  std::atomic<bool> *cancel_flag = nullptr;
  std::shared_ptr<std::atomic<bool>> cancel_flag_owner;

  [[nodiscard]] bool is_cancelled() const noexcept {
    if (cancel_flag != nullptr &&
        cancel_flag->load(std::memory_order_acquire)) {
      return true;
    }
    return cancel_flag_owner &&
           cancel_flag_owner->load(std::memory_order_acquire);
  }
};

struct dd_state_1d {
  double voltage_v = 0.0;
  std::vector<double> z_nm;                // Cell center positions [nm]
  std::vector<double> dz_nm;               // Cell widths [nm]
  std::vector<int> layer_indices;          // Owning active-stack layer per cell
  std::vector<double> potential_v;         // Electrostatic potential psi [V]
  std::vector<double> electric_field_v_m;  // E = -d(psi)/dz [V/m]
  std::vector<double> electron_density_m3; // n [m^-3]
  std::vector<double> hole_density_m3;     // p [m^-3]
  std::vector<double> recomb_rate_m3_s;    // R(z) [m^-3 s^-1]
  std::vector<double> recomb_profile_norm; // Normalized p_rec(z) [1/m]
  std::vector<double> homo_band_ev;        // E_HOMO - q*psi [eV]
  std::vector<double> lumo_band_ev;        // E_LUMO - q*psi [eV]
  double j_total_a_m2         = 0.0;
  double j_electron_a_m2      = 0.0;
  double j_hole_a_m2          = 0.0;
  double j_recomb_eml_a_m2    = 0.0; // Recombination strictly inside EML
  double j_conservation_err   = 0.0;
  double charge_balance_gamma = 0.0; // EML-only charge balance factor
  double recomb_center_nm     = 0.0;
  double eml_recomb_width_m =
      0.0; // Effective EML recombination width w_eff [m]
  double eml_polaron_density_m3 =
      0.0; // Recombination-weighted (n+p) in EML [m^-3]
  int newton_iters      = 0;
  double final_residual = 0.0;
  solver_status status  = solver_status::converged;
};

struct dd_iv_point {
  double voltage_v               = 0.0;
  double j_total_a_m2            = 0.0;
  double j_total_ma_cm2          = 0.0;
  double j_recomb_a_m2           = 0.0;
  double charge_balance_gamma    = 0.0;
  double recomb_center_nm        = 0.0;
  double eml_recomb_width_m      = 0.0;
  double eml_polaron_density_m3  = 0.0;
  double luminance_cd_m2         = 0.0;
  double current_efficiency_cd_a = 0.0;
  int newton_iters               = 0;
  double residual                = 0.0;
};

struct dd_result {
  solver_status status = solver_status::converged;
  std::string message;
  double built_in_voltage_v = 0.0;
  double von_v              = 0.0;
  double elapsed_ms         = 0.0;
  dd_state_1d equilibrium_state;
  dd_state_1d final_state;
  std::vector<dd_iv_point> iv_curve;
};

struct tmm_config {
  double lambda_min_nm  = 380.0;
  double lambda_max_nm  = 780.0;
  int num_wavelengths   = 81;
  int num_u_air         = 48;
  int num_u_substrate   = 32;
  int num_u_waveguide   = 40;
  int num_u_spp         = 48;
  double u_max          = 3.0;
  int max_dipole_z_pts  = 7; // Multi-z dipole integration points inside EML
  bool use_gpu_if_avail = false;
  std::atomic<bool> *cancel_flag = nullptr;
  std::shared_ptr<std::atomic<bool>> cancel_flag_owner;

  [[nodiscard]] bool is_cancelled() const noexcept {
    if (cancel_flag != nullptr &&
        cancel_flag->load(std::memory_order_acquire)) {
      return true;
    }
    return cancel_flag_owner &&
           cancel_flag_owner->load(std::memory_order_acquire);
  }
};

struct tmm_result {
  bool success = false;
  std::string message;
  std::vector<double> wavelengths_nm;
  std::vector<double> pl_spectrum_norm;
  std::vector<double> el_spectrum_norm;
  std::vector<double> el_spectrum_normal_norm; // Normal (0 deg, u=0) EL spectrum
  std::vector<double> purcell_factor;
  std::vector<double> eta_out_lambda;
  double mean_purcell_factor    = 1.0;
  double cavity_plqy            = 0.0;
  double outcoupling_efficiency = 0.0;
  double air_mode_fraction      = 0.0;
  double substrate_fraction     = 0.0;
  double waveguide_fraction     = 0.0;
  double spp_fraction           = 0.0;
  double absorption_fraction    = 0.0;
  double luminous_efficacy_lm_w =
      0.0; // Exact LER from EL power spectrum & V(lambda)
  double mean_photon_energy_ev = 2.38;
  double cie_x                 = 0.0; // Forward normal (0 deg) CIE x
  double cie_y                 = 0.0; // Forward normal (0 deg) CIE y
  double cie_x_normal          = 0.0; // Explicit normal (0 deg, u=0) CIE x
  double cie_y_normal          = 0.0; // Explicit normal (0 deg, u=0) CIE y
  double cie_x_hemi            = 0.0; // Hemispherical (2*pi) CIE x
  double cie_y_hemi            = 0.0; // Hemispherical (2*pi) CIE y
  double elapsed_ms            = 0.0;
};

struct exciton_params {
  // auto_detect inherits the emitting layer's material.emitter_kind; any other
  // value explicitly overrides it (including overriding back to tadf).
  emitter_type emitter_kind = emitter_type::auto_detect;
  double kr_s_inv_s         = 1.0e7; // Free-space singlet radiative rate [s^-1]
  double knr_s_inv_s        = 2.0e6; // Singlet non-radiative rate [s^-1]
  double k_isc_inv_s        = 5.0e7; // Intersystem crossing rate [s^-1]
  double kr_t_inv_s =
      5.0e5; // Free-space triplet radiative rate (PhOLED) [s^-1]
  double knr_t_inv_s = 1.0e4;   // Triplet non-radiative rate [s^-1]
  double k_tta_m3_s  = 1.0e-18; // Triplet-triplet annihilation [m^3/s]
  double k_tpa_m3_s  = 5.0e-19; // Triplet-polaron annihilation [m^3/s]
  double k_sta_m3_s  = 1.0e-18; // Singlet-triplet annihilation [m^3/s]
  double k_spa_m3_s  = 2.0e-19; // Singlet-polaron annihilation [m^3/s]
  double tta_singlet_fraction =
      0.25;                    // alpha_S in [0, 0.5]: T+T -> S1 upconversion
  double delta_est_ev  = 0.05; // S1 - T1 gap [eV]
  double temperature_k = 300.0;
  bool is_phosphorescent =
      false; // Legacy alias for emitter_kind::phosphorescence
  bool anchor_rates_to_plqy =
      true; // Anchor free-space knr to EML material PLQY
  std::atomic<bool> *cancel_flag = nullptr;
  std::shared_ptr<std::atomic<bool>> cancel_flag_owner;

  [[nodiscard]] bool is_cancelled() const noexcept {
    if (cancel_flag != nullptr &&
        cancel_flag->load(std::memory_order_acquire)) {
      return true;
    }
    return cancel_flag_owner &&
           cancel_flag_owner->load(std::memory_order_acquire);
  }
};

struct exciton_point {
  double j_ma_cm2            = 0.0;
  double luminance_cd_m2     = 0.0;
  double singlet_density_m3  = 0.0;
  double triplet_density_m3  = 0.0;
  double exciton_utilization = 0.0;
  double iq_efficiency       = 0.0;
  double eqe                 = 0.0;
};

struct exciton_result {
  bool success            = false;
  bool reached_1000_cd_m2 = false;
  double k_risc_inv_s     = 0.0;
  double eqe_max          = 0.0;
  double eqe_at_1000      = 0.0;
  double j50_ma_cm2       = 0.0;
  double lt50_index_rel   = 0.0;
  std::vector<exciton_point> rolloff_curve;
};

struct simulation_result {
  bool success = false;
  std::string device_name;
  dd_result electrical;
  tmm_result optical;
  exciton_result exciton;
  double eqe_max_percent = 0.0;
  double von_v           = 0.0;
  double cie_x           = 0.0;
  double cie_y           = 0.0;
  double cie_x_normal    = 0.0;
  double cie_y_normal    = 0.0;
  double cie_x_hemi      = 0.0;
  double cie_y_hemi      = 0.0;
  std::vector<std::string> imputed_fields;
  std::vector<std::string> warnings;
};

struct experimental_target {
  std::string device_label;
  double von_exp_v        = -1.0; // Negative means unspecified
  von_criterion von_mode  = von_criterion::luminance_cd_m2;
  double von_threshold    = 1.0;  // [cd/m^2] or [mA/cm^2] according to von_mode
  double eqe_max_exp_pct  = -1.0;
  double eqe_1000_exp_pct = -1.0;
  double cie_x_exp        = -1.0;
  double cie_y_exp        = -1.0;
  double von_weight       = 1.0;
  double eqe_max_weight   = 2.0;
  double eqe_1000_weight  = 1.5;
  double cie_weight       = 0.5;
  std::vector<std::pair<double, double>>
      jv_exp_v_ma_cm2; // Optional (V, J) pairs
};

inline void apply_target_von_criterion(dd_config &cfg,
                                       const experimental_target &target) noexcept {
  cfg.von_mode = target.von_mode;
  if (target.von_threshold > 0.0) {
    if (target.von_mode == von_criterion::current_ma_cm2) {
      cfg.von_current_ma_cm2 = target.von_threshold;
    } else {
      cfg.von_luminance_cd_m2 = target.von_threshold;
    }
  }
}

struct inversion_config {
  int max_evaluations  = 120;
  int num_restarts     = 4;
  double loss_tol      = 1.0e-4;
  double simplex_tol   = 1.0e-3; // Early stop on logit-space simplex diameter
  double map_prior_reg = 1.0e-3; // Weak Gaussian MAP regularization weight
  // Physical box bounds for inverted EML/device parameters.
  double log10_mu_h_min = -11.0; // m^2/(V*s) -> 1e-7 cm^2/Vs
  double log10_mu_h_max = -6.0;  // m^2/(V*s) -> 1e-2 cm^2/Vs
  double log10_mu_e_min = -11.0;
  double log10_mu_e_max = -6.0;
  double log10_eta_min  = -3.0; // Reduced Langevin prefactor 1e-3 .. 1.0
  double log10_eta_max  = 0.0;
  double log10_ktta_min = -20.0; // m^3/s
  double log10_ktta_max = -16.0;
  double plqy_min       = 0.15;
  double plqy_max       = 0.99;
};

struct inversion_result {
  bool success = false;
  std::string message;
  double initial_loss        = 0.0;
  double best_loss           = 0.0;
  int evaluations            = 0;
  double elapsed_ms          = 0.0;
  double fitted_mu_h_m2_vs   = 0.0;
  double fitted_mu_e_m2_vs   = 0.0;
  double fitted_langevin_eta = 0.0;
  double fitted_k_tta_m3_s   = 0.0;
  double fitted_plqy         = 0.0;
  device_stack calibrated_stack;
  simulation_result calibrated_sim;
};

} // namespace sim
