#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>
#include <stdexcept>
#include <vector>

#include "osim.hpp"

namespace py = pybind11;

namespace {

// Zero-copy NumPy array returning ownership via py::capsule (P1-12),
// guarded by std::unique_ptr for strong exception safety if capsule/array
// construction throws.
py::array_t<double> vector_to_numpy_zerocopy(std::vector<double> vec) {
  auto heap_vec = std::make_unique<std::vector<double>>(std::move(vec));
  const auto n  = static_cast<py::ssize_t>(heap_vec->size());
  double *data  = heap_vec->data();
  py::capsule free_when_done(heap_vec.get(), [](void *ptr) {
    delete static_cast<std::vector<double> *>(ptr);
  });
  auto *raw_owner = heap_vec.release();
  (void)raw_owner;
  return py::array_t<double>({n}, {static_cast<py::ssize_t>(sizeof(double))},
                             data, free_when_done);
}

} // namespace

PYBIND11_MODULE(oled_simulator_cpp, m) {
  m.doc() = "High-performance C++20/CUDA M9 OLED Drift-Diffusion, Optical TMM "
            "& Parameter Inversion solver";

  py::enum_<sim::layer_role>(m, "layer_role")
      .value("anode", sim::layer_role::anode)
      .value("hil", sim::layer_role::hil)
      .value("htl", sim::layer_role::htl)
      .value("ebl", sim::layer_role::ebl)
      .value("eml", sim::layer_role::eml)
      .value("hbl", sim::layer_role::hbl)
      .value("etl", sim::layer_role::etl)
      .value("eil", sim::layer_role::eil)
      .value("cathode", sim::layer_role::cathode)
      .value("unknown", sim::layer_role::unknown)
      .value("host", sim::layer_role::host);

  py::enum_<sim::emitter_type>(m, "emitter_type")
      .value("fluorescence", sim::emitter_type::fluorescence)
      .value("tadf", sim::emitter_type::tadf)
      .value("phosphorescence", sim::emitter_type::phosphorescence)
      .value("auto_detect", sim::emitter_type::auto_detect);

  py::enum_<sim::mobility_model>(m, "mobility_model")
      .value("constant", sim::mobility_model::constant)
      .value("poole_frenkel", sim::mobility_model::poole_frenkel)
      .value("pasveer_egdm", sim::mobility_model::pasveer_egdm);

  py::enum_<sim::statistics_model>(m, "statistics_model")
      .value("boltzmann", sim::statistics_model::boltzmann)
      .value("gauss_fermi", sim::statistics_model::gauss_fermi);

  py::enum_<sim::mesh_grading_mode>(m, "mesh_grading_mode")
      .value("uniform", sim::mesh_grading_mode::uniform)
      .value("tanh_interface", sim::mesh_grading_mode::tanh_interface)
      .value("geometric_interface", sim::mesh_grading_mode::geometric_interface)
      .value("debye_adaptive", sim::mesh_grading_mode::debye_adaptive);

  py::enum_<sim::solver_status>(m, "solver_status")
      .value("converged", sim::solver_status::converged)
      .value("max_iterations", sim::solver_status::max_iterations)
      .value("diverged", sim::solver_status::diverged)
      .value("cancelled", sim::solver_status::cancelled)
      .value("invalid_input", sim::solver_status::invalid_input);

  py::enum_<sim::von_criterion>(m, "von_criterion")
      .value("luminance_cd_m2", sim::von_criterion::luminance_cd_m2)
      .value("current_ma_cm2", sim::von_criterion::current_ma_cm2);

  py::class_<sim::nk_dispersion_table>(m, "nk_dispersion_table")
      .def(py::init<>())
      .def_readwrite("wavelengths_nm", &sim::nk_dispersion_table::wavelengths_nm)
      .def_readwrite("n", &sim::nk_dispersion_table::n)
      .def_readwrite("k", &sim::nk_dispersion_table::k)
      .def("empty", &sim::nk_dispersion_table::empty);

  py::class_<sim::base::cancel_token>(m, "cancel_token")
      .def(py::init<>())
      .def("request_cancel", &sim::base::cancel_token::request_cancel)
      .def("reset", &sim::base::cancel_token::reset)
      .def("is_cancelled", &sim::base::cancel_token::is_cancelled);

  py::class_<sim::material_params>(m, "material_params")
      .def(py::init<>())
      .def_readwrite("name", &sim::material_params::name)
      .def_readwrite("role", &sim::material_params::role)
      .def_readwrite("emitter_kind", &sim::material_params::emitter_kind)
      .def_readwrite("homo_ev", &sim::material_params::homo_ev)
      .def_readwrite("lumo_ev", &sim::material_params::lumo_ev)
      .def_readwrite("work_function_ev",
                     &sim::material_params::work_function_ev)
      .def_readwrite("mu_h_m2_vs", &sim::material_params::mu_h_m2_vs)
      .def_readwrite("mu_e_m2_vs", &sim::material_params::mu_e_m2_vs)
      .def_readwrite("pf_beta_h", &sim::material_params::pf_beta_h)
      .def_readwrite("pf_beta_e", &sim::material_params::pf_beta_e)
      .def_readwrite("relative_permittivity",
                     &sim::material_params::relative_permittivity)
      .def_readwrite("dos_sites_m3", &sim::material_params::dos_sites_m3)
      .def_readwrite("dos_sigma_ev", &sim::material_params::dos_sigma_ev)
      .def_readwrite("doping_net_m3", &sim::material_params::doping_net_m3)
      .def_readwrite("doping_wt_percent",
                     &sim::material_params::doping_wt_percent)
      .def_readwrite("langevin_prefactor",
                     &sim::material_params::langevin_prefactor)
      .def_readwrite("refractive_index_n",
                     &sim::material_params::refractive_index_n)
      .def_readwrite("extinction_coeff_k",
                     &sim::material_params::extinction_coeff_k)
      .def_readwrite("dispersion_nk", &sim::material_params::dispersion_nk)
      .def_readwrite("dipole_horizontal_ratio",
                     &sim::material_params::dipole_horizontal_ratio)
      .def_readwrite("plqy", &sim::material_params::plqy)
      .def_readwrite("lambda_em_nm", &sim::material_params::lambda_em_nm)
      .def_readwrite("fwhm_nm", &sim::material_params::fwhm_nm)
      .def_readwrite("t1_ev", &sim::material_params::t1_ev)
      .def_readwrite("delta_est_ev", &sim::material_params::delta_est_ev)
      .def_readwrite("provenance", &sim::material_params::provenance);

  py::class_<sim::layer_spec>(m, "layer_spec")
      .def(py::init<>())
      .def_readwrite("label", &sim::layer_spec::label)
      .def_readwrite("role", &sim::layer_spec::role)
      .def_readwrite("thickness_nm", &sim::layer_spec::thickness_nm)
      .def_readwrite("material", &sim::layer_spec::material)
      .def_readwrite("is_emitting", &sim::layer_spec::is_emitting)
      .def_readwrite("optical_only", &sim::layer_spec::optical_only);

  py::class_<sim::device_stack>(m, "device_stack")
      .def(py::init<>())
      .def_readwrite("name", &sim::device_stack::name)
      .def_readwrite("temperature_k", &sim::device_stack::temperature_k)
      .def_readwrite("anode_work_func_ev",
                     &sim::device_stack::anode_work_func_ev)
      .def_readwrite("cathode_work_func_ev",
                     &sim::device_stack::cathode_work_func_ev)
      .def_readwrite("substrate_n", &sim::device_stack::substrate_n)
      .def_readwrite("anode_n", &sim::device_stack::anode_n)
      .def_readwrite("anode_k", &sim::device_stack::anode_k)
      .def_readwrite("anode_thickness_nm",
                     &sim::device_stack::anode_thickness_nm)
      .def_readwrite("cathode_n", &sim::device_stack::cathode_n)
      .def_readwrite("cathode_k", &sim::device_stack::cathode_k)
      .def_readwrite("cathode_thickness_nm",
                     &sim::device_stack::cathode_thickness_nm)
      .def_readwrite("substrate_dispersion_nk",
                     &sim::device_stack::substrate_dispersion_nk)
      .def_readwrite("anode_dispersion_nk",
                     &sim::device_stack::anode_dispersion_nk)
      .def_readwrite("cathode_dispersion_nk",
                     &sim::device_stack::cathode_dispersion_nk)
      .def_readwrite("layers", &sim::device_stack::layers);

  py::class_<sim::dd_config>(m, "dd_config")
      .def(py::init<>())
      .def_readwrite("mobility_mode", &sim::dd_config::mobility_mode)
      .def_readwrite("stats_mode", &sim::dd_config::stats_mode)
      .def_readwrite("mesh_mode", &sim::dd_config::mesh_mode)
      .def_readwrite("enable_bipolar", &sim::dd_config::enable_bipolar)
      .def_readwrite("enable_recomb", &sim::dd_config::enable_recomb)
      .def_readwrite("enable_schottky_lowering",
                     &sim::dd_config::enable_schottky_lowering)
      .def_readwrite("use_analytic_jacobian",
                     &sim::dd_config::use_analytic_jacobian)
      .def_readwrite("min_mesh_step_nm", &sim::dd_config::min_mesh_step_nm)
      .def_readwrite("max_mesh_step_nm", &sim::dd_config::max_mesh_step_nm)
      .def_readwrite("max_grading_ratio", &sim::dd_config::max_grading_ratio)
      .def_readwrite("min_cells_per_layer",
                     &sim::dd_config::min_cells_per_layer)
      .def_readwrite("max_newton_iters", &sim::dd_config::max_newton_iters)
      .def_readwrite("v_start_v", &sim::dd_config::v_start_v)
      .def_readwrite("v_end_v", &sim::dd_config::v_end_v)
      .def_readwrite("v_step_v", &sim::dd_config::v_step_v)
      .def_readwrite("min_v_step_v", &sim::dd_config::min_v_step_v)
      .def_readwrite("von_mode", &sim::dd_config::von_mode)
      .def_readwrite("von_luminance_cd_m2",
                     &sim::dd_config::von_luminance_cd_m2)
      .def_readwrite("von_current_ma_cm2", &sim::dd_config::von_current_ma_cm2)
      .def(
          "attach_cancel_token",
          [](sim::dd_config &cfg, sim::base::cancel_token &tok) {
            cfg.cancel_flag_owner = tok.shared_flag();
            cfg.cancel_flag       = cfg.cancel_flag_owner.get();
          },
          py::keep_alive<1, 2>());

  py::class_<sim::tmm_config>(m, "tmm_config")
      .def(py::init<>())
      .def_readwrite("lambda_min_nm", &sim::tmm_config::lambda_min_nm)
      .def_readwrite("lambda_max_nm", &sim::tmm_config::lambda_max_nm)
      .def_readwrite("num_wavelengths", &sim::tmm_config::num_wavelengths)
      .def_readwrite("num_u_air", &sim::tmm_config::num_u_air)
      .def_readwrite("num_u_substrate", &sim::tmm_config::num_u_substrate)
      .def_readwrite("num_u_waveguide", &sim::tmm_config::num_u_waveguide)
      .def_readwrite("num_u_spp", &sim::tmm_config::num_u_spp)
      .def_readwrite("u_max", &sim::tmm_config::u_max)
      .def_readwrite("max_dipole_z_pts", &sim::tmm_config::max_dipole_z_pts)
      .def_readwrite("use_gpu_if_avail", &sim::tmm_config::use_gpu_if_avail)
      .def(
          "attach_cancel_token",
          [](sim::tmm_config &cfg, sim::base::cancel_token &tok) {
            cfg.cancel_flag_owner = tok.shared_flag();
            cfg.cancel_flag       = cfg.cancel_flag_owner.get();
          },
          py::keep_alive<1, 2>());

  py::class_<sim::exciton_params>(m, "exciton_params")
      .def(py::init<>())
      .def_readwrite("emitter_kind", &sim::exciton_params::emitter_kind)
      .def_readwrite("kr_s_inv_s", &sim::exciton_params::kr_s_inv_s)
      .def_readwrite("knr_s_inv_s", &sim::exciton_params::knr_s_inv_s)
      .def_readwrite("k_isc_inv_s", &sim::exciton_params::k_isc_inv_s)
      .def_readwrite("kr_t_inv_s", &sim::exciton_params::kr_t_inv_s)
      .def_readwrite("knr_t_inv_s", &sim::exciton_params::knr_t_inv_s)
      .def_readwrite("k_tta_m3_s", &sim::exciton_params::k_tta_m3_s)
      .def_readwrite("k_tpa_m3_s", &sim::exciton_params::k_tpa_m3_s)
      .def_readwrite("k_sta_m3_s", &sim::exciton_params::k_sta_m3_s)
      .def_readwrite("k_spa_m3_s", &sim::exciton_params::k_spa_m3_s)
      .def_readwrite("tta_singlet_fraction",
                     &sim::exciton_params::tta_singlet_fraction)
      .def_readwrite("delta_est_ev", &sim::exciton_params::delta_est_ev)
      .def_readwrite("temperature_k", &sim::exciton_params::temperature_k)
      .def_readwrite("is_phosphorescent",
                     &sim::exciton_params::is_phosphorescent)
      .def_readwrite("anchor_rates_to_plqy",
                     &sim::exciton_params::anchor_rates_to_plqy)
      .def(
          "attach_cancel_token",
          [](sim::exciton_params &cfg, sim::base::cancel_token &tok) {
            cfg.cancel_flag_owner = tok.shared_flag();
            cfg.cancel_flag       = cfg.cancel_flag_owner.get();
          },
          py::keep_alive<1, 2>());

  py::class_<sim::experimental_target>(m, "experimental_target")
      .def(py::init<>())
      .def_readwrite("device_label", &sim::experimental_target::device_label)
      .def_readwrite("von_exp_v", &sim::experimental_target::von_exp_v)
      .def_readwrite("von_mode", &sim::experimental_target::von_mode)
      .def_readwrite("von_threshold", &sim::experimental_target::von_threshold)
      .def_readwrite("eqe_max_exp_pct",
                     &sim::experimental_target::eqe_max_exp_pct)
      .def_readwrite("eqe_1000_exp_pct",
                     &sim::experimental_target::eqe_1000_exp_pct)
      .def_readwrite("cie_x_exp", &sim::experimental_target::cie_x_exp)
      .def_readwrite("cie_y_exp", &sim::experimental_target::cie_y_exp)
      .def_readwrite("jv_exp_v_ma_cm2",
                     &sim::experimental_target::jv_exp_v_ma_cm2);

  py::class_<sim::inversion_config>(m, "inversion_config")
      .def(py::init<>())
      .def_readwrite("max_evaluations", &sim::inversion_config::max_evaluations)
      .def_readwrite("num_restarts", &sim::inversion_config::num_restarts)
      .def_readwrite("loss_tol", &sim::inversion_config::loss_tol)
      .def_readwrite("simplex_tol", &sim::inversion_config::simplex_tol)
      .def_readwrite("map_prior_reg", &sim::inversion_config::map_prior_reg)
      .def_readwrite("log10_mu_h_min", &sim::inversion_config::log10_mu_h_min)
      .def_readwrite("log10_mu_h_max", &sim::inversion_config::log10_mu_h_max)
      .def_readwrite("log10_mu_e_min", &sim::inversion_config::log10_mu_e_min)
      .def_readwrite("log10_mu_e_max", &sim::inversion_config::log10_mu_e_max)
      .def_readwrite("log10_eta_min", &sim::inversion_config::log10_eta_min)
      .def_readwrite("log10_eta_max", &sim::inversion_config::log10_eta_max)
      .def_readwrite("log10_ktta_min", &sim::inversion_config::log10_ktta_min)
      .def_readwrite("log10_ktta_max", &sim::inversion_config::log10_ktta_max)
      .def_readwrite("plqy_min", &sim::inversion_config::plqy_min)
      .def_readwrite("plqy_max", &sim::inversion_config::plqy_max);

  py::class_<sim::prior_material_library>(m, "prior_material_library")
      .def(py::init<>())
      .def("load_from_file",
           [](sim::prior_material_library &self, const std::string &p) {
             std::string err;
             if (!self.load_from_file(p, &err)) {
               throw std::runtime_error(err);
             }
             return self.size();
           })
      .def("load_dispersion_from_file",
           [](sim::prior_material_library &self, const std::string &p) {
             std::string err;
             if (!self.load_dispersion_from_file(p, &err)) {
               throw std::runtime_error(err);
             }
             return self.dispersion_size();
           })
      .def("size", &sim::prior_material_library::size)
      .def("dispersion_size", &sim::prior_material_library::dispersion_size);

  py::class_<sim::oled_simulator>(m, "oled_simulator")
      .def(py::init<>())
      .def_static("version_string", &sim::oled_simulator::version_string)
      .def_static("has_cuda_backend", &sim::oled_simulator::has_cuda_backend)
      .def(
          "run_full_simulation_json",
          [](const sim::oled_simulator &self, const sim::device_stack& stack,
             const sim::dd_config& dd_cfg, const sim::tmm_config& tmm_cfg,
             const sim::exciton_params& exc_params) {
            // Arguments are copied by value while GIL is held; release GIL only
            // after snapshots are isolated from Python-side mutation.
            sim::simulation_result res;
            {
              py::gil_scoped_release release;
              res =
                  self.run_full_simulation(stack, dd_cfg, tmm_cfg, exc_params);
            }
            return sim::to_json_string(res, -1);
          },
          py::arg("stack"), py::arg("dd_cfg") = sim::dd_config{},
          py::arg("tmm_cfg")    = sim::tmm_config{},
          py::arg("exc_params") = sim::exciton_params{})
      .def(
          "run_full_simulation_arrays",
          [](const sim::oled_simulator &self, const sim::device_stack& stack,
             const sim::dd_config& dd_cfg, const sim::tmm_config& tmm_cfg,
             const sim::exciton_params& exc_params) {
            sim::simulation_result res;
            {
              py::gil_scoped_release release;
              res =
                  self.run_full_simulation(stack, dd_cfg, tmm_cfg, exc_params);
            }
            py::dict d;
            d["success"]         = res.success;
            d["eqe_max_percent"] = res.eqe_max_percent;
            d["von_v"]           = res.von_v;
            d["cie_x"]           = res.cie_x;
            d["cie_y"]           = res.cie_y;
            d["cie_x_normal"]    = res.cie_x_normal;
            d["cie_y_normal"]    = res.cie_y_normal;
            d["cie_x_hemi"]      = res.cie_x_hemi;
            d["cie_y_hemi"]      = res.cie_y_hemi;
            d["z_nm"]            = vector_to_numpy_zerocopy(
                std::move(res.electrical.final_state.z_nm));
            d["potential_v"] = vector_to_numpy_zerocopy(
                std::move(res.electrical.final_state.potential_v));
            d["electron_density_m3"] = vector_to_numpy_zerocopy(
                std::move(res.electrical.final_state.electron_density_m3));
            d["hole_density_m3"] = vector_to_numpy_zerocopy(
                std::move(res.electrical.final_state.hole_density_m3));
            d["recomb_rate_m3_s"] = vector_to_numpy_zerocopy(
                std::move(res.electrical.final_state.recomb_rate_m3_s));
            d["wavelengths_nm"] =
                vector_to_numpy_zerocopy(std::move(res.optical.wavelengths_nm));
            d["el_spectrum_norm"] = vector_to_numpy_zerocopy(
                std::move(res.optical.el_spectrum_norm));
            d["el_spectrum_normal_norm"] = vector_to_numpy_zerocopy(
                std::move(res.optical.el_spectrum_normal_norm));
            d["purcell_factor"] =
                vector_to_numpy_zerocopy(std::move(res.optical.purcell_factor));
            d["eta_out_lambda"] =
                vector_to_numpy_zerocopy(std::move(res.optical.eta_out_lambda));

            std::vector<double> rj;
            std::vector<double> reqe;
            std::vector<double> rlum;
            rj.reserve(res.exciton.rolloff_curve.size());
            reqe.reserve(res.exciton.rolloff_curve.size());
            rlum.reserve(res.exciton.rolloff_curve.size());
            for (const auto &pt : res.exciton.rolloff_curve) {
              rj.push_back(pt.j_ma_cm2);
              reqe.push_back(pt.eqe * 100.0);
              rlum.push_back(pt.luminance_cd_m2);
            }
            d["rolloff_j_ma_cm2"] = vector_to_numpy_zerocopy(std::move(rj));
            d["rolloff_eqe_pct"]  = vector_to_numpy_zerocopy(std::move(reqe));
            d["rolloff_luminance_cd_m2"] =
                vector_to_numpy_zerocopy(std::move(rlum));

            std::vector<double> iv_v;
            std::vector<double> iv_j;
            std::vector<double> iv_g;
            std::vector<double> iv_w;
            iv_v.reserve(res.electrical.iv_curve.size());
            iv_j.reserve(res.electrical.iv_curve.size());
            iv_g.reserve(res.electrical.iv_curve.size());
            iv_w.reserve(res.electrical.iv_curve.size());
            for (const auto &pt : res.electrical.iv_curve) {
              iv_v.push_back(pt.voltage_v);
              iv_j.push_back(pt.j_total_ma_cm2);
              iv_g.push_back(pt.charge_balance_gamma);
              iv_w.push_back(pt.eml_recomb_width_m);
            }
            d["iv_voltage_v"]       = vector_to_numpy_zerocopy(std::move(iv_v));
            d["iv_j_ma_cm2"]        = vector_to_numpy_zerocopy(std::move(iv_j));
            d["iv_gamma"]           = vector_to_numpy_zerocopy(std::move(iv_g));
            d["iv_eml_width_m"]     = vector_to_numpy_zerocopy(std::move(iv_w));
            return d;
          },
          py::arg("stack"), py::arg("dd_cfg") = sim::dd_config{},
          py::arg("tmm_cfg")    = sim::tmm_config{},
          py::arg("exc_params") = sim::exciton_params{})
      .def(
          "run_batch_simulation_json",
          [](const sim::oled_simulator &self,
             const std::vector<sim::device_stack>& stacks, const sim::dd_config& dd_cfg,
             const sim::tmm_config& tmm_cfg, const sim::exciton_params& exc_params) {
            std::vector<sim::simulation_result> results;
            {
              py::gil_scoped_release release;
              results =
                  self.run_batch_simulation(stacks, dd_cfg, tmm_cfg, exc_params);
            }
            std::vector<std::string> out;
            out.reserve(results.size());
            for (const auto &r : results) {
              out.push_back(sim::to_json_string(r, -1));
            }
            return out;
          },
          py::arg("stacks"), py::arg("dd_cfg") = sim::dd_config{},
          py::arg("tmm_cfg")    = sim::tmm_config{},
          py::arg("exc_params") = sim::exciton_params{})
      .def(
          "invert_literature_device_json",
          [](const sim::oled_simulator &self, const sim::device_stack& stack,
             const sim::experimental_target& target, const sim::dd_config& dd_cfg,
             const sim::tmm_config& tmm_cfg, const sim::exciton_params& exc_params,
             sim::inversion_config inv_cfg) {
            sim::inversion_result res;
            {
              py::gil_scoped_release release;
              res = self.invert_literature_device(stack, target, dd_cfg,
                                                  tmm_cfg, exc_params, inv_cfg);
            }
            return sim::to_json_string(res, -1);
          },
          py::arg("stack"), py::arg("target"),
          py::arg("dd_cfg")     = sim::dd_config{},
          py::arg("tmm_cfg")    = sim::tmm_config{},
          py::arg("exc_params") = sim::exciton_params{},
          py::arg("inv_cfg")    = sim::inversion_config{});

  m.def(
      "simulate_from_literature_json",
      [](const std::string &lit_json_path, const std::string &prior_json_path,
         const std::string &device_label, bool invert, double v_end) {
        sim::prior_material_library prior_lib;
        std::string err;
        if (!prior_lib.load_from_file(prior_json_path, &err)) {
          throw std::runtime_error(err);
        }
        sim::json_literature_provider provider(lit_json_path, prior_lib);
        auto bundle = provider.load_device(device_label);
        if (!bundle.has_value()) {
          throw std::runtime_error("Device not found: " + device_label);
        }
        sim::dd_config dd_cfg{};
        dd_cfg.v_end_v = v_end;
        sim::apply_target_von_criterion(dd_cfg, bundle->target);
        sim::oled_simulator engine;
        if (invert) {
          sim::inversion_config inv_cfg{};
          inv_cfg.max_evaluations = 80;
          inv_cfg.num_restarts    = 3;
          return sim::to_json_string(
              engine.invert_literature_device(bundle->stack, bundle->target,
                                              dd_cfg, {}, {}, inv_cfg),
              -1);
        }
        auto res           = engine.run_full_simulation(bundle->stack, dd_cfg);
        res.imputed_fields = bundle->imputed_fields;
        res.warnings.insert(res.warnings.end(), bundle->warnings.begin(),
                            bundle->warnings.end());
        return sim::to_json_string(res, -1);
      },
      py::call_guard<py::gil_scoped_release>(), py::arg("lit_json_path"),
      py::arg("prior_json_path"), py::arg("device_label"),
      py::arg("invert") = false, py::arg("v_end") = 6.0);
}
