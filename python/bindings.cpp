#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "io/datainterface.hpp"
#include "solver/simulator.hpp"

namespace py = pybind11;

PYBIND11_MODULE(oled_simulator_cpp, m) {
  m.doc() = "High-performance C++20 M9 OLED Drift-Diffusion, Optical TMM & "
            "Parameter Inversion solver";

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
      .value("unknown", sim::layer_role::unknown);

  py::enum_<sim::mobility_model>(m, "mobility_model")
      .value("constant", sim::mobility_model::constant)
      .value("poole_frenkel", sim::mobility_model::poole_frenkel)
      .value("pasveer_egdm", sim::mobility_model::pasveer_egdm);

  py::enum_<sim::statistics_model>(m, "statistics_model")
      .value("boltzmann", sim::statistics_model::boltzmann)
      .value("gauss_fermi", sim::statistics_model::gauss_fermi);

  py::enum_<sim::solver_status>(m, "solver_status")
      .value("converged", sim::solver_status::converged)
      .value("max_iterations", sim::solver_status::max_iterations)
      .value("diverged", sim::solver_status::diverged)
      .value("cancelled", sim::solver_status::cancelled)
      .value("invalid_input", sim::solver_status::invalid_input);

  py::class_<sim::material_params>(m, "material_params")
      .def(py::init<>())
      .def_readwrite("name", &sim::material_params::name)
      .def_readwrite("role", &sim::material_params::role)
      .def_readwrite("homo_ev", &sim::material_params::homo_ev)
      .def_readwrite("lumo_ev", &sim::material_params::lumo_ev)
      .def_readwrite("mu_h_m2_vs", &sim::material_params::mu_h_m2_vs)
      .def_readwrite("mu_e_m2_vs", &sim::material_params::mu_e_m2_vs)
      .def_readwrite("pf_beta_h", &sim::material_params::pf_beta_h)
      .def_readwrite("pf_beta_e", &sim::material_params::pf_beta_e)
      .def_readwrite("relative_permittivity",
                     &sim::material_params::relative_permittivity)
      .def_readwrite("dos_sites_m3", &sim::material_params::dos_sites_m3)
      .def_readwrite("dos_sigma_ev", &sim::material_params::dos_sigma_ev)
      .def_readwrite("langevin_prefactor",
                     &sim::material_params::langevin_prefactor)
      .def_readwrite("refractive_index_n",
                     &sim::material_params::refractive_index_n)
      .def_readwrite("extinction_coeff_k",
                     &sim::material_params::extinction_coeff_k)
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
      .def_readwrite("is_emitting", &sim::layer_spec::is_emitting);

  py::class_<sim::device_stack>(m, "device_stack")
      .def(py::init<>())
      .def_readwrite("name", &sim::device_stack::name)
      .def_readwrite("temperature_k", &sim::device_stack::temperature_k)
      .def_readwrite("anode_work_func_ev",
                     &sim::device_stack::anode_work_func_ev)
      .def_readwrite("cathode_work_func_ev",
                     &sim::device_stack::cathode_work_func_ev)
      .def_readwrite("layers", &sim::device_stack::layers);

  py::class_<sim::dd_config>(m, "dd_config")
      .def(py::init<>())
      .def_readwrite("mobility_mode", &sim::dd_config::mobility_mode)
      .def_readwrite("stats_mode", &sim::dd_config::stats_mode)
      .def_readwrite("enable_bipolar", &sim::dd_config::enable_bipolar)
      .def_readwrite("enable_recomb", &sim::dd_config::enable_recomb)
      .def_readwrite("v_start_v", &sim::dd_config::v_start_v)
      .def_readwrite("v_end_v", &sim::dd_config::v_end_v)
      .def_readwrite("v_step_v", &sim::dd_config::v_step_v);

  py::class_<sim::tmm_config>(m, "tmm_config")
      .def(py::init<>())
      .def_readwrite("num_wavelengths", &sim::tmm_config::num_wavelengths);

  py::class_<sim::exciton_params>(m, "exciton_params")
      .def(py::init<>())
      .def_readwrite("k_tta_m3_s", &sim::exciton_params::k_tta_m3_s)
      .def_readwrite("delta_est_ev", &sim::exciton_params::delta_est_ev);

  py::class_<sim::experimental_target>(m, "experimental_target")
      .def(py::init<>())
      .def_readwrite("device_label", &sim::experimental_target::device_label)
      .def_readwrite("von_exp_v", &sim::experimental_target::von_exp_v)
      .def_readwrite("eqe_max_exp_pct",
                     &sim::experimental_target::eqe_max_exp_pct)
      .def_readwrite("eqe_1000_exp_pct",
                     &sim::experimental_target::eqe_1000_exp_pct)
      .def_readwrite("cie_x_exp", &sim::experimental_target::cie_x_exp)
      .def_readwrite("cie_y_exp", &sim::experimental_target::cie_y_exp);

  py::class_<sim::inversion_config>(m, "inversion_config")
      .def(py::init<>())
      .def_readwrite("max_evaluations", &sim::inversion_config::max_evaluations)
      .def_readwrite("num_restarts", &sim::inversion_config::num_restarts)
      .def_readwrite("loss_tol", &sim::inversion_config::loss_tol);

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
      .def("size", &sim::prior_material_library::size);

  py::class_<sim::oled_simulator>(m, "oled_simulator")
      .def(py::init<>())
      .def_static("version_string", &sim::oled_simulator::version_string)
      .def_static("has_cuda_backend", &sim::oled_simulator::has_cuda_backend)
      .def(
          "run_full_simulation_json",
          [](const sim::oled_simulator &self, const sim::device_stack &stack,
             const sim::dd_config &dd_cfg, const sim::tmm_config &tmm_cfg,
             const sim::exciton_params &exc_params) {
            const auto res =
                self.run_full_simulation(stack, dd_cfg, tmm_cfg, exc_params);
            return sim::to_json_string(res, -1);
          },
          py::call_guard<py::gil_scoped_release>(), py::arg("stack"),
          py::arg("dd_cfg")     = sim::dd_config{},
          py::arg("tmm_cfg")    = sim::tmm_config{},
          py::arg("exc_params") = sim::exciton_params{})
      .def(
          "invert_literature_device_json",
          [](const sim::oled_simulator &self, const sim::device_stack &stack,
             const sim::experimental_target &target,
             const sim::dd_config &dd_cfg, const sim::tmm_config &tmm_cfg,
             const sim::exciton_params &exc_params,
             const sim::inversion_config &inv_cfg) {
            const auto res = self.invert_literature_device(
                stack, target, dd_cfg, tmm_cfg, exc_params, inv_cfg);
            return sim::to_json_string(res, -1);
          },
          py::call_guard<py::gil_scoped_release>(), py::arg("stack"),
          py::arg("target"), py::arg("dd_cfg") = sim::dd_config{},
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
        sim::oled_simulator engine;
        if (invert) {
          sim::inversion_config inv_cfg{};
          inv_cfg.max_evaluations = 45;
          inv_cfg.num_restarts    = 2;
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
