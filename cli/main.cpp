#include <fstream>
#include <iostream>
#include <string>

#include "io/datainterface.hpp"
#include "solver/simulator.hpp"
#include "utils/log.hpp"

namespace {

void print_usage(const char *prog) {
  std::cout << "Usage: " << prog << " [options]\n"
            << "  --version                Print simulator version\n"
            << "  --prior <path>           Path to prior_materials.json\n"
            << "  --literature <path>      Path to NERRE extraction JSON\n"
            << "  --device <label>         Device label inside literature JSON "
               "(e.g. Green1)\n"
            << "  --invert                 Run M6/M9 parameter inversion "
               "against targets\n"
            << "  --output <path>          Write JSON output to file instead "
               "of stdout\n"
            << "  --v-end <volts>          Max bias voltage (default 6.0)\n";
}

} // namespace

int main(int argc, char **argv) {
  std::string prior_path = "config/prior_materials.json";
  std::string lit_path;
  std::string device_label;
  std::string out_path;
  bool do_invert = false;
  double v_end   = 6.0;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--version") {
      std::cout << "oled_simulator " << sim::oled_simulator::version_string()
                << " (cuda="
                << (sim::oled_simulator::has_cuda_backend() ? "on" : "off")
                << ")\n";
      return 0;
    }
    if (arg == "--help" || arg == "-h") {
      print_usage(argv[0]);
      return 0;
    }
    if (arg == "--prior" && i + 1 < argc) {
      prior_path = argv[++i];
    } else if (arg == "--literature" && i + 1 < argc) {
      lit_path = argv[++i];
    } else if (arg == "--device" && i + 1 < argc) {
      device_label = argv[++i];
    } else if (arg == "--output" && i + 1 < argc) {
      out_path = argv[++i];
    } else if (arg == "--invert") {
      do_invert = true;
    } else if (arg == "--v-end" && i + 1 < argc) {
      v_end = std::stod(argv[++i]);
    }
  }

  if (lit_path.empty() || device_label.empty()) {
    print_usage(argv[0]);
    return 1;
  }

  sim::prior_material_library prior_lib;
  std::string err;
  if (!prior_lib.load_from_file(prior_path, &err)) {
    LOG(ERROR) << "Error loading prior materials: " << err;
    return 2;
  }

  sim::json_literature_provider provider(lit_path, prior_lib);
  auto bundle = provider.load_device(device_label);
  if (!bundle.has_value()) {
    LOG(ERROR) << "Device '" << device_label << "' not found in " << lit_path;
    return 3;
  }

  sim::dd_config dd_cfg{};
  dd_cfg.v_end_v = v_end;

  sim::oled_simulator engine;
  std::string json_out;
  if (do_invert) {
    sim::inversion_config inv_cfg{};
    inv_cfg.max_evaluations             = 45;
    inv_cfg.num_restarts                = 2;
    const sim::inversion_result inv_res = engine.invert_literature_device(
        bundle->stack, bundle->target, dd_cfg, {}, {}, inv_cfg);
    json_out = sim::to_json_string(inv_res, 2);
  } else {
    sim::simulation_result sim_res =
        engine.run_full_simulation(bundle->stack, dd_cfg);
    sim_res.imputed_fields = bundle->imputed_fields;
    sim_res.warnings.insert(sim_res.warnings.end(), bundle->warnings.begin(),
                            bundle->warnings.end());
    json_out = sim::to_json_string(sim_res, 2);
  }

  if (!out_path.empty()) {
    std::ofstream ofs(out_path);
    if (!ofs.is_open()) {
      std::cerr << "Failed to write output file: " << out_path << "\n";
      return 4;
    }
    ofs << json_out << "\n";
  } else {
    std::cout << json_out << "\n";
  }
  return 0;
}
