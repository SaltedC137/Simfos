#include <cmath>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "osim.hpp"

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
            << "  --invert-evals <n>       Max inversion evaluations (default "
               "120)\n"
            << "  --restarts <n>           Multi-start restarts (default 4)\n"
            << "  --gpu                    Use CUDA GPU optical TMM when "
               "available\n"
            << "  --output <path>          Write JSON output to file instead "
               "of stdout\n"
            << "  --v-end <volts>          Max bias voltage (default 6.0)\n";
}

bool parse_strict_double(const std::string &s, double &out) {
  try {
    std::size_t pos = 0;
    const double v  = std::stod(s, &pos);
    if (pos != s.size() || !std::isfinite(v)) {
      return false;
    }
    out = v;
    return true;
  } catch (...) {
    return false;
  }
}

bool parse_strict_int(const std::string &s, int &out) {
  try {
    std::size_t pos = 0;
    const int v     = std::stoi(s, &pos);
    if (pos != s.size()) {
      return false;
    }
    out = v;
    return true;
  } catch (...) {
    return false;
  }
}

std::string resolve_prior_path(const std::string &explicit_path,
                               const char *argv0) {
  if (!explicit_path.empty()) {
    return explicit_path;
  }
  std::vector<std::filesystem::path> candidates;
  if (const char *env_p = std::getenv("OLED_SIM_PRIOR_PATH");
      env_p != nullptr && *env_p != '\0') {
    candidates.emplace_back(env_p);
  }
  candidates.emplace_back("config/prior_materials.json");
  candidates.emplace_back("src/oled_simulator/config/prior_materials.json");

  if (argv0 != nullptr && *argv0 != '\0') {
    std::error_code ec;
    const auto exe_dir =
        std::filesystem::weakly_canonical(std::filesystem::path(argv0), ec)
            .parent_path();
    if (!ec && !exe_dir.empty()) {
      candidates.push_back(exe_dir / "config" / "prior_materials.json");
      candidates.push_back(exe_dir / ".." / "share" / "oled_simulator" /
                           "prior_materials.json");
      candidates.push_back(exe_dir / ".." / ".." / "config" /
                           "prior_materials.json");
    }
  }
#ifdef OLED_SIM_INSTALL_DATADIR
  candidates.push_back(std::filesystem::path(OLED_SIM_INSTALL_DATADIR) /
                       "prior_materials.json");
#endif
  for (const auto &c : candidates) {
    std::error_code ec;
    if (std::filesystem::is_regular_file(c, ec)) {
      return c.string();
    }
  }
  return "config/prior_materials.json";
}

} // namespace

int main(int argc, char **argv) {
  try {
    std::string prior_path_arg;
    std::string lit_path;
    std::string device_label;
    std::string out_path;
    bool do_invert   = false;
    bool use_gpu     = false;
    double v_end     = 6.0;
    int invert_evals = 120;
    int restarts     = 4;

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
      auto require_value = [&](const std::string &flag) -> std::string {
        if (i + 1 >= argc) {
          throw std::invalid_argument("Missing argument value after " + flag);
        }
        return argv[++i];
      };
      if (arg == "--prior") {
        prior_path_arg = require_value(arg);
      } else if (arg == "--literature") {
        lit_path = require_value(arg);
      } else if (arg == "--device") {
        device_label = require_value(arg);
      } else if (arg == "--output") {
        out_path = require_value(arg);
      } else if (arg == "--invert") {
        do_invert = true;
      } else if (arg == "--gpu") {
        use_gpu = true;
      } else if (arg == "--v-end") {
        const std::string val = require_value(arg);
        if (!parse_strict_double(val, v_end) || v_end < -20.0 || v_end > 50.0) {
          std::cerr << "Invalid --v-end value: " << val << "\n";
          return 1;
        }
      } else if (arg == "--invert-evals") {
        const std::string val = require_value(arg);
        if (!parse_strict_int(val, invert_evals) || invert_evals < 10) {
          std::cerr << "Invalid --invert-evals value: " << val << "\n";
          return 1;
        }
      } else if (arg == "--restarts") {
        const std::string val = require_value(arg);
        if (!parse_strict_int(val, restarts) || restarts < 1) {
          std::cerr << "Invalid --restarts value: " << val << "\n";
          return 1;
        }
      } else {
        std::cerr << "Unknown option: " << arg << "\n";
        print_usage(argv[0]);
        return 1;
      }
    }

    if (lit_path.empty() || device_label.empty()) {
      print_usage(argv[0]);
      return 1;
    }

    const std::string prior_path = resolve_prior_path(prior_path_arg, argv[0]);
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
    sim::apply_target_von_criterion(dd_cfg, bundle->target);
    sim::tmm_config tmm_cfg{};
    tmm_cfg.use_gpu_if_avail = use_gpu;

    sim::oled_simulator engine;
    std::string json_out;
    if (do_invert) {
      sim::inversion_config inv_cfg{};
      inv_cfg.max_evaluations             = invert_evals;
      inv_cfg.num_restarts                = restarts;
      const sim::inversion_result inv_res = engine.invert_literature_device(
          bundle->stack, bundle->target, dd_cfg, tmm_cfg, {}, inv_cfg);
      json_out = sim::to_json_string(inv_res, 2);
    } else {
      sim::simulation_result sim_res =
          engine.run_full_simulation(bundle->stack, dd_cfg, tmm_cfg);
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
  } catch (const std::exception &exc) {
    std::cerr << "Fatal error: " << exc.what() << "\n";
    return 10;
  } catch (...) {
    std::cerr << "Fatal unknown error in oled_sim_cli\n";
    return 11;
  }
}
