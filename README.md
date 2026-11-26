# OLED Simulator (`liboledsim.a`)

High-performance C++20 / CUDA numerical solver for cross-scale OLED device physics simulation (M9) and automated literature parameter inversion (M6).

## Module Layout (`namespace sim`)

All source and header files follow all-lowercase naming; C++ symbols follow `snake_case` formatted with `.clang-format` and checked by `.clang-tidy`.

```text
src/oled_simulator/
├── CMakeLists.txt             # Builds liboledsim.a, oled_sim_cli, oled_sim_test, oled_simulator_cpp
├── CMakePresets.json          # release / asan / cuda / debug Ninja presets
├── config/
│   ├── setting.cmake          # Centralized CMake feature & target option() declarations
│   └── prior_materials.json   # Baseline electro-optical parameters for 20+ standard OLED materials
├── include/ & src/
│   ├── utils/                 # log.hpp, check.hpp, bench.hpp, mathutils.hpp
│   ├── base/                  # constants.hpp, types.hpp, constitutive.hpp (PF / Pasveer EGDM / Gauss-Fermi)
│   ├── mesh/                  # mesh1d.hpp (uniform / tanh / geometric / Debye + zone refinement)
│   ├── linalg/                # blocktridiagonal.hpp (row-equilibrated O(N) 3x3 Block-Thomas)
│   ├── fem/                   # sgdiscretization.hpp (Koprucki-Gartner GSG fluxes & Schottky contacts)
│   ├── asm/                   # ddassembler.hpp (coupled residuals & 3-color CPR Jacobian)
│   ├── solver/                # driftdiffusion, opticaltmm, excitonkinetics, parameterinversion, simulator
│   └── io/                    # datainterface.hpp (abstract data_provider, stack parser, JSON IO)
├── cuda/tmmcudakernel.cu      # CUDA GPU 4-region stratified TMM & batched 3x3 Block-Thomas solver
├── cli/main.cpp               # Standalone CLI (oled_sim_cli)
├── python/bindings.cpp        # GIL-releasing Pybind11 extension (oled_simulator_cpp)
└── tests/testmain.cpp         # Catch2 physics & numerical verification suite
```

## Build & Verification

```bash
# 1. Release build (produces build/release/liboledsim.a)
cmake -S . --preset release
cmake --build build/release
ctest --test-dir build/release --output-on-failure

# 2. AddressSanitizer + LeakSanitizer build
cmake -S . --preset asan
cmake --build build/asan
ASAN_OPTIONS=detect_leaks=1 ./build/asan/oled_sim_test

# 3. CLI forward simulation & literature parameter inversion
./build/release/oled_sim_cli \
  --prior config/prior_materials.json \
  --literature ../../output/workbench/runs/tian2020__抽取_001.json \
  --device Green1 --v-end 5.0 --invert
```

## Physics Verification Guarantees

- **Thermodynamic Equilibrium**: Multilayer heterojunctions exhibit zero leakage current at $V = 0\text{ V}$ ($|J(0)| / J_0 < 10^{-14}$) for both Boltzmann and Gauss-Fermi statistics.
- **Mott-Gurney SCLC**: Single-carrier hole-only drift-diffusion matches analytical $J = \frac{9}{8}\varepsilon_0\varepsilon_r\mu V^2/L^3$ and quadratic $V^2$ scaling.
- **Current Conservation**: Bipolar multilayer OLED simulations satisfy $\Delta J / J < 10^{-4}$ across all heterointerfaces.
- **Detailed Balance**: Exciton kinetics enforces $k_{\text{RISC}} = \frac{1}{3} k_{\text{ISC}} \exp(-\Delta E_{\text{ST}} / k_B T)$.
- **CUDA Parity**: GPU 4-region TMM and 64-system batched 3×3 Block-Thomas match CPU Eigen3 solvers to $< 10^{-6}$ (TMM) and $< 10^{-11}$ (linear solver).
