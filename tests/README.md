# OLED Simulator Test & Benchmark Suite

Modular verification suite mirroring the `src/oled_simulator` layered architecture.

## Directory Layout

```text
tests/
├── CMakeLists.txt
├── README.md
├── base/           # Bernoulli, Pasveer EGDM, Gauss-Fermi, Langevin & utils/check tests
├── mesh/           # 1D heterojunction grading modes, Selberherr ratio guard & zone refinement
├── linalg/         # Scalar Thomas & row-equilibrated 3x3 Block-Thomas vs Eigen dense LU
├── solver/         # Thermodynamic equilibrium, Mott-Gurney SCLC, 3-layer OLED, TMM, inversion
├── cuda/           # RTX GPU 4-region TMM & batched 3x3 Block-Thomas parity tests
└── benchmarks/     # RDTSC micro-benchmarks powered by utils/bench.hpp
```

## Running Tests

```bash
# Run all registered CTest suites (Release or ASan)
ctest --test-dir build/release --output-on-failure

# Run a single module test
./build/release/tests/solver/oled_sim_solver_test

# Run RDTSC micro-benchmarks
./build/release/tests/benchmarks/oled_sim_bench_test
```
