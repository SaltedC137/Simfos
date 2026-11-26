# Feature toggles
option(ENABLE_NATIVE_OPTIMIZATION
       "Enable CPU-native SIMD instructions (-march=native / AVX2)" ON)
option(ENABLE_ASAN
       "Enable AddressSanitizer + LeakSanitizer for memory leak verification"
       OFF)
option(ENABLE_CLANG_TIDY "Enable clang-tidy static analysis during build" OFF)
option(ENABLE_OPENMP "Enable OpenMP multi-threading acceleration" ON)
option(ENABLE_TBB "Enable Intel oneAPI TBB parallel task scheduling" ON)

# Target build toggles
option(BUILD_OLED_SIM_CLI
       "Build standalone command-line executable (oled_sim_cli)" ON)
option(BUILD_OLED_SIM_TESTS
       "Build C++ Catch2 unit & physics verification suite" ON)
option(BUILD_OLED_SIM_PYTHON
       "Build Python native extension module via pybind11" ON)
option(BUILD_OLED_SIM_CUDA
       "Build CUDA GPU acceleration kernels (TMM + batched Block-Thomas)" OFF)
