cmake_minimum_required(VERSION 3.20)
project(oled_simulator 
    VERSION 1.0.0 
    DESCRIPTION "High-performance C++ numerical solver for OLED molecular & device simulation"
    LANGUAGES CXX
)

# Standard C++20
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Export compile commands for VS Code / clangd
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Default to Release build
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Choose build type" FORCE)
endif()

option(ENABLE_NATIVE_OPTIMIZATION "Enable CPU-native SIMD instructions (-march=native / AVX2)" ON)

if(MSVC)
    add_compile_options(/W4 /permissive- /utf-8)
    if(CMAKE_BUILD_TYPE STREQUAL "Release")
        add_compile_options(/O2 /Oi /Ot /GL)
        if(ENABLE_NATIVE_OPTIMIZATION)
            add_compile_options(/arch:AVX2)
        endif()
    endif()
else()
    add_compile_options(-Wall -Wextra -Wpedantic)
    if(CMAKE_BUILD_TYPE STREQUAL "Release")
        add_compile_options(-O3 -funroll-loops)
        if(ENABLE_NATIVE_OPTIMIZATION)
            # Use native architecture instruction set for vectorized matrix math
            add_compile_options(-march=native)
        endif()
    endif()
endif()

# OpenMP multi-threading acceleration
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    message(STATUS "OpenMP multi-threading acceleration enabled")
endif()

option(BUILD_OLED_SIM_CLI "Build standalone command-line executable" ON)
option(BUILD_OLED_SIM_TESTS "Build C++ unit test suite" ON)
option(BUILD_OLED_SIM_PYTHON "Build Python native module via pybind11" ON)


# 1. nlohmann_json
find_package(nlohmann_json CONFIG QUIET)
if(NOT nlohmann_json_FOUND)
    # Check system /usr/include path
    find_path(NLOHMANN_JSON_INCLUDE_DIR "nlohmann/json.hpp")
    if(NLOHMANN_JSON_INCLUDE_DIR)
        add_library(nlohmann_json::nlohmann_json INTERFACE IMPORTED)
        set_target_properties(nlohmann_json::nlohmann_json PROPERTIES
            INTERFACE_INCLUDE_DIRECTORIES "${NLOHMANN_JSON_INCLUDE_DIR}"
        )
        set(nlohmann_json_FOUND TRUE)
    endif()
endif()

# 2. Eigen3 (High-performance dense & sparse linear algebra)
find_package(Eigen3 CONFIG QUIET)
if(Eigen3_FOUND)
    message(STATUS "Found Eigen3: High-performance linear algebra solver linked")
endif()

# 3. Intel oneAPI TBB (Threading Building Blocks)
find_package(TBB CONFIG QUIET)
if(TBB_FOUND)
    message(STATUS "Found Intel TBB: Multi-core task parallelism enabled")
endif()

# 4. fmt (Fast formatting)
find_package(fmt CONFIG QUIET)

# 5. pybind11 (Python native extension)
if(BUILD_OLED_SIM_PYTHON)
    find_package(pybind11 CONFIG QUIET)
    if(NOT pybind11_FOUND)
        # Check python-installed pybind11
        execute_process(
            COMMAND python3 -m pybind11 --cmakedir
            OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
        )
        if(PYBIND11_CMAKE_DIR)
            list(APPEND CMAKE_PREFIX_PATH "${PYBIND11_CMAKE_DIR}")
            find_package(pybind11 CONFIG QUIET)
        endif()
    endif()
endif()

add_library(oled_sim_core
    src/drift_diffusion.cpp
    src/optical_tmm.cpp
    src/simulator.cpp
)

target_include_directories(oled_sim_core PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

if(TARGET nlohmann_json::nlohmann_json)
    target_link_libraries(oled_sim_core PUBLIC nlohmann_json::nlohmann_json)
endif()

if(TARGET Eigen3::Eigen)
    target_link_libraries(oled_sim_core PUBLIC Eigen3::Eigen)
    target_compile_definitions(oled_sim_core PUBLIC OLED_SIM_HAS_EIGEN=1)
endif()

if(TARGET TBB::tbb)
    target_link_libraries(oled_sim_core PUBLIC TBB::tbb)
    target_compile_definitions(oled_sim_core PUBLIC OLED_SIM_HAS_TBB=1)
endif()

if(TARGET fmt::fmt)
    target_link_libraries(oled_sim_core PUBLIC fmt::fmt)
endif()

if(OpenMP_CXX_FOUND)
    target_link_libraries(oled_sim_core PUBLIC OpenMP::OpenMP_CXX)
endif()

if(BUILD_OLED_SIM_TESTS)
    enable_testing()
    add_executable(oled_sim_test
        tests/test_main.cpp
    )
    target_link_libraries(oled_sim_test PRIVATE oled_sim_core)
    add_test(NAME SimulatorSanityTest COMMAND oled_sim_test)
endif()

if(BUILD_OLED_SIM_CLI)
    add_executable(oled_sim_cli
        cli/main.cpp
    )
    target_link_libraries(oled_sim_cli PRIVATE oled_sim_core)
endif()

if(BUILD_OLED_SIM_PYTHON AND TARGET pybind11::module)
    pybind11_add_module(oled_simulator_cpp
        python/bindings.cpp
    )
    target_link_libraries(oled_simulator_cpp PRIVATE oled_sim_core)
    
    set_target_properties(oled_simulator_cpp PROPERTIES
        OUTPUT_NAME "oled_simulator_cpp"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/python"
    )
    message(STATUS "Configured Python native extension module: oled_simulator_cpp")
else()
    message(STATUS "pybind11 not found or disabled. Python module skipped.")
endif()
