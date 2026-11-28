cmake_minimum_required(VERSION 3.24)
project(oled_simulator
    VERSION 1.1.0
    DESCRIPTION "High-performance C++20/CUDA numerical solver for OLED molecular & device simulation"
    LANGUAGES CXX
)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Choose build type (Release/Debug)" FORCE)
endif()

# Feature and target options (strictly option() declarations only)
include(config/setting.cmake)

set(OLED_SIM_STATIC_LIB_NAME "oledsim" CACHE STRING "Output base name of the static library (produces liboledsim.a)")
set(OLED_SIM_CUDA_ARCHS      "native"  CACHE STRING "Target CUDA GPU architectures (e.g. native, 75;80;86;89)")

function(oled_sim_apply_compile_settings target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:/W4 /permissive- /utf-8>
            $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:/O2 /Oi /Ot>
        )
        if(ENABLE_NATIVE_OPTIMIZATION)
            target_compile_options(${target_name} PRIVATE
                $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:/arch:AVX2>
            )
        endif()
    else()
        target_compile_options(${target_name} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>
            $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:-O3 -funroll-loops>
            $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Debug>>:-g -O1>
        )
        if(ENABLE_NATIVE_OPTIMIZATION)
            target_compile_options(${target_name} PRIVATE
                $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:-march=native>
            )
        else()
            target_compile_options(${target_name} PRIVATE
                $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>,$<STREQUAL:${CMAKE_SYSTEM_PROCESSOR},x86_64>>:-march=x86-64-v3>
            )
        endif()

        if(ENABLE_ASAN)
            target_compile_options(${target_name} PRIVATE
                $<$<COMPILE_LANGUAGE:CXX>:-fsanitize=address -fno-omit-frame-pointer -g>
            )
            target_link_options(${target_name} PUBLIC -fsanitize=address)
        endif()
    endif()

    if(BUILD_OLED_SIM_CUDA)
        # nvcc options (preserve strict IEEE-754 FP64 precision; do not enable --use_fast_math)
        target_compile_options(${target_name} PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
            $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:-lineinfo>
            $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-G;-g;-O0>
        )
    endif()
endfunction()

if(ENABLE_CLANG_TIDY)
    find_program(CLANG_TIDY_EXE NAMES clang-tidy)
    if(CLANG_TIDY_EXE)
        set(CMAKE_CXX_CLANG_TIDY "${CLANG_TIDY_EXE};--config-file=${CMAKE_CURRENT_SOURCE_DIR}/.clang-tidy")
        message(STATUS "clang-tidy enabled: ${CLANG_TIDY_EXE}")
    else()
        message(WARNING "ENABLE_CLANG_TIDY is ON, but clang-tidy executable was not found")
    endif()
endif()

set(OLED_SIM_WITH_OPENMP OFF)
if(ENABLE_OPENMP)
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        set(OLED_SIM_WITH_OPENMP ON)
        message(STATUS "OpenMP multi-threading acceleration enabled")
    endif()
endif()

# 1. nlohmann_json (REQUIRED PRIVATE — only used internally by datainterface.cpp)
find_package(nlohmann_json CONFIG QUIET)
if(NOT nlohmann_json_FOUND)
    find_path(NLOHMANN_JSON_INCLUDE_DIR "nlohmann/json.hpp")
    if(NLOHMANN_JSON_INCLUDE_DIR)
        add_library(nlohmann_json::nlohmann_json INTERFACE IMPORTED)
        set_target_properties(nlohmann_json::nlohmann_json PROPERTIES
            INTERFACE_INCLUDE_DIRECTORIES "${NLOHMANN_JSON_INCLUDE_DIR}"
        )
        set(nlohmann_json_FOUND TRUE)
    else()
        message(FATAL_ERROR "nlohmann_json is required to build oled_simulator")
    endif()
endif()

# 2. Eigen3 (SIMD dense & sparse linear algebra)
find_package(Eigen3 CONFIG REQUIRED)
message(STATUS "Found Eigen3: High-performance linear algebra solver linked")

# 3. Intel oneAPI TBB
set(OLED_SIM_WITH_TBB OFF)
if(ENABLE_TBB)
    find_package(TBB CONFIG QUIET)
    if(TBB_FOUND)
        set(OLED_SIM_WITH_TBB ON)
        message(STATUS "Found Intel TBB: Multi-core task parallelism enabled")
    endif()
endif()

# 4. pybind11 (Python native extension)
if(BUILD_OLED_SIM_PYTHON)
    set(Python3_FIND_VIRTUALENV FIRST)
    set(PYBIND11_FINDPYTHON ON)
    find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
    find_package(pybind11 CONFIG QUIET)
    if(NOT pybind11_FOUND)
        execute_process(
            COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
            OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
        )
        if(PYBIND11_CMAKE_DIR)
            list(APPEND CMAKE_PREFIX_PATH "${PYBIND11_CMAKE_DIR}")
            find_package(pybind11 CONFIG QUIET)
        endif()
    endif()
    if(NOT pybind11_FOUND)
        message(FATAL_ERROR "BUILD_OLED_SIM_PYTHON=ON, but pybind11 was not found for ${Python3_EXECUTABLE}")
    endif()
endif()

# 5. Optional CUDA GPU backend compiled strictly with NVIDIA nvcc
set(OLED_SIM_WITH_CUDA OFF)
set(OLED_SIM_EXTRA_SOURCES "")
if(BUILD_OLED_SIM_CUDA)
    if(NOT CMAKE_CUDA_COMPILER OR NOT CMAKE_CUDA_COMPILER MATCHES "nvcc(\\.exe)?$")
        find_program(OLED_SIM_NVCC_EXECUTABLE
            NAMES nvcc
            HINTS
                ENV CUDA_PATH
                ENV CUDA_HOME
                ENV CUDAToolkit_ROOT
                /usr/local/cuda
                /opt/cuda
            PATH_SUFFIXES bin
        )
        if(NOT OLED_SIM_NVCC_EXECUTABLE)
            message(FATAL_ERROR
                "BUILD_OLED_SIM_CUDA is ON, but NVIDIA nvcc was not found. "
                "Install CUDA Toolkit, set CUDA_HOME, or pass -DCMAKE_CUDA_COMPILER=/path/to/nvcc."
            )
        endif()
        set(CMAKE_CUDA_COMPILER "${OLED_SIM_NVCC_EXECUTABLE}"
            CACHE FILEPATH "NVIDIA CUDA compiler (nvcc)" FORCE)
    endif()

    set(CMAKE_CUDA_ARCHITECTURES "${OLED_SIM_CUDA_ARCHS}")
    set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
    enable_language(CUDA)

    if(NOT CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
        message(FATAL_ERROR
            "CUDA backend requires NVIDIA nvcc, but detected compiler '${CMAKE_CUDA_COMPILER_ID}' "
            "at '${CMAKE_CUDA_COMPILER}'."
        )
    endif()

    find_package(CUDAToolkit REQUIRED)
    set(OLED_SIM_WITH_CUDA ON)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_EXTENSIONS OFF)
    list(APPEND OLED_SIM_EXTRA_SOURCES
        cuda/cudamem.cu
        cuda/tmmkernel.cu
        cuda/thomaskernel.cu
    )
    message(STATUS
        "CUDA GPU backend enabled via nvcc: ${CMAKE_CUDA_COMPILER} "
        "(v${CMAKE_CUDA_COMPILER_VERSION}, architectures: ${CMAKE_CUDA_ARCHITECTURES}, runtime: Shared)"
    )
endif()

# Static library target producing liboledsim.a (bench.cpp excluded from production lib)
add_library(oledsim STATIC
    src/utils/mathutils.cpp
    src/utils/log.cpp
    src/base/memory.cpp
    src/base/scheduler.cpp
    src/base/constitutive.cpp
    src/mesh/mesh1d.cpp
    src/linalg/vector.cpp
    src/linalg/operator.cpp
    src/linalg/solvers.cpp
    src/linalg/blocktridiagonal.cpp
    src/fem/sgdiscretization.cpp
    src/asm/ddassembler.cpp
    src/solver/driftdiffusion.cpp
    src/solver/opticaltmm.cpp
    src/solver/excitonkinetics.cpp
    src/solver/parameterinversion.cpp
    src/solver/simulator.cpp
    src/io/materialdb.cpp
    src/io/stackparser.cpp
    src/io/jsonprovider.cpp
    src/io/jsonserializer.cpp
    ${OLED_SIM_EXTRA_SOURCES}
)

add_library(oled_sim_core ALIAS oledsim)
add_library(oled_simulator::oled_sim_core ALIAS oledsim)

set_target_properties(oledsim PROPERTIES
    OUTPUT_NAME "${OLED_SIM_STATIC_LIB_NAME}"
    EXPORT_NAME "oled_sim_core"
    POSITION_INDEPENDENT_CODE ON
)

target_compile_features(oledsim PUBLIC cxx_std_20)
oled_sim_apply_compile_settings(oledsim)

target_include_directories(oledsim PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

if(BUILD_OLED_SIM_CUDA)
    set_target_properties(oledsim PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
        CUDA_EXTENSIONS OFF
        CUDA_SEPARABLE_COMPILATION OFF
        CUDA_RUNTIME_LIBRARY Shared
    )
    target_compile_definitions(oledsim PUBLIC OLED_SIM_HAS_CUDA=1)
    target_link_libraries(oledsim PUBLIC CUDA::cudart)
endif()

target_include_directories(oledsim PRIVATE $<BUILD_INTERFACE:$<TARGET_PROPERTY:nlohmann_json::nlohmann_json,INTERFACE_INCLUDE_DIRECTORIES>>)

if(TARGET Eigen3::Eigen)
    target_link_libraries(oledsim PUBLIC Eigen3::Eigen)
    target_compile_definitions(oledsim PUBLIC OLED_SIM_HAS_EIGEN=1)
endif()

if(OLED_SIM_WITH_TBB AND TARGET TBB::tbb)
    target_link_libraries(oledsim PUBLIC TBB::tbb)
    target_compile_definitions(oledsim PUBLIC OLED_SIM_HAS_TBB=1)
endif()

if(OLED_SIM_WITH_OPENMP)
    target_link_libraries(oledsim PUBLIC OpenMP::OpenMP_CXX)
endif()

if(BUILD_OLED_SIM_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

if(BUILD_OLED_SIM_CLI)
    add_executable(oled_sim_cli
        cli/main.cpp
    )
    oled_sim_apply_compile_settings(oled_sim_cli)
    target_link_libraries(oled_sim_cli PRIVATE oledsim)
    target_compile_definitions(oled_sim_cli PRIVATE
        OLED_SIM_INSTALL_DATADIR="${CMAKE_INSTALL_FULL_DATADIR}/oled_simulator"
    )
endif()

if(BUILD_OLED_SIM_PYTHON AND TARGET pybind11::module)
    pybind11_add_module(oled_simulator_cpp
        python/bindings.cpp
    )
    oled_sim_apply_compile_settings(oled_simulator_cpp)
    target_link_libraries(oled_simulator_cpp PRIVATE oledsim)

    set_target_properties(oled_simulator_cpp PROPERTIES
        OUTPUT_NAME "oled_simulator_cpp"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/python"
    )
    message(STATUS "Configured Python native extension module: oled_simulator_cpp (${Python3_EXECUTABLE})")
endif()

# Install & CMake Package Config Export
install(TARGETS oledsim
    EXPORT oled_simulatorTargets
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
)
if(BUILD_OLED_SIM_CLI)
    install(TARGETS oled_sim_cli
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    )
endif()
install(DIRECTORY include/ DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(FILES osim.hpp DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(FILES config/prior_materials.json config/optical_dispersion.json
    DESTINATION "${CMAKE_INSTALL_DATADIR}/oled_simulator"
)

configure_package_config_file(
    cmake/oled_simulatorConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/oled_simulatorConfig.cmake"
    INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/oled_simulator"
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/oled_simulatorConfigVersion.cmake"
    VERSION "${PROJECT_VERSION}"
    COMPATIBILITY SameMajorVersion
)
install(EXPORT oled_simulatorTargets
    NAMESPACE oled_simulator::
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/oled_simulator"
)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/oled_simulatorConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/oled_simulatorConfigVersion.cmake"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/oled_simulator"
)
