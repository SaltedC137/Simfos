find_package(Catch2 3 CONFIG QUIET)
if(Catch2_FOUND)
    set(OLED_SIM_CATCH2_TARGET Catch2::Catch2WithMain)
    set(OLED_SIM_CATCH2_DEFINE OLED_SIM_CATCH2_V3=1)
else()
    find_package(Catch2 2 CONFIG REQUIRED)
    set(OLED_SIM_CATCH2_TARGET Catch2::Catch2)
    set(OLED_SIM_CATCH2_DEFINE OLED_SIM_CATCH2_V2=1)
endif()

function(oled_sim_add_catch_test target_name source_file)
    add_executable(${target_name} ${source_file})
    oled_sim_apply_compile_settings(${target_name})
    target_link_libraries(${target_name} PRIVATE oledsim ${OLED_SIM_CATCH2_TARGET})
    target_compile_definitions(${target_name} PRIVATE
        ${OLED_SIM_CATCH2_DEFINE}
        OLED_SIM_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
    )
    add_test(NAME ${target_name} COMMAND ${target_name})
    set_tests_properties(${target_name} PROPERTIES LABELS "unit")
endfunction()

add_subdirectory(base)
add_subdirectory(mesh)
add_subdirectory(linalg)
add_subdirectory(solver)
add_subdirectory(benchmarks)

if(BUILD_OLED_SIM_CUDA)
    add_subdirectory(cuda)
endif()
