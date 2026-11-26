add_executable(oled_sim_bench_test
    benchtest.cpp
    ${PROJECT_SOURCE_DIR}/src/utils/bench.cpp
)
oled_sim_apply_compile_settings(oled_sim_bench_test)
target_link_libraries(oled_sim_bench_test PRIVATE oledsim)
add_test(NAME oled_sim_bench_test COMMAND oled_sim_bench_test --iters 20)
set_tests_properties(oled_sim_bench_test PROPERTIES LABELS "benchmark")
