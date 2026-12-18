# hydro_core: renderer-independent simulation core (CPU reference lives here;
# CUDA backend is added in Milestone 2 behind HYDRO_BUILD_CUDA).
add_library(hydro_core src/config.cpp src/particles.cpp src/sph_cpu.cpp src/wire_format.cpp)
add_library(hydro::core ALIAS hydro_core)
target_include_directories(hydro_core PUBLIC include)
target_compile_features(hydro_core PUBLIC cxx_std_17)

if(HYDRO_BUILD_TESTS)
  add_executable(hydro_test_config tests/test_config.cpp)
  target_link_libraries(hydro_test_config PRIVATE hydro::core)
  add_test(NAME config COMMAND hydro_test_config)
endif()

if(HYDRO_BUILD_TESTS)
  add_executable(hydro_test_sph_cpu tests/test_sph_cpu.cpp)
  target_link_libraries(hydro_test_sph_cpu PRIVATE hydro::core)
  add_test(NAME sph_cpu COMMAND hydro_test_sph_cpu)

  add_executable(hydro_test_wire_format tests/test_wire_format.cpp)
  target_link_libraries(hydro_test_wire_format PRIVATE hydro::core)
  add_test(NAME wire_format
           COMMAND hydro_test_wire_format ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/frame_v1.bin)
endif()

if(HYDRO_BUILD_CUDA)
  add_library(hydro_cuda src/cuda/sph_naive.cu src/cuda/sph_grid.cu)
  add_library(hydro::cuda ALIAS hydro_cuda)
  target_link_libraries(hydro_cuda PUBLIC hydro::core)
  set_target_properties(hydro_cuda PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
  if(HYDRO_BUILD_TESTS)
    add_executable(hydro_test_gpu_vs_cpu tests/test_gpu_vs_cpu.cu)
    target_link_libraries(hydro_test_gpu_vs_cpu PRIVATE hydro::cuda)
    add_test(NAME gpu_vs_cpu COMMAND hydro_test_gpu_vs_cpu)  # needs NVIDIA GPU
    add_executable(hydro_test_grid_vs_cpu tests/test_grid_vs_cpu.cu)
    target_link_libraries(hydro_test_grid_vs_cpu PRIVATE hydro::cuda)
    add_test(NAME grid_vs_cpu COMMAND hydro_test_grid_vs_cpu)  # needs NVIDIA GPU
  endif()
  add_executable(hydro_bench_grid ${CMAKE_SOURCE_DIR}/bench/bench_grid_vs_naive.cu)
  target_link_libraries(hydro_bench_grid PRIVATE hydro::cuda)
endif()
