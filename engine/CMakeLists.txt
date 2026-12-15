# hydro_core: renderer-independent simulation core (CPU reference lives here;
# CUDA backend is added in Milestone 2 behind HYDRO_BUILD_CUDA).
add_library(hydro_core src/config.cpp)
add_library(hydro::core ALIAS hydro_core)
target_include_directories(hydro_core PUBLIC include)
target_compile_features(hydro_core PUBLIC cxx_std_17)

if(HYDRO_BUILD_TESTS)
  enable_testing()
  add_executable(hydro_test_config tests/test_config.cpp)
  target_link_libraries(hydro_test_config PRIVATE hydro::core)
  add_test(NAME config COMMAND hydro_test_config)
endif()
