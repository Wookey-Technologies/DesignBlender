# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.24)
project(DesignBlenderSolver LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

include(FetchContent)
FetchContent_Declare(eigen
  URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
  URL_HASH SHA256=8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72
  SOURCE_SUBDIR none) # headers only; skip Eigen's own build
FetchContent_MakeAvailable(eigen)
file(GENERATE OUTPUT eigen-source.txt CONTENT "${eigen_SOURCE_DIR}\n")
find_package(Threads REQUIRED)

file(GLOB SOLVER_SOURCES CONFIGURE_DEPENDS SansarClothFit/*.cpp)
add_library(clothfit OBJECT fast_cloth.cpp cloth_translation.cpp body_holds.cpp point_holds.cpp tacks.cpp wind.cpp rest_size.cpp elastic.cpp piece_loads.cpp hardware_weight.cpp surface_stitches.cpp moving_frame.cpp moving_body.cpp cloth_separation.cpp ${SOLVER_SOURCES})
set_target_properties(clothfit PROPERTIES POSITION_INDEPENDENT_CODE ON)
add_library(designblender_solver SHARED capi.cpp $<TARGET_OBJECTS:clothfit>)
set_target_properties(designblender_solver PROPERTIES PREFIX "")

# The core tests also run these programs from build/native, including on Windows.
enable_testing()
set(native_tests)
foreach(name fabrics self_impact holds elastic piece_loads moving_body hardware_weight threads pockets)
  add_executable(test_${name} ../tests/native/${name}.cpp $<TARGET_OBJECTS:clothfit>)
  set_target_properties(test_${name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_BINARY_DIR}")
  list(APPEND native_tests test_${name})
  add_test(NAME ${name} COMMAND test_${name})
endforeach()
set_tests_properties(self_impact piece_loads PROPERTIES ENVIRONMENT "SANSAR_CLOTH_PROFILE=1")

if(MSVC)
  # Keep the headers used by this build for the package's Eigen notices.
  file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/includes")
  target_compile_options(clothfit PRIVATE /sourceDependencies "${CMAKE_CURRENT_BINARY_DIR}/includes")
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  target_link_options(designblender_solver PRIVATE -static-libstdc++ -static-libgcc -Wl,--exclude-libs,ALL)
endif()

# The solver's results depend on strict floating point.
foreach(target clothfit designblender_solver ${native_tests})
  target_compile_features(${target} PRIVATE cxx_std_17)
  target_compile_definitions(${target} PRIVATE EIGEN_MPL2_ONLY)
  target_include_directories(${target} SYSTEM PRIVATE ${eigen_SOURCE_DIR})
  target_link_libraries(${target} PRIVATE Threads::Threads)
  set_target_properties(${target} PROPERTIES
    CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
  if(MSVC)
    set_target_properties(${target} PROPERTIES MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    target_compile_options(${target} PRIVATE /fp:strict /fp:except- /EHsc /permissive- /bigobj /utf-8)
    target_compile_definitions(${target} PRIVATE _HAS_EXCEPTIONS=1 NOMINMAX _WIN32_WINNT=0x0603
      _CRT_SECURE_NO_WARNINGS) # std::getenv for profiling
  else()
    target_compile_options(${target} PRIVATE -fno-fast-math -ffp-contract=off)
  endif()
endforeach()
