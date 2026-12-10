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
add_library(designblender_solver SHARED capi.cpp fast_cloth.cpp ${SOLVER_SOURCES})
target_compile_features(designblender_solver PRIVATE cxx_std_17)
target_compile_definitions(designblender_solver PRIVATE EIGEN_MPL2_ONLY)
target_include_directories(designblender_solver SYSTEM PRIVATE ${eigen_SOURCE_DIR})
target_link_libraries(designblender_solver PRIVATE Threads::Threads)
set_target_properties(designblender_solver PROPERTIES
  PREFIX "" CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)

# The solver's results depend on strict floating point.
if(MSVC)
  target_compile_options(designblender_solver PRIVATE /fp:strict /fp:except- /EHsc /permissive-)
  target_compile_definitions(designblender_solver PRIVATE _HAS_EXCEPTIONS=1 NOMINMAX)
else()
  target_compile_options(designblender_solver PRIVATE -fno-fast-math -ffp-contract=off)
endif()
