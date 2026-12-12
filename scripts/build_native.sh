#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Build the solver and put it where the add-on looks for it.
set -eu
cd "$(dirname "$0")/.."
case "$(uname -s)" in
  Darwin) library=designblender_solver.dylib ;;
  Linux) library=designblender_solver.so ;;
  *) echo "On Windows use scripts/build_native.bat." >&2; exit 1 ;;
esac
# Use the same output directory for single- and multi-configuration builds.
cmake -S native -B build/native "$@" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_LIBRARY_OUTPUT_DIRECTORY_RELEASE="$PWD/build/native"
cmake --build build/native --config Release --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-2}"
mkdir -p designblender/solver/bin
# Replace the file, never write into it: macOS kills programs that load a signed
# library whose file was overwritten in place.
cp "build/native/$library" designblender/solver/bin/new
mv -f designblender/solver/bin/new "designblender/solver/bin/$library"
ls -l "designblender/solver/bin/$library"
