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
cmake -S native -B build/native -DCMAKE_BUILD_TYPE=Release "$@"
cmake --build build/native --config Release --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-2}"
mkdir -p designblender/solver/bin
# Replace the file, never write into it: macOS kills programs that load a signed
# library whose file was overwritten in place.
source="build/native/$library"
if [ -f "build/native/Release/$library" ]; then source="build/native/Release/$library"; fi
cp "$source" designblender/solver/bin/new
mv -f designblender/solver/bin/new "designblender/solver/bin/$library"
ls -l "designblender/solver/bin/$library"
