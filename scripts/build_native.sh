#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Build the solver and put it where the add-on looks for it.
set -eu
cd "$(dirname "$0")/.."
cmake -S native -B build/native -DCMAKE_BUILD_TYPE=Release "$@"
cmake --build build/native --config Release --parallel
mkdir -p designblender/solver/bin
# Replace the file, never write into it: macOS kills programs that load a signed
# library whose file was overwritten in place.
find build/native -maxdepth 2 \( -name 'designblender_solver.dylib' -o -name 'designblender_solver.so' \
  -o -name 'designblender_solver.dll' \) -exec cp -f {} designblender/solver/bin/new \; \
  -exec sh -c 'mv -f designblender/solver/bin/new "designblender/solver/bin/$(basename "$1")"' _ {} \;
ls -l designblender/solver/bin
