#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
set -eu
cd "$(dirname "$0")/.."
case "$(uname -sm)" in
  "Darwin arm64")
    platform=macos-arm64
    BLENDER="${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}"
    scripts/build_native.sh -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=13.0 ;;
  "Linux x86_64")
    platform=linux-x64
    BLENDER="${BLENDER:-blender}"
    scripts/build_native.sh -G "Unix Makefiles" -DCMAKE_CXX_COMPILER=g++ ;;
  *) echo "Build on an Apple Silicon Mac or Linux x64. On Windows x64 use scripts/package.bat." >&2; exit 1 ;;
esac
ctest --test-dir build/native -C Release --output-on-failure --no-tests=error
"$BLENDER" -b --factory-startup --python-exit-code 1 --python scripts/package.py -- "$platform"
