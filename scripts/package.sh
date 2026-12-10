#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Build and prove the Apple Silicon package.
set -eu
cd "$(dirname "$0")/.."
if [ "$(uname -sm)" != "Darwin arm64" ]; then
  echo "This package is for Apple Silicon Macs. Build it on an Apple Silicon Mac." >&2
  exit 1
fi
BLENDER="${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}"
scripts/build_native.sh -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=13.0
"$BLENDER" -b --factory-startup --python-exit-code 1 --python scripts/package.py
