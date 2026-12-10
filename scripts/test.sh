#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Run the core tests with Blender's Python, then the add-on tests in Blender.
set -eu
cd "$(dirname "$0")/.."
BLENDER="${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}"

PY="$("$BLENDER" -b --factory-startup --python-expr \
  'import sys; print("PYTHON_PREFIX=" + sys.prefix)' | sed -n 's/^PYTHON_PREFIX=//p')"
PY="$(ls "$PY"/bin/python3.[0-9]* | head -1)"

echo "== core tests"
PYTHONPATH="$PWD:$PWD/tests" "$PY" -m unittest discover -v -s tests/core
echo "== manifest"
"$BLENDER" --factory-startup --command extension validate designblender
echo "== Blender tests"
"$BLENDER" -b --factory-startup --python-exit-code 1 --python tests/run_blender_tests.py
echo "== all tests passed"
