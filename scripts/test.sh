#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Run all tests, or just the test files named on the command line.
set -eu
cd "$(dirname "$0")/.."
BLENDER="${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}"
export BLENDER

mkdir -p build
RUN="$(mktemp -d "$PWD/build/test-python.XXXXXX")"
trap 'rm -rf "$RUN"' EXIT
mkdir -p "$RUN/tmp" "$RUN/config" "$RUN/cache" "$RUN/datafiles" "$RUN/scripts" "$RUN/extensions"
if ! (cd "$RUN"
  TMPDIR="$RUN/tmp" TMP="$RUN/tmp" TEMP="$RUN/tmp" BLENDER_USER_RESOURCES="$RUN" \
  BLENDER_USER_CONFIG="$RUN/config" BLENDER_USER_DATAFILES="$RUN/datafiles" \
  BLENDER_USER_SCRIPTS="$RUN/scripts" BLENDER_USER_EXTENSIONS="$RUN/extensions" XDG_CACHE_HOME="$RUN/cache" \
  "$BLENDER" -b --factory-startup -t 1 --python-expr \
  'import sys; print("PYTHON_PREFIX=" + sys.prefix)') > "$RUN/python.log" 2>&1; then
  cat "$RUN/python.log"
  exit 1
fi
PY="$(sed -n 's/^PYTHON_PREFIX=//p' "$RUN/python.log")"
if [ -z "$PY" ]; then
  cat "$RUN/python.log"
  echo "Blender did not report its Python folder" >&2
  exit 1
fi
PY="$(ls "$PY"/bin/python3.[0-9]* | head -1)"
"$PY" scripts/run_tests.py "$@"
