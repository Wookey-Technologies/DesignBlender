#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Test the interactive tools with simulated input. Opens a Blender window.
#
# DESIGNBLENDER_UI_TEST=name  run only tests whose name contains this
# DESIGNBLENDER_SHOTS=folder  save the pictures that tests take
set -u
cd "$(dirname "$0")/.."
BLENDER="${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}"
LOG="$(mktemp)"
trap 'rm -f "$LOG"' EXIT
# The last option keeps macOS from asking to reopen windows after a crash.
"$BLENDER" --factory-startup --enable-event-simulate --no-window-focus -p 50 50 1400 900 \
  --python-exit-code 1 --python tests/ui/run.py -- -ApplePersistenceIgnoreState YES 2>&1 | tee "$LOG"
# Blender only prints errors from panels and drawing code, so look for them.
if grep -q "^Traceback" "$LOG"; then
  echo "UI TESTS LOGGED ERRORS"
  exit 1
fi
grep -q "^UI TESTS PASSED" "$LOG"
