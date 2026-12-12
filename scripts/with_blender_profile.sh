#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Keep Blender preferences and Recover Last Session private to this command.
set -eu
if [ -n "${TMPDIR:-}" ]; then
  run="$(mktemp -d "$TMPDIR/designblender.XXXXXX")"
else
  run="$(mktemp -d)"
fi
trap 'rm -rf "$run"' EXIT
unset BLENDER_USER_CONFIG BLENDER_USER_SCRIPTS BLENDER_USER_DATAFILES BLENDER_USER_EXTENSIONS
export TMPDIR="$run" TMP="$run" TEMP="$run"
export BLENDER_USER_RESOURCES="$run/profile" XDG_CACHE_HOME="$run/cache"
"$@"
