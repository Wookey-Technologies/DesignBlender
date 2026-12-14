# SPDX-License-Identifier: Apache-2.0
"""Blender -P entry point. The launchers redirect even Blender's startup log."""

from importlib import import_module
import json
import os
from pathlib import Path
import sys
import traceback


def _addon():
    import bpy

    root = Path(__file__).resolve().parent.parent
    if (root / "designblender/api.py").is_file():
        sys.path.insert(0, str(root))
        return import_module("designblender")
    for repo in bpy.context.preferences.extensions.repos:
        if repo.enabled and (Path(repo.directory) / "designblender/api.py").is_file():
            return import_module(f"bl_ext.{repo.module}.designblender")
    raise RuntimeError("Run from the checkout or install the DesignBlender extension")


def main():
    # Use a separate channel for the reply. Native Blender logs also use fd 1.
    if path := os.environ.get("DESIGNBLENDER_CLI_OUTPUT"):
        output = open(path, "w", encoding="utf-8")
    else:
        channel = os.environ.get("DESIGNBLENDER_CLI_FD")
        fd = int(channel) if channel else os.dup(1)
        output = os.fdopen(fd, "w", encoding="utf-8")
    os.dup2(2, 1)
    try:
        import bpy

        words = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
        addon = _addon()
        if not bpy.data.filepath:
            bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
        if not hasattr(bpy.context.scene, "designblender"):
            addon.register()
        cli = import_module(addon.__name__ + ".blender.cli")
        status, result = cli.run(words)
        text = result if isinstance(result, str) else json.dumps(result, indent=2, allow_nan=False)
        if status == 1 and "--json" not in words:
            summary = "\n".join(cli.problem_lines(result))
            if output.isatty() or (path and os.environ.get("DESIGNBLENDER_CLI_TTY") == "1"):
                text = summary
            else:
                # Pipelines already read JSON from stdout without --json.
                print(summary, file=sys.stderr)
    except Exception as error:
        traceback.print_exc()
        status = 3
        problem = dict(code="internal_error", severity="error", message=str(error), fix="Check the installation.",
                       where=dict(pieces=[], seams=[], edges=[]), values={})
        text = json.dumps(dict(ok=False, stage="startup", result=None, warnings=[], artifacts=[], problems=[problem]))
    with output:
        print(text, file=output)
    return status


if __name__ == "__main__":
    sys.exit(main())
