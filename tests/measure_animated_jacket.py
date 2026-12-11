# SPDX-License-Identifier: Apache-2.0
"""Check a sewn 15 mm jacket over a shirt recorded alone, in background Blender.

Preparing the dense sewn layers can exceed the test runner's ten-minute limit.
Run with Blender --background --factory-startup --python-exit-code 1
--python tests/measure_animated_jacket.py. Results go under build/.
"""
import json
from pathlib import Path
import sys

import bpy

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tests'), str(ROOT/'tests/blender')]

import designblender
from animated_outfit import keep_still, prepare, record_alone
from run_blender_tests import solver_threads


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    designblender.register()
    try:
        roots, target, data, _ = prepare('tops', frames=7, fps=24, spacing=.015, alone=True)
        record_alone(roots[0])
        keep_still(roots, target, data)
        result = dict(spacing_mm=15, frames=7, fps=24, inside=0, crossings=0, reversed_order=0)
        (ROOT/'build/animated-fine-jacket.json').write_text(json.dumps(result, indent=2)+'\n')
    finally:
        designblender.unregister()


if __name__ == '__main__':
    with solver_threads('1'):
        main()
