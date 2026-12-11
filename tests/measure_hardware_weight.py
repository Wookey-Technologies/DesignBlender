# SPDX-License-Identifier: Apache-2.0
"""Run with Blender: repeat the hardware stress matrix and compare main's bits."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tests')]

from designblender.solver import sansar_clothfit
from hardware_samples import measure, scene


def compare_main():
    path = ROOT/'build/main_backend.py'
    if not path.exists():
        return
    spec = importlib.util.spec_from_file_location('designblender.solver.main_reference', path)
    main = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(main)
    main.LIBRARY = str(ROOT/'build/main_solver.dylib')
    for animated in (False, True):
        _, _, data, body, _ = scene(.02, 0)
        start = 'start_animation' if animated else 'start'
        a, b = getattr(main, start)(data, [body]), getattr(sansar_clothfit, start)(data, [body])
        try:
            for step in range(240):
                for sim in (a, b):
                    if animated:
                        pose = type(body)(body.positions+(.01*np.sin(step/30),0,0), body.triangles)
                        count = sim.begin_frame([pose], np.eye(4), 1/120)
                        for i in range(count):
                            sim.animation_step((i+1)/count, 1/120/count)
                    else:
                        sim.step(1/120)
                assert a.positions().tobytes()==b.positions().tobytes(), (animated, step)
        finally:
            a.close(); b.close()
    print('Main comparison: 240 static and 240 animated steps bitwise identical', flush=True)


if __name__ == '__main__':
    compare_main()
    results = []
    for spacing in (.01,.02,.04):
        for grams in (.1,10,2000):
            for animated in (False,True):
                result = measure(spacing, grams, animated)
                results.append(result)
                print(json.dumps(result), flush=True)
                (ROOT/'build/hardware-weight.json').write_text(json.dumps(results, indent=2)+'\n')
