# SPDX-License-Identifier: Apache-2.0
"""Compare each stored float32 frame with origin/main's native library."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tests')]

from designblender import solver
from designblender.solver import sansar_clothfit
from designblender.solver.outfit import combine
from moving_body import fast_tube, fast_walking
from measure_moving_body import prepared


def main():
    source = ROOT/'build/animation-main/designblender/solver/sansar_clothfit.py'
    spec = importlib.util.spec_from_file_location('designblender.solver.animation_main', source)
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    baseline.LIBRARY = str(ROOT/'build/animation-main-native/designblender_solver.dylib')
    for backend in (baseline, sansar_clothfit):
        library = backend._load()
        create = library.dbs_create
        library.dbs_create = lambda _, create=create: create(1)
    report = {}
    for name, sample in (('tube', fast_tube(.04)), ('walking-skirt', fast_walking(.04))):
        data, bodies, pose = prepared(sample)
        data, _ = combine([('Garment', data, False)])
        a, b = baseline.start_animation(data, bodies), sansar_clothfit.start_animation(data, bodies)
        difference = 0.
        try:
            for frame in range(37):
                target = pose(frame/24)
                if frame:
                    for sim in (a, b):
                        steps = sim.begin_frame(target, np.eye(4), 1/24)
                        for step in range(steps):
                            sim.animation_step((step+1)/steps, 1/(24*steps))
                left, right = a.positions(), b.positions()
                difference = max(difference, float(np.max(abs(left-right))))
                np.testing.assert_array_equal(left.view(np.uint64), right.view(np.uint64), err_msg=f'{name}: frame {frame}')
                np.testing.assert_array_equal(left.astype(np.float32).view(np.uint32), right.astype(np.float32).view(np.uint32))
        finally:
            a.close()
            b.close()
        report[name] = dict(points=len(data.positions), frames=37, bitwise_cache_equal=True, maximum_difference_m=difference)
    (ROOT/'build/animation-main-comparison.json').write_text(json.dumps(report, indent=2)+'\n')
    print(report, flush=True)


if __name__ == '__main__':
    main()
