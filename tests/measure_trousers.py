# SPDX-License-Identifier: Apache-2.0
"""Compare walking trousers with the saved main library; no profile timers."""
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tests')]

from designblender.solver import sansar_clothfit
from designblender.solver.moving import diagnostics
from measure_moving_body import prepared
from moving_body import fast_walking


def main():
    source = ROOT/'build/animation-main/designblender/solver/sansar_clothfit.py'
    spec = importlib.util.spec_from_file_location('designblender.solver.trousers_main', source)
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    baseline.LIBRARY = str(ROOT/'build/animation-main-native/designblender_solver.dylib')
    data, bodies, pose = prepared(fast_walking(.01, trousers=True))
    simulations = [baseline.start_animation(data, bodies), sansar_clothfit.start_animation(data, bodies)]
    samples, difference, cache_equal = [[], []], 0., True
    try:
        for frame in range(1, 13):
            target = pose(frame/24)
            for index in ((0, 1) if frame % 2 else (1, 0)):
                sim = simulations[index]
                began = time.perf_counter()
                steps = sim.begin_frame(target, np.eye(4), 1/24)
                for step in range(steps):
                    sim.animation_step((step+1)/steps, 1/(24*steps))
                samples[index].append(time.perf_counter()-began)
            a, b = [sim.positions() for sim in simulations]
            difference = max(difference, float(abs(a-b).max()))
            cache_equal &= np.array_equal(a.astype(np.float32).view(np.uint32), b.astype(np.float32).view(np.uint32))
            report = diagnostics(data, target, b)
            assert report['inside'] == report['crossings'] == 0, (frame, report)
            assert difference <= 1e-12 and cache_equal, (frame, difference, cache_equal)
            print(frame, samples[0][-1], samples[1][-1], difference, flush=True)
    finally:
        for sim in simulations:
            sim.close()
    result = dict(points=len(data.positions), frames=12, fps=24,
                  main_seconds_per_frame=float(np.mean(samples[0])),
                  seconds_per_frame=float(np.mean(samples[1])), maximum_difference_m=difference,
                  bitwise_cache_equal=cache_equal, inside=0, crossings=0)
    (ROOT/'build/trousers-comparison.json').write_text(json.dumps(result, indent=2)+'\n')
    print(result, flush=True)


if __name__ == '__main__':
    main()
