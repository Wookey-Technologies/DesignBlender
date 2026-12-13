# SPDX-License-Identifier: Apache-2.0
"""Compare plain, saved and live Steam with main; libraries live in build/."""
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tests')]

from designblender.solver import sansar_clothfit
from designblender import solver
from designblender.core import steam
from held_bands import comparison_skirt, STEP
from steam_samples import fill


def main():
    path = ROOT/'build/steam-main-source/designblender/solver/sansar_clothfit.py'
    spec = importlib.util.spec_from_file_location('designblender.solver.steam_main', path)
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    baseline.LIBRARY = str(ROOT/'build/steam-main-native/designblender_solver.dylib')
    for backend in (baseline, sansar_clothfit):
        library = backend._load()
        create = library.dbs_create
        library.dbs_create = lambda _, create=create: create(1)
    report = {}
    for mode in ('plain', 'saved', 'live'):
        garment, mesh, data, body = comparison_skirt(distance=.03)
        for piece in garment.pieces:
            fill(piece, 8, lambda p: float(np.clip(1-p[1]/.12, 0, 1)))
        if mode == 'saved':
            data = solver.cloth_input(garment, mesh, data.positions)[0]
        target = 1-steam.triangle_values(garment, mesh)/100
        a, b = baseline.start(data, [body]), sansar_clothfit.start(data, [body])
        costs = [[], []]
        try:
            for step in range(600):
                for index in ((0, 1) if step % 2 else (1, 0)):
                    sim = (a, b)[index]
                    if mode == 'live':
                        used = sim.set_triangle_rest_scales(target)
                    start = time.process_time_ns()
                    sim.step(STEP)
                    costs[index].append((time.process_time_ns()-start)/1e6)
                left, right = a.positions(), b.positions()
                np.testing.assert_array_equal(left.view(np.uint64), right.view(np.uint64), err_msg=f'{mode}, step {step}')
            if mode == 'live':
                np.testing.assert_array_equal(used, target)
        finally:
            a.close()
            b.close()
        report[mode] = dict(steps=600, points=len(data.positions), bitwise_identical_to_main=True,
                           main_step_ms=float(np.median(costs[0])), steam_step_ms=float(np.median(costs[1])))
    (ROOT/'build/steam-main-comparison.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)
    return report


if __name__ == '__main__':
    main()
