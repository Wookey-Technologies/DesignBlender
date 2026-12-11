# SPDX-License-Identifier: Apache-2.0
"""Compare untouched steps with local main; both libraries live in build/."""
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tests')]

from designblender.solver import sansar_clothfit
from held_bands import skirt, STEP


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
    _, _, data, body = skirt(distance=.03)
    a, b = baseline.start(data, [body]), sansar_clothfit.start(data, [body])
    costs = [[], []]
    try:
        for step in range(600):
            for index in ((0, 1) if step % 2 else (1, 0)):
                start = time.process_time_ns()
                (a, b)[index].step(STEP)
                costs[index].append((time.process_time_ns()-start)/1e6)
            left, right = a.positions(), b.positions()
            np.testing.assert_array_equal(left.view(np.uint64), right.view(np.uint64))
    finally:
        a.close()
        b.close()
    report = dict(steps=600, points=len(data.positions), bitwise_identical_to_main=True,
                  main_step_ms=float(np.median(costs[0])), steam_step_ms=float(np.median(costs[1])))
    (ROOT/'build/steam-main-comparison.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
