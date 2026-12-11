# SPDX-License-Identifier: Apache-2.0
"""Short, one-thread pin measurements. Run with background Blender."""

import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tests'), str(ROOT/'tests/blender')]

from designblender import solver
from designblender.core import pins
from designblender.solver import sansar_clothfit
from test_pin_solver import STEP, fit_on_horizontal_body, sheet


def one_thread(backend):
    library = backend._load()
    create = library.dbs_create
    library.dbs_create = lambda _: create(1)


def slip():
    result = []
    for spacing in (.005, .01, .02):
        g, p, mesh, positions = sheet(spacing, density=1/.03)
        pins.add(g, p.id, (.06, .015))
        data, _ = solver.cloth_input(g, mesh, positions)
        sim = sansar_clothfit.start(data)
        try:
            for _ in range(240):
                sim.step(STEP)
            held = data.pins[0]
            value = float(np.linalg.norm(held.patch.center(sim.positions())-held.target)*1000)
            assert value < 5
            result.append(dict(spacing_mm=spacing*1000, points=len(positions), mass_kg=1,
                               seconds=2, slip_mm=value, stretch=sim.stretch()))
        finally:
            sim.close()
    return result


def step_cost():
    sims, costs = [], {0: [], 5: [], 50: []}
    for count in costs:
        g, piece, mesh, positions = sheet()
        for i in range(count):
            pins.add(g, piece.id, (.012 + (i % 5)*.024, .012 + (i // 5)*.024))
        data, _ = solver.cloth_input(g, mesh, positions)
        sims.append((count, sansar_clothfit.start(data, gravity=0)))
    try:
        for step in range(150):
            for count, sim in sims[::(-1 if step % 2 else 1)]:
                began = time.process_time_ns()
                sim.step(STEP)
                if step >= 30:
                    costs[count].append((time.process_time_ns()-began)/1e6)
        return [dict(pins=count, points=len(positions), samples=len(values),
                     median_ms=float(np.median(values)), mean_ms=float(np.mean(values)))
                for count, values in costs.items()]
    finally:
        for _, sim in sims:
            sim.close()


def unchanged():
    spec = importlib.util.spec_from_file_location('designblender.solver.pins_main', ROOT/'build/pins-main-backend.py')
    main = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(main)
    main.LIBRARY = str(ROOT/'build/pins-main.dylib')
    one_thread(main)
    from test_solver import ellipsoid
    results = []
    for contact in (False, True):
        g, _, mesh, positions = sheet(.01)
        positions[:, 1] = -.11
        data, _ = solver.cloth_input(g, mesh, positions)
        bodies = [ellipsoid(np.array((.1, .08, .3)), np.array((.06, 0, .88)))] if contact else []
        sims = [main.start(data, bodies), sansar_clothfit.start(data, bodies)]
        try:
            for _ in range(180):
                for sim in sims:
                    sim.step(STEP)
                np.testing.assert_array_equal(sims[0].positions(), sims[1].positions())
            results.append(dict(case='contact' if contact else 'fall', steps=180, bitwise_identical=True))
        finally:
            for sim in sims:
                sim.close()
    return results


if __name__ == '__main__':
    one_thread(sansar_clothfit)
    result = dict(slip=slip(), step_cost=step_cost(), fit=fit_on_horizontal_body(), unchanged=unchanged())
    (ROOT/'build/pins.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2), flush=True)
