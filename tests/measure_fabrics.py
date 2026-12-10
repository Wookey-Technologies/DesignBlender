# SPDX-License-Identifier: Apache-2.0
"""Run with Blender --background --factory-startup --python tests/measure_fabrics.py."""
from dataclasses import replace
from pathlib import Path
import statistics
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(ROOT / "tests/blender")]

from designblender import solver
from designblender.blender.delaunay import cdt
from designblender.core import meshing
from samples import two_panels
from test_solver import STEP, around_body, ellipsoid


garment = two_panels()
garment.particle_distance = .008
mesh = meshing.build(garment, cdt)
start = around_body(mesh, .21, .06, .75)
body = ellipsoid(np.array([.19, .16, .6]), np.array([0, 0, .75]))
single, _ = solver.cloth_input(garment, mesh, start)
denim = replace(garment.fabrics[0], id="denim", name="Denim", density=.4,
                stretch_weft=80000, stretch_warp=120000, shear=450, bend_warp=3e-4, bend_weft=3e-4)
garment.fabrics.append(denim)
garment.pieces[1].fabric = denim.id
mixed, _ = solver.cloth_input(garment, mesh, start)

measurements = {"single": [], "mixed": []}
for repeat in range(3):
    cases = [("single", single), ("mixed", mixed)]
    for name, data in cases[::(-1 if repeat % 2 else 1)]:
        began = time.perf_counter()
        sim = solver.backend().start(data, [body])
        preparation = time.perf_counter() - began
        try:
            for _ in range(30):
                sim.step(STEP)
            began = time.perf_counter()
            for _ in range(120):
                sim.step(STEP)
            milliseconds = (time.perf_counter() - began) / 120 * 1000
            measurements[name].append(milliseconds)
            print(f"{len(mesh.rest)} points, {name}, prepare {preparation:.3f} s, "
                  f"step {milliseconds:.3f} ms", flush=True)
        finally:
            sim.close()
one, mixed = (statistics.median(measurements[name]) for name in ("single", "mixed"))
print(f"Median single {one:.3f} ms, mixed {mixed:.3f} ms, mixed/single {mixed / one:.3f}")
