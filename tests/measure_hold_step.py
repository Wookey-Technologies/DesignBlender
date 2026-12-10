# SPDX-License-Identifier: Apache-2.0
"""Compare the unchanged path to a main library and backend saved in build/."""

import importlib.util
import json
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
from designblender.core.document import new_garment
from designblender.solver import sansar_clothfit
from samples import add_rectangle
from test_solver import STEP, ellipsoid


def benchmark():
    spec = importlib.util.spec_from_file_location("designblender.solver._main_backend", ROOT / "build/main_backend.py")
    main = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(main)
    main.LIBRARY = str(ROOT / "build/main_solver.dylib")
    garment = new_garment("Step comparison")
    garment.particle_distance = .01
    add_rectangle(garment, "Panel", .93, .93)
    mesh = meshing.build(garment, cdt)
    records = []
    for with_body in (False, True):
        down = mesh.rest[:, 1]
        if with_body:
            positions = np.column_stack([mesh.rest[:, 0] - .465, -.15 - down * np.sin(.35), 1.3 - down * np.cos(.35)])
            bodies = [ellipsoid(np.array([.3, .2, .6]), np.array([0, 0, .6]))]
        else:
            positions, bodies = np.column_stack([mesh.rest - .465, np.ones(len(mesh.rest))]), []
        data, _ = solver.cloth_input(garment, mesh, positions)
        if with_body:
            data.locked[:] = down < .005
        sims = [("main", main.start(data, bodies)), ("held-band branch", sansar_clothfit.start(data, bodies))]
        try:
            for _ in range(120):
                for _, sim in sims:
                    sim.step(STEP)
            for repeat in range(3):
                costs = {label: [] for label, _ in sims}
                for step in range(90):
                    for label, sim in sims[::(-1 if step % 2 else 1)]:
                        began = time.perf_counter()
                        sim.step(STEP)
                        costs[label].append((time.perf_counter() - began) * 1000)
                for label, sim in sims:
                    ms = statistics.mean(costs[label])
                    record = dict(case="body" if with_body else "fall", backend=label, repeat=repeat,
                                  points=len(positions), ms_per_step=ms)
                    records.append(record)
                    print(json.dumps(record), flush=True)
                np.testing.assert_array_equal(sims[0][1].positions(), sims[1][1].positions())
        finally:
            for _, sim in sims:
                sim.close()
    (ROOT / "build/hold-step.json").write_text(json.dumps(records, indent=2) + "\n")
    for case in ("fall", "body"):
        values = [statistics.median([r["ms_per_step"] for r in records if r["case"] == case and r["backend"] == label])
                  for label in ("main", "held-band branch")]
        print(case, values, "ratio", values[1] / values[0], "bitwise identical positions", flush=True)


if __name__ == "__main__":
    benchmark()
