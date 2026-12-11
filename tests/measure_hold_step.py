# SPDX-License-Identifier: Apache-2.0
"""Alternate one-thread runs using process CPU time; main library/backend in build/."""

import importlib.util
import json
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
from designblender.core.document import new_garment
from designblender.solver import sansar_clothfit
from samples import add_rectangle
from test_solver import STEP, ellipsoid
from held_bands import skirt


def single_thread(backend):
    library = backend._load()
    create = library.dbs_create
    library.dbs_create = lambda _: create(1)


def benchmark():
    spec = importlib.util.spec_from_file_location("designblender.solver._main_backend", ROOT / "build/main_backend.py")
    main = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(main)
    main.LIBRARY = str(ROOT / "build/main_solver.dylib")
    single_thread(main)
    single_thread(sansar_clothfit)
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
                        began = time.process_time()
                        sim.step(STEP)
                        costs[label].append((time.process_time() - began) * 1000)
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

    for case in ("fall", "body"):
        values = [statistics.median([r["ms_per_step"] for r in records if r["case"] == case and r["backend"] == label])
                  for label in ("main", "held-band branch")]
        print(case, values, "ratio", values[1] / values[0], "bitwise identical positions", flush=True)
    for distance, repeats in ((.02, 1), (.01, 3), (.006, 1)):
        records.extend(held_costs(distance, repeats))
    (ROOT / "build/hold-step.json").write_text(json.dumps(records, indent=2) + "\n")


def held_costs(distance, repeats):
    _, mesh, data, body = skirt(distance)
    records = []
    for repeat in range(repeats):
        variants = [("unmarked", replace(data, holds=[])), ("held", data)]
        sims = [(label, sansar_clothfit.start(cloth, [body])) for label, cloth in variants]
        costs = {label: {"sewing": [], "draping": []} for label, _ in sims}
        try:
            for step in range(840):
                for label, sim in sims[::(-1 if (step + repeat) % 2 else 1)]:
                    phase = "draping" if sim.sewn() else "sewing"
                    if phase == "draping" and len(costs[label][phase]) == 240:
                        continue
                    began = time.process_time()
                    sim.step(STEP)
                    costs[label][phase].append((time.process_time() - began) * 1000)
                if all(len(costs[label]["draping"]) == 240 for label, _ in sims):
                    break
            for label, sim in sims:
                assert len(costs[label]["draping"]) == 240, "skirt did not finish sewing and draping"
                assert sim.sewn(), "skirt did not close"
                for phase, values in costs[label].items():
                    record = dict(case=phase, backend=label, repeat=repeat,
                                  points=len(mesh.rest), steps=len(values), ms_per_step=statistics.mean(values))
                    records.append(record)
                    print(json.dumps(record), flush=True)
        finally:
            for _, sim in sims:
                sim.close()
    for phase, limit in (("sewing", 2), ("draping", 1.2)):
        values = [statistics.median([r["ms_per_step"] for r in records
                                    if r["case"] == phase and r["backend"] == label])
                  for label in ("unmarked", "held")]
        ratio = values[1] / values[0]
        print(len(mesh.rest), "points", phase, values, "held/unmarked CPU ratio", ratio, flush=True)
        assert ratio <= limit, f"held {phase} exceeded {limit} times unmarked CPU time"
    return records


if __name__ == "__main__":
    benchmark()
