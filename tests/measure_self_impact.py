# SPDX-License-Identifier: Apache-2.0
"""Run in background Blender; SELF_IMPACT_LABEL names the result in build/."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from designblender import solver
from designblender.blender.delaunay import cdt
from designblender.core import meshing
from designblender.core.document import new_garment
from samples import add_rectangle
from self_impact import STEP, impact, meeting_folds

if os.environ.get("SELF_IMPACT_LIBRARY"):
    from designblender.solver import sansar_clothfit
    sansar_clothfit.LIBRARY = os.path.abspath(os.environ["SELF_IMPACT_LIBRARY"])


def benchmark():
    from blender.test_solver import ellipsoid

    garment = new_garment("Step cost")
    garment.particle_distance = 0.01
    add_rectangle(garment, "Panel", 0.93, 0.93)
    mesh = meshing.build(garment, cdt)
    positions = np.column_stack([mesh.rest - 0.465, np.ones(len(mesh.rest))])
    data, _ = solver.cloth_input(garment, mesh, positions)
    results = []
    for body in (False, True):
        if body:
            down = mesh.rest[:, 1]
            data.positions = np.column_stack([mesh.rest[:, 0] - 0.465,
                                             -0.15 - down * np.sin(0.35), 1.3 - down * np.cos(0.35)])
            data.locked[:] = down < 0.005
        bodies = [ellipsoid(np.array([0.3, 0.2, 0.6]), np.array([0, 0, 0.6]))] if body else []
        sim = solver.backend().start(data, bodies)
        try:
            for _ in range(120):
                sim.step(STEP)
            costs = []
            for repeat in range(3):
                began = time.perf_counter()
                for _ in range(30):
                    sim.step(STEP)
                costs.append((time.perf_counter() - began) / 30 * 1000)
            results.append(dict(vertices=len(positions), case="hanging" if body else "fall",
                                ms_per_step=costs))
        finally:
            sim.close()
    return results


def onset(distance):
    trials = []
    for gap in (3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 30, 40, 50, 80, 100, 150, 200, 250, 300, 350, 400):
        result = impact(distance, gap / 1000)
        trials.append(result)
        if result["passed"] or result["crossings"]:
            break
    return dict(spacing_mm=distance * 1000, trials=trials)


def measure():
    label = os.environ.get("SELF_IMPACT_LABEL", "current")
    folder = ROOT / "build" / "self-impact"
    folder.mkdir(parents=True, exist_ok=True)
    records = dict(onset=[], impacts=[], patches=[], folds=[], benchmark=[])
    for distance in (0.02, 0.015, 0.01, 0.005):
        records["onset"].append(onset(distance))
        for body, frozen in ((False, True), (True, True), (False, False), (True, False)):
            for height in (0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8):
                record = impact(distance, height, frozen, body)
                records["impacts"].append(record)
                print(json.dumps(record), flush=True)
        for drag in (0.1, 0.5, 1, 2, 5, 10):
            record = impact(distance, 0.08, drag=drag)
            records["impacts"].append(record)
            print(json.dumps(record), flush=True)
            record = impact(distance, 0.08, drag=drag, patch=True)
            records["patches"].append(record)
            print(json.dumps(record), flush=True)
        record = impact(distance, 0.2, folded=True)
        records["impacts"].append(record)
        print(json.dumps(record), flush=True)
        record = meeting_folds(distance)
        records["folds"].append(record)
        print(json.dumps(record), flush=True)
        (folder / (label + ".json")).write_text(json.dumps(records, indent=2) + "\n")
    records["benchmark"] = benchmark()
    print(json.dumps(records["benchmark"]), flush=True)
    (folder / (label + ".json")).write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    measure()
