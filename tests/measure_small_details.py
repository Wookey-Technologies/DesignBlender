# SPDX-License-Identifier: Apache-2.0
"""Run in background Blender; writes measurements to build/small-details/."""
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from designblender import solver
from designblender.blender.delaunay import cdt
from designblender.core import meshing
from designblender.solver.sansar_clothfit import _search_radius
from blender.test_solver import STEP, ellipsoid
from small_details import CASES, pattern


def cloth(case, distance):
    garment = pattern(case, distance)
    mesh = meshing.build(garment, cdt)
    start = np.column_stack([mesh.rest - (0.15, 0.2), np.full(len(mesh.rest), 1.02)])
    return mesh, solver.cloth_input(garment, mesh, start)[0]


def free_fall(case, distance):
    mesh, data = cloth(case, distance)
    sim = solver.backend().start(data)
    try:
        for _ in range(60):
            sim.step(STEP)
        fallen = 1.02 - sim.positions()[:, 2]
        return dict(spacing_mm=distance * 1000, vertices=len(mesh.rest),
                    radius_mm=_search_radius(data) * 1000,
                    min_m=float(fallen.min()), mean_m=float(fallen.mean()), max_m=float(fallen.max()))
    finally:
        sim.close()


def drape(case, step):
    mesh, data = cloth(case, 0.02)
    down = mesh.rest[:, 1].max() - mesh.rest[:, 1]
    data.positions = np.column_stack([mesh.rest[:, 0] - 0.15,
                                     -0.07 - down * np.sin(0.35), 1.3 - down * np.cos(0.35)])
    data.locked[:] = down < 0.01
    body = ellipsoid(np.array([0.16, 0.12, 0.35]), np.array([0, 0, 0.9]))
    sim = solver.backend().start(data, [body])
    try:
        old, stable = sim.positions(), 0
        steps = round(1 / step)
        for second in range(1, 121):
            for _ in range(steps):
                sim.step(step)
            end = sim.positions()
            moved = np.linalg.norm(end - old, axis=1)
            stable = stable + 1 if moved.max() < 0.0005 else 0
            old = end
            if stable >= 3:
                break
        record = dict(step_s=step, steps=second * steps, settled=stable >= 3,
                      last_max_mm=float(moved.max() * 1000))
        return mesh, end, record
    finally:
        sim.close()


def measure():
    folder = ROOT / "build" / "small-details"
    folder.mkdir(parents=True, exist_ok=True)
    speed = expected = 0.0
    for _ in range(60):
        speed = speed * 0.985 + 9.81 * STEP
        expected += speed * STEP
    records = dict(expected_fall_m=expected, cases=[])
    for case in CASES:
        record = dict(case=case, fall=[])
        records["cases"].append(record)
        for distance in (0.02, 0.01):
            try:
                record["fall"].append(free_fall(case, distance))
            except solver.SolverError as error:
                record["fall"].append(dict(spacing_mm=distance * 1000, error=str(error)))
        try:
            mesh, end, record["normal"] = drape(case, STEP)
            _, reference, record["reference"] = drape(case, STEP / 4)
            difference = np.linalg.norm(end - reference, axis=1) * 1000
            record["drape_rms_mm"] = float(np.sqrt(np.mean(difference**2)))
            record["drape_max_mm"] = float(difference.max())
            np.savez(folder / (case + ".npz"), rest=mesh.rest, triangles=mesh.triangles,
                     normal=end, reference=reference)
        except solver.SolverError as error:
            record["drape_error"] = str(error)
        print(json.dumps(record), flush=True)
        (folder / "measurements.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    os.chdir(ROOT)
    measure()
