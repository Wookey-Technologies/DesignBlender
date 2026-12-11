# SPDX-License-Identifier: Apache-2.0
"""Run with background Blender; compare libraries with SELF_IMPACT_LIBRARY."""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from designblender.solver import sansar_clothfit

if os.environ.get("SELF_IMPACT_LIBRARY"):
    sansar_clothfit.LIBRARY = os.path.abspath(os.environ["SELF_IMPACT_LIBRARY"])

from self_impact import hand_drag, sewing
from measure_self_impact import benchmark
from designblender import solver
from designblender.blender.delaunay import cdt
from designblender.core import meshing
from designblender.core.document import new_garment
from samples import add_rectangle


def dragging_cost():
    garment = new_garment("Hand drag cost")
    garment.particle_distance = .005
    add_rectangle(garment, "Panel", .465, .465)
    mesh = meshing.build(garment, cdt)
    start = np.column_stack([mesh.rest - .2325, np.ones(len(mesh.rest))])
    data, _ = solver.cloth_input(garment, mesh, start)
    held = np.flatnonzero(np.linalg.norm(mesh.rest - .2325, axis=1) < .02)
    sim = solver.backend().start(data, gravity=0)
    try:
        for _ in range(30):
            sim.step(1 / 120)
        costs = []
        for step in range(90):
            sim.grab(held, start[held] + (0, 0, .5 / 120 * (step + 1)))
            began = time.perf_counter()
            sim.step(1 / 120)
            if step >= 30:
                costs.append((time.perf_counter() - began) * 1000)
        return dict(points=len(start), ms_per_step=float(np.mean(costs)))
    finally:
        sim.close()


if __name__ == "__main__":
    records = {}
    for name, measure in (("drags", lambda: [hand_drag(s, body) for body in (False, True)
                                             for s in (.5, 1, 5, 10)]),
                          ("sewing", sewing), ("benchmark", benchmark), ("drag_cost", dragging_cost)):
        records[name] = measure()
        print(name, json.dumps(records[name]), flush=True)
    label = os.environ.get("SELF_IMPACT_LABEL", "review-current")
    (ROOT / "build" / "self-impact" / (label + ".json")).write_text(json.dumps(records, indent=2) + "\n")
