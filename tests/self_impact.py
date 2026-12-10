# SPDX-License-Identifier: Apache-2.0
"""Small cloth layers for impact tests and measurements."""
import math

import numpy as np

from designblender import solver
from designblender.blender.delaunay import cdt
from designblender.core import meshing
from designblender.core.document import Edge, Fold, InternalLine, new_garment
from samples import add_rectangle
from tangles import crossings

STEP = 1 / 120


def layers(distance=0.01, height=0.2, frozen=True, folded=False):
    garment = new_garment("Falling layers")
    garment.particle_distance = distance
    for name, size in (("Lower", 0.16), ("Upper", 0.08)):
        add_rectangle(garment, name, size, size)
    garment.pieces[0].state = "frozen" if frozen else "active"
    mesh = meshing.build(garment, cdt)
    upper = mesh.vertex_piece == 1
    start = np.column_stack([mesh.rest - np.where(upper, 0.04, 0.08)[:, None],
                             np.where(upper, height, 0.0)])
    start[upper, :2] += (0.0023, 0.0017)
    if folded:
        start[upper, 2] += np.abs(start[upper, 0]) * 0.6
    return mesh, solver.cloth_input(garment, mesh, start)[0], upper


def impact(distance, height, frozen=True, body=False, folded=False, drag=None, patch=False):
    from blender.test_solver import ellipsoid

    mesh, data, upper = layers(distance, height, frozen, folded)
    bodies = [ellipsoid(np.full(3, 0.1), np.array([0, 0, -0.3]), around=12, up=8)] if body else []
    sim = solver.backend().start(data, bodies, gravity=0 if drag else -9.81)
    peak = tangles = speed = 0.0
    passed = False
    released = frozen
    contact = None
    closest = height
    held = upper.copy()
    if patch:
        held &= np.linalg.norm(data.positions[:, :2] - (0.0023, 0.0017), axis=1) < 0.02
    held = np.flatnonzero(held)
    try:
        if not frozen:
            sim.grab(np.flatnonzero(~upper), data.positions[~upper])
        previous = sim.positions()
        steps = max(240, round((height + 0.04) / drag / STEP) + 60) if drag else 240
        for step in range(steps):
            if drag:
                target = data.positions[held] - (0, 0, drag * STEP * (step + 1))
                sim.grab(held, target)
            if not frozen and not released and previous[upper, 2].min() < 0.04:
                sim.release()
                released = True
            sim.step(STEP)
            end = sim.positions()
            separation = end[upper, 2].min() - end[~upper, 2].max()
            closest = min(closest, separation)
            incoming = np.max(np.linalg.norm(end[upper] - previous[upper], axis=1)) / STEP
            if previous[upper, 2].min() - previous[~upper, 2].max() > distance * 0.6:
                speed = incoming
            if separation <= 0:
                tangles = max(tangles, crossings(end, data.triangles))
            passed |= end[upper, 2].min() < end[~upper, 2].min() - 1e-5
            peak = max(peak, incoming)
            previous = end
            if contact is None and separation < 0.005:
                contact = step
            if passed or tangles or (contact is not None and step >= contact + 60):
                break
        return dict(spacing_mm=distance * 1000, height_m=height, frozen=frozen, body=body,
                    folded=folded, drag_m_s=drag, patch=patch, incoming_m_s=float(speed), peak_m_s=float(peak),
                    crossings=int(tangles), passed=bool(passed), steps=step + 1,
                    separation_m=float(separation), closest_m=float(closest))
    finally:
        sim.close()


def meeting_folds(distance):
    garment = new_garment("Meeting folds")
    garment.particle_distance = distance
    piece = add_rectangle(garment, "Strip", 0.3, 0.08)
    for x in (0.1, 0.2):
        ends = [garment.new_id("point") for _ in range(2)]
        piece.points.update(zip(ends, [(x, 0), (x, 0.08)]))
        piece.lines.append(InternalLine(garment.new_id("line"),
                          [Edge(garment.new_id("edge"), *ends)], fold=Fold(math.pi, "valley")))
    mesh = meshing.build(garment, cdt)
    x, y = mesh.rest.T
    left, right = x < 0.1 - 1e-8, x > 0.2 + 1e-8
    start = np.column_stack([x - 0.15, y - 0.04, np.zeros(len(x))])
    sine, cosine = math.sin(math.radians(75)), math.cos(math.radians(75))
    start[left, 0], start[left, 2] = -0.05 + (0.1 - x[left]) * cosine, (0.1 - x[left]) * sine
    start[right, 0], start[right, 2] = 0.05 - (x[right] - 0.2) * cosine, (x[right] - 0.2) * sine
    data, _ = solver.cloth_input(garment, mesh, start)
    data.locked[:] = ~(left | right)
    sim = solver.backend().start(data)
    peak = tangled = 0
    try:
        previous = sim.positions()
        for step in range(240):
            sim.step(STEP)
            end = sim.positions()
            peak = max(peak, np.linalg.norm(end - previous, axis=1).max() / STEP)
            tangled = max(tangled, crossings(end, data.triangles))
            previous = end
            if tangled:
                break
        return dict(spacing_mm=distance * 1000, peak_m_s=float(peak), crossings=int(tangled),
                    steps=step + 1, final_height_m=float(end[:, 2].max()))
    finally:
        sim.close()
