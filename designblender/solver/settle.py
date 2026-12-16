# SPDX-License-Identifier: Apache-2.0
"""Check the pose a maker will keep. Relax only the cloth around a crossing."""

from dataclasses import replace

import numpy as np

from . import SolverError, backend
from ..core import checks, finish, seam_clearance


def clear_crossings(data, positions, bodies, gravity, floor, *, stored, dt, scale=1., steam=None, pins=None,
                    winds=(), iterations=4):
    """Return the original pose on a clean check or a failed repair."""
    tris = data.triangles
    moving = ~data.locked[tris].all(axis=1)
    shown = stored(positions)
    found = checks.check_cloth_crossings(shown, tris, moving=moving)
    if not found.count:
        return positions, None

    # Ordinary stitches move together. A pocket keeps its designed gap.
    edges = [pair for i, pair in enumerate(data.seams) if not data.seam_info or not data.seam_info[i].gap]
    pairs = found.detail['face_pairs']
    unit = data.working_unit()
    rounding = not checks.check_cloth_crossings(positions, tris, moving=moving).count
    if rounding:
        # Another solve can tip a clean fold through the other panel.
        points = seam_clearance.ease_rounding(positions, tris, edges, pairs, data.locked, unit, stored)
        if points is None:
            return positions, found
        fixed = (points == positions).all(axis=1)
    else:
        trial = seam_clearance.ease_fold(positions, tris, edges, pairs, data.locked, unit)
        if trial is None:
            return positions, found
        points, fixed = trial
    local = ~fixed[tris].all(axis=1)
    if checks.check_cloth_crossings(points, tris, moving=local).count:
        return positions, found

    result = points
    if not rounding:
        result = _settle(data, points, fixed, bodies, gravity, floor, dt, scale, steam, pins, winds, iterations)
        if result is None:
            return positions, found
        result[fixed] = positions[fixed]

    saved = stored(result)
    limits, _ = finish.clearance_limits(shown, tris, data.thickness)
    if rounding:
        limits = np.minimum(limits, seam_clearance.ROUNDING_LIMIT)
    if (not np.isfinite(saved).all() or (np.linalg.norm(saved - shown, axis=1) > limits).any()
            or not seam_clearance.kept_sides(positions, saved, tris, pairs)
            or checks.check_cloth_crossings(saved, tris, moving=moving).count):
        return positions, found
    for body in bodies:
        if (checks.check_surface_crossings(saved, tris[local], body.positions, body.triangles).count
                or checks.check_body_penetration(body.positions, body.triangles, saved[~fixed]).count):
            return positions, found
    return result, None


def _settle(data, points, fixed, bodies, gravity, floor, dt, scale, steam, pins, winds, iterations):
    # No layer placement on a sewn drape. Keep every other panel in contact
    # at its current position and use the body's normal collision surface.
    patch = replace(data, positions=points, locked=fixed, layers=[], pins=data.pins if pins is None else pins)
    if steam is not None:
        # Start at the reached size. Live Steam advances just 0.1% per step.
        patch.metric = data.metric * steam[:, None, None]
        patch.metric_rest = True
    try:
        simulation = backend().start(patch, bodies, gravity, floor)
        try:
            if scale != 1:
                simulation.set_rest_scale(scale)
            if iterations != 4:
                simulation.set_iterations(iterations)
            if winds:
                simulation.set_wind(winds)
            # Spread one cloth step over four short steps. A loose flap
            # can otherwise swing well past the fold on the first bounce.
            for _ in range(4):
                simulation.step(dt / 4)
            if not simulation.sewn():
                return
            return simulation.positions()
        finally:
            simulation.close()
    except SolverError:
        return
