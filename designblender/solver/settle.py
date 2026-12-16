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
    # Detect on the saved mesh, but use the gap before rounding to choose a side.
    pairs = found.detail['face_pairs']
    trial = seam_clearance.ease_fold(positions, tris, edges, pairs, data.locked, data.working_unit())
    if trial is None:
        return positions, found
    points, fixed = trial
    local = ~fixed[tris].all(axis=1)
    if checks.check_cloth_crossings(points, tris, moving=local).count:
        return positions, found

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
                return positions, found
            result = simulation.positions()
        finally:
            simulation.close()
    except SolverError:
        return positions, found

    result[fixed] = positions[fixed]
    saved = stored(result)
    limits, _ = finish.clearance_limits(shown, tris, data.thickness)
    if (not np.isfinite(saved).all() or (np.linalg.norm(saved - shown, axis=1) > limits).any()
            or not seam_clearance.kept_sides(positions, saved, tris, pairs)
            or checks.check_cloth_crossings(saved, tris, moving=moving).count):
        return positions, found
    for body in bodies:
        if (checks.check_surface_crossings(saved, tris[local], body.positions, body.triangles).count
                or checks.check_body_penetration(body.positions, body.triangles, saved[~fixed]).count):
            return positions, found
    return result, None
