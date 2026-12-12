# SPDX-License-Identifier: Apache-2.0
"""Prepare the solver's copy, leaving patterns and visible cloth alone."""

import bpy
import numpy as np

from .. import solver
from ..core import seam_clearance
from ..solver import outfit
from . import drape_record, shape_object


def _draped(name):
    root = bpy.data.objects.get(name) if isinstance(name, str) else name
    obj = shape_object.find(root) if root else None
    return obj is not None and drape_record.was_draped(obj.data)


def join(entries, data, bodies):
    """Preview all seams together, including the other garments' folds."""
    return solver.prepare_join(data, bodies, all(_draped(name) for name, _, still in entries if not still))


def prepare(entries, bodies, combined=None):
    """First clear local overlaps, then check the join at the outfit's scale."""
    if combined is None:
        combined, _ = outfit.combine(entries)
    unit = combined.working_unit()
    for _, data, still in entries:
        if not still:
            data.positions = seam_clearance.separate(
                data.positions, data.rest, data.triangles, data.seams,
                gaps=[s.gap for s in data.seam_info], unit=unit, locked=data.locked,
                obstacles=_obstacles(data, entries, bodies))
    if len(entries) > 1:
        combined.positions = np.concatenate([d.positions for _, d, _ in entries])
    points, blocked = join(entries, combined, bodies)
    if points is not combined.positions:
        combined.positions = points
        for (_, data, still), region in zip(entries, combined.garments):
            if not still:
                data.positions = points[region]
    return blocked


def _obstacles(data, entries, bodies):
    """Read only when points need to move."""
    for surface in bodies:
        yield surface.positions, surface.triangles
    for _, other, _ in entries:
        if other is not data:
            yield other.positions, other.triangles
