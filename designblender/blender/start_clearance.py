# SPDX-License-Identifier: Apache-2.0
"""Open small overlaps beside seams as a simulation starts.

Only the solver's input changes. The pattern, placement and 3D shape stay.
"""

from .. import solver
from ..core import seam_clearance
from . import shape_object, store


def prepare(scene, root, data, bodies):
    data.positions = seam_clearance.separate(
        data.positions, data.rest, data.triangles, data.seams,
        locked=data.locked, obstacles=_obstacles(scene, root, bodies))


def _obstacles(scene, root, bodies):
    """Read only if the cloth crosses, so a clear start does no extra work."""
    from . import outfit
    for surface in bodies:
        yield surface.positions, surface.triangles
    for other, mode in outfit.choices(scene, root):
        if other == root or mode == 'IGNORE':
            continue
        if mode == 'STILL':
            shape = shape_object.read(shape_object.find(other))
            yield shape.positions, shape.triangles
        else:
            garment = store.load(other)
            mesh, positions, _ = shape_object.starting_shape(other, garment)
            data, _ = solver.cloth_input(garment, mesh, positions, shape_object.world_matrix(other))
            yield data.positions, data.triangles
