# SPDX-License-Identifier: Apache-2.0
"""Keep the fitted size in the pattern, around the middle of its drape."""

import numpy as np

from ..core import editing, meshing
from . import shape_object, store
from .delaunay import cdt


def keep(root, factor):
    obj = shape_object.find(root)
    shape = shape_object.read(obj)
    garment = store.load(root)
    try:
        inverse = np.linalg.inv(np.array(shape_object.world_matrix(root)))
        own = shape.positions @ inverse[:3, :3].T + inverse[:3, 3]
    except np.linalg.LinAlgError:  # stopped after the garment was given zero scale
        local = np.empty(len(obj.data.vertices) * 3, np.float32)
        obj.data.vertices.foreach_get("co", local)
        relative = np.array(obj.matrix_parent_inverse @ obj.matrix_basis)
        own = local.reshape(-1, 3) @ relative[:3, :3].T + relative[:3, 3]
    center = (own.min(0) + own.max(0)) / 2
    targets = {pin.id: pin.target for piece in garment.pieces for pin in piece.pins}
    editing.scale_garment(garment, factor, center)
    for piece in garment.pieces:
        for pin in piece.pins:
            pin.target = targets[pin.id]
    mesh = meshing.build(garment, cdt, shape.pieces, spacing_scale=shape_object.mesh_spacing(obj))
    if (shape.pieces == mesh.pieces and np.array_equal(shape.triangles, mesh.triangles)
            and np.array_equal(shape.vertex_piece, mesh.vertex_piece)):
        shape_object.remember_size(obj, mesh)
    else:
        # A pattern edit ended the run. Keep its drape available for transfer.
        shape.rest *= factor
        shape_object.remember_size(obj, shape)
    # The print refresh needs the fitted rest positions on this same save.
    store.save(root, garment)
    return obj, garment, mesh
