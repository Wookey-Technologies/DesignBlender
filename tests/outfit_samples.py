# SPDX-License-Identifier: Apache-2.0
"""Independent tube garments on a shared body, including crossed starts."""

import bpy
import numpy as np
from mathutils import Matrix

from designblender import solver
from designblender.blender import drape_record, shape_object, store
from held_bands import skirt


def garments(count=2, start='outside', body=None, turn=None, distance=.04):
    roots = []
    collider = None
    base_positions = None
    for index in range(count):
        garment, mesh, data, collider = skirt(distance=distance, body=body, height=.04 if body is not None else .12,
            ease=.06, flare=.06, offset=.02, gap=.001)
        garment.name = ('Shirt', 'Jacket', 'Coat')[index]
        garment.fabrics[0].density *= 1 + .4*index
        garment.fabrics[0].bend_warp *= 1 + index
        garment.fabrics[0].color = ((.7, .7, .6), (.025, .08, .19), (.3, .08, .03))[index]
        garment.fabrics[0].name = ('Cotton', 'Denim', 'Wool')[index]
        root = store.create(bpy.context, garment)
        root.matrix_world = Matrix.Translation((.4*index, -.2*index, .1*index)) @ Matrix.Rotation(.3*index, 4, 'Z')
        bpy.context.view_layer.update()
        simulation = solver.backend().start(data, [collider], gravity=0)
        try:
            for _ in range(90):
                simulation.step(1/120)
            positions = simulation.positions()
        finally:
            simulation.close()
        if index == 0:
            base_positions = positions.copy()
        else:
            positions = base_positions.copy()
            from held_bands import body_slice
            path = body_slice(collider, 1.05)
            center = (path.min(0)+path.max(0))/2
            radial = positions[:, :2]-center
            radial /= np.linalg.norm(radial, axis=1)[:, None]
            offset = (.012*index if start == 'outside' else -.007 if start == 'inside'
                      else .008*np.sin(positions[:, 0]*22+positions[:, 1]*17))
            positions[:, :2] += radial * np.broadcast_to(offset, (len(positions),))[:, None]
        if turn is not None:
            positions = positions @ turn.T
        obj = shape_object.show(root, mesh, positions)
        drape_record.write(obj.data, collider if turn is None else solver.Body(collider.positions @ turn.T, collider.triangles), positions, True)
        roots.append(root)
    if turn is not None:
        collider = solver.Body(collider.positions @ turn.T, collider.triangles)
    data = bpy.data.meshes.new('Body')
    data.from_pydata(collider.positions.tolist(), [], collider.triangles.tolist())
    target = bpy.data.objects.new('Body', data)
    bpy.context.scene.collection.objects.link(target)
    bpy.context.scene.designblender.body = target
    bpy.context.scene.designblender.garment = roots[-1]
    return roots, collider
