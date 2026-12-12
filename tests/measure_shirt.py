# SPDX-License-Identifier: Apache-2.0
"""Check a settled Shirt on an upright body, including failures invisible to Check Garment.

Save the scene after Simulate stops with Stop When Settled enabled. Run with
Blender -b shirt.blend --python-exit-code 1 --python tests/measure_shirt.py
on each of the male, female and stocky forms. Full drapes take minutes.
"""
from pathlib import Path
import sys

import bpy
from mathutils.bvhtree import BVHTree
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import designblender
from designblender.blender import body, shape_object, state, store
from designblender.core import buttons, checks, placement


def check_fit(garment, mesh, x, vertices, triangles):
    for finding in checks.run_all(garment, mesh, x, vertices, triangles):
        assert not finding.count, finding.message
    pieces = {p.name: p for p in garment.pieces}
    guides = {g.id: g for g in garment.guides}
    indices = {name: mesh.pieces.index(p.id) for name, p in pieces.items()}
    height = np.ptp(vertices[:, 2])
    surface = mesh.pieces, mesh.triangle_piece, mesh.rest[mesh.triangles], x[mesh.triangles]

    def placed(piece, points):
        frames, on_cloth = buttons._frames(surface, piece.id, points)
        assert on_cloth.all(), piece.name
        return frames[:, 0]

    collar = pieces['Collar']
    a, b, right, back, left = placed(collar, [collar.points[e.start] for e in collar.outline])
    fronts = np.isin(mesh.triangle_piece, [indices['Left Front'], indices['Right Front']])
    cloth = BVHTree.FromPolygons(x.tolist(), mesh.triangles[fronts].tolist(), all_triangles=True)
    forward = (a + b) / 2 - back
    forward[2] = 0
    for tip, end in ((left, a), (right, b)):
        print('Collar drop (mm)', round(1000 * (end[2] - tip[2]), 1))
        assert tip[2] < end[2], 'Collar point turned up'
        assert cloth.ray_cast(tip, forward)[0] is None, 'Collar point tucked under a front'

    front = pieces['Left Front']
    holes = placed(front, [h.position for h in front.buttonholes])
    skin = BVHTree.FromPolygons(vertices.tolist(), triangles.tolist(), all_triangles=True)
    gaps = np.array([skin.find_nearest(p)[3] for p in holes])
    print('Buttonhole distances (mm)', np.round(1000 * gaps, 1))
    assert gaps[4] < .04 * height, 'Waist hangs too far from the body'
    assert gaps[4] - (gaps[3] + gaps[5]) / 2 < .01 * height, 'Peak at the fifth button'

    for name in ('Left Cuff', 'Right Cuff'):
        cuff = pieces[name]
        arm = guides[cuff.placement.guide]
        distance = (x[mesh.vertex_piece == indices[name]] - arm.location) @ placement.rotation_matrix(arm.rotation)[:, 2]
        shortfall = arm.length - distance.max()
        print(name, 'short of wrist (mm)', round(1000 * shortfall, 1))
        assert shortfall < .015 * height, name + ' stops short of wrist'


if __name__ == '__main__':
    if not hasattr(bpy.types.Scene, 'designblender'):
        designblender.register()
    root = state.root(bpy.context)
    garment = store.load(root)
    mesh, positions, _ = shape_object.starting_shape(root, garment)
    skin = body.read(bpy.context, bpy.context.scene.designblender.body)
    check_fit(garment, mesh, positions, skin.positions, skin.triangles)
