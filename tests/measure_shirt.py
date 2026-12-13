# SPDX-License-Identifier: Apache-2.0
"""Check a settled Shirt on an upright body, including failures invisible to Check Garment.

Save the scene after Simulate stops with Stop When Settled enabled. Run with
Blender -b shirt.blend --python-exit-code 1 --python tests/measure_shirt.py
on the male (both unturned and turned 90 degrees), female and stocky forms,
and a body with its arms straight out.
Repeat with a pocket on the male and female. Full drapes take minutes.
"""
from pathlib import Path
import sys

import bpy
from mathutils.bvhtree import BVHTree
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import designblender
from designblender.blender import body, shape_object, state, store
from designblender.core import buttons, checks, fit_map, placement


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

    # A sleeve can sew closed by stretching over the arm. Check the worn
    # forearm in the same units as the Stretch map.
    for side in ('Left', 'Right'):
        name = side + ' Sleeve'
        arm = guides[pieces[name].placement.guide]
        panel = mesh.triangle_piece == indices[name]
        faces = mesh.triangles[panel]
        stretch = fit_map.Stretch(mesh.rest[faces], faces, mesh.triangle_piece[panel])
        along = (x[stretch.vertices] - arm.location) @ placement.rotation_matrix(arm.rotation)[:, 2] / arm.length
        middle = (along > .45) & (along < .80)
        assert middle.any(), name + ' misses the forearm'
        extension = np.median(stretch.measure(x)[middle])
        print(side, 'median forearm stretch (%)', round(extension, 1))
        assert extension < 10, name + ' stretches over the forearm'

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
    torso = next(g for g in garment.guides if g.name == 'Torso')
    across = placement.rotation_matrix(torso.rotation)[:, 0]
    offsets = (holes - torso.location) @ across
    print('Buttonhole offsets across body (mm)', np.round(1000 * offsets, 1))
    assert len(offsets) == 6 and np.ptp(offsets) < .012 * height, 'Button row veers sideways'
    # A straight row of holes can hide a gap between the two fronts.
    under = pieces['Right Front']
    by_hole = {b.hole: b for b in under.buttons if b.fastened}
    assert all(h.id in by_hole for h in front.buttonholes), 'Front button unfastened'
    row = [by_hole[h.id] for h in front.buttonholes]
    distances = np.linalg.norm(placed(under, [b.position for b in row]) - holes, axis=1)
    print('Button to hole distances (mm)', np.round(1000 * distances, 1))
    assert all(d < b.diameter for b, d in zip(row, distances)), 'Button pulled away from its hole'
    # Both outlines start at the bottom corner of the button band.
    left, right = [placed(p, [p.points[p.outline[0].start]])[0] for p in (front, under)]
    assert (right - left) @ np.cross([0., 0., 1.], forward) > 0, 'Fronts part at the hem'
    assert abs(left[2] - right[2]) < .01 * height, 'One front rides up at the hem'
    # Follow the exposed edge all the way from the last hole to the hem.
    corner = front.points[front.outline[0].start]
    last = min(h.position[1] for h in front.buttonholes)
    edge = placed(front, np.linspace((corner[0], last), corner, 6))
    shift = np.ptp(edge @ across)
    print('Band below last button, sideways travel (mm)', round(1000 * shift, 1))
    assert shift < row[-1].diameter, 'Button band hooks sideways below the last button'
    skin = BVHTree.FromPolygons(vertices.tolist(), triangles.tolist(), all_triangles=True)
    gaps = np.array([skin.find_nearest(p)[3] for p in holes])
    print('Buttonhole distances (mm)', np.round(1000 * gaps, 1))
    assert gaps[4] < .04 * height, 'Waist hangs too far from the body'
    assert gaps[4] - (gaps[3] + gaps[5]) / 2 < .01 * height, 'Peak at the fifth button'

    if 'Left Pocket' in pieces:
        pocket = pieces['Left Pocket']
        opening = pocket.outline[-1]
        a, b = placed(pocket, [pocket.points[opening.start], pocket.points[opening.end]])
        width = np.linalg.norm(a - b)
        rise = abs(a[2] - b[2])
        panel = mesh.triangle_piece == indices['Left Front']
        chest = BVHTree.FromPolygons(x.tolist(), mesh.triangles[panel].tolist(), all_triangles=True)
        gap = max(chest.find_nearest(p)[3] for p in x[mesh.vertex_piece == indices['Left Pocket']])
        print('Pocket rise and largest gap (mm)', np.round(1000 * np.array([rise, gap]), 1))
        assert rise < .06 * width, 'Pocket opening tilts'
        assert gap < .12 * width, 'Pocket lifts off the chest'

    for side in ('Left', 'Right'):
        sleeve = pieces[side + ' Sleeve']
        crown, = placed(sleeve, [max(sleeve.points.values(), key=lambda p: p[1])])
        gap = skin.find_nearest(crown)[3]
        print(side, 'sleeve cap above shoulder (mm)', round(1000 * gap, 1))
        assert gap < .015 * height, side + ' sleeve cap stands up'

        name = side + ' Cuff'
        cuff = pieces[name]
        arm = guides[cuff.placement.guide]
        own = mesh.vertex_piece == indices[name]
        distance = (x[own] - arm.location) @ placement.rotation_matrix(arm.rotation)[:, 2]
        shortfall = arm.length - distance.max()
        print(name, 'short of wrist (mm)', round(1000 * shortfall, 1))
        assert shortfall < .015 * height, name + ' stops short of wrist'
        # Use the whole free edge, including the part farthest from the skin.
        bottom = min(p[1] for p in cuff.points.values())
        edge = np.abs(mesh.rest[own, 1] - bottom) < 1e-6 * height
        reach = np.median(distance[edge]) - arm.length
        gap = max(skin.find_nearest(p)[3] for p in x[own][edge])
        print(name, 'median reach and largest gap (mm)', np.round(1000 * np.array([reach, gap]), 1))
        assert reach < .009 * height, name + ' hangs over the hand'
        assert gap < .022 * height, name + ' flares away from the wrist'


if __name__ == '__main__':
    if not hasattr(bpy.types.Scene, 'designblender'):
        designblender.register()
    root = state.root(bpy.context)
    garment = store.load(root)
    mesh, positions, _ = shape_object.starting_shape(root, garment)
    skin = body.read(bpy.context, bpy.context.scene.designblender.body)
    check_fit(garment, mesh, positions, skin.positions, skin.triangles)
