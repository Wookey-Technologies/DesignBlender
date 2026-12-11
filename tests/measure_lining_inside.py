# SPDX-License-Identifier: Apache-2.0
"""Blender -b -t 1 --python tests/measure_lining_inside.py: inside lining proof."""
import json
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tests'), str(ROOT/'tests/blender')]
from designblender import solver
from pockets import STEP, measure, worn
from measure_pockets import render
from designblender.core import checks
from designblender.core.measure import tri_closest_features
g, mesh, original, body = worn('lining')
high = mesh.vertex_piece == 1
positions = original.positions.copy()
radial = positions[high, :2]
positions[high, :2] -= .012*radial/np.linalg.norm(radial, axis=1)[:, None]
g.pieces[1].layer = -1
data, _ = solver.cloth_input(g, mesh, positions)
data.locked = original.locked
sim = solver.backend().start(data, [body])
try:
    for step in range(720):
        sim.step(STEP)
        if step % 120 == 119:
            report = measure(g, mesh, sim.positions(), body, side=-1)
            assert report['crossings'] == report['inside'] == 0, report
    end = sim.positions()
    triangles = mesh.triangles[mesh.triangle_piece == 0]
    face_n, edge_n, vertex_n, edges, *_ = checks._body_normals(end, triangles)
    corners = end[triangles]
    heights = []
    for point in end[high]:
        feet, features = tri_closest_features(point, *corners.transpose(1, 0, 2))
        i = np.argmin(np.linalg.norm(feet-point, axis=1))
        f = features[i]
        normal = vertex_n[triangles[i, f]] if f < 3 else edge_n[edges[i, f-3]] if f < 6 else face_n[i]
        heights.append(-float((point-feet[i]) @ normal))
    report['surface_side_mm'] = min(heights)*1000
    c = mesh.chains[0]
    report['side_mm'] = float(np.einsum('ij,ij->i', end[c.b]-end[c.a], vertex_n[c.b]).min()*1000)
    report['sewn'] = sim.sewn()
    assert report['sewn'] and report['surface_side_mm'] > 0 and report['gap_error_mm'] < 1, report
finally:
    sim.close()
(ROOT/'build/lining-inside.json').write_text(json.dumps(report, indent=2)+'\n')
print('inside lining', report, flush=True)
render('lining-inside-leg', mesh, end, body, False)
import bpy
cloth = bpy.data.meshes['Separate stitched cloth surfaces']
cloth.materials[0].node_tree.nodes['Principled BSDF'].inputs['Alpha'].default_value = .12
bpy.context.scene.render.filepath = str(ROOT/'build/lining-inside-cutaway.png')
bpy.ops.render.render(write_still=True)
