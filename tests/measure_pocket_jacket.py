# SPDX-License-Identifier: Apache-2.0
"""Full-size drape regression, kept separate from the short simulation tests.

Run with Blender -b --factory-startup --python-exit-code 1 -P tests/measure_pocket_jacket.py
"""
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import bpy
from mathutils.bvhtree import BVHTree
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tests'), str(ROOT / 'tests/blender')]

import designblender
from designblender.blender import check_tools, drape_record, finished_mesh, shape_object, simulate, state, store
from designblender.core import checks, surface_seams
from run_blender_tests import solver_threads
from test_outfit import Run
from test_placement_tools import make_standing_body


def sew(context):
    settings = context.scene.designblender_simulation
    settings.gravity = settings.stop_when_settled = True
    run = Run()
    run._start(context)
    simulate._operator = run
    event = SimpleNamespace(type='TIMER', value='NOTHING', ctrl=False, oskey=False)
    try:
        while 'PASS_THROUGH' in run.modal(context, event):
            if run.runner.steps >= 6000:
                raise AssertionError('Jacket still moving after 6000 steps')
            time.sleep(1 / 30)
    finally:
        if simulate._operator is run:
            run._finish(context, 'Stopped')
    print(simulate._message, flush=True)
    root = state.root(context)
    assert drape_record.read(shape_object.find(root).data)['settled'], simulate._message
    return root


def check_pockets(root):
    garment = store.load(root)
    mesh, x, _ = shape_object.starting_shape(root, garment)
    sewn = {s.edge for seam in garment.seams for s in seam.a + seam.b}
    pairs = []
    for _, patch, panel, _ in surface_seams.supports(garment, mesh, x, mesh.chains):
        a, b = mesh.vertex_piece[patch[0]], mesh.vertex_piece[panel[0]]
        pocket = garment.piece(mesh.pieces[a])
        front = garment.piece(mesh.pieces[b])
        pairs.append((pocket.name, front.name))
        mouth = pocket.outline[-1].id
        assert mouth not in sewn
        lip = mesh.edge_vertices[mouth][1:-1]
        assert len(lip) and not np.intersect1d(lip, patch).size
        support = mesh.triangles[mesh.triangle_piece == b]
        tree = BVHTree.FromPolygons(x.tolist(), support.tolist(), all_triangles=True)
        gaps = []
        for i in lip:
            q, normal, _, distance = tree.find_nearest(x[i])
            assert np.dot(x[i] - q, normal) > 0, pocket.name
            gaps.append(distance)
        print(pocket.name, 'opening in mm', np.round(np.array(gaps) * 1000, 2))
        assert max(gaps) < garment.particle_distance, pocket.name
    assert sorted(pairs) == [('Left Pocket', 'Left Front'), ('Right Pocket', 'Right Front')], pairs


def check_finish(context, root):
    root.designblender_finish.density = 0
    root.designblender_finish.thickness = False
    assert bpy.ops.designblender.create_finished_mesh() == {'FINISHED'}
    context.view_layer.update()
    obj = finished_mesh.find(root)
    data = obj.evaluated_get(context.evaluated_depsgraph_get()).data
    data.calc_loop_triangles()
    x = np.array([v.co[:] for v in data.vertices])
    triangles = np.array([t.vertices[:] for t in data.loop_triangles])
    garment = store.load(root)
    pieces = [garment.piece(pid).name for pid in obj.data[finished_mesh._PIECES]]
    owners = data.attributes[shape_object._PIECE].data
    names = np.array([pieces[owners[t.polygon_index].value] for t in data.loop_triangles])
    for side in ('Left', 'Right'):
        patch, front = (triangles[names == f'{side} {part}'] for part in ('Pocket', 'Front'))
        assert len(patch) and len(front)
        assert not checks.check_surface_crossings(x, patch, x, front).count, side


def check_garment():
    assert bpy.ops.designblender.check_garment() == {'FINISHED'}
    problems = [f.message for f in check_tools._findings if f.count or f.skipped]
    assert not problems, problems


def main():
    # Broaden the same primitive form used for the shirt.
    context = bpy.context
    form = make_standing_body('Stocky', facing_y=-1)
    context.view_layer.objects.active = form
    form.select_set(True)
    for v in form.data.vertices:
        if .85 < v.co.z < 1.4 and abs(v.co.x) < .2:
            v.co.x *= 1.25
            v.co.y *= 1.3
    form.data.remesh_voxel_size = .025
    bpy.ops.object.voxel_remesh()
    context.view_layer.update()
    context.scene.designblender.body = form
    assert bpy.ops.designblender.add_starter(kind='hooded_jacket', pockets=True) == {'FINISHED'}
    root = sew(context)
    check_garment()
    check_pockets(root)
    check_finish(context, root)
    check_garment()
    print('Pocket jacket passed')


if __name__ == '__main__':
    bpy.ops.wm.read_factory_settings(use_empty=True)
    designblender.register()
    try:
        with solver_threads('1'):
            main()
    finally:
        designblender.unregister()
