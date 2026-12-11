# SPDX-License-Identifier: Apache-2.0
import bpy
import numpy as np

from designblender.blender import shape_object, state, store
from designblender.core import checks, document
from pockets import coupon
from samples import add_rectangle


def test_place_on_sewn_lines(ui):
    g, _, _ = coupon()
    g.pieces[0].placement = document.Placement(location=(0, 0, 1))
    g.pieces[1].placement = None
    sleeve = add_rectangle(g, 'Sleeve', .1, .2)
    sleeve.placement = None
    root = store.create(bpy.context, g)
    root.location, root.rotation_euler, root.scale = (.3, .4, .2), (.2, .3, .4), (3, 3, 3)
    bpy.context.view_layer.update()
    bpy.context.scene.designblender.garment = root
    state.selection.clear()
    state.selection.update((g.pieces[1].id, sleeve.id))
    ui.area.ui_type = 'VIEW_3D'
    yield
    with ui.context():
        assert bpy.ops.designblender.place_on_sewn_lines() == {'FINISHED'}
    yield
    saved = store.load(root)
    assert saved.piece(sleeve.id).placement is None
    mesh, positions, missing = shape_object.starting_shape(root, saved)
    assert [piece.id for piece in missing] == [sleeve.id]
    assert sleeve.id not in shape_object.read(shape_object.find(root)).pieces
    assert checks.check_open_seams(positions, mesh.chains).count == 0
    assert checks.check_cloth_crossings(positions, mesh.triangles, mesh.chains).count == 0
    ui.screenshot('pocket-placed-on-lines')


def test_place_inside_lining_on_sewn_lines(ui):
    g, _, _ = coupon('lining')
    coat, lining = g.pieces
    coat.placement = document.Placement(location=(0, 0, 1))
    lining.layer = -1
    root = store.create(bpy.context, g)
    bpy.context.scene.designblender.garment = root
    state.selection.clear()
    state.selection.add(lining.id)
    ui.area.ui_type = 'VIEW_3D'
    yield
    with ui.context():
        assert bpy.ops.designblender.place_on_sewn_lines() == {'FINISHED'}
    yield
    saved = store.load(root)
    assert saved.pieces[0].placement == coat.placement
    mesh, positions, missing = shape_object.starting_shape(root, saved)
    assert not missing
    np.testing.assert_allclose(positions[mesh.vertex_piece == 1, 2], 1-mesh.chains[0].gap, atol=1e-6)
    assert checks.check_open_seams(positions, mesh.chains).count == 0
