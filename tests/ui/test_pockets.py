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


def test_place_on_surface_first_placement_is_one_undo_step(ui):
    g, _, _ = coupon()
    front, pocket = g.pieces
    front.placement = document.Placement(location=(0, 0, 1))
    root = store.create(bpy.context, g)
    bpy.context.scene.designblender.garment = root
    state.selection.clear()
    state.selection.add(pocket.id)
    ui.area.ui_type = 'VIEW_3D'
    obj = shape_object.sync(root, g)
    before = shape_object.read(obj)
    saved = root[store.PROPERTY]
    yield
    with ui.context():
        bpy.ops.ed.undo_push(message="Before placing the pocket")
        assert bpy.ops.designblender.place_on_surface('EXEC_DEFAULT', True) == {'FINISHED'}
    yield

    def shape():
        return shape_object.read(shape_object.find(state.root(bpy.context)))

    placed = shape()
    assert placed.pieces == [front.id, pocket.id]
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert state.root(bpy.context)[store.PROPERTY] == saved
    assert shape().pieces == [front.id]
    np.testing.assert_array_equal(shape().positions, before.positions)
    with ui.context():
        bpy.ops.ed.redo()
    yield
    np.testing.assert_array_equal(shape().positions, placed.positions)
    assert ui.garment().piece(pocket.id).placement is not None


def test_place_on_surface_from_3d_selection_and_undo(ui):
    from panel_helpers import click_property
    from test_select_cloth import click, ready, show, view

    g, mesh, positions = coupon()
    pocket = g.pieces[1]
    positions[mesh.vertex_piece == 1, 0] += .3
    root = show(g, mesh, positions)
    view(ui, center=(.28, .2, 1), distance=.9)
    ui.area.spaces.active.show_region_ui = True
    yield
    sidebar = next(r for r in ui.area.regions if r.type == 'UI')
    sidebar.active_panel_category = 'DesignBlender'
    yield from ready(ui)
    before = shape_object.read(shape_object.find(root)).positions
    saved = root[store.PROPERTY]
    yield from click(ui, (.5, .16, 1.006))
    assert state.selection == {pocket.id}
    # Start at the top regardless of earlier tests, then scroll past Starters
    # and part of Simulation so the lower Placement buttons are in view.
    with bpy.context.temp_override(window=ui.window, area=ui.area, region=sidebar):
        bpy.ops.view2d.reset()
        bpy.ops.view2d.pan(deltax=0, deltay=-(sidebar.height // 2))
    yield
    yield from click_property(ui, sidebar, 'place_on_surface()')
    yield
    ui.screenshot('sewn_surface_options')
    yield from ui.key('RET')
    yield

    def current():
        return shape_object.read(shape_object.find(state.root(bpy.context))).positions

    after = current()
    own = mesh.vertex_piece == 1
    np.testing.assert_array_equal(after[~own], before[~own])
    np.testing.assert_allclose(after[own], before[own] - (.3, 0, .003), atol=1e-6)
    ui.screenshot('sewn_surface_placed')
    ui.at = (450, 450)
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    yield from ui.key('F9')
    yield
    ui.screenshot('sewn_surface_redo')
    # Change Side and Offset in the anchored Adjust Last Operation popup.
    for y in (382, 339):
        ui.at = (600, y)
        ui.send('MOUSEMOVE', 'NOTHING')
        yield
        yield from ui.key('LEFTMOUSE')
    yield from ui.key('A', ctrl=True)
    yield from ui.type('0.005')
    yield from ui.key('RET')
    yield
    yield from ui.key('ESC')
    after = current()
    np.testing.assert_allclose(after[own], before[own] - (.3, 0, .011), atol=1e-6)
    with ui.context():
        bpy.ops.ed.undo()
    yield
    np.testing.assert_array_equal(current(), before)
    assert state.root(bpy.context)[store.PROPERTY] == saved
    with ui.context():
        bpy.ops.ed.redo()
    yield
    np.testing.assert_array_equal(current(), after)
    assert ui.garment().piece(pocket.id).placement is not None
    ui.area.spaces.active.show_region_ui = False
