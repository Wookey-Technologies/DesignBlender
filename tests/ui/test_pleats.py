# SPDX-License-Identifier: Apache-2.0
"""Pleat commands, settings, cloth, undo and redo through the Pattern Editor."""
import bpy
import numpy as np
from mathutils import Euler

from designblender import solver
from designblender.blender import pattern_editor, shape_object, state, store
from designblender.blender.delaunay import cdt
from designblender.core import document, lines, meshing, mirroring, sewing, shaping
from pleat_samples import panel
from test_shape_tools import saved


def create(ui, **kwargs):
    g, p, lid = panel(**kwargs)
    # Leave equal finished room on either side of the slash.
    for pid in shaping._points(shaping._find_line(g, lid)[1].edges):
        p.points[pid] = (0, p.points[pid][1])
    root = store.create(bpy.context, g)
    bpy.context.scene.designblender.garment = root
    state.selection.clear()
    settings = bpy.context.scene.designblender_shape
    settings.pleat_kind, settings.pleat_depth, settings.pleat_flip = 'knife', .015, False
    settings.pleat_count, settings.pleat_spacing = 1, 0
    settings.pleat_sew, settings.pleat_close = True, 'start'
    ui.area.spaces.active.show_region_ui = False
    with ui.context():
        bpy.ops.designblender.frame_pattern(everything=True)
        bpy.ops.view2d.zoom_out()
    ui.tool('edit_piece')
    return g, lid


def menu_pleat(ui):
    yield from ui.key('RIGHTMOUSE')
    yield from ui.key('P')
    yield from ui.key('RET')
    yield


def check(ui):
    g = ui.garment()
    document.validate(g)
    mesh = meshing.build(g, cdt)
    assert len(mesh.triangles)
    return g


def test_pleat_menu_kinds_flip_repeats_seams_undo_and_redo(ui):
    for kind in ('knife', 'box'):
        for flip in (False, True):
            g, lid = create(ui, band=True)
            root = state.root(bpy.context)
            obj = shape_object.sync(root, g)
            old = shape_object.read(obj)
            name = obj.name
            settings = bpy.context.scene.designblender_shape
            settings.pleat_kind, settings.pleat_flip = kind, flip
            settings.pleat_depth, settings.pleat_count, settings.pleat_spacing = .01, 2, .035
            settings.pleat_close = 'both'
            with ui.context():
                bpy.ops.ed.undo_push(message='Before pleat')
            yield
            yield from ui.click((.12, .06))
            assert state.selection == {lid}, state.selection
            before = saved()
            yield from ui.key('RIGHTMOUSE')
            ui.screenshot('pleat_menu_' + kind)
            yield from ui.key('ESC')
            assert saved() == before
            yield from menu_pleat(ui)
            after = saved()
            assert after != before
            result = check(ui)
            assert len(state.selection) == (4 if kind == 'knife' else 8)
            assert state.selection == {l.id for l in result.pieces[0].lines if l.fold.angle}
            assert abs(sewing.side_length(result, result.seams[0].a) - .24) < 1e-8
            new = shape_object.read(bpy.data.objects[name])
            with ui.context():
                bpy.ops.designblender.frame_pattern(everything=True)
            ui.screenshot(f'pleat_{kind}_{"left" if flip else "right"}')
            yield from ui.key('Z', oskey=True)
            yield
            assert saved() == before
            np.testing.assert_array_equal(shape_object.read(bpy.data.objects[name]).positions, old.positions)
            yield from ui.key('Z', oskey=True, shift=True)
            yield
            assert saved() == after
            np.testing.assert_array_equal(shape_object.read(bpy.data.objects[name]).positions, new.positions)
            check(ui)


def test_pleat_refusals_leave_document_and_cloth_and_undo_unchanged(ui):
    g, lid = create(ui)
    root = state.root(bpy.context)
    obj = shape_object.sync(root, g)
    name, data_name = obj.name, obj.data.name
    before = saved()
    for selection, count, spacing in ((set(), 1, 0), ({g.pieces[0].id}, 1, 0), ({lid}, 3, 0),
                                       ({lid}, 3, .2)):
        state.selection.clear()
        state.selection.update(selection)
        settings = bpy.context.scene.designblender_shape
        settings.pleat_count, settings.pleat_spacing = count, spacing
        with ui.context():
            assert bpy.ops.designblender.pleat() == {'CANCELLED'}
        yield
        assert saved() == before
        assert bpy.data.objects[name].data.name == data_name
        assert state.selection == selection
    settings.pleat_count, settings.pleat_spacing = 1, 0
    with ui.context():
        bpy.ops.ed.undo_push(message='Before accepted pleat')
        assert bpy.ops.designblender.pleat('EXEC_DEFAULT', True) == {'FINISHED'}
    yield
    yield from ui.key('Z', oskey=True)
    yield
    assert saved() == before
    # Curved and unattached source lines are refused by the same command.
    root = state.root(bpy.context)
    g = store.load(root)
    free = lines.add_line(g, g.pieces[0].id, [(.17, .03), (.19, .08)])
    store.save(root, g, undo_message='Free line')
    state.selection.clear()
    state.selection.add(free)
    before = saved()
    with ui.context():
        assert bpy.ops.designblender.pleat() == {'CANCELLED'}
    assert saved() == before
    ui.screenshot('pleat_refusal')


def test_pleat_linked_slanted_curved_piece_undo_redo(ui):
    g, lid = create(ui, slant=True, curved=True)
    p = g.pieces[0]
    mirroring.mirror_copy(g, [p.id])
    root = state.root(bpy.context)
    store.save(root, g, undo_message='Linked curved pleat source')
    state.selection.clear()
    state.selection.add(lid)
    before = saved()
    with ui.context():
        assert bpy.ops.designblender.pleat('EXEC_DEFAULT', True) == {'FINISHED'}
        bpy.ops.designblender.frame_pattern(everything=True)
    yield
    after = saved()
    result = check(ui)
    assert len(state.selection) == 4
    assert len(result.pairs[0].match) > len(g.pairs[0].match)
    ui.screenshot('pleat_linked_curved')
    yield from ui.key('Z', oskey=True)
    yield
    assert saved() == before
    yield from ui.key('Z', oskey=True, shift=True)
    yield
    assert saved() == after
    check(ui)


def test_pleat_simulated_two_knives_band_3d(ui):
    g, lid = create(ui, band=True)
    root = state.root(bpy.context)
    state.selection.add(lid)
    settings = bpy.context.scene.designblender_shape
    settings.pleat_depth, settings.pleat_count, settings.pleat_spacing = .02, 2, .05
    settings.pleat_close = 'end'
    with ui.context():
        assert bpy.ops.designblender.pleat('EXEC_DEFAULT', True) == {'FINISHED'}
    g = check(ui)
    mesh, positions, _ = shape_object.starting_shape(root, g)
    data, warnings = solver.cloth_input(g, mesh, positions)
    assert warnings == []
    sim = solver.backend().start(data, gravity=0)
    try:
        for _ in range(600):
            sim.step(1 / 120)
        settled = sim.positions()
        assert sim.sewn()
    finally:
        sim.close()
    assert np.isfinite(settled).all()
    shape_object.move(shape_object.find(root), settled)
    for obj in bpy.context.scene.objects:
        if obj != root and obj.parent != root:
            obj.hide_set(True)
    ui.area.ui_type = 'VIEW_3D'
    space = ui.area.spaces.active
    space.show_region_ui = False
    space.overlay.show_overlays = False
    with ui.context():
        bpy.ops.wm.tool_set_by_id(name='builtin.select_box')
        view = bpy.context.region_data
        view.view_location = (.12, .06, 0)
        view.view_distance = .4
        view.view_perspective = 'ORTHO'
        view.view_rotation = Euler((.9, 0, -.2), 'XYZ').to_quaternion()
    yield
    ui.screenshot('pleat_simulated_3d')
    with ui.context():
        bpy.context.region_data.view_location = (.15, .065, -.002)
        bpy.context.region_data.view_distance = .13
        bpy.context.region_data.view_rotation = Euler((1.35, 0, -.2), 'XYZ').to_quaternion()
    yield
    ui.screenshot('pleat_simulated_layers_3d')
    space.overlay.show_overlays = True


def test_pleat_panel_button_and_settings(ui):
    g, lid = create(ui)
    yield
    yield from ui.click((.12, .06))
    assert state.selection == {lid}
    ui.area.spaces.active.show_region_ui = True
    yield
    region = next(r for r in ui.area.regions if r.type == 'UI')
    region.active_panel_category = 'Pattern'
    yield
    scale = bpy.context.preferences.system.ui_scale
    def click_panel(dx, dy):
        ui.at = (round(region.x + dx * scale), round(region.y + region.height - dy * scale))
        ui.send('MOUSEMOVE', 'NOTHING')
        yield
        ui.send('LEFTMOUSE', 'PRESS')
        yield
        ui.send('LEFTMOUSE', 'RELEASE')
        yield
    yield from click_panel(60, 339)
    ui.screenshot('pleat_panel_before')
    # Pleat is immediately below the unchanged Cut and Join rows.
    before = saved()
    with ui.context():
        bpy.ops.ed.undo_push(message='Before panel pleat')
    yield from click_panel(100, 550)
    ui.screenshot('pleat_panel_after_click')
    assert saved() != before
    check(ui)
    ui.move((.12, .06))
    yield
    yield from ui.key('Z', oskey=True)
    yield
    assert saved() == before
    # Leave Shape closed for later tests with fixed sidebar positions.
    yield from click_panel(60, 339)
