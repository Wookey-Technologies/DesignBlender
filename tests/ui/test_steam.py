# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import bpy
import numpy as np

from designblender.blender import fit_map, outfit, shape_object, simulate, steam, store
from designblender.blender.delaunay import cdt
from designblender.core import document, editing, lines, meshing
from test_cloth_drag import move, prepare, stop
from test_simulate import start, until


def amount():
    g = store.load(bpy.context.scene.designblender.garment)
    return sum(sum(p.steam.values.values()) for p in g.pieces if p.steam)


def stroke(ui, x=0, **modifiers):
    move(ui, (x, 0, 1), **modifiers)
    yield
    ui.send('LEFTMOUSE', 'PRESS', **modifiers)
    yield
    for delta in (.01, .02, .03):
        move(ui, (x+delta, 0, 1), **modifiers)
        yield
    ui.send('LEFTMOUSE', 'RELEASE', **modifiers)
    yield


def test_steam_stopped_mouse_modifiers_stroke_undo_redo_and_clear(ui):
    prepare(ui)
    yield
    ui.tool('steam')
    bpy.context.scene.designblender_steam.radius = .07
    bpy.context.scene.designblender_fit_map.mode = 'STEAM'
    yield
    yield from stroke(ui)
    first = amount()
    assert first > 0, 'Steam did not shrink stopped cloth'
    yield from stroke(ui, x=-.08, ctrl=True)
    stretched = amount()
    assert stretched < first, 'Ctrl did not stretch'
    yield from ui.key('Z', ctrl=True)
    assert abs(amount()-first) < 1e-6, 'Undo did not restore one whole stroke'
    yield from ui.key('Z', ctrl=True, shift=True)
    assert abs(amount()-stretched) < 1e-6, 'Redo did not restore Steam'
    yield from stroke(ui, shift=True)
    assert amount() < stretched, 'Shift did not smooth shrinkage toward none'
    with ui.context():
        bpy.ops.designblender.clear_steam(everything=True)
    yield
    assert amount() == 0
    yield from ui.key('Z', ctrl=True)
    assert amount() != 0, 'Clear was not undoable'
    obj = shape_object.find(bpy.context.scene.designblender.garment)
    before = shape_object.read(obj).positions
    start(ui)
    runner = simulate._runner
    yield from until(lambda: runner.steps > 160, 'applying saved Steam')
    after = simulate._operator.drag.positions
    assert np.linalg.norm(after-before, axis=1).max() > .0002, 'Saved Steam did not apply at Simulate'
    yield from stop(ui)
    bpy.context.scene.designblender_fit_map.mode = 'OFF'
    with ui.context():
        bpy.ops.wm.tool_set_by_id(name='builtin.select_box')
    yield


def test_steam_mouse_during_simulate_persists_and_undo_restores_a_stroke(ui):
    obj, mesh, before = prepare(ui)
    yield
    start(ui)
    runner = simulate._runner
    yield from until(lambda: runner.state == 'settled', 'settling before Steam')
    ui.tool('steam')
    bpy.context.scene.designblender_steam.radius = .07
    yield
    yield from stroke(ui)
    assert simulate.running(), 'Steam interrupted Simulate'
    assert not runner._held, 'Steam picked the hand tool'
    assert amount() > 0, 'The running stroke was not saved'
    yield from until(lambda: runner.steps > 200, 'responding to Steam')
    after = simulate._operator.drag.positions.copy()
    assert np.linalg.norm(after-before, axis=1).max() > .0002, 'Live Steam did not move cloth'
    saved = amount()
    yield from stroke(ui, x=-.1)
    assert amount() > saved
    yield from ui.key('Z', ctrl=True)
    yield from until(lambda: not simulate.running(), 'stopping for undo')
    assert abs(amount()-saved) < 1e-6, 'Live undo removed more than one stroke'
    with ui.context():
        bpy.ops.wm.tool_set_by_id(name='builtin.select_box')
    bpy.context.scene.designblender_simulation.gravity = True
    bpy.context.scene.designblender_simulation.stop_when_settled = True
    yield


def test_steam_frozen_and_back_faces_are_not_brushed(ui):
    for frozen in (True, False):
        prepare(ui, frozen=frozen)
        yield
        ui.tool('steam')
        if not frozen:
            with ui.context():
                bpy.ops.view3d.view_axis(type='BOTTOM')
        yield
        yield from stroke(ui)
        assert amount() == 0, 'Steam affected frozen cloth or its back face'
    with ui.context():
        bpy.ops.wm.tool_set_by_id(name='builtin.select_box')
    yield


def layers(ui, still=False):
    obj, mesh, positions = prepare(ui)
    inner = bpy.context.scene.designblender.garment
    garment = store.load(inner)
    garment.name = 'Outer'
    outer = store.create(bpy.context, garment)
    shape_object.show(outer, mesh, positions+(0, 0, .03))
    outfit.order([inner, outer])
    outfit.choose(inner, outer, 'STILL' if still else 'SIMULATE')
    bpy.context.scene.designblender_steam.radius = .07
    bpy.context.scene.designblender_fit_map.mode = 'STEAM'
    with ui.context():
        bpy.ops.ed.undo_push(message='Two Steam garments')
    return inner.name, outer.name


def test_steam_outer_cloth_with_inner_active_escape_undo_and_fit_map(ui):
    inner, outer = layers(ui)
    yield
    start(ui)
    runner = simulate._runner
    yield from until(lambda: runner.state == 'settled', 'settling Steam layers')
    ui.tool('steam')
    yield
    move(ui, (0, 0, 1))
    yield
    ui.send('LEFTMOUSE', 'PRESS')
    yield
    yield from ui.key('ESC')
    assert simulate.running(), 'Esc during Steam stopped the outfit'
    assert all(p.steam is None for p in store.load(bpy.data.objects[outer]).pieces)
    member = next(m for m in simulate._operator.members if m.root == outer)
    assert all(p.steam is None for p in member.garment.pieces), 'Esc left live Steam behind'
    ui.send('LEFTMOUSE', 'RELEASE')
    yield
    yield from stroke(ui)
    assert bpy.context.scene.designblender.garment.name == inner
    assert amount() == 0, 'The nearer garment did not block the active one'
    saved = bpy.data.objects[outer][store.PROPERTY]
    assert any(p.steam for p in store.load(bpy.data.objects[outer]).pieces), 'Outer cloth was not steamed'
    assert simulate.running() and simulate._operator._changed(bpy.context) is None
    steps = runner.steps
    yield from until(lambda: runner.steps > steps+80, 'showing each Steam map')
    settings = bpy.context.scene.designblender_fit_map
    assert member.fit_display.prepare(settings) and member.fit_display.values.max() > 0
    assert fit_map._display.prepare(settings) and fit_map._display.values.max() == 0
    ui.screenshot('outfit-steam-outer')
    yield from stroke(ui, x=-.1)
    yield from ui.key('Z', ctrl=True)
    yield from until(lambda: not simulate.running(), 'undoing outer Steam')
    assert bpy.data.objects[outer][store.PROPERTY] == saved, 'Undo did not restore the outer stroke'
    assert amount() == 0
    with ui.context():
        bpy.ops.ed.redo()
    yield
    assert bpy.data.objects[outer][store.PROPERTY] != saved, 'Redo lost the outer stroke'
    with ui.context():
        bpy.ops.wm.tool_set_by_id(name='builtin.select_box')
    bpy.context.scene.designblender_fit_map.mode = 'OFF'
    bpy.context.scene.designblender_simulation.gravity = True
    bpy.context.scene.designblender_simulation.stop_when_settled = True
    yield


def test_steam_kept_outer_cloth_blocks_the_moving_inner_cloth(ui):
    inner, outer = layers(ui, still=True)
    saved = [bpy.data.objects[name][store.PROPERTY] for name in (inner, outer)]
    positions = shape_object.read(shape_object.find(bpy.data.objects[outer])).positions
    yield
    start(ui)
    runner = simulate._runner
    yield from until(lambda: runner.state == 'settled', 'settling below kept cloth')
    ui.tool('steam')
    yield
    yield from stroke(ui)
    assert simulate.running() and not runner._held
    assert saved == [bpy.data.objects[name][store.PROPERTY] for name in (inner, outer)]
    assert not simulate._operator.steam_changed, 'Kept cloth let Steam through'
    np.testing.assert_array_equal(shape_object.read(shape_object.find(bpy.data.objects[outer])).positions, positions)
    yield from stop(ui)
    with ui.context():
        bpy.ops.wm.tool_set_by_id(name='builtin.select_box')
    bpy.context.scene.designblender_fit_map.mode = 'OFF'
    yield


def test_steam_says_to_simulate_after_an_edit_before_the_stroke(ui):
    prepare(ui)
    yield  # Let the new 3D View draw its sidebar before selecting a tab.
    ui.tool('steam')
    bpy.context.scene.designblender_steam.radius = .07
    root = bpy.context.scene.designblender.garment
    sidebar = next(r for r in ui.area.regions if r.type == 'UI')
    sidebar.active_panel_category = 'DesignBlender'
    yield
    assert not steam.edited(bpy.context)

    # Moving a corner already leaves the cloth usable.
    g = store.load(root)
    editing.transform_points(g, [next(iter(g.pieces[0].points))], (-.01, 0))
    store.save(root, g, undo_message='Move a corner')
    yield
    assert not steam.edited(bpy.context)
    yield from stroke(ui)
    assert amount() > 0, 'Steam refused cloth that still fits the pattern'

    # A crease changes the mesh.
    g = store.load(root)
    sheet = g.pieces[0]
    before = amount()
    lines.add_line(g, sheet.id, [(sheet.outline[0].id, .5), (sheet.outline[2].id, .5)])
    store.save(root, g, undo_message='Add a crease')
    yield
    assert steam.edited(bpy.context)
    labels = []
    status = SimpleNamespace(layout=SimpleNamespace(label=lambda text, icon: labels.append(text)))
    with ui.context():
        steam.draw_status(status, bpy.context)
    assert labels == ['Simulate the edited pattern before steaming it']
    ui.screenshot('steam-after-edit')
    yield from stroke(ui)
    assert amount() == before, 'Steam changed an edited pattern'
    start(ui)
    runner = simulate._runner
    yield from until(lambda: runner.steps > 3, 'simulating the edited pattern')
    assert not steam.edited(bpy.context)
    yield from stop(ui)
    assert not steam.edited(bpy.context)
    yield from stroke(ui, x=-.1)
    assert amount() > before
    with ui.context():
        bpy.ops.wm.tool_set_by_id(name='builtin.select_box')
        steam.draw_status(status, bpy.context)
    assert len(labels) == 1, 'the status bar speaks without the Steam tool'
    yield


def test_steam_warns_before_a_stroke_when_a_valid_corner_move_inverts_the_mapping(ui):
    prepare(ui)
    root = bpy.context.scene.designblender.garment
    g = document.new_garment('Steam after moving a corner')
    piece = editing.add_rectangle(g, 'Panel', (0, 0), (.4, .6))
    g.particle_distance = .05
    mesh = meshing.build(g, cdt)
    store.save(root, g)
    shape_object.show(root, mesh, np.column_stack((mesh.rest, np.ones(len(mesh.rest)))))
    ui.tool('steam')
    yield
    assert not steam.edited(bpy.context)
    editing.set_point_position(g, next(iter(piece.points)), (.05, -.15))
    meshing.build(g, cdt)
    store.save(root, g, undo_message='Move a corner')
    yield
    assert steam.edited(bpy.context)
    labels = []
    status = SimpleNamespace(layout=SimpleNamespace(label=lambda text, icon: labels.append(text)))
    with ui.context():
        steam.draw_status(status, bpy.context)
    assert labels == ['Simulate the edited pattern before steaming it']
    ui.screenshot('steam-invalid-mapping-before-stroke')
    yield from stroke(ui)
    assert amount() == 0, 'Steam accepted an inverted mapping'
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert not steam.edited(bpy.context)
    yield from stroke(ui)
    assert amount() > 0, 'Steam stayed blocked after undoing the corner move'
    with ui.context():
        bpy.ops.wm.tool_set_by_id(name='builtin.select_box')
    yield
