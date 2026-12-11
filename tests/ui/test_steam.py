# SPDX-License-Identifier: Apache-2.0
import bpy
import numpy as np

from designblender.blender import shape_object, simulate, store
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
