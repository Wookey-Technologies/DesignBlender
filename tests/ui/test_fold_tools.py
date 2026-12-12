# SPDX-License-Identifier: Apache-2.0
import math
import tempfile
from pathlib import Path

import bpy
import numpy as np
from mathutils import Euler, Vector

from designblender.blender import animation_cache, fold_tools, shape_object, state, store
from designblender.export.point_cache import Writer
from designblender.core import document, folding, lines
from designblender.core.document import Placement
from samples import add_rectangle
from test_placement_tools import _screen_of


def _setup(ui):
    for obj in list(bpy.context.scene.objects):
        if obj.name not in {'Cube', 'Camera', 'Light'}:
            bpy.data.objects.remove(obj, do_unlink=True)
        else:
            obj.hide_set(True)
    bpy.context.scene.designblender.body = None
    g = document.new_garment('Fold')
    g.particle_distance = .012
    p = add_rectangle(g, 'Cloth', .20, .16)
    p.placement = Placement()
    item = lines.add_line(g, p.id, [(p.outline[0].id, .6), (p.outline[2].id, .4)])
    root = store.create(bpy.context, g)
    root.empty_display_size = .02
    bpy.context.scene.designblender.garment = root
    shape_object.sync(root, store.load(root))
    root.select_set(True)
    bpy.context.view_layer.objects.active = root
    state.selection.clear()
    ui.area.ui_type = 'VIEW_3D'
    ui.area.spaces.active.show_region_toolbar = True
    ui.area.spaces.active.show_region_ui = False
    yield
    rv = ui.region.data
    rv.view_perspective = 'ORTHO'
    rv.view_location = Vector((.1, .08, 0))
    rv.view_rotation = Euler((math.radians(55), 0, math.radians(-35)), 'XYZ').to_quaternion()
    rv.view_distance = .5
    ui.area.spaces.active.overlay.show_floor = False
    ui.area.spaces.active.overlay.show_axis_x = False
    ui.area.spaces.active.overlay.show_axis_y = False
    with ui.context():
        bpy.ops.wm.tool_set_by_id(name='designblender.fold_tool')
        bpy.ops.ed.undo_push(message='Before fold')
    yield
    yield
    return item


def _shape():
    return shape_object.read(shape_object.find(state.root(bpy.context))).positions


def _wait_preview():
    while fold_tools._label is not None and 'Folding…' in fold_tools._label[0]:
        yield


def _wait_confirm():
    while fold_tools._label is not None:
        yield


def test_fold_tools_type_cancel_undo_and_drag(ui):
    item = yield from _setup(ui)
    before = _shape().copy()
    at = _screen_of(ui, (.12, .08, 0))
    ui.at = at
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    assert fold_tools._hover == item
    ui.send('LEFTMOUSE', 'PRESS')
    yield
    yield from ui.type('90')
    yield from _wait_preview()
    ui.screenshot('fold_typed_preview')
    assert np.ptp(_shape()[:, 2]) > .06
    yield from ui.key('ESC')
    ui.send('LEFTMOUSE', 'RELEASE')
    yield
    np.testing.assert_allclose(_shape(), before, atol=1e-7)
    assert folding.signed(ui.garment(), item) == 0

    ui.at = at
    ui.send('LEFTMOUSE', 'PRESS')
    yield
    yield from ui.type('90')
    yield from ui.key('RET')
    yield from _wait_confirm()
    ui.send('LEFTMOUSE', 'RELEASE')
    yield
    assert math.isclose(folding.signed(ui.garment(), item), math.pi / 2, abs_tol=1e-5)
    assert np.ptp(_shape()[:, 2]) > .06
    ui.screenshot('fold_confirmed')
    with ui.context():
        bpy.ops.ed.undo()
    yield
    np.testing.assert_allclose(_shape(), before, atol=1e-7)
    assert folding.signed(ui.garment(), item) == 0
    with ui.context():
        bpy.ops.ed.redo()
    yield
    assert np.ptp(_shape()[:, 2]) > .06
    with ui.context():
        bpy.ops.ed.undo()
    yield

    # Switching sides keeps a typed angle and still commits as one edit.
    ui.at = at
    ui.send('LEFTMOUSE', 'PRESS')
    yield
    yield from ui.type('90')
    yield from ui.key('F')
    yield from _wait_preview()
    assert np.ptp(_shape()[:, 2]) > .11
    yield from ui.key('RET')
    yield from _wait_confirm()
    ui.send('LEFTMOUSE', 'RELEASE')
    yield
    assert list(fold_tools.fold_sides(state.root(bpy.context)).values()) == [True]
    with ui.context():
        bpy.ops.ed.undo()
    yield
    np.testing.assert_allclose(_shape(), before, atol=1e-7)

    # Drag the actual flap toward its projected quarter-turn position.
    state.selection.clear()
    state.selection.add(item)
    ui.at = _screen_of(ui, (.19, .08, 0))
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    ui.send('LEFTMOUSE', 'PRESS')
    yield
    end = _screen_of(ui, (.12, .08, -.07))
    ui.at = end
    ui.send('MOUSEMOVE', 'NOTHING', ctrl=True)
    yield
    yield from _wait_preview()
    ui.screenshot('fold_mouse_preview')
    ui.send('LEFTMOUSE', 'RELEASE')
    yield
    yield from _wait_confirm()
    assert abs(folding.signed(ui.garment(), item)) > math.radians(45)
    with ui.context():
        bpy.ops.ed.undo()
    yield
    np.testing.assert_allclose(_shape(), before, atol=1e-7)


def test_fold_tools_cancel_preserves_animation(ui):
    item = yield from _setup(ui)
    root = state.root(bpy.context)
    obj = shape_object.find(root)
    before = _shape().copy()
    with tempfile.TemporaryDirectory() as tmp:
        cache = Writer(Path(tmp) / 'fold.pc2', len(before))
        cache.append(before)
        cache.append(before + [0, 0, .005])
        cache.close()
        animation_cache.attach(root, obj, cache, 1, [])
        saved = obj[animation_cache.PROPERTY]
        for preview in (False, True):
            ui.at = _screen_of(ui, (.12, .08, 0))
            ui.send('LEFTMOUSE', 'PRESS')
            yield
            if preview:
                yield from ui.type('180')
                assert 'Folding…' in fold_tools._label[0]
            yield from ui.key('ESC')
            ui.send('LEFTMOUSE', 'RELEASE')
            yield
            np.testing.assert_array_equal(_shape(), before)
            assert obj[animation_cache.PROPERTY] == saved
            modifier = obj.modifiers[animation_cache.MODIFIER]
            assert modifier.show_viewport and modifier.show_render
            np.testing.assert_allclose(animation_cache.positions(obj, 2), before + [0, 0, .005], atol=1e-7)
        animation_cache.clear(obj)


def test_fold_tools_button_yields_cancels_and_undoes(ui):
    item = yield from _setup(ui)
    state.selection.add(item)
    before = _shape().copy()
    with ui.context():
        assert bpy.ops.designblender.fold('INVOKE_DEFAULT') == {'RUNNING_MODAL'}
    yield
    yield from ui.key('ESC')
    np.testing.assert_array_equal(_shape(), before)
    assert folding.signed(ui.garment(), item) == 0
    with ui.context():
        result = bpy.ops.designblender.fold('INVOKE_DEFAULT', angle=math.pi / 2)
    assert result == {'RUNNING_MODAL'}
    yield
    ui.screenshot('fold_settings_dialog')
    # Choosing settings leaves the cloth and document alone.
    np.testing.assert_array_equal(_shape(), before)
    assert folding.signed(ui.garment(), item) == 0
    yield from ui.key('RET')
    while np.ptp(_shape()[:, 2]) < .001:
        yield
    assert folding.signed(ui.garment(), item) == 0
    yield from ui.key('ESC')
    np.testing.assert_array_equal(_shape(), before)
    assert folding.signed(ui.garment(), item) == 0

    with ui.context():
        assert bpy.ops.designblender.fold(angle=math.pi / 2) == {'RUNNING_MODAL'}
    while folding.signed(ui.garment(), item) == 0:
        yield
    assert math.isclose(folding.signed(ui.garment(), item), math.pi / 2, abs_tol=1e-5)
    ui.screenshot('fold_button_confirmed')
    with ui.context():
        bpy.ops.ed.undo()
    yield
    np.testing.assert_array_equal(_shape(), before)
    assert folding.signed(ui.garment(), item) == 0
    with ui.context():
        bpy.ops.ed.redo()
    yield
    assert math.isclose(folding.signed(ui.garment(), item), math.pi / 2, abs_tol=1e-5)

    # Adjusting a completed fold also yields and keeps the new shape undoable.
    with ui.context():
        assert bpy.ops.designblender.fold(angle=math.pi / 4) == {'RUNNING_MODAL'}
    while math.isclose(folding.signed(ui.garment(), item), math.pi / 2, abs_tol=1e-5):
        yield
    assert math.isclose(folding.signed(ui.garment(), item), math.pi / 4, abs_tol=1e-5)
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert math.isclose(folding.signed(ui.garment(), item), math.pi / 2, abs_tol=1e-5)
