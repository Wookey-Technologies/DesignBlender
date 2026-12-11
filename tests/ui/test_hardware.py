# SPDX-License-Identifier: Apache-2.0
import math
from unittest.mock import patch

import bpy
import numpy as np
from mathutils import Quaternion, Vector
from bpy_extras.view3d_utils import location_3d_to_region_2d

from designblender.blender import finished_mesh, hardware_mesh, hardware_tools, shape_object, state, store
from designblender.core import document, editing, hardware, sizes


def source():
    mesh = bpy.data.meshes.new('Buckle')
    mesh.from_pydata([(-.006, -.006, 0), (.006, -.006, 0), (.006, .006, .004), (-.006, .006, .004)], [], [(0, 1, 2, 3)])
    obj = bpy.data.objects.new('Modeled buckle', mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = (3, 0, 0)
    bpy.context.scene.designblender_hardware.source = obj
    return obj


def current():
    return store.load(state.root(bpy.context)).pieces[0].hardware


def start(ui, action):
    with ui.context():
        assert bpy.ops.designblender.hardware_mouse('INVOKE_DEFAULT', action=action) == {'RUNNING_MODAL'}


def test_hardware_mouse_place_drag_turn_scale_delete_cancel_undo_redo(ui):
    ui.create(((-.2, -.2), (.2, .2)))
    source()
    start(ui, 'PLACE')
    yield
    yield from ui.click((-.06, -.03))
    assert len(current()) == 1
    item_id = current()[0].id
    initial = state.root(bpy.context)[store.PROPERTY]
    ui.tool('hardware')
    yield
    yield from ui.drag((-.06, -.03), (.02, .01))
    np.testing.assert_allclose(current()[0].position, (.02, .01), atol=.002)
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert state.root(bpy.context)[store.PROPERTY] == initial
    with ui.context():
        bpy.ops.ed.redo()
    yield
    center = np.array(current()[0].position)
    start(ui, 'ROTATE')
    yield
    yield from ui.drag(center+(.04, 0), center+(0, .04))
    assert abs(current()[0].rotation-math.pi/2) < .04
    start(ui, 'SCALE')
    yield
    yield from ui.drag(center+(.03, 0), center+(.06, 0))
    np.testing.assert_allclose(current()[0].scale, (2, 2, 2), atol=.06)
    text = state.root(bpy.context)[store.PROPERTY]
    start(ui, 'MOVE')
    yield
    ui.move(center)
    yield
    ui.send('LEFTMOUSE', 'PRESS')
    yield
    ui.move(center+(.04, 0))
    yield
    yield from ui.key('ESC')
    ui.send('LEFTMOUSE', 'RELEASE')
    yield
    assert state.root(bpy.context)[store.PROPERTY] == text
    settings = bpy.context.scene.designblender_hardware
    settings.copies = 4
    start(ui, 'ROW')
    yield
    yield from ui.click((-.12, .1))
    yield from ui.click((.12, .1))
    assert len(current()) == 5
    np.testing.assert_allclose([x.position for x in current()[1:]], [(-.12, .1), (-.04, .1), (.04, .1), (.12, .1)], atol=.002)
    start(ui, 'DELETE')
    yield
    yield from ui.click(center)
    assert len(current()) == 4
    assert all(x.id != item_id for x in current())
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert len(current()) == 5
    with ui.context():
        bpy.ops.ed.redo()
    yield
    assert len(current()) == 4
    ui.screenshot('hardware_pattern_row')


def test_hardware_mouse_place_on_3d_cloth(ui):
    ui.create(((-.2, -.2), (.2, .2)))
    source()
    root = state.root(bpy.context)
    g = store.load(root)
    g.pieces[0].placement = document.Placement()
    store.save(root, g)
    cloth = shape_object.sync(root, g)
    bpy.context.view_layer.update()
    ui.area.ui_type = 'VIEW_3D'
    yield
    space = ui.area.spaces.active
    space.show_region_toolbar = space.show_region_ui = False
    view = ui.region.data
    view.view_rotation = Quaternion((1, 0, 0, 0))
    view.view_perspective = 'ORTHO'
    view.view_location, view.view_distance = Vector((0, 0, 0)), .8
    yield
    for finished in (False, True):
        if finished:
            root.designblender_finish.density = 1
            finished_mesh.create(root, store.load(root))
        for side in ('front', 'back'):
            view.view_rotation = Quaternion((1, 0, 0, 0)) if side == 'front' else Quaternion((1, 0, 0), math.pi)
            yield
            flat = (.07 if side == 'front' else -.07, .04 if finished else -.04)
            with ui.context():
                point = location_3d_to_region_2d(ui.region, view, Vector((*flat, 0)))
            ui.at = round(ui.region.x+point.x), round(ui.region.y+point.y)
            start(ui, 'PLACE')
            yield
            ui.send('MOUSEMOVE', 'NOTHING')
            yield
            ui.send('LEFTMOUSE', 'PRESS')
            yield
            ui.send('LEFTMOUSE', 'RELEASE')
            yield
            assert current()[-1].side == side
            np.testing.assert_allclose(current()[-1].position, flat, atol=.002)
            instance = next(x for x in hardware_mesh.instances(root) if x[hardware_mesh.MARK] == current()[-1].id)
            assert np.sign(instance.matrix_world.to_3x3()[2][2]) == (1 if side == 'front' else -1)
    assert len(current()) == 4
    assert len(hardware_mesh.instances(root)) == 4
    ui.screenshot('hardware_3d_placed')


def test_hardware_sizes_drag_preview_release_cancel_and_undo(ui):
    ui.create(((-.2, -.2), (.2, .2)))
    source()
    start(ui, 'PLACE')
    yield
    yield from ui.click((.04, .04))
    root = state.root(bpy.context)
    g = store.load(root)
    sizes.from_percent(g, {'L': 150})
    sizes.switch(g, 'L')
    store.save(root, g)
    base = sizes.capture(sizes.at_size(g, 'Base'))
    before = root[store.PROPERTY]
    with ui.context():
        bpy.ops.ed.undo_push(message='Hardware sizes')
    ui.tool('hardware')
    yield
    center = np.array(current()[0].position)
    with patch.object(store, 'save', wraps=store.save) as save:
        ui.move(center)
        yield
        ui.send('LEFTMOUSE', 'PRESS')
        yield
        ui.move(center + (.03, .02))
        yield
        assert save.call_count == 0
        assert root[store.PROPERTY] == before
        np.testing.assert_allclose(state.garment(bpy.context).pieces[0].hardware[0].position, center + (.03, .02), atol=.002)
        assert state.garment(bpy.context).sizes == g.sizes
        ui.send('LEFTMOUSE', 'RELEASE')
        yield
        assert save.call_count == 1
    after = root[store.PROPERTY]
    np.testing.assert_allclose(current()[0].position, center + (.03, .02), atol=.002)
    assert sizes.capture(sizes.at_size(store.load(root), 'Base')) == base
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert state.root(bpy.context)[store.PROPERTY] == before
    with ui.context():
        bpy.ops.ed.redo()
    yield
    assert state.root(bpy.context)[store.PROPERTY] == after
    center = np.array(current()[0].position)
    ui.move(center)
    yield
    ui.send('LEFTMOUSE', 'PRESS')
    yield
    ui.move(center + (.02, -.02))
    yield
    yield from ui.key('ESC')
    ui.send('LEFTMOUSE', 'RELEASE')
    yield
    assert state.root(bpy.context)[store.PROPERTY] == after


def test_hardware_weight_undo_redo_duplicate_and_rows(ui):
    ui.create(((-.2, -.2), (.2, .2)))
    source()
    start(ui, 'PLACE')
    yield
    yield from ui.click((.04, .04))
    root = state.root(bpy.context)
    item_id = current()[0].id
    state.selection.clear(); state.selection.add(item_id)
    before = root[store.PROPERTY]
    with ui.context():
        bpy.ops.ed.undo_push(message='Unweighted hardware')
        bpy.context.scene.designblender_hardware.weight = 3.5
        bpy.ops.ed.undo_push(message='Hardware weight')
    yield
    assert current()[0].weight == 3.5
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert state.root(bpy.context)[store.PROPERTY] == before
    with ui.context():
        bpy.ops.ed.redo()
    yield
    assert current()[0].weight == 3.5
    with ui.context():
        bpy.ops.designblender.hardware_command(action='DUPLICATE')
    yield
    assert [x.weight for x in current()] == [3.5, 3.5]
    state.selection.clear(); state.selection.add(item_id)
    bpy.context.scene.designblender_hardware.copies = 3
    start(ui, 'ROW')
    yield
    yield from ui.click((-.12, -.1))
    yield from ui.click((.12, -.1))
    assert [x.weight for x in current()] == [3.5]*5
