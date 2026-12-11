# SPDX-License-Identifier: Apache-2.0
import math

import bpy
import numpy as np
from mathutils import Quaternion, Vector
from bpy_extras.view3d_utils import location_3d_to_region_2d

from designblender.blender import hardware_mesh, hardware_tools, shape_object, state, store
from designblender.core import document, editing, hardware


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
    with ui.context():
        point = location_3d_to_region_2d(ui.region, view, Vector((.07, -.04, 0)))
    ui.at = round(ui.region.x+point.x), round(ui.region.y+point.y)
    start(ui, 'PLACE')
    yield
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    ui.send('LEFTMOUSE', 'PRESS')
    yield
    ui.send('LEFTMOUSE', 'RELEASE')
    yield
    assert len(current()) == 1
    np.testing.assert_allclose(current()[0].position, (.07, -.04), atol=.002)
    assert len(hardware_mesh.instances(root)) == 1
    ui.screenshot('hardware_3d_placed')
