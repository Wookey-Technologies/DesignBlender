# SPDX-License-Identifier: Apache-2.0
import bpy
import numpy as np

from designblender.blender import finish_armature, finished_mesh, shape_object
from blender.test_finish_armature import rigged_tubes
from blender.test_finished_mesh import flat_panels
from test_finished_mesh import _click, _view


def test_quad_mesh_panel_attach_one_step_undo_and_update(ui):
    g, root, cloth = flat_panels(.025)
    rig, body = rigged_tubes()
    rig.pose.bones[1].rotation_mode = 'XYZ'
    rig.pose.bones[1].rotation_euler.x = .4
    root_name = root.name
    yield from _view(ui)
    sidebar = next(r for r in ui.area.regions if r.type == 'UI')
    # The lower controls stay in place when topology adds the size field.
    yield from _click(ui, sidebar.x+3*sidebar.width//4, sidebar.y+152)
    assert root.designblender_finish.topology == 'QUADS'
    yield from _bottom(ui, sidebar)
    yield from _click(ui, sidebar.x+sidebar.width//2, sidebar.y+48)
    obj = finished_mesh.find(root)
    assert obj is not None and obj['designblender_quad_share'] > .8
    assert any(len(p.vertices) == 4 for p in obj.data.polygons)
    name = obj.name
    before = finish_armature._positions(obj.data)
    ui.screenshot('quads_before_attachment')
    with ui.context():
        bpy.ops.ed.undo_push(message='Before attaching quads')
    yield from _bottom(ui, sidebar)
    yield from _click(ui, sidebar.x+sidebar.width//2, sidebar.y+152)
    assert obj.get(finish_armature._RIG) is not None
    assert [m.type for m in obj.modifiers] == ['ARMATURE', 'SUBSURF', 'SOLIDIFY']
    ui.screenshot('quads_after_attachment')
    with ui.context():
        bpy.ops.ed.undo()
    yield
    root, obj = bpy.data.objects[root_name], bpy.data.objects[name]
    assert obj.get(finish_armature._RIG) is None
    np.testing.assert_array_equal(finish_armature._positions(obj.data), before)
    with ui.context():
        bpy.ops.ed.redo()
    yield
    root, obj = bpy.data.objects[root_name], bpy.data.objects[name]
    assert obj.get(finish_armature._RIG) is not None
    # The same panel updates the attached result from a newly edited drape.
    cloth = shape_object.find(root)
    positions = shape_object.read(cloth).positions
    positions[:, 2] += .01
    shape_object.move(cloth, positions)
    yield from _bottom(ui, sidebar)
    yield from _click(ui, sidebar.x+sidebar.width//2, sidebar.y+48)
    obj = finished_mesh.find(root)
    assert root.designblender_finish.topology == 'QUADS'
    assert obj.get(finish_armature._RIG) is not None
    assert obj.modifiers[0].type == 'ARMATURE'
    ui.area.spaces.active.overlay.show_overlays = True


def _bottom(ui, sidebar):
    ui.at = sidebar.x+sidebar.width//2, sidebar.y+sidebar.height//2
    for _ in range(8):
        ui.send('WHEELDOWNMOUSE', 'PRESS')
        yield
