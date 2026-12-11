# SPDX-License-Identifier: Apache-2.0
import bpy
import numpy as np

from designblender.blender import hold_record, shape_object, simulate, state, store
from held_bands import skirt
from test_simulate import start, until


def test_held_waistband_settles_continues_and_undoes(ui):
    garment, mesh, data, body = skirt(ease=.06)
    root = store.create(bpy.context, garment)
    bpy.context.scene.designblender.garment = root
    body_mesh = bpy.data.meshes.new("Held skirt body")
    body_mesh.from_pydata(body.positions.tolist(), [], body.triangles.tolist())
    target = bpy.data.objects.new(body_mesh.name, body_mesh)
    bpy.context.scene.collection.objects.link(target)
    bpy.context.scene.designblender.body = target
    shape_object.show(root, mesh, data.positions)
    bpy.context.scene.designblender_simulation.stop_when_settled = True
    with ui.context():
        bpy.ops.ed.undo_push(message="Place held skirt")
    start(ui)
    yield from until(lambda: not simulate.running(), "held skirt settling")
    assert simulate._message.startswith("Settled"), simulate._message
    held = data.holds[0].vertices

    def shape():
        return shape_object.find(state.root(bpy.context))

    first = shape_object.read(shape()).positions
    slip = np.einsum("ij,ij->i", data.positions[held] - first[held], data.holds[0].across)
    assert abs(slip.mean()) < .001
    assert (data.positions[held, 2] - first[held, 2]).max() < .005
    assert hold_record._PROPERTY in shape().data
    start(ui)
    yield from until(lambda: not simulate.running(), "continuing a held skirt")
    assert simulate._message.startswith("Settled"), simulate._message
    final = shape_object.read(shape()).positions
    assert abs(first[held, 2].mean() - final[held, 2].mean()) < .0005, "the waistband crept on restart"
    ui.area.ui_type = "VIEW_3D"
    for obj in bpy.context.scene.objects:
        if obj.type == "MESH" and obj not in (shape(), target):
            obj.hide_set(True)
    with ui.context():
        bpy.ops.object.select_all(action="DESELECT")
        shape().select_set(True)
        bpy.context.view_layer.objects.active = shape()
        bpy.ops.view3d.view_axis(type="FRONT")
        bpy.ops.view3d.view_selected()
    for _ in range(20):
        yield
    ui.screenshot("held-skirt")
    with ui.context():
        bpy.ops.ed.undo()
    yield
    np.testing.assert_allclose(shape_object.read(shape()).positions, first, atol=1e-6)
    assert hold_record._PROPERTY in shape().data
    with ui.context():
        bpy.ops.ed.undo()
    yield
    np.testing.assert_allclose(shape_object.read(shape()).positions, data.positions, atol=1e-6)
    assert hold_record._PROPERTY not in shape().data
    with ui.context():
        bpy.ops.ed.redo()
    yield
    assert hold_record._PROPERTY in shape().data
