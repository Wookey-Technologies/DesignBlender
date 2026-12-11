# SPDX-License-Identifier: Apache-2.0
"""Trim selection, undo, and live cloth through real window events."""
import bpy

from designblender.blender import shape_object, simulate, state, store, trim_mesh
from designblender.core import trims
from test_shape_tools import undo_redo
from test_simulate import set_up, until


def test_trim_add_pick_delete_and_undo(ui):
    ui.create(((-.2, -.15), (.2, .2)))
    with ui.context():
        bpy.ops.designblender.frame_pattern(everything=True)
    ui.tool('edit_shape')
    yield
    yield from ui.click((0, -.15))
    before = state.root(bpy.context)[store.PROPERTY]
    bpy.context.scene.designblender_trim.width = 6
    with ui.context():
        bpy.ops.ed.undo_push(message="Before trim")
        assert bpy.ops.designblender.add_trim(kind='binding') == {'FINISHED'}
    yield
    item = ui.garment().trims[0]
    assert abs(item.width-.006) < 1e-9
    with ui.context():
        bpy.ops.ed.undo_push(message="Add binding")
    yield from undo_redo(ui, before)
    state.selection.clear()
    ui.tool('trim')
    yield
    yield from ui.click((0, -.148))
    assert state.selection == {item.id}
    ui.screenshot('binding_pattern_real_width')
    before = state.root(bpy.context)[store.PROPERTY]
    yield from ui.key('X')
    assert not ui.garment().trims
    yield from undo_redo(ui, before)


def test_trim_real_simulation_stays_visible_and_moves(ui):
    set_up(distance=.04)
    root = state.root(bpy.context)
    g = store.load(root)
    trims.add_trim(g, [e.id for p in g.pieces for e in p.outline])
    store.save(root, g)
    obj = trim_mesh.find(root)
    assert obj and len(obj.data.vertices)
    before = [v.co[:] for v in obj.data.vertices]
    bpy.context.scene.designblender_simulation.gravity = True
    try:
        with ui.context():
            assert bpy.ops.designblender.simulate('INVOKE_DEFAULT') == {'RUNNING_MODAL'}
        yield from until(lambda: simulate._runner and simulate._runner.steps > 4, 'trim simulation steps', 150)
        for _ in range(12):
            yield
        obj = trim_mesh.find(root)
        assert not obj.hide_viewport
        assert [v.co[:] for v in obj.data.vertices] != before
        ui.screenshot('piping_live_simulation')
    finally:
        if simulate.running():
            with ui.context():
                bpy.ops.designblender.stop_simulation()
        yield from until(lambda: not simulate.running(), 'stop trim simulation', 150)
    assert not trim_mesh.find(root).hide_viewport
