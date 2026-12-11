# SPDX-License-Identifier: Apache-2.0
import bpy
import gpu
import numpy as np
from mathutils import Euler, Matrix

from designblender.blender import seam_view, shape_object, simulate, state, store
from designblender.blender.delaunay import cdt
from designblender.core import meshing
from samples import two_panels
from test_placement_tools import _setup_3d_view
from test_simulate import set_up, start, until


def shown(ui):
    with ui.context():
        return seam_view.current(bpy.context)


def test_seam_feedback_stall_running_stop_transform_edit_undo(ui):
    garment = two_panels()
    garment.particle_distance = .06
    for piece in garment.pieces:
        piece.state = 'frozen'
    root = store.create(bpy.context, garment)
    bpy.context.scene.designblender.garment = root
    bpy.context.scene.designblender.body = None
    root.matrix_world = Matrix.Translation((.3, -.2, .5)) @ Matrix.Rotation(.37, 4, 'Z') @ Matrix.Scale(1.2, 4)
    bpy.context.view_layer.update()
    mesh = meshing.build(garment, cdt)
    positions = np.column_stack((mesh.rest[:, 0], .032 * mesh.vertex_piece, mesh.rest[:, 1] + .6))
    obj = shape_object.show(root, mesh, positions)
    for other in bpy.context.scene.objects:
        other.hide_set(other not in {root, obj})
    bpy.context.scene.designblender_placement.show_guides = False
    settings = bpy.context.scene.designblender_simulation
    settings.gravity, settings.floor, settings.stop_when_settled = False, False, False
    yield from _setup_3d_view(ui, target=(.25, 0, .9), distance=1.6)
    ui.region.data.view_rotation = Euler((1.2, 0, .6)).to_quaternion()
    with ui.context():
        bpy.ops.ed.undo_push(message='Before seam feedback')
    start(ui)
    yield from until(lambda: shown(ui) and shown(ui).history.stalled.any(), 'stalled sewing feedback')
    display = shown(ui)
    assert display.gaps.open.sum() == 2
    assert 'Front and Back' in ' '.join(display.stall_text())
    assert len(display.lines)
    ui.screenshot('seam-feedback-running')
    with ui.context():  # the running cloth may have moved since the last redraw
        bpy.ops.wm.redraw_timer(type='DRAW_WIN', iterations=1)
    assert display._batches is not None, 'The overlay did not draw'
    space = ui.area.spaces.active
    space.shading.type, space.shading.color_type = 'SOLID', 'OBJECT'
    for name, color in (('dark', .02), ('light', 1)):
        obj.color = (color, color, color, 1)
        yield
        ui.screenshot('seam-feedback-' + name)
    with ui.context():
        depth, blend = gpu.state.depth_test_get(), gpu.state.blend_get()
        seam_view.draw()
        assert gpu.state.depth_test_get() == depth and gpu.state.blend_get() == blend
    ui.at = (ui.region.x + 700, ui.region.y + ui.region.height - 200)
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    with ui.context():
        bpy.ops.wm.call_panel(name='DESIGNBLENDER_PT_simulate', keep_open=True)
    yield
    yield
    ui.screenshot('seam-feedback-popup')
    yield from ui.key('ESC')
    # Each live intervention clears the warning and starts a new observation.
    runner = simulate._runner
    runner.set_pins([])
    yield
    yield
    assert not shown(ui).history.stalled.any()
    bpy.context.window_manager.designblender_fit = 104
    yield
    yield
    assert not shown(ui).history.stalled.any()
    ui.screenshot('seam-feedback-fit')
    yield from until(lambda: runner.shown_scale == 1.04, 'requested Fit')
    yield from until(lambda: shown(ui).history.stalled.any(), 'sewing after Fit')
    with ui.context():
        bpy.ops.designblender.stop_simulation()
    yield from until(lambda: not simulate.running(), 'stopping sewing feedback')
    assert shown(ui) is display and display.stopped
    saved = display.lines.copy()
    yield
    np.testing.assert_array_equal(shown(ui).lines, saved)
    ui.screenshot('seam-feedback-stopped')
    obj = shape_object.find(state.root(bpy.context))
    obj.data.vertices[0].co.x += .02
    obj.data.update()
    yield
    assert shown(ui) is None
    ui.screenshot('seam-feedback-edited')
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert seam_view._display is None
    # A stopped result also clears after an object transform.
    root = state.root(bpy.context)
    obj = shape_object.find(root)
    garment = store.load(root)
    mesh, positions, _ = shape_object.starting_shape(root, garment)
    seam_view.begin(root, obj, garment, mesh, positions)
    seam_view._display.freeze(root, obj)
    root.rotation_euler.x += .2
    bpy.context.view_layer.update()
    yield
    assert shown(ui) is None


def test_seam_feedback_normal_sewing_with_body_closes_without_a_stall(ui):
    set_up(distance=.04)
    bpy.context.scene.designblender_simulation.gravity = True
    bpy.context.scene.designblender_simulation.stop_when_settled = True
    yield from _setup_3d_view(ui, target=(0, 0, .9), distance=2)
    start(ui)
    while simulate.running():
        display = shown(ui)
        assert display is None or not display.history.stalled.any(), 'Closing garment was reported stuck'
        yield
    display = shown(ui)
    assert simulate._message.startswith('Settled')
    assert display is not None and not display.gaps.open.any()
    assert display.measure.summary(display.gaps) == 'All seams are closed'
    assert not len(display.lines)
    ui.screenshot('seam-feedback-closed')
