# SPDX-License-Identifier: Apache-2.0
import bpy
import gpu
import numpy as np
from mathutils import Euler, Matrix

from designblender.blender import outfit, seam_view, shape_object, simulate, state, store
from designblender.blender.delaunay import cdt
from designblender.core import document, meshing, sewing
from samples import add_rectangle, two_panels
from test_placement_tools import _setup_3d_view
from test_simulate import set_up, start, until


def shown(ui):
    with ui.context():
        return seam_view.current(bpy.context)


def _closing_seam(root):
    # Keep a second seam closing off camera while the frozen pair shows its
    # warning. A long travel gives the UI time to handle pins, Fit and Stop.
    garment = document.new_garment('Closing')
    garment.particle_distance = .04
    a = add_rectangle(garment, 'Left', .30, .30)
    b = add_rectangle(garment, 'Right', .30, .30)
    sewing.add_seam(garment, [document.Span(a.outline[1].id)], [document.Span(b.outline[3].id, 1., 0.)])
    other = store.create(bpy.context, garment)
    mesh = meshing.build(garment, cdt)
    points = np.column_stack((mesh.rest, np.full(len(mesh.rest), -5.)))
    points[mesh.vertex_piece == 1, 0] += 180
    shape_object.show(other, mesh, points)
    outfit.choose(root, other, 'SIMULATE')
    bpy.context.view_layer.update()
    return other.name


def frozen_panels():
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
    return root, mesh


def show_panels(ui, root, mesh, positions):
    obj = shape_object.show(root, mesh, positions)
    for other in bpy.context.scene.objects:
        other.hide_set(other not in {root, obj})
    bpy.context.scene.designblender_placement.show_guides = False
    yield from _setup_3d_view(ui, target=(.25, 0, .9), distance=1.6)
    ui.area.spaces.active.overlay.show_overlays = True
    ui.region.data.view_rotation = Euler((1.2, 0, .6)).to_quaternion()
    return obj


def show_panel(ui):
    ui.at = (ui.region.x + 700, ui.region.y + ui.region.height - 200)
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    with ui.context():
        bpy.ops.wm.call_panel(name='DESIGNBLENDER_PT_simulate', keep_open=True)
    yield
    yield


def test_seam_feedback_narrow_gap_still_needs_a_join(ui):
    root, mesh = frozen_panels()
    # Replay the last samples of a stalled run. Starting a new simulation
    # with all gaps this small would join the pieces immediately.
    angle = np.pi * mesh.rest[:, 0] / .5
    side = np.where(mesh.vertex_piece, 1, -1)
    positions = np.column_stack((-.16 * np.cos(angle), side * (.16 * np.sin(angle) + .0001),
                                 mesh.rest[:, 1] + .6))
    obj = yield from show_panels(ui, root, mesh, positions)
    seam_view.begin(root, obj, store.load(root), mesh, positions)
    display = shown(ui)
    for step in range(0, 601, 15):
        display.update(obj, positions, step, 0, False)
    display.freeze(root, obj)
    assert display.gaps.open.all() and not len(display.lines)
    assert 'Stopped closing at 0.2 mm' in ' '.join(display.stall_text())
    assert 'Move the pieces and simulate again.' in display.stall_text()[2]
    assert any(sid in display.stall_text()[0] for sid in display.measure.seams)
    yield from show_panel(ui)
    ui.screenshot('seam-feedback-narrow')
    yield from ui.key('ESC')
    seam_view.clear()


def test_seam_feedback_stall_running_stop_transform_edit_undo(ui):
    root, mesh = frozen_panels()
    positions = np.column_stack((mesh.rest[:, 0], .032 * mesh.vertex_piece, mesh.rest[:, 1] + .6))
    settings = bpy.context.scene.designblender_simulation
    settings.gravity, settings.floor, settings.stop_when_settled = False, False, False
    obj = yield from show_panels(ui, root, mesh, positions)
    other = _closing_seam(root)
    with ui.context():
        bpy.ops.ed.undo_push(message='Before seam feedback')
    start(ui)
    yield from until(lambda: not simulate.running() or shown(ui) and shown(ui).history.stalled.any(),
                     'stalled sewing feedback')
    assert simulate.running(), simulate._message
    display = shown(ui)
    moving = seam_view._others[other]
    gap = moving.gaps.maxima[0]
    assert simulate.running() and gap > 0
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
    yield from show_panel(ui)
    ui.screenshot('seam-feedback-popup')
    yield from ui.key('ESC')
    # Each live intervention clears the warning and starts a new observation.
    runner = simulate._runner
    assert runner
    yield from until(lambda: not simulate.running() or moving.gaps.maxima[0] < gap,
                     'the other seam to keep closing')
    assert simulate.running(), simulate._message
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
    yield from until(lambda: not simulate.running() or shown(ui).history.stalled.any(), 'sewing after Fit')
    assert simulate.running() and shown(ui).history.stalled.any(), simulate._message
    with ui.context():
        assert bpy.ops.designblender.stop_simulation() == {'FINISHED'}
    yield from until(lambda: not simulate.running(), 'stopping sewing feedback')
    assert simulate._message.startswith('Stopped'), simulate._message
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
    # Without another seam making progress, this same pair stops on its own.
    root = state.root(bpy.context)
    outfit.choose(root, bpy.data.objects[other], 'IGNORE')
    start(ui)
    yield from until(lambda: not simulate.running(), 'automatic stop on frozen seams')
    message = simulate.summary(bpy.context)
    assert 'sewing stopped closing' in message and 'Front and Back' in message, message
    assert any(f'({seam.id})' in message for seam in store.load(root).seams), message
    assert 'Simulate again. Stopped after ' in message, message
    assert shown(ui).stopped and shown(ui).gaps.open.sum() == 2
    ui.screenshot('seam-feedback-automatic-stop')
    # Dismiss Blender's report before it takes the next cloth selection.
    yield from ui.key('ESC')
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
