# SPDX-License-Identifier: Apache-2.0
import math

import bpy
import numpy as np
from mathutils import Euler, Matrix

from designblender.blender import shape_object, simulate, state, store
from designblender.core import document, editing, graphics
from test_placement_tools import _setup_3d_view, _screen_of, _drag_pixels
from test_simulate import until


def _scene():
    g = document.new_garment('Resize garment')
    g.particle_distance = .025
    piece = editing.add_rectangle(g, 'Panel', (-.16, -.2), (.16, .2))
    piece.placement = document.Placement(location=(0, 0, .9),
                                         rotation=tuple(Euler((math.pi / 2, 0, 0)).to_quaternion()))
    graphic = graphics.add_graphic(g, piece.id, name='Artwork')
    graphics.set_graphic(g, graphic.id, width=.08, height=.05)
    root = store.create(bpy.context, g)
    bpy.context.scene.designblender.garment = root
    bpy.context.scene.designblender.body = None
    bpy.context.scene.designblender_placement.show_guides = False
    state.selection.clear()
    state.selection.add(piece.id)
    cloth = shape_object.sync(root, g)
    for other in bpy.context.scene.objects:
        other.hide_set(other not in {root, cloth})
    return root, piece.id


def _shape():
    return shape_object.read(shape_object.find(state.root(bpy.context)))


def test_resize_moved_parented_place_drag_fields_reset(ui):
    root, pid = _scene()
    g = store.load(root)
    g.pieces[0].placement = None
    store.save(root, g)
    parent = bpy.data.objects.new('Placement parent', None)
    bpy.context.collection.objects.link(parent)
    parent.matrix_world = Matrix.Translation((.35, .1, .4)) @ Matrix.Rotation(.35, 4, 'Z')
    root.parent = parent
    root.location = (.2, -.1, .5)
    root.rotation_euler = (.1, .2, .4)
    bpy.context.view_layer.update()
    yield from _setup_3d_view(ui, target=(.5, .1, .9), distance=1.9)
    with ui.context():
        assert bpy.ops.designblender.place_free() == {'FINISHED'}
    settings = bpy.context.scene.designblender_placement
    settings.location = (0, 0, 0)
    settings.rotation = (math.pi / 2, 0, 0)
    with ui.context():
        bpy.ops.ed.undo_push(message='Placed after moving')
        bpy.ops.wm.tool_set_by_id(name='designblender.place_piece_tool')
    yield
    g = store.load(root)
    center = shape_object.placed_positions(root, g, g.piece(pid), np.zeros((1, 2)))[0]
    start = _screen_of(ui, center)
    before = _shape().positions
    yield from _drag_pixels(ui, start, (start[0] + 65, start[1] + 35))
    g = store.load(root)
    assert np.linalg.norm(g.piece(pid).placement.location) > .05
    np.testing.assert_allclose(settings.location, g.piece(pid).placement.location, atol=1e-7)
    expected = shape_object.placed_positions(root, g, g.piece(pid), _shape().rest)
    np.testing.assert_allclose(_shape().positions, expected, atol=2e-7)
    saved = _shape().positions
    with ui.context():
        bpy.ops.ed.undo()
    yield
    np.testing.assert_allclose(_shape().positions, before, atol=2e-7)
    with ui.context():
        bpy.ops.ed.redo()
    yield
    np.testing.assert_allclose(_shape().positions, saved, atol=2e-7)
    root = state.root(bpy.context)
    g = store.load(root)
    center = shape_object.placed_positions(root, g, g.piece(pid), np.zeros((1, 2)))[0]
    start = _screen_of(ui, center)
    old_rotation = tuple(settings.rotation)
    yield from _drag_pixels(ui, start, (start[0] + 30, start[1]), shift=True)
    assert np.linalg.norm(np.array(settings.rotation) - old_rotation) > .1
    saved = _shape().positions
    obj = shape_object.find(root)
    shape_object.move(obj, saved + (.15, 0, .1))
    with ui.context():
        assert bpy.ops.designblender.reset_placement() == {'FINISHED'}
    np.testing.assert_allclose(_shape().positions, saved, atol=3e-7)
    ui.screenshot('resize_free_placement')


def test_resize_apply_30_and_300_percent_simulate_and_undo(ui):
    yield from _setup_3d_view(ui, target=(0, 0, .9), distance=2.2)
    settings = bpy.context.scene.designblender_simulation
    old = settings.gravity, settings.floor, settings.stop_when_settled
    try:
        for factor in (.3, 3):
            root, pid = _scene()
            settings = bpy.context.scene.designblender_simulation
            settings.gravity = True
            settings.floor = True
            settings.stop_when_settled = False
            # Keep the cloth in the view while changing its size around its origin.
            root.location.z = .9 * (1 - factor)
            root.scale = (factor,) * 3
            bpy.context.view_layer.update()
            before = _shape()
            with ui.context():
                bpy.ops.ed.undo_push(message='Changed garment size')
            for _ in range(6):
                yield
            ui.screenshot(f'resize_{int(factor * 100)}_before_apply')
            with ui.context():
                assert bpy.ops.designblender.apply_size('EXEC_DEFAULT', True) == {'FINISHED'}
            yield
            np.testing.assert_allclose(root.scale, 1)
            np.testing.assert_allclose(_shape().positions, before.positions, atol=2e-7)
            np.testing.assert_allclose(_shape().rest, before.rest * factor, atol=5e-8)
            with ui.context():
                bpy.ops.ed.undo()
            yield
            root = state.root(bpy.context)
            np.testing.assert_allclose(root.scale, factor)
            np.testing.assert_allclose(_shape().rest, before.rest, atol=1e-8)
            with ui.context():
                bpy.ops.ed.redo()
            yield
            root = state.root(bpy.context)
            np.testing.assert_allclose(root.scale, 1)
            start = _shape().positions
            with ui.context():
                assert bpy.ops.designblender.simulate('INVOKE_DEFAULT') == {'RUNNING_MODAL'}
            yield from until(lambda: simulate._runner and simulate._runner.steps >= 5, 'resized cloth simulation', 300)
            yield
            with ui.context():
                bpy.ops.designblender.stop_simulation()
            yield from until(lambda: not simulate.running(), 'resized cloth stopping', 300)
            assert np.isfinite(_shape().positions).all()
            assert np.max(np.abs(_shape().positions - start)) > 1e-5
            cloth = shape_object.find(root)
            for other in bpy.context.scene.objects:
                other.hide_set(other not in {root, cloth})
            yield
            ui.screenshot(f'resize_{int(factor * 100)}_simulated')
    finally:
        if simulate.running():
            simulate._stop()
        settings = bpy.context.scene.designblender_simulation
        settings.gravity, settings.floor, settings.stop_when_settled = old


def test_resize_zero_scale_simulate_has_plain_message(ui):
    root, _ = _scene()
    yield from _setup_3d_view(ui)
    root.scale = (0, 0, 0)
    bpy.context.view_layer.update()
    settings = bpy.context.scene.designblender_simulation
    old = settings.gravity
    settings.gravity = False
    try:
        with ui.context():
            try:
                result = bpy.ops.designblender.simulate('INVOKE_DEFAULT')
                assert result == {'CANCELLED'}
            except RuntimeError as error:
                assert 'zero or invalid scale' in str(error), str(error)
        assert not simulate.running()
        ui.screenshot('resize_zero_scale')
    finally:
        settings.gravity = old


def test_resize_simulate_bakes_size_and_undoes_drape_together(ui):
    root, _ = _scene()
    yield from _setup_3d_view(ui)
    settings = bpy.context.scene.designblender_simulation
    settings.gravity = False
    settings.stop_when_settled = False
    root.scale = (.3,) * 3
    bpy.context.view_layer.update()
    before, text = _shape(), root[store.PROPERTY]
    with ui.context():
        bpy.ops.ed.undo_push(message='Scaled garment')
        assert bpy.ops.designblender.simulate('INVOKE_DEFAULT') == {'RUNNING_MODAL'}
    yield from until(lambda: simulate._runner and simulate._runner.steps >= 5, 'scaled simulation')
    with ui.context():
        bpy.ops.designblender.stop_simulation()
    yield from until(lambda: not simulate.running(), 'scaled simulation stopping')
    np.testing.assert_allclose(state.root(bpy.context).scale, 1)
    np.testing.assert_allclose(_shape().rest, before.rest * .3, atol=1e-8)
    assert 'Pattern resized to 30%' in simulate._message, simulate._message
    with ui.context():
        bpy.ops.ed.undo()
    yield
    root = state.root(bpy.context)
    assert root[store.PROPERTY] == text
    np.testing.assert_allclose(root.scale, .3)
    np.testing.assert_allclose(_shape().positions, before.positions, atol=1e-7)
    np.testing.assert_array_equal(_shape().rest, before.rest)
    bpy.context.scene.designblender_simulation.gravity = True
    bpy.context.scene.designblender_simulation.stop_when_settled = True


def test_resize_zero_during_simulation_stops_without_traceback(ui):
    root, _ = _scene()
    yield from _setup_3d_view(ui)
    settings = bpy.context.scene.designblender_simulation
    old = settings.gravity, settings.stop_when_settled
    settings.gravity = False
    settings.stop_when_settled = False
    try:
        with ui.context():
            assert bpy.ops.designblender.simulate('INVOKE_DEFAULT') == {'RUNNING_MODAL'}
        yield from until(lambda: simulate._runner and simulate._runner.steps >= 3, 'simulation before zero scale', 300)
        root.scale = (0, 0, 0)
        bpy.context.view_layer.update()
        yield from until(lambda: not simulate.running(), 'stopping at zero scale', 300)
    finally:
        if simulate.running():
            simulate._stop()
        settings = bpy.context.scene.designblender_simulation
        settings.gravity, settings.stop_when_settled = old
