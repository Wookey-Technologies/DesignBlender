# SPDX-License-Identifier: Apache-2.0
import bpy
import numpy as np

import designblender
from designblender import solver
from designblender.blender import drape_record, hold_record, shape_object, simulate, state, store
from designblender.blender.delaunay import cdt
from designblender.core import meshing
from held_bands import skirt
from test_resize import _scene, _shape
from test_placement_tools import _setup_3d_view
from test_simulate import until


def test_fit_stop_escape_failure_cancel_and_settle_keep_size_with_one_undo(ui):
    yield from _setup_3d_view(ui, target=(0, 0, .9), distance=2)
    for ending in ('stop', 'escape', 'failure', 'cancel', 'unregister', 'settle', 'body', 'document', 'edit', 'zero'):
        root, _ = _scene()
        settings = bpy.context.scene.designblender_simulation
        settings.gravity, settings.stop_when_settled = False, False
        before, text = _shape(), root[store.PROPERTY]
        with ui.context():
            bpy.ops.ed.undo_push(message='Before Fit')
            assert bpy.ops.designblender.simulate('INVOKE_DEFAULT') == {'RUNNING_MODAL'}
        runner = simulate._runner
        yield from until(lambda: runner.state == 'settled', 'cloth settling before Fit')
        assert bpy.context.window_manager.designblender_fit == 100
        bpy.context.window_manager.designblender_fit = 80
        assert runner.state == 'running', 'Fit did not wake settled cloth'
        yield from until(lambda: runner.rest_scale == .8, 'fitting the cloth')
        yield
        if ending == 'stop':
            with ui.context():
                bpy.ops.designblender.stop_simulation()
        elif ending == 'escape':
            ui.at = (ui.region.x + 20, ui.region.y + 20)
            yield from ui.key('ESC')
        elif ending == 'failure':
            runner.stop()
            runner.error, runner.state = 'Fit test failure', 'failed'
        elif ending == 'cancel':
            simulate._operator.cancel(bpy.context)
        elif ending == 'unregister':
            designblender.unregister()
            designblender.register()
        elif ending == 'body':
            bpy.ops.mesh.primitive_cube_add(size=.1, location=(3, 0, 0))
            bpy.context.scene.designblender.body = bpy.context.object
        elif ending == 'document':
            garment = store.load(root)
            garment.name = 'Changed while fitting'
            store.save(root, garment)
        elif ending == 'edit':
            obj = shape_object.find(root)
            bpy.context.view_layer.objects.active = obj
            obj.select_set(True)
            with ui.context():
                bpy.ops.object.mode_set(mode='EDIT')
        elif ending == 'zero':
            root.scale = (0, 0, 0)
            bpy.context.view_layer.update()
        else:
            settings.stop_when_settled = True
        yield from until(lambda: not simulate.running(), ending + ' after Fit')
        root = state.root(bpy.context)
        after, fitted = _shape(), root[store.PROPERTY]
        assert bpy.context.window_manager.designblender_fit == 100
        np.testing.assert_allclose(after.rest, before.rest * .8, atol=1e-8)
        assert 'Pattern fitted to 80%' in simulate._message, simulate._message
        assert np.linalg.norm(np.ptp(after.positions, axis=0)) < np.linalg.norm(np.ptp(before.positions, axis=0))
        if ending == 'edit':
            with ui.context():
                bpy.ops.object.mode_set(mode='OBJECT')
        yield
        with ui.context():
            bpy.ops.ed.undo()
        yield
        assert state.root(bpy.context)[store.PROPERTY] == text, ending + ' needs more than one undo'
        np.testing.assert_array_equal(_shape().rest, before.rest)
        np.testing.assert_allclose(_shape().positions, before.positions, atol=1e-7)
        assert bpy.context.window_manager.designblender_fit == 100
        with ui.context():
            bpy.ops.ed.redo()
        yield
        assert state.root(bpy.context)[store.PROPERTY] == fitted
        np.testing.assert_array_equal(_shape().rest, after.rest)
        if bpy.context.mode != 'OBJECT':
            with ui.context():
                bpy.ops.object.mode_set(mode='OBJECT')
    bpy.context.scene.designblender_simulation.gravity = True
    bpy.context.scene.designblender_simulation.stop_when_settled = True
    # Dismiss the deliberate failure and invalid-scale reports before the next tool.
    yield from ui.key('ESC')
    yield from ui.key('ESC')


def test_fit_keeps_drape_and_band_frames_valid_for_restart(ui):
    g, mesh, data, body = skirt(distance=.04)
    root = store.create(bpy.context, g)
    bpy.context.scene.designblender.garment = root
    shape_object.show(root, mesh, data.positions)
    body_mesh = bpy.data.meshes.new('Fit body')
    body_mesh.from_pydata(body.positions.tolist(), [], body.triangles.tolist())
    target = bpy.data.objects.new('Fit body', body_mesh)
    bpy.context.collection.objects.link(target)
    bpy.context.scene.designblender.body = target
    settings = bpy.context.scene.designblender_simulation
    settings.gravity, settings.stop_when_settled = False, False
    yield from _setup_3d_view(ui, target=(0, 0, .9), distance=2)
    with ui.context():
        bpy.ops.ed.undo_push(message='Skirt before Fit')
        bpy.ops.designblender.simulate('INVOKE_DEFAULT')
    runner = simulate._runner
    bpy.context.window_manager.designblender_fit = 103
    yield from until(lambda: runner.rest_scale == 1.03, 'fitted band')
    yield
    frames = [(h.reference.copy(), h.across.copy()) for h in simulate._operator.data.holds]
    with ui.context():
        bpy.ops.designblender.stop_simulation()
    yield from until(lambda: not simulate.running(), 'storing fitted band')
    root = state.root(bpy.context)
    obj = shape_object.find(root)
    record = drape_record.read(obj.data)
    assert record is not None and record['kind'] == 'custom'
    garment = store.load(root)
    sized = meshing.build(garment, cdt)
    positions = shape_object.read(obj).positions
    fresh, _ = solver.cloth_input(garment, sized, positions)
    hold_record.read(obj, hold_record.key(garment, sized, body), fresh)
    for hold, (reference, across) in zip(fresh.holds, frames):
        np.testing.assert_array_equal(hold.reference, reference)
        np.testing.assert_array_equal(hold.across, across)
    with ui.context():
        bpy.ops.designblender.simulate('INVOKE_DEFAULT')
    assert simulate._runner.fit_target == 1
    for hold, (reference, across) in zip(simulate._operator.data.holds, frames):
        np.testing.assert_array_equal(hold.reference, reference)
    with ui.context():
        bpy.ops.designblender.stop_simulation()
    yield from until(lambda: not simulate.running(), 'restart stopping')
    settings.gravity, settings.stop_when_settled = True, True


def test_fit_slider_typing_and_drag_use_the_simulation_panel(ui):
    root, _ = _scene()
    yield from _setup_3d_view(ui)
    settings = bpy.context.scene.designblender_simulation
    settings.gravity, settings.stop_when_settled = False, False
    before, text = _shape(), root[store.PROPERTY]
    with ui.context():
        bpy.ops.ed.undo_push(message='Before Fit control')
        bpy.ops.designblender.simulate('INVOKE_DEFAULT')
    runner = simulate._runner
    yield from until(lambda: runner.state == 'settled', 'ready for Fit control')
    ui.at = (ui.region.x + 300, ui.region.y + 400)
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    with ui.context():
        bpy.ops.wm.call_panel(name='DESIGNBLENDER_PT_simulate', keep_open=True)
    yield
    yield
    ui.screenshot('fit_control')
    ui.at = (ui.at[0] + 80, ui.at[1])
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    yield from ui.key('LEFTMOUSE')
    yield from ui.key('LEFTMOUSE')
    yield from ui.key('A', ctrl=True)
    yield from ui.type('80')
    yield from ui.key('RET')
    assert runner.fit_target == .8, 'Typing in the Fit control did not reach the solver'
    ui.screenshot('fit_typed')
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    ui.send('LEFTMOUSE', 'PRESS')
    yield
    ui.at = (ui.at[0] - 12, ui.at[1])
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    ui.at = (ui.at[0] - 13, ui.at[1])
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    ui.send('LEFTMOUSE', 'RELEASE')
    yield
    ui.screenshot('fit_dragged')
    assert runner.fit_target != .8, 'Dragging Fit did not change the size'
    yield from ui.key('ESC')
    with ui.context():
        bpy.ops.designblender.stop_simulation()
    yield from until(lambda: not simulate.running(), 'Fit control stopping')
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert state.root(bpy.context)[store.PROPERTY] == text, 'Fit control added an undo step'
    np.testing.assert_array_equal(_shape().rest, before.rest)
    np.testing.assert_allclose(_shape().positions, before.positions, atol=1e-7)
    settings = bpy.context.scene.designblender_simulation
    settings.gravity, settings.stop_when_settled = True, True
