# SPDX-License-Identifier: Apache-2.0
import bpy
import numpy as np
from types import SimpleNamespace
from unittest.mock import patch

import designblender
from designblender import solver
from designblender.blender import drape_record, hold_record, pattern_editor, shape_object, simulate, state, store
from designblender.blender.delaunay import cdt
from designblender.core import meshing
from held_bands import skirt
from test_resize import _scene, _shape
from test_placement_tools import _setup_3d_view
from test_simulate import until
from panel_helpers import find_property, path_at, property_bounds, sidebar_width


def test_fit_panel_bounds_stay_fixed_through_feedback_and_narrow_width(ui):
    _scene()
    yield from _setup_3d_view(ui)
    sidebar = next(r for r in ui.area.regions if r.type == 'UI')
    ui.at = sidebar.x + 80, sidebar.y + 80
    for _ in range(40):
        ui.send('WHEELUPMOUSE', 'PRESS')
        yield
    panel = simulate.DESIGNBLENDER_PT_simulate
    original = panel.draw
    runner = SimpleNamespace(state='starting', steps=12, step_ms=6.7, shown_scale=1., fit_target=1., tight=False, rest_scale=1.)
    operator = SimpleNamespace(size=.75, frozen=False, members=[])
    shown, message, items = None, '', []

    def draw(self, context):
        with patch.object(simulate, '_runner', shown), patch.object(simulate, '_operator', operator), patch.object(simulate, 'summary', return_value=message):
            original(self, context)
            items[:] = self.layout.introspect()

    panel.draw = draw
    try:
        for width in (sidebar.width, 190):
            if width == 190:
                yield from sidebar_width(ui, sidebar, width)
                assert 160 <= sidebar.width < 240, sidebar.width
            reference = {}
            for phase in ('stopped', 'preparing', 'sewing', 'running', 'fitting', 'tight', 'hanging', 'stopped_message'):
                shown = None if phase.startswith('stopped') else runner
                runner.state = 'starting' if phase == 'preparing' else 'running'
                runner.hanging = phase == 'hanging'
                runner.sewing = phase == 'sewing'
                runner.fit_target = .95 if phase in ('fitting', 'tight') else 1.
                runner.tight = phase == 'tight'
                operator.frozen = phase == 'tight'
                message = 'Pattern fitted to 95%. Stopped with open seams. Check the garment before finishing.' if phase == 'stopped_message' else ''
                state.redraw(bpy.context)
                yield
                yield
                bounds = {}
                for field in ('simulate()', 'designblender_fit', 'gravity', 'floor'):
                    # Blender's Copy Data Path cannot inspect a disabled Fit field.
                    # Its row remains between the action and Gravity in stopped states.
                    if field == 'designblender_fit' and shown is None:
                        continue
                    bounds[field] = yield from property_bounds(ui, sidebar, field)
                    reference.setdefault(field, bounds[field])
                    assert bounds[field] == reference[field], (width, phase, reference, bounds)
                if shown is not None:
                    left, right, bottom, top = bounds['designblender_fit']
                    assert right - left > sidebar.width - 80, bounds
                    assert bottom > sidebar.y and top < sidebar.y + sidebar.height
                def strings(nodes):
                    for item in nodes:
                        yield item.get('draw_string', '')
                        yield from strings(item.get('items', []))
                assert any('Fit' in value and '%' in value for value in strings(items)), items
                if runner.hanging:
                    assert 'Letting the fabric hang' in ' '.join(filter(None, strings(items))), items
                ui.screenshot(f'fit_panel_{width}_{phase}')
            print('Stable Fit/Stop/Gravity/Floor bounds:', width, reference)
    finally:
        panel.draw = original
        yield from sidebar_width(ui, sidebar, 275)


def test_drape_header_starts_and_stops_with_sidebar_scrolled(ui):
    _scene()
    yield from _setup_3d_view(ui)
    with ui.context():
        bpy.ops.screen.area_split(direction='VERTICAL', factor=.5)
    yield
    other = next(a for a in ui.window.screen.areas if a.type == 'VIEW_3D' and a != ui.area)
    other.ui_type = pattern_editor.TREE_TYPE
    yield
    assert 450 <= ui.area.width <= 700, ui.area.width
    sidebar = next(r for r in ui.area.regions if r.type == 'UI')
    header = next(r for r in ui.area.regions if r.type == 'HEADER')
    settings = bpy.context.scene.designblender_simulation
    settings.gravity, settings.stop_when_settled = False, False
    ui.at = sidebar.x + 80, sidebar.y + 80
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    for _ in range(40):
        ui.send('WHEELDOWNMOUSE', 'PRESS')
        yield

    def click_header(command):
        for x in range(header.x + header.width - 20, header.x, -16):
            path = yield from path_at(ui, header, x, header.y + header.height // 2)
            if 'designblender.' + command + '(' in path:
                yield from ui.key('LEFTMOUSE')
                return
        raise AssertionError('Missing header action: ' + command)

    yield from click_header('simulate')
    assert simulate.running()
    ui.screenshot('split_header_stop_sidebar_scrolled')
    yield from click_header('stop_simulation')
    yield from until(lambda: not simulate.running(), 'header stopping the run')
    ui.screenshot('split_header_simulate_sidebar_scrolled')
    settings.gravity, settings.stop_when_settled = True, True
    with ui.context():
        bpy.ops.screen.area_join(source_xy=(other.x + other.width // 2, other.y + other.height // 2),
                                 target_xy=(ui.area.x + ui.area.width // 2, ui.area.y + ui.area.height // 2))
    yield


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
    sidebar = next(r for r in ui.area.regions if r.type == 'UI')
    ui.at = sidebar.x + 80, sidebar.y + 80
    for _ in range(40):
        ui.send('WHEELUPMOUSE', 'PRESS')
        yield
    ui.at = yield from find_property(ui, sidebar, 'designblender_fit')
    ui.screenshot('fit_control')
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
