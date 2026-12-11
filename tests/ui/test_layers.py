# SPDX-License-Identifier: Apache-2.0
import bpy
import numpy as np

from designblender.blender import shape_object, simulate, state, store
from designblender.blender.delaunay import cdt
from designblender.core import checks, meshing, pins
from test_fabric_panels import _drag_slider, _find_slider, _open_sidebar
from test_shape_tools import undo_redo
from test_simulate import start, until


def test_layer_and_pressure_fields_cancel_undo_redo_and_save(ui):
    g = ui.create(((-.2, -.15), (.2, .15)))
    state.selection.add(g.pieces[0].id)
    sidebar = yield from _open_sidebar(ui)
    sidebar.active_panel_category = 'Cloth'
    yield
    yield
    top = sidebar.y + sidebar.height
    for field in ('layer', 'pressure'):
        read = lambda: getattr(bpy.context.scene.designblender_treatments, field)
        before = state.root(bpy.context)[store.PROPERTY]
        pos = yield from _find_slider(ui, sidebar, read, top - 110, top - 180, dx=80)
        assert pos is not None, 'Missing ' + field + ' field'
        assert state.root(bpy.context)[store.PROPERTY] == before, 'Escape changed ' + field
        original = read()
        yield from _drag_slider(ui, *pos, dx=80)
        assert read() != original, 'Dragging did not change ' + field
        yield from undo_redo(ui, before)
        assert getattr(ui.garment().pieces[0], field) == read()
        committed = state.root(bpy.context)[store.PROPERTY]
        yield from _drag_slider(ui, *pos, dx=80, cancel=True)
        assert state.root(bpy.context)[store.PROPERTY] == committed
    ui.screenshot('layer_and_pressure')
    sidebar.active_panel_category = 'Pattern'
    ui.area.spaces.active.show_region_ui = False


def test_pressure_drape_stops_and_undoes_with_its_piece_settings(ui):
    g = ui.create(((0, 0), (.12, .08)))
    p = g.pieces[0]
    p.layer, p.pressure = 2, 30
    for point in ((-.055, -.035), (.055, -.035), (.055, .035), (-.055, .035)):
        pins.add(g, p.id, point, radius=.015)
    root = state.root(bpy.context)
    store.save(root, g)
    mesh = meshing.build(g, cdt)
    before = np.column_stack((mesh.rest, np.ones(len(mesh.rest))))
    shape_object.show(root, mesh, before)
    settings = bpy.context.scene.designblender_simulation
    previous = settings.gravity, settings.floor, settings.stop_when_settled
    body = bpy.context.scene.designblender.body
    body_name = body.name if body else None
    bpy.context.scene.designblender.body = None
    settings.gravity, settings.floor, settings.stop_when_settled = False, False, False
    with ui.context():
        bpy.ops.ed.undo_push(message='Before pressure')
    start(ui)
    runner = simulate._runner
    yield from until(lambda: runner.steps >= 240 or runner.state == 'failed', 'inflation')
    assert runner.state != 'failed', runner.error
    with ui.context():
        bpy.ops.designblender.stop_simulation()
    yield from until(lambda: not simulate.running(), 'stopping inflation')

    def positions():
        return shape_object.read(shape_object.find(state.root(bpy.context))).positions

    after = positions()
    assert np.max(after[:, 2]-1) > .002, 'Pressure did not inflate the pinned piece'
    assert np.mean(after[:, 2]-1) > .0005
    assert checks.check_cloth_crossings(after, mesh.triangles).count == 0
    with ui.context():
        bpy.ops.ed.undo()
    yield
    np.testing.assert_allclose(positions(), before, atol=1e-6)
    assert (ui.garment().pieces[0].layer, ui.garment().pieces[0].pressure) == (2, 30)
    with ui.context():
        bpy.ops.ed.redo()
    yield
    np.testing.assert_allclose(positions(), after, atol=1e-6)
    settings = bpy.context.scene.designblender_simulation
    settings.gravity, settings.floor, settings.stop_when_settled = previous
    bpy.context.scene.designblender.body = bpy.data.objects.get(body_name) if body_name else None
