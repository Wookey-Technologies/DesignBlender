# SPDX-License-Identifier: Apache-2.0
"""Use the real Details controls, including cancel and undo."""
import bpy

from designblender.blender import state, store
from panel_helpers import click_property, find_property
from test_fabric_panels import _drag_slider, _open_sidebar
from test_shape_tools import undo_redo


def test_puckering_slider_commit_cancel_and_undo(ui):
    g = ui.create(((-.2, -.15), (.2, .2)))
    with ui.context():
        bpy.ops.designblender.frame_pattern(everything=True)
        bpy.ops.view2d.zoom_out()
    state.selection.add(g.pieces[0].outline[0].id)
    sidebar = yield from _open_sidebar(ui, 'Details')
    before = state.root(bpy.context)[store.PROPERTY]
    yield from click_property(ui, sidebar, 'designblender_pucker.enabled')
    assert ui.garment().pieces[0].outline[0].pucker
    yield from undo_redo(ui, before)
    ui.screenshot('puckering')
    before = state.root(bpy.context)[store.PROPERTY]
    position = yield from find_property(ui, sidebar, 'designblender_pucker.strength')
    yield from _drag_slider(ui, *position, dx=40, cancel=True)
    assert state.root(bpy.context)[store.PROPERTY] == before
    ui.at = position
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    ui.send('LEFTMOUSE', 'PRESS')
    yield
    for delta in (20, 40):
        ui.at = position[0] + delta, position[1]
        ui.send('MOUSEMOVE', 'NOTHING')
        yield
        assert state.root(bpy.context)[store.PROPERTY] == before
    ui.send('LEFTMOUSE', 'RELEASE')
    yield
    assert ui.garment().pieces[0].outline[0].pucker.strength != .5
    yield from undo_redo(ui, before)
    before = state.root(bpy.context)[store.PROPERTY]
    position = yield from find_property(ui, sidebar, 'designblender_pucker.width')
    yield from _drag_slider(ui, *position, dx=40)
    assert ui.garment().pieces[0].outline[0].pucker.width != .018
    yield from undo_redo(ui, before)
