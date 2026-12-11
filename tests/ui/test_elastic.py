# SPDX-License-Identifier: Apache-2.0
import bpy

from designblender.blender import state, store
from test_attachment_tools import click_pixel
from test_fabric_panels import _drag_slider, _find_slider, _open_sidebar
from test_shape_tools import undo_redo


def test_elastic_piece_treatments_fields_remove_and_undo(ui):
    g = ui.create(((-.2, -.15), (.2, .15)))
    p = g.pieces[0]
    state.selection.update((p.id, p.outline[0].id))
    sidebar = yield from _open_sidebar(ui)
    sidebar.active_panel_category = 'Cloth'
    yield
    yield
    top = sidebar.y + sidebar.height
    ui.screenshot('elastic_before')
    before = state.root(bpy.context)[store.PROPERTY]
    yield from click_pixel(ui, sidebar.x + 30, top - 44)
    assert len(ui.garment().elastics) == 1, 'Elastic checkbox did not add elastic'
    assert ui.garment().elastics[0].relaxed == 80
    yield from undo_redo(ui, before)
    for field in ('relaxed', 'strength', 'shrink_warp', 'shrink_weft'):
        read = lambda: getattr(bpy.context.scene.designblender_treatments, field)
        before = state.root(bpy.context)[store.PROPERTY]
        pos = yield from _find_slider(ui, sidebar, read, top - 58, top - 190, dx=40)
        assert pos is not None, 'Missing treatment field ' + field
        assert state.root(bpy.context)[store.PROPERTY] == before, 'Escape changed ' + field
        original = read()
        yield from _drag_slider(ui, *pos, dx=40)
        assert read() != original, 'Dragging did not change ' + field
        yield from undo_redo(ui, before)
        committed = state.root(bpy.context)[store.PROPERTY]
        yield from _drag_slider(ui, *pos, dx=40, cancel=True)
        assert state.root(bpy.context)[store.PROPERTY] == committed
    ui.screenshot('elastic_and_shrinkage')
    # The interfacing checkbox follows two shrinkage fields.
    before = state.root(bpy.context)[store.PROPERTY]
    yield from click_pixel(ui, sidebar.x + 30, top - 194)
    assert ui.garment().pieces[0].interfacing is not None
    yield from undo_redo(ui, before)
    for field in ('stretch', 'bending'):
        read = lambda: getattr(bpy.context.scene.designblender_treatments, field)
        before = state.root(bpy.context)[store.PROPERTY]
        pos = yield from _find_slider(ui, sidebar, read, top - 205, top - 270, dx=40)
        assert pos is not None, 'Missing interfacing field ' + field
        yield from _drag_slider(ui, *pos, dx=40)
        yield from undo_redo(ui, before)
    ui.screenshot('elastic_interfacing')
    before = state.root(bpy.context)[store.PROPERTY]
    yield from click_pixel(ui, sidebar.x + 30, top - 44)
    assert not ui.garment().elastics
    yield from undo_redo(ui, before)
    sidebar.active_panel_category = 'Pattern'
    ui.area.spaces.active.show_region_ui = False
