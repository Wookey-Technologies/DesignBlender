# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import tempfile

import bpy

from designblender.blender import pattern_editor, state, store
from designblender.core import fabrics, mirroring
from panel_helpers import find_property
from small_details import pattern
from stitch_samples import tank
from test_attachment_tools import click_pixel
from test_fabric_panels import _drag_slider, _open_sidebar
from test_shape_tools import undo_redo


def _scroll_bottom(ui, sidebar):
    ui.at = sidebar.x + 80, sidebar.y + 80
    for _ in range(35):
        ui.send('WHEELDOWNMOUSE', 'PRESS')
        yield
    yield


def test_seam_allowance_sliders_mixed_units_reset_undo_redo_reload(ui):
    ui.create(((-.25, -.15), (-.05, .15)), ((.05, -.15), (.25, .15)))
    root = state.root(bpy.context); g = store.load(root)
    a, b = g.pieces
    a.seam_allowance = .0123456789123; b.seam_allowance = .02
    a.outline[0].seam_allowance = 0
    for _ in range(4):
        fabrics.add_fabric(g)
    store.save(root, g, undo_message='Ready allowance fields')
    state.selection.update([a.id, b.id, a.outline[0].id, a.outline[1].id])
    bpy.context.scene.designblender.unit = 'MM'
    sidebar = yield from _open_sidebar(ui)
    yield from _scroll_bottom(ui, sidebar)
    ui.screenshot('allowance_panel_closed')
    # Only Attachment follows Seam Allowance for this selection.
    yield from click_pixel(ui, sidebar.x + 25, sidebar.y + 42)
    yield from _scroll_bottom(ui, sidebar)
    ui.screenshot('allowance_panel_mixed_mm')
    for field in ('piece', 'edge'):
        read = lambda: getattr(bpy.context.scene.designblender_allowance, field)
        pos = yield from find_property(ui, sidebar, 'designblender_allowance.' + field)
        before = state.root(bpy.context)[store.PROPERTY]
        original = read()
        yield from _drag_slider(ui, *pos, dx=40)
        assert read() != original
        yield from undo_redo(ui, before)
        # Return to the mixed selection, including its unset and explicit-zero edges.
        with ui.context():
            bpy.ops.ed.undo()
        yield
        assert state.root(bpy.context)[store.PROPERTY] == before
        yield from _drag_slider(ui, *pos, dx=40, cancel=True)
        assert state.root(bpy.context)[store.PROPERTY] == before
    for unit, factor in [('CM', .01), ('IN', .0254)]:
        bpy.context.scene.designblender.unit = unit
        yield
        shown = bpy.context.scene.designblender_allowance.piece
        assert abs(shown * factor - a.seam_allowance) < 1e-8
        ui.screenshot('allowance_panel_mixed_' + unit.lower())
    before = state.root(bpy.context)[store.PROPERTY]
    _, y = yield from find_property(ui, sidebar, 'designblender_allowance.edge')
    yield from click_pixel(ui, sidebar.x + sidebar.width - 53, y)
    assert all(e.seam_allowance is None for e in ui.garment().pieces[0].outline[:2])
    yield from undo_redo(ui, before)
    # Close the panel while the selection still exists. Loading clears it.
    yield from _scroll_bottom(ui, sidebar)
    _, y = yield from find_property(ui, sidebar, 'designblender_allowance.piece')
    yield from click_pixel(ui, sidebar.x + 25, y + 25)
    with tempfile.TemporaryDirectory(dir='.') as folder:
        path = str(Path(folder, 'allowances.blend').resolve())
        before = state.root(bpy.context)[store.PROPERTY]
        with ui.context():
            bpy.ops.wm.save_as_mainfile(filepath=path, check_existing=False)
            bpy.ops.wm.open_mainfile(filepath=path, load_ui=False)
        yield
        assert state.root(bpy.context)[store.PROPERTY] == before
    ui.at = sidebar.x + 80, sidebar.y + 80
    for _ in range(35):
        ui.send('WHEELUPMOUSE', 'PRESS')
        yield
    ui.area.spaces.active.show_region_ui = False
    bpy.context.scene.designblender.unit = 'CM'


def test_seam_allowance_tank_mixed_mirrored_and_refusal_screenshots(ui):
    g = tank(); p = g.pieces[0]
    p.seam_allowance = .01
    p.outline[0].seam_allowance = .025
    p.outline[1].seam_allowance = 0
    p.outline[2].seam_allowance = .007
    p.outline[3].seam_allowance = .012
    root = store.create(bpy.context, g)
    bpy.context.scene.designblender.garment = root
    with ui.context():
        bpy.ops.designblender.frame_pattern(everything=True)
    yield
    assert not pattern_editor.build(g, set(), None).allowance_messages
    ui.screenshot('allowance_tank_mixed')
    other = mirroring.mirror_copy(g, [p.id])[0]
    store.save(root, g)
    with ui.context():
        bpy.ops.designblender.frame_pattern(everything=True)
    yield
    assert not pattern_editor.build(g, set(), None).allowance_messages
    ui.screenshot('allowance_tank_mixed_mirrored')
    bad = pattern('step', .01); bad.pieces[0].seam_allowance = .02
    for _ in range(4):
        fabrics.add_fabric(bad)
    root = store.create(bpy.context, bad)
    bpy.context.scene.designblender.garment = root
    state.selection.clear(); state.selection.add(bad.pieces[0].id)
    sidebar = yield from _open_sidebar(ui)
    yield from _scroll_bottom(ui, sidebar)
    # Sizes and Reference Pictures separate Mirror from Seam Allowance.
    _, y = yield from find_property(ui, sidebar, 'designblender_mirror.symmetry')
    yield from click_pixel(ui, sidebar.x + 25, y - 95)
    yield from _scroll_bottom(ui, sidebar)
    yield from find_property(ui, sidebar, 'designblender_allowance.piece')
    with ui.context():
        bpy.ops.designblender.frame_pattern(everything=True)
    yield
    message = pattern_editor.build(bad, set(), None).allowance_messages[bad.pieces[0].id]
    assert 'edge-' in message and 'seam allowance is too large' in message
    ui.screenshot('allowance_refusal_panel')
    ui.at = sidebar.x + 80, sidebar.y + 80
    for _ in range(35):
        ui.send('WHEELUPMOUSE', 'PRESS')
        yield
    ui.area.spaces.active.show_region_ui = False
