# SPDX-License-Identifier: Apache-2.0
import math
from pathlib import Path
import tempfile
from unittest import mock

import bpy
import numpy as np
from mathutils import Euler, Vector

from designblender.blender import button_mesh, button_tools, finished_mesh, pattern_editor, shape_object, state, store, surface_parts
from designblender.blender.delaunay import cdt
from designblender.core import buttons, document as doc, editing, fabrics, meshing
from button_samples import shirt, drape_front
from run_blender_tests import solver_threads
from panel_helpers import find_property
from test_attachment_tools import click_pixel
from test_fabric_panels import _drag_slider, _find_slider, _open_sidebar
from test_stitches import _scroll



def text():
    return state.root(bpy.context)[store.PROPERTY]


def test_buttons_place_select_move_box_duplicate_rotate_undo(ui):
    ui.create(((-.25, -.2), (-.02, .2)), ((.02, -.2), (.25, .2)))
    ui.tool('add_button')
    yield
    before = text()
    yield from ui.click((-.12, -.08))
    first = ui.garment().pieces[0].buttons[0].id
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert text() == before
    with ui.context():
        bpy.ops.ed.redo()
    yield
    assert ui.garment().pieces[0].buttons[0].id == first
    yield from ui.click((-.12, .08))
    ui.tool('add_buttonhole')
    yield
    yield from ui.click((.12, -.08))
    yield from ui.click((.12, .08))
    ui.tool('buttons')
    yield
    yield from ui.click((-.12, -.08))
    assert state.selection == {first}
    before = text()
    yield from ui.drag((-.12, -.08), (-.1, -.06), ctrl=True)
    assert text() != before
    moved = text()
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert text() == before
    with ui.context():
        bpy.ops.ed.redo()
    yield
    assert text() == moved
    yield from ui.key('D', shift=True)
    ui.move((-.07, -.06))
    yield
    yield from ui.key('ESC')
    assert text() == moved
    yield from ui.key('D', shift=True)
    yield from ui.click((-.07, -.06), ctrl=True)
    assert len(ui.garment().pieces[0].buttons) == 3
    yield from ui.key('DEL')
    assert len(ui.garment().pieces[0].buttons) == 2
    # Box select includes both kinds and Fasten pairs by local Y order.
    yield from ui.drag((-.16, -.12), (.16, .12))
    assert len(state.selection) == 4, state.selection
    with ui.context():
        assert bpy.ops.designblender.fasten_buttons('EXEC_DEFAULT', True) == {'FINISHED'}
    yield
    assert all(b.fastened for b in ui.garment().pieces[0].buttons)
    assert len(buttons.fastened_pairs(ui.garment())) == 2
    ui.screenshot('buttons_fastened_pattern_pairs')
    before = text()
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert not any(b.fastened for b in ui.garment().pieces[0].buttons)
    with ui.context():
        bpy.ops.ed.redo()
    yield
    assert text() == before
    # A group drag is one undo step and moves every anchor.
    yield from ui.drag((-.1, -.06), (-.09, -.05), ctrl=True)
    assert text() != before
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert text() == before
    yield from ui.click((.12, -.08))
    assert len(state.selection) == 1
    hole_id = next(iter(state.selection))
    ui.move((.15, -.08))
    yield
    yield from ui.key('R')
    yield from ui.type('90')
    yield from ui.key('RET')
    assert abs(abs(buttons.find(ui.garment(), hole_id)[1].rotation)-math.pi/2) < 1e-6
    ui.screenshot('buttonhole_rotated')


def test_buttons_panel_slider_multi_edit_cancel_save_reload(ui):
    g = ui.create(((-.2, -.15), (.2, .2)))
    root = state.root(bpy.context)
    g = store.load(root)
    b = buttons.add(g, g.pieces[0].id, (-.05, -.02))
    other = buttons.add(g, g.pieces[0].id, (.05, -.02))
    for _ in range(4):
        fabrics.add_fabric(g)
    store.save(root, g)
    state.selection.clear(); state.selection.update((b.id, other.id))
    ui.tool('buttons')
    with ui.context():
        bpy.ops.ed.undo_push(message='Buttons ready')
    sidebar = yield from _open_sidebar(ui)
    yield from _scroll(ui, sidebar)
    ui.screenshot('buttons_panel_closed')
    yield from click_pixel(ui, sidebar.x + 30, sidebar.y + sidebar.height - 483)
    yield from _scroll(ui, sidebar)
    ui.screenshot('buttons_panel_fields')
    read = lambda: bpy.context.scene.designblender_buttons.diameter
    before = text()
    _, y = yield from find_property(ui, sidebar, 'diameter')
    pos = yield from _find_slider(ui, sidebar, read, y, y - 1, dx=35)
    assert pos is not None, 'Could not find button diameter'
    assert text() == before
    yield from _drag_slider(ui, *pos, dx=35)
    assert all(abs(x.diameter-.015) > 1e-6 for x in ui.garment().pieces[0].buttons)
    changed = text()
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert text() == before, 'Diameter drag must undo in one step'
    with ui.context():
        bpy.ops.ed.redo()
    yield
    assert text() == changed
    yield from _drag_slider(ui, *pos, dx=35, cancel=True)
    assert text() == changed
    root_name = state.root(bpy.context).name
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder, 'buttons-ui.blend'))
        with ui.context():
            bpy.ops.wm.save_as_mainfile(filepath=path, check_existing=False)
            bpy.ops.wm.open_mainfile(filepath=path, load_ui=False)
        yield
        assert bpy.data.objects[root_name][store.PROPERTY] == changed
    surface_parts._tick()
    sidebar = next(r for r in ui.area.regions if r.type == 'UI')
    ui.at = sidebar.x+80, sidebar.y+80
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    for _ in range(35):
        ui.send('WHEELUPMOUSE', 'PRESS')
        yield
    ui.area.spaces.active.show_region_ui = False


def test_buttons_draped_shirt_front_row_close_and_finished(ui):
    g = shirt()
    root = store.create(bpy.context, g)
    bpy.context.scene.designblender.garment = root
    mesh = meshing.build(g, cdt)
    with solver_threads('1'):
        positions = drape_front(g, mesh)
    assert np.isfinite(positions).all()
    cloth = shape_object.show(root, mesh, positions)
    bpy.context.view_layer.update()
    surface_parts.refresh(root)
    hardware = button_mesh.find(root)
    assert len(buttons.fastened_pairs(g)) == 6
    assert hardware and len(hardware.data.vertices) > 5000
    ui.area.ui_type = 'VIEW_3D'
    yield
    space = ui.area.spaces.active
    space.show_region_toolbar = False
    space.show_region_ui = False
    space.overlay.show_overlays = False
    space.shading.type = 'MATERIAL'
    for obj in bpy.context.scene.objects:
        if obj not in {root, cloth, hardware} and obj.parent != root:
            obj.hide_set(True)
    ui.region.data.view_perspective = 'ORTHO'
    ui.region.data.view_rotation = Euler((math.pi/2, 0, .04), 'XYZ').to_quaternion()
    ui.region.data.view_location = Vector((0, .05, .47))
    ui.region.data.view_distance = .9
    for _ in range(30):
        yield
    ui.screenshot('buttons_draped_shirt_front')
    root.designblender_finish.density = 1
    finished_mesh.create(root, g)
    yield
    surface_parts.refresh(root)
    surface = surface_parts._surface(finished_mesh.find(root), bpy.context.evaluated_depsgraph_get())
    piece = g.pieces[1]
    middle = buttons._frames(surface, piece.id, [piece.buttonholes[3].position])[0][0, 0]
    ui.region.data.view_location = Vector(middle)
    ui.region.data.view_distance = .17
    for _ in range(15):
        yield
    ui.screenshot('buttons_draped_shirt_fastened_row_close')
    ui.region.data.view_rotation = Euler((1.35, 0, .4), 'XYZ').to_quaternion()
    ui.region.data.view_distance = .065
    for _ in range(15):
        yield
    ui.screenshot('buttons_disk_rim_four_dimples_thread_close')
    space.shading.type = 'SOLID'
    space.overlay.show_overlays = True
