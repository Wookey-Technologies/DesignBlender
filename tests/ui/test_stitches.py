# SPDX-License-Identifier: Apache-2.0
"""Topstitching through window events, including the single GPU batch."""
import time

import bpy
import gpu
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector

from designblender.blender import finished_mesh, pattern_editor, shape_object, simulate, state, stitch_draw, stitch_mesh, store
from designblender.core import document, editing, fabrics, stitches
from stitch_samples import tank
from test_attachment_tools import click_pixel
from test_fabric_panels import _drag_slider, _open_sidebar
from test_shape_tools import undo_redo
from test_simulate import set_up, until


def _scroll(ui, sidebar):
    ui.at = sidebar.x + 80, sidebar.y + 80
    for _ in range(30):
        ui.send('WHEELDOWNMOUSE', 'PRESS')
        yield
    yield


def test_stitch_add_click_delete_undo_and_panel_fields(ui):
    g = ui.create(((-.2, -.15), (.2, .2)))
    with ui.context():
        bpy.ops.designblender.frame_pattern(everything=True)
        bpy.ops.view2d.zoom_out()
    ui.tool('edit_shape')
    yield
    yield from ui.click((0, -.15))
    with ui.context():
        assert bpy.ops.designblender.add_stitch() == {'FINISHED'}
    yield
    a = ui.garment().stitches[0]
    ui.tool('stitch')
    yield
    yield from ui.click((0, -.144))
    assert state.selection == {a.id}
    root = state.root(bpy.context)
    work = store.load(root)
    for _ in range(4):
        fabrics.add_fabric(work)
    store.save(root, work, undo_message='Ready stitch fields')
    sidebar = yield from _open_sidebar(ui)
    yield from _scroll(ui, sidebar)
    ui.screenshot('stitch_panel_closed')
    # Extra fabric rows keep the last header at the bottom of the sidebar.
    yield from click_pixel(ui, sidebar.x+30, sidebar.y+14)
    yield from _scroll(ui, sidebar)
    x = sidebar.x + int(sidebar.width*.55)
    ui.screenshot('stitch_panel_open')
    for field, y in (('offset', 195), ('rows', 170), ('spacing', 145),
                     ('length', 120), ('gap', 95), ('thickness', 70)):
        read = lambda: getattr(bpy.context.scene.designblender_stitch, field)
        before = state.root(bpy.context)[store.PROPERTY]
        original = read()
        pos = x, sidebar.y+y
        yield from _drag_slider(ui, *pos, dx=40)
        assert read() != original, field
        yield from undo_redo(ui, before)
        committed = state.root(bpy.context)[store.PROPERTY]
        yield from _drag_slider(ui, *pos, dx=40, cancel=True)
        assert state.root(bpy.context)[store.PROPERTY] == committed, field
    before = state.root(bpy.context)[store.PROPERTY]
    yield from click_pixel(ui, x, sidebar.y+220)
    yield from ui.key('HOME')
    yield from ui.key('END', shift=True)
    yield from ui.type('Hem thread')
    yield from ui.key('RET')
    assert ui.garment().stitches[0].name == 'Hem thread'
    yield from undo_redo(ui, before)
    for cancel in (True, False):
        before = state.root(bpy.context)[store.PROPERTY]
        yield from click_pixel(ui, x, sidebar.y+45)
        ui.screenshot('stitch_color_picker')
        yield from _drag_slider(ui, sidebar.x+220, sidebar.y+300, dx=20)
        assert state.root(bpy.context)[store.PROPERTY] != before
        if cancel:
            yield from ui.key('ESC')
        else:
            yield from click_pixel(ui, sidebar.x-20, sidebar.y+400)
            state.selection.clear()
            state.selection.add(a.id)
        if cancel:
            assert state.root(bpy.context)[store.PROPERTY] == before
        else:
            yield from undo_redo(ui, before)
    before = state.root(bpy.context)[store.PROPERTY]
    original = bpy.context.scene.designblender_stitch.offset
    yield from click_pixel(ui, sidebar.x+sidebar.width-45, sidebar.y+195)
    assert bpy.context.scene.designblender_stitch.offset != original
    yield from undo_redo(ui, before)
    yield from click_pixel(ui, sidebar.x+22, sidebar.y+250)
    ui.at = sidebar.x+80, sidebar.y+80
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    for _ in range(20):
        ui.send('WHEELUPMOUSE', 'PRESS')
        yield
    ui.area.spaces.active.show_region_ui = False
    yield
    before = state.root(bpy.context)[store.PROPERTY]
    yield from ui.key('DEL')
    assert not ui.garment().stitches
    yield from undo_redo(ui, before)
    ui.screenshot('stitch_edited_row')


def test_stitch_corners_tank_and_many_dashes_one_batch(ui):
    g = document.new_garment('Corners')
    p = editing.add_polygon(g, 'Corner sample', [(0, 0), (.08, 0), (.08, .03), (.03, .03), (.03, .08), (0, .08)])
    stitches.add_stitch(g, [e.id for e in p.outline], rows=2)
    root = store.create(bpy.context, g)
    bpy.context.scene.designblender.garment = root
    with ui.context():
        bpy.ops.designblender.frame_pattern(everything=True)
    yield
    ui.screenshot('stitch_inside_outside_corners_close')
    g = tank(); root = store.create(bpy.context, g)
    bpy.context.scene.designblender.garment = root
    with ui.context():
        bpy.ops.designblender.frame_pattern(everything=True)
    yield
    ui.screenshot('stitch_tank_neck_armholes_hem')
    # Similar colors retain the thin contrasting border without changing cloth opacity.
    for s in g.stitches:
        s.color = g.fabrics[0].color
    store.save(root, g)
    yield
    ui.screenshot('stitch_matching_cloth_color')
    g = document.new_garment('Many stitches')
    p = editing.add_rectangle(g, 'Limit', (0, 0), (1.5, 1.5))
    stitches.add_stitch(g, [e.id for e in p.outline], rows=4)
    root = store.create(bpy.context, g); bpy.context.scene.designblender.garment = root
    with ui.context():
        bpy.ops.designblender.frame_pattern(everything=True)
    yield
    with ui.context():
        start = time.perf_counter(); drawing = pattern_editor.build(g, set(), None); build = time.perf_counter()-start
        start = time.perf_counter(); batches = pattern_editor._batches(drawing); upload = time.perf_counter()-start
        batch = [b for b in batches if b[0] == stitch_draw._shader]
        assert len(batch) == 1
        count = sum(len(s[0]) for s in drawing.stitches)
        assert count > 5000
        buffer = gpu.types.GPUOffScreen(512, 512)
        with buffer.bind():
            with gpu.matrix.push_pop():
                gpu.matrix.load_matrix(Matrix.Identity(4))
                gpu.matrix.load_projection_matrix(Matrix(((1/1600, 0, 0, -.9375),
                    (0, 1/1600, 0, -.9375), (0, 0, 1, 0), (0, 0, 0, 1))))
                start = time.perf_counter()
                for _ in range(50):
                    pattern_editor._draw_raw(bpy.context, batch)
                submit = (time.perf_counter()-start)/50
                start = time.perf_counter()
                for _ in range(20):
                    pattern_editor._draw_raw(bpy.context, batch)
                    gpu.state.active_framebuffer_get().read_color(0, 0, 1, 1, 4, 0, 'FLOAT')
                complete = (time.perf_counter()-start)/20
        buffer.free()
        print(f'STITCH VIEW: {count} segments, 1 batch; {build*1000:.2f} ms build, {upload*1000:.2f} ms upload, {submit*1000:.3f} ms submission, {complete*1000:.3f} ms with GPU wait')
    yield
    ui.screenshot('stitch_limit_zoomed_out')


def test_stitch_finished_mesh_visible_surface_screenshots(ui):
    g = tank(); root = store.create(bpy.context, g)
    bpy.context.scene.designblender.garment = root
    cloth = shape_object.sync(root, g)
    positions = shape_object.read(cloth).positions
    positions[:, 2] = .03 * np.cos(positions[:, 0]*8)
    shape_object.move(cloth, positions)
    bpy.context.view_layer.update()
    obj, _ = finished_mesh.create(root, g)
    bpy.context.view_layer.update(); stitch_mesh.refresh(root)
    thread = stitch_mesh.find(root)
    assert thread and not thread.hide_viewport
    ui.area.ui_type = 'VIEW_3D'
    yield
    space = ui.area.spaces.active
    space.show_region_toolbar = False; space.show_region_ui = False
    space.overlay.show_overlays = False
    space.shading.type = 'MATERIAL'
    for other in bpy.context.scene.objects:
        if other not in (root, cloth, obj, thread):
            other.hide_set(True)
    ui.region.data.view_perspective = 'ORTHO'
    ui.region.data.view_rotation = Quaternion((1, 0, 0, 0))
    ui.region.data.view_location = Vector((0, 0, .02))
    ui.region.data.view_distance = .9
    for _ in range(30):
        yield
    ui.screenshot('stitch_finished_tank')
    ui.region.data.view_rotation = Euler((.35, .1, 0)).to_quaternion()
    ui.region.data.view_location = Vector((0, .225, .03))
    ui.region.data.view_distance = .14
    for _ in range(15):
        yield
    ui.screenshot('stitch_finished_neck_close')
    finished_mesh.show(root, False)
    yield
    yield
    assert not stitch_mesh.find(root).hide_viewport
    space.shading.type = 'SOLID'; space.overlay.show_overlays = True


def test_stitch_real_simulation_hides_and_returns_without_thread_work(ui):
    set_up(distance=.04)
    root = state.root(bpy.context)
    g = store.load(root)
    stitches.add_stitch(g, [edge.id for piece in g.pieces for edge in piece.outline], rows=4)
    store.save(root, g)
    assert stitch_mesh.find(root) is not None
    assert len(stitch_mesh.find(root).data.vertices) > 3000 * 26
    bpy.context.scene.designblender_simulation.gravity = True
    try:
        with ui.context():
            assert bpy.ops.designblender.simulate('INVOKE_DEFAULT') == {'RUNNING_MODAL'}
        yield from until(lambda: (simulate._runner and simulate._runner.steps > 2
                                 and stitch_mesh.find(root).hide_viewport) or not simulate.running(),
                         'hiding thread during short stitched simulation', 150)
        assert simulate.running(), simulate._message
        assert stitch_mesh.find(root).hide_viewport
    finally:
        if simulate.running():
            with ui.context():
                bpy.ops.designblender.stop_simulation()
        yield from until(lambda: not simulate.running(), 'stopping stitched simulation', 150)
    yield from until(lambda: not stitch_mesh.find(root).hide_viewport, 'restoring thread', 100)
    assert len(stitch_mesh.find(root).data.vertices) > 0
    # Undo another document while the stopped garment still has live thread.
    stitched_name = root.name
    ui.create(((-.1, -.1), (.1, .1)))
    other = state.root(bpy.context)
    g = store.load(other)
    g.name = 'Other edit'
    store.save(other, g, undo_message='Other edit')
    for action in ('undo', 'redo'):
        with ui.context():
            getattr(bpy.ops.ed, action)()
        for _ in range(5):
            yield
        thread = stitch_mesh.find(bpy.data.objects[stitched_name])
        assert thread is not None and len(thread.data.vertices) > 0
