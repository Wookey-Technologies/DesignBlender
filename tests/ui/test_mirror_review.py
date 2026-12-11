# SPDX-License-Identifier: Apache-2.0
import bpy
import numpy as np

from designblender.blender import fabric_panels, state, store
from designblender.blender.delaunay import cdt
from designblender.core import document, editing, lines, meshing, mirror_sewing, mirroring, sewing, sizes, stitches
from core.test_mirror_sewing_review import graded_seam
from test_shape_tools import saved, start_drag, undo_redo


def show(ui, g):
    root = store.create(bpy.context, g)
    bpy.context.scene.designblender.garment = root
    root.location, root.rotation_euler, root.scale = (.7, -.2, .4), (.3, -.2, .6), (1.3, .8, 1.1)
    bpy.context.view_layer.update()
    bpy.context.scene.designblender_mirror_sewing = True
    state.selection.clear()
    with ui.context():
        bpy.ops.designblender.frame_pattern(everything=True)
        bpy.ops.view2d.zoom_out()
        bpy.ops.ed.undo_push(message='Ready mirror review')


def test_mirror_review_graded_copy_slide_escape_and_undo(ui):
    for current in ('Base', 'L'):
        g, front, seam_id = graded_seam()
        sizes.switch(g, current)
        show(ui, g)
        state.selection.add(front)
        ui.tool('edit_piece')
        yield
        yield from ui.click(editing.to_table(ui.garment().piece(front), (0, 0)))
        assert state.selection == {front}
        before = saved()
        yield from ui.key('D', alt=True)
        for name, length in [('Base', .3), ('L', .4)]:
            view = sizes.at_size(ui.garment(), name)
            assert len(mirror_sewing.with_images(view, [seam_id])) == 2
            assert abs(sewing.side_length(view, view.seams[1].b)-length) < 1e-9
        yield from undo_redo(ui, before)
        state.selection.clear()
        state.selection.add(seam_id)
        ui.tool('edit_seam')
        yield
        seam = next(s for s in ui.garment().seams if s.id == seam_id)
        edge = seam.a[0].edge
        at = lambda fraction: sewing.place_position(ui.garment(), (edge, fraction))
        before = saved()
        yield from start_drag(ui, at(0), at(.1))
        yield from ui.key('ESC')
        ui.send('LEFTMOUSE', 'RELEASE')
        yield
        assert saved() == before
        yield from ui.drag(at(0), at(.1), ctrl=True)
        assert saved() != before
        for name, length in [('Base', .3), ('L', .4)]:
            view = sizes.at_size(ui.garment(), name)
            assert abs(sewing.side_length(view, view.seams[0].b)-length) < 1e-9
        ui.screenshot('mirror_review_graded_' + current)
        yield from undo_redo(ui, before)


def test_mirror_review_mixed_stitches_and_zero_rows_all_sizes_undo(ui):
    for current in ('Base', 'Small', 'Large'):
        g = document.new_garment('Mirror rows')
        left = editing.add_rectangle(g, 'Left', (-.5, -.2), (-.1, .4))
        line_id = lines.add_line(g, left.id, [(-.4, -.1), (-.4, .3)])
        edge = next(line for line in left.lines if line.id == line_id).edges[0].id
        right = mirroring.mirror_copy(g, [left.id])[0]
        other_edge = g.pairs[0].match[edge]
        sizes.from_percent(g, {'Small': 90, 'Large': 110})
        sizes.switch(g, current)
        show(ui, g)
        state.selection.update([left.outline[0].id, edge])
        ui.tool('edit_shape')
        yield
        before = saved()
        with ui.context():
            bpy.ops.designblender.add_stitch('EXEC_DEFAULT', True)
        yield
        yield from undo_redo(ui, before)
        other = next(row for row in ui.garment().stitches if any(s.edge == other_edge for s in row.spans))
        piece = ui.garment().piece(right.id)
        data = stitches.segments(ui.garment(), piece.id)
        position = data.positions[data.ids == other.id][3].mean(axis=0)
        ui.tool('stitch')
        yield
        yield from ui.click(editing.to_table(piece, position))
        assert state.selection == {other.id}
        before = saved()
        settings = bpy.context.scene.designblender_stitch
        with ui.context():
            settings.length = 4
            bpy.ops.ed.undo_push(message='Change mirrored thread')
        for size in ui.garment().sizes:
            view = sizes.at_size(ui.garment(), size.name)
            own = next(row for row in view.stitches if any(s.edge == edge for s in row.spans))
            assert abs(own.length-.004) < 1e-9
        yield from undo_redo(ui, before)
        state.selection.clear()
        state.selection.add(other.id)
        before = saved()
        with ui.context():
            settings.rows = 3
            settings.offset = 0
            bpy.ops.ed.undo_push(message='Mirror rows at zero offset')
        for size in ui.garment().sizes:
            view = sizes.at_size(ui.garment(), size.name)
            a, b = [stitches.segments(view, pid).positions for pid in (left.id, right.id)]
            np.testing.assert_allclose(np.sort(-a[..., 0], axis=None), np.sort(b[..., 0], axis=None), atol=1e-9)
        ui.screenshot('mirror_review_rows_' + current)
        yield from undo_redo(ui, before)
        fabric_panels._forget_field_edit()


def test_mirror_review_seam_selected_in_3d_keeps_images_and_undo(ui):
    from test_select_cloth import click, ready, view
    g, front, seam_id = graded_seam()
    g.particle_distance = .08
    mirror_sewing.mirror_copy(g, [front])
    mesh = meshing.build(g, cdt)
    positions = np.column_stack((mesh.rest, np.zeros(len(mesh.rest))))
    for index, pid in enumerate(mesh.pieces):
        own = mesh.vertex_piece == index
        positions[own, :2] = editing.to_table(g.piece(pid), mesh.rest[own])
    for obj in bpy.context.scene.objects:
        obj.hide_set(True)
    root = store.create(bpy.context, g)
    bpy.context.scene.designblender.garment = root
    from designblender.blender import shape_object
    shape_object.show(root, mesh, positions)
    bpy.context.scene.designblender_mirror_sewing = True
    view(ui, (.75, .3, 0), 2)
    yield from ready(ui)
    yield from click(ui, (.25, .15, 0))
    assert state.selection == {seam_id}, state.selection
    before = saved()
    with ui.context():
        bpy.ops.designblender.toggle_zipper('EXEC_DEFAULT', True)
    assert all(s.zipper is not None for s in ui.garment().seams)
    yield from undo_redo(ui, before)
    state.selection.clear()
    state.selection.add(seam_id)
    before = saved()
    with ui.context():
        bpy.context.scene.designblender_seam.angle = .7
        bpy.ops.ed.undo_push(message='Fold mirrored seams in 3D')
    assert all(abs(s.fold.angle-.7) < 1e-7 for s in ui.garment().seams)
    ui.screenshot('mirror_review_3d_seam')
    yield from undo_redo(ui, before)
