# SPDX-License-Identifier: Apache-2.0
"""Symmetric editing through the window's mouse and keyboard queue."""
import bpy
import numpy as np

from designblender.blender import pattern_editor, state, store
from designblender.core import curves, document, editing, lines, symmetry
from panel_helpers import click_property
from test_mirror_tools import open_panel
from test_shape_tools import end_drag, saved, start_drag, undo_redo

BOX = ((-.2, -.15), (.2, .2))


def check(ui):
    g = ui.garment()
    document.validate(g)
    for piece in g.pieces:
        assert piece.symmetry is not None
        for pid, xy in piece.points.items():
            assert piece.points[piece.symmetry[pid]] == (-xy[0], xy[1])
        edges = {e.id: e for e in document.piece_edges(piece)}
        for edge in edges.values():
            other = edges[piece.symmetry[edge.id]]
            forward = edge.id == other.id and piece.symmetry[edge.start] == edge.start
            a, b = editing.edge_curve(piece, edge), editing.edge_curve(piece, other)
            np.testing.assert_allclose(a * (-1, 1), b if forward else b[::-1], atol=1e-14)


def create(ui):
    g = ui.create(BOX)
    symmetry.make_symmetric(g, g.pieces[0].id)
    store.save(state.root(bpy.context), g, undo_message="Symmetric back")
    ui.area.spaces.active.show_region_ui = False
    with ui.context():
        bpy.ops.designblender.frame_pattern(everything=True)
        bpy.ops.view2d.zoom_out()
    return g


def test_symmetry_checkbox_mouse_undo_redo_off_and_refusal(ui):
    ui.create(BOX)
    ui.tool("edit_piece")
    yield
    yield from ui.click((.08, .05))
    sidebar = yield from open_panel(ui)
    ui.screenshot("symmetry_checkbox_before")
    before = saved()
    yield from click_property(ui, sidebar, "designblender_mirror.symmetry")
    check(ui)
    ui.screenshot("symmetry_checkbox_on")
    ui.move((0, .25))
    yield
    yield from undo_redo(ui, before)
    before = saved()
    yield from click_property(ui, sidebar, "designblender_mirror.symmetry")
    assert ui.garment().pieces[0].symmetry is None
    ui.move((0, .25))
    yield
    yield from undo_redo(ui, before)
    # An unmatched outline reports through the usual field warning.
    g = ui.garment()
    p = g.pieces[0]
    p.points[p.outline[0].start] = (-.1, -.12)
    store.save(state.root(bpy.context), g, undo_message="Unmatched back")
    before = saved()
    yield from click_property(ui, sidebar, "designblender_mirror.symmetry")
    assert saved() == before


def test_symmetry_unfold_edge_button_mouse_undo_redo(ui):
    g = ui.create(((0, -.15), (.2, .2)))
    p = g.pieces[0]
    lines.add_line(g, p.id, [(p.outline[-1].id, .5), (.12, .02)])
    lines.add_notch(g, p.outline[0].id, .3)
    g.attachments.append(document.Attachment(g.new_id("attachment"), "waist", [document.Span(p.outline[0].id)]))
    g.seams.append(document.Seam(g.new_id("seam"), [document.Span(p.outline[0].id)], [document.Span(p.outline[2].id)]))
    store.save(state.root(bpy.context), g, undo_message="Half back")
    ui.tool("edit_shape")
    yield
    yield from ui.click((0, -.08))
    assert len(state.selection) == 1
    sidebar = yield from open_panel(ui)
    ui.screenshot("symmetry_unfold_button")
    before = saved()
    yield from click_property(ui, sidebar, "unfold()")
    check(ui)
    assert len(ui.garment().pieces[0].outline) == 6
    assert len(ui.garment().attachments[0].spans) == 2
    assert len(ui.garment().seams) == 1
    ui.screenshot("symmetry_unfold_result")
    ui.move((0, .25))
    yield
    yield from undo_redo(ui, before)


def test_symmetry_points_handles_splits_delete_escape_undo_redo(ui):
    create(ui)
    ui.tool("edit_shape")
    yield
    before = saved()
    yield from start_drag(ui, (-.2, .2), (-.24, .23))
    check(ui)
    ui.screenshot("symmetry_point_preview")
    yield from ui.key("ESC")
    yield from end_drag(ui)
    assert saved() == before
    yield from ui.drag((-.2, .2), (-.24, .23))
    check(ui)
    yield from undo_redo(ui, before)
    # Split away from the center of a crossing edge: two cuts, then delete both.
    before = saved()
    yield from ui.click((-.1, -.15), ctrl=True)
    assert len(ui.garment().pieces[0].outline) == 6
    check(ui)
    yield from undo_redo(ui, before)
    before = saved()
    yield from ui.click((-.1, -.15))
    yield from ui.key("X")
    assert len(ui.garment().pieces[0].outline) == 4
    check(ui)
    yield from undo_redo(ui, before)
    # Curve a side by dragging with the bend tool, then drag a handle.
    ui.tool("edit_curve")
    yield
    before = saved()
    piece = ui.garment().pieces[0]
    edge = piece.outline[1]
    at = curves.evaluate(editing.to_table(piece, editing.edge_curve(piece, edge)), .5)
    yield from ui.drag(at, at + (.04, .01))
    check(ui)
    assert any(e.start_handle is not None for e in ui.garment().pieces[0].outline)
    yield from undo_redo(ui, before)
    ui.screenshot("symmetry_curved_sides")
    piece = ui.garment().pieces[0]
    edge = piece.outline[1]
    curve = editing.to_table(piece, editing.edge_curve(piece, edge))
    before = saved()
    yield from start_drag(ui, curve[1], curve[1] + (.015, .01))
    check(ui)
    yield from ui.key("ESC")
    yield from end_drag(ui)
    assert saved() == before
    yield from ui.drag(curve[1], curve[1] + (.015, .01))
    check(ui)
    yield from undo_redo(ui, before)


def test_symmetry_lines_hole_notches_darts_offset_escape_undo_redo(ui):
    create(ui)
    ui.tool("draw_line")
    yield
    before = saved()
    yield from ui.click((-.14, -.04))
    yield from ui.click((-.1, .06))
    yield from ui.key("ESC")
    assert saved() == before
    yield from ui.click((-.14, -.04))
    yield from ui.click((-.1, .06))
    yield from ui.key("RET")
    assert len(ui.garment().pieces[0].lines) == 2
    check(ui)
    yield from undo_redo(ui, before)
    ui.tool("notch")
    yield
    before = saved()
    yield from ui.click((-.12, -.15))
    assert len(ui.garment().pieces[0].notches) == 2
    check(ui)
    yield from undo_redo(ui, before)
    before = saved()
    yield from start_drag(ui, (-.12, -.15), (-.07, -.15))
    check(ui)
    yield from ui.key("ESC")
    yield from end_drag(ui)
    assert saved() == before
    yield from ui.drag((-.12, -.15), (-.07, -.15))
    check(ui)
    yield from undo_redo(ui, before)
    ui.tool("dart")
    yield
    before = saved()
    yield from start_drag(ui, (0, -.15), (.015, -.08))
    check(ui)
    yield from ui.key("ESC")
    yield from end_drag(ui)
    assert saved() == before
    yield from ui.drag((0, -.15), (.015, -.08))
    check(ui)
    assert len(ui.garment().seams) == 1
    yield from undo_redo(ui, before)
    before = saved()
    yield from ui.drag((0, .08), (.018, .12))
    check(ui)
    assert len(ui.garment().pieces[0].lines) == 3
    assert ui.garment().pieces[0].lines[-1].hole
    yield from undo_redo(ui, before)
    ui.screenshot("symmetry_lines_darts_notches")


def test_symmetry_axes_corners_edges_rotated_layout_mouse(ui):
    shapes = [[(0, -.15), (.2, .025), (0, .2), (-.2, .025)],
              [(-.2, -.15), (.2, -.15), (0, .2)],
              [(-.2, -.15), (.2, -.15), (.2, .2), (-.2, .2)]]
    for index, corners in enumerate(shapes):
        g = ui.create()
        p = editing.add_polygon(g, "Back", corners)
        editing.rotate_pieces(g, [p.id], .35, (0, 0))
        store.save(state.root(bpy.context), g, undo_message="Back with rotated layout")
        state.selection.clear()
        state.selection.add(p.id)
        ui.tool("edit_piece")
        yield
        sidebar = yield from open_panel(ui)
        before = saved()
        yield from click_property(ui, sidebar, "designblender_mirror.symmetry")
        check(ui)
        ui.screenshot(f"symmetry_axis_{index}")
        ui.move((0, .3))
        yield
        yield from undo_redo(ui, before)
        ui.area.spaces.active.show_region_ui = False
        yield


def test_symmetry_offsets_lines_axis_and_outline_mouse(ui):
    create(ui)
    ui.tool("offset")
    bpy.context.scene.designblender_shape.move_outline = False
    yield
    before = saved()
    yield from start_drag(ui, (0, -.15), (0, -.12))
    assert state._preview is not None
    check(ui)
    yield from ui.key("ESC")
    yield from end_drag(ui)
    assert saved() == before
    yield from ui.drag((0, -.15), (0, -.12))
    check(ui)
    assert len(ui.garment().pieces[0].lines) == 1
    yield from undo_redo(ui, before)
    before = saved()
    yield from start_drag(ui, (0, -.15), (0, -.18))
    yield from ui.key("O")
    check(ui)
    yield from end_drag(ui)
    yield from undo_redo(ui, before)
    ui.screenshot("symmetry_outline_offset")

    create(ui)
    ui.tool("draw_line")
    yield
    yield from ui.click((0, -.08))
    yield from ui.click((0, .12))
    yield from ui.key("RET")
    check(ui)
    assert len(ui.garment().pieces[0].lines) == 1
    ui.tool("offset")
    bpy.context.scene.designblender_shape.move_outline = False
    yield
    before = saved()
    yield from ui.drag((0, .02), (.03, .02))
    check(ui)
    assert len(ui.garment().pieces[0].lines) == 3
    yield from undo_redo(ui, before)
    ui.screenshot("symmetry_line_offset")
