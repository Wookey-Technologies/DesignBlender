# SPDX-License-Identifier: Apache-2.0
import math

import numpy as np

from designblender.blender import state
from designblender.core import curves, editing, picking
from test_draw_tools import close, corners

LEFT = ((-0.2, -0.1), (-0.05, 0.1))
RIGHT = ((0.05, -0.1), (0.2, 0.1))


def test_uistart_duplicate_piece_names(ui):
    piece = ui.create(LEFT).pieces[0]
    state.selection.add(piece.id)
    ui.move((0, 0))
    yield
    yield from ui.key("D", shift=True)
    ui.move((.3, 0))
    yield
    yield from ui.key("RET")
    ui.screenshot("uistart_duplicate_names")
    assert [p.name for p in ui.garment().pieces] == ["Piece 1", "Piece 1 Copy"]
    yield from ui.key("Z", oskey=True)
    yield
    assert [p.name for p in ui.garment().pieces] == ["Piece 1"]


def places(ui, ids):
    garment = ui.garment()
    return [editing.to_table(p, p.points[i]) for i in ids for p in garment.pieces if i in p.points]


def test_click_shift_click_and_box_select_pieces(ui):
    a, b = (p.id for p in ui.create(LEFT, RIGHT).pieces)
    ui.tool("edit_piece")
    yield
    yield from ui.click((-0.12, 0.05))
    assert state.selection == {a}, state.selection
    yield from ui.click((0.12, 0.05))
    assert state.selection == {b}
    yield from ui.click((-0.12, 0.05), shift=True)
    assert state.selection == {a, b}
    yield from ui.click((-0.12, 0.05), shift=True)
    assert state.selection == {b}
    yield from ui.click((0.0, 0.15))
    assert state.selection == set()
    yield from ui.drag((-0.22, -0.12), (0.0, 0.12))
    assert state.selection == {a}
    yield from ui.key("A")
    assert state.selection == {a, b}
    yield from ui.key("A", alt=True)
    assert state.selection == set()


def test_drag_piece_snaps_and_undoes(ui):
    piece = ui.create(LEFT, RIGHT).pieces[0]
    start = np.array(piece.layout.position)
    ui.tool("edit_piece")
    yield
    # Nearly touching the right piece's side, so it lands on it exactly.
    yield from ui.drag((-0.12, 0.05), (-0.021, 0.051))
    close(ui.garment().pieces[0].layout.position, start + (0.1, 0.0), 1e-9)
    yield from ui.key("Z", oskey=True)
    yield
    close(ui.garment().pieces[0].layout.position, start, 1e-9)
    yield from ui.key("G")
    ui.move((0.0, 0.0))
    yield
    yield from ui.key("ESC")
    close(ui.garment().pieces[0].layout.position, start, 1e-9)


def test_typed_move_on_one_axis(ui):
    piece = ui.create(LEFT).pieces[0]
    start = np.array(piece.layout.position)
    state.selection.add(piece.id)
    ui.move((0.0, 0.0))
    yield
    yield from ui.key("G")
    ui.move((-0.03, 0.08))
    yield
    yield from ui.key("X")
    yield from ui.type("7.5")
    yield from ui.key("RET")
    close(ui.garment().pieces[0].layout.position, start + (0.075, 0.0), 1e-9)
    ui.screenshot('24-positive-x-against-pointer')
    # Negative Y remains negative even with the pointer above the start.
    ui.move((0.0, 0.0))
    yield
    yield from ui.key('G')
    ui.move((0.03, 0.08))
    yield
    yield from ui.key('Y')
    yield from ui.type('-2')
    yield from ui.key('RET')
    close(ui.garment().pieces[0].layout.position, start + (0.075, -0.02), 1e-9)
    # Without a constraint the pointer still chooses the direction.
    ui.move((0.0, 0.0))
    yield
    yield from ui.key('G')
    ui.move((-0.03, 0.0))
    yield
    yield from ui.type('2')
    yield from ui.key('RET')
    close(ui.garment().pieces[0].layout.position, start + (0.055, -0.02), 1e-9)


def test_rotate_scale_and_duplicate(ui):
    piece = ui.create(LEFT).pieces[0]
    state.selection.add(piece.id)
    ui.move((0.0, 0.0))
    yield
    yield from ui.key("R")
    ui.move((0.0, 0.05))
    yield
    yield from ui.type("30")
    ui.screenshot("rotate")
    yield from ui.key("RET")
    assert math.isclose(ui.garment().pieces[0].layout.rotation, math.radians(30))
    yield from ui.key("R")
    ui.move((0.0, -0.05))
    yield
    yield from ui.type("30")
    yield from ui.key("RET")
    assert abs(ui.garment().pieces[0].layout.rotation) < 1e-9

    yield from ui.key("S")
    ui.move((0.1, 0.0))
    yield
    yield from ui.key("Y")
    yield from ui.type("1.5")
    yield from ui.key("RET")
    low, high = picking.piece_bounds(ui.garment().pieces[0])
    close(high - low, (0.15, 0.3), 1e-9)

    yield from ui.key("D", shift=True)
    ui.move((0.3, 0.0))
    yield
    yield from ui.key("ESC")
    assert len(ui.garment().pieces) == 1 and state.selection == {piece.id}
    yield from ui.key("D", shift=True)
    ui.move((0.2, 0.0))
    yield
    yield from ui.key("RET")
    assert len(ui.garment().pieces) == 2
    assert state.selection == {ui.garment().pieces[1].id}
    yield from ui.key("X")
    assert [p.id for p in ui.garment().pieces] == [piece.id]


def test_drag_point_and_edge(ui):
    piece = ui.create(LEFT, RIGHT).pieces[0]
    ui.tool("edit_shape")
    yield
    yield from ui.drag((-0.05, 0.1), (0.02, 0.13), ctrl=False)
    close(corners(ui, 0)[2], (0.02, 0.13))
    close(corners(ui, 0)[[0, 1, 3]], [(-0.2, -0.1), (-0.05, -0.1), (-0.2, 0.1)], 1e-9)
    ui.screenshot("drag_point")
    # The bottom edge, straight down.
    yield from ui.drag((-0.12, -0.1), (-0.121, -0.15))
    close(corners(ui, 0)[:2], [(-0.2, -0.15), (-0.05, -0.15)])
    assert state.selection == {piece.outline[0].id}


def test_shape_box_select_and_delete(ui):
    piece = ui.create(RIGHT).pieces[0]
    ui.tool("edit_shape")
    yield
    yield from ui.drag((0.15, 0.08), (0.22, 0.12))
    assert state.selection == {piece.outline[2].start}
    yield from ui.key("X")
    assert len(ui.garment().pieces[0].outline) == 3
    yield from ui.click((0.05, -0.1))
    yield from ui.key("X")
    assert len(ui.garment().pieces[0].outline) == 3, "a triangle keeps its corners"


def test_corners_cannot_meet(ui):
    ui.create(LEFT)
    ui.tool("edit_piece")
    ui.move((0.0, 0.0))
    yield
    state.selection.update(p for p in [ui.garment().pieces[0].outline[0].end])
    yield from ui.key("G")
    ui.move((-0.1, 0.0))
    yield
    yield from ui.key("X")
    yield from ui.type("-15")
    yield from ui.key("RET")
    close(corners(ui, 0)[1], (-0.05, -0.1), 1e-9)


def test_add_points(ui):
    ui.create(LEFT)
    ui.tool("add_point")
    yield
    yield from ui.click((-0.123, -0.1))
    close(corners(ui, 0)[1], (-0.125, -0.1), 1e-9)  # snapped to the middle
    ui.tool("edit_shape")
    yield
    yield from ui.click((-0.05, 0.03), ctrl=True)
    close(corners(ui, 0)[3], (-0.05, 0.03))
    assert len(ui.garment().pieces[0].outline) == 6


def test_add_point_at_typed_distance(ui):
    ui.create(LEFT)
    ui.tool("add_point")
    yield
    ui.move((-0.2, 0.06))
    yield
    ui.send("LEFTMOUSE", "PRESS")
    yield
    yield from ui.type("3")
    ui.send("LEFTMOUSE", "RELEASE")
    yield
    close(corners(ui, 0)[4], (-0.2, 0.07), 1e-9)


def test_bend_edge_then_drag_handle(ui):
    piece = ui.create(LEFT).pieces[0]
    edge = piece.outline[2]  # the top, from right to left
    ui.tool("edit_curve")
    yield
    yield from ui.drag((-0.125, 0.1), (-0.125, 0.05))

    def curve():
        piece, edge_now = ui.garment().edge_owners()[edge.id]
        return editing.to_table(piece, editing.edge_curve(piece, edge_now))

    close(curves.evaluate(curve(), 0.5), (-0.125, 0.05))
    assert state.selection == {edge.id}
    ui.screenshot("bend")
    start = curve()[1]
    # Nearly level with the corner, so the handle becomes exactly level.
    yield from ui.drag(start, (start[0] - 0.02, 0.101))
    close(curve()[1], (start[0] - 0.02, 0.1))
    assert abs(curve()[1][1] - 0.1) < 1e-9
    ui.move((0.1, 0.0))
    yield
    yield from ui.key("V")
    assert len(curve()) == 2


def test_hover(ui):
    piece = ui.create(LEFT).pieces[0]
    ui.tool("edit_piece")
    ui.move((0.0, 0.0))
    yield
    ui.move((-0.12, 0.03))
    yield
    yield
    assert state.hover is not None and state.hover.id == piece.id
    ui.move((0.1, 0.03))
    yield
    yield
    assert state.hover is None


def test_home_frames_clear_of_toolbar_header_and_open_sidebar(ui):
    import bpy
    from designblender.blender import pattern_editor
    from designblender.core import picking

    ui.create(((-0.27, 0.0), (0.27, 0.66)), ((0.45, 0.0), (0.99, 0.66)))
    ui.area.spaces.active.show_region_toolbar = True
    ui.area.spaces.active.show_region_ui = True
    yield
    sidebar = next(r for r in ui.area.regions if r.type == "UI")
    sidebar.active_panel_category = "Pattern"
    yield

    try:
        for scale, shot_name in ((1.0, "home_framed_scale1"), (1.5, "home_framed_scale15")):
            bpy.context.preferences.view.ui_scale = scale
            yield
            yield
            region = ui.region
            ui.at = (region.x + region.width // 2, region.y + region.height // 2)
            yield from ui.key("HOME")
            yield
            box = picking.garment_bounds(ui.garment())
            (x0, y0), (x1, y1) = pattern_editor.to_region(region, box[0]), pattern_editor.to_region(region, box[1])
            left, bottom, right, top = pattern_editor._clear_rect(ui.area, region, 0.0)
            assert x0 > left, (scale, x0, left)
            assert x1 < right, (scale, x1, right)
            assert y0 > bottom, (scale, y0, bottom)
            assert y1 < top, (scale, y1, top)
            ui.screenshot(shot_name)
    finally:
        bpy.context.preferences.view.ui_scale = 1.0
        ui.area.spaces.active.show_region_ui = False
        yield
        yield
