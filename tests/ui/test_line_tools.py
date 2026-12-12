# SPDX-License-Identifier: Apache-2.0
import math

import bpy
import numpy as np

from designblender.blender import draw_tools, line_tools, state, store
from designblender.core import editing, lines
from test_draw_tools import close

BOX = ((-0.2, -0.1), (0.2, 0.15))


def test_draw_open_internal_line_attach_and_enter(ui):
    ui.create(BOX)
    ui.tool("draw_line")
    yield
    # Start on bottom outline edge, pass through center, attach to top outline edge.
    yield from ui.click((-0.05, -0.1))
    yield from ui.click((0.0, 0.02))
    yield from ui.click((0.05, 0.15))
    yield from ui.key("RET")

    garment = ui.garment()
    piece = garment.pieces[0]
    assert len(piece.lines) == 1
    line = piece.lines[0]
    assert not line.closed
    assert len(piece.outline) == 6  # bottom and top edges were split
    outline_pts = {e.start for e in piece.outline}
    assert line.edges[0].start in outline_pts
    assert line.edges[-1].end in outline_pts
    assert state.selection == {line.id}

    yield from ui.key("Z", oskey=True)
    yield
    assert ui.garment().pieces[0].lines == []
    assert len(ui.garment().pieces[0].outline) == 4


def test_draw_line_double_click_shift_typed_backspace_and_bad_preview(ui):
    ui.create(BOX)
    ui.tool("draw_line")
    yield
    yield from ui.click((-0.12, -0.05))
    # Shift + typed length of 10 cm horizontally.
    ui.move((0.05, -0.044), shift=True)
    yield
    yield from ui.type("10")
    ui.move((0.05, -0.044), shift=True)
    yield
    ui.send("LEFTMOUSE", "PRESS", shift=True)
    yield
    ui.send("LEFTMOUSE", "RELEASE", shift=True)
    yield
    # Add a third point, then undo it with Backspace.
    yield from ui.click((0.05, 0.08))
    yield from ui.key("BACK_SPACE")
    # Hover outside the piece -> preview must use BAD color.
    ui.move((0.3, 0.0))
    yield
    assert state.overlay is not None
    assert state.overlay.lines[0][2] == draw_tools.BAD
    ui.screenshot("internal_line_bad_preview")
    # Place a valid third point and double-click it to finish open line.
    yield from ui.click((0.05, 0.05))
    yield from ui.click((0.05, 0.05))

    piece = ui.garment().pieces[0]
    assert len(piece.lines) == 1
    line = piece.lines[0]
    assert not line.closed and len(line.edges) == 2
    p0 = editing.to_table(piece, piece.points[line.edges[0].start])
    p1 = editing.to_table(piece, piece.points[line.edges[0].end])
    close(p1 - p0, (0.1, 0.0), 1e-6)


def test_draw_closed_internal_line_by_clicking_first_point(ui):
    ui.create(BOX)
    ui.tool("draw_line")
    yield
    for pt in [(-0.1, -0.05), (0.08, -0.05), (0.0, 0.08)]:
        yield from ui.click(pt)
    yield from ui.click((-0.1, -0.05))

    piece = ui.garment().pieces[0]
    assert len(piece.lines) == 1
    assert piece.lines[0].closed
    assert len(piece.lines[0].edges) == 3


def test_internal_rectangle_and_ellipse_tools(ui):
    ui.create(BOX)
    ui.tool("rectangle_line")
    yield
    # Drag outside first to check bad preview, then back inside.
    ui.move((-0.15, -0.05))
    yield
    ui.send("LEFTMOUSE", "PRESS")
    yield
    ui.move((0.3, 0.2))
    yield
    assert state.overlay is not None and state.overlay.lines[0][2] == draw_tools.BAD
    ui.move((-0.02, 0.08))
    yield
    assert state.overlay.lines[0][2] == draw_tools.PREVIEW
    ui.send("LEFTMOUSE", "RELEASE")
    yield

    ui.tool("ellipse_line")
    yield
    yield from ui.drag((0.1, 0.02), (0.15, 0.04), shift=True, alt=True)
    ui.screenshot("internal_shapes")

    piece = ui.garment().pieces[0]
    assert len(piece.lines) == 2
    assert all(line.closed for line in piece.lines)
    assert all(e.start_handle is not None for e in piece.lines[1].edges)

    yield from ui.key("Z", oskey=True)
    yield
    assert len(ui.garment().pieces[0].lines) == 1


def test_select_internal_line_panel_and_make_piece(ui):
    ui.create(BOX)
    root = state.root(bpy.context)
    garment = store.load(root)
    line_id = lines.add_rectangle(garment, garment.pieces[0].id, (-0.1, -0.08), (0.1, 0.08))
    store.save(root, garment, undo_message="add line")
    state.garment(bpy.context)

    ui.tool("edit_piece")
    yield
    # Click on the internal line's bottom edge -> selects the line, not the piece.
    yield from ui.click((0.0, -0.08))
    assert state.selection == {line_id}, state.selection

    ui.area.spaces.active.show_region_ui = True
    yield
    ui_region = next(r for r in ui.area.regions if r.type == "UI")
    ui_region.active_panel_category = "Pattern"
    yield
    with ui.context():
        assert line_tools.DESIGNBLENDER_PT_line.poll(bpy.context)

    # Drawing the panel must never modify the stored garment document.
    before_draw = root[store.PROPERTY]
    yield
    assert root[store.PROPERTY] == before_draw

    settings = bpy.context.scene.designblender_line
    settings.fold_angle = math.pi / 2
    with ui.context():
        bpy.ops.ed.undo_push(message="set fold angle")

    scale = bpy.context.preferences.system.ui_scale

    def click_panel(dx, dy):
        ui.at = (round(ui_region.x + dx * scale), round(ui_region.y + ui_region.height - dy * scale))
        ui.send("MOUSEMOVE", "NOTHING")
        yield
        ui.send("LEFTMOUSE", "PRESS")
        yield
        ui.send("LEFTMOUSE", "RELEASE")
        yield

    # Click Valley in the Line panel -> one undo step.
    yield from click_panel(170, 318)
    ui.screenshot("line_panel")
    line = ui.garment().pieces[0].lines[0]
    assert math.isclose(line.fold.angle, math.pi / 2, abs_tol=1e-6)
    assert line.fold.direction == "valley"

    # Click Hole in the Line panel -> one undo step.
    yield from click_panel(40, 271)
    assert ui.garment().pieces[0].lines[0].hole, "clicking Hole checkbox should toggle hole on"
    ui.screenshot("line_hole")

    # One undo restores Hole (keeping Valley); a second undo restores Mountain.
    ui.move((0.0, 0.0))
    yield
    yield from ui.key("Z", oskey=True)
    yield
    line = ui.garment().pieces[0].lines[0]
    assert not line.hole and line.fold.direction == "valley"
    assert math.isclose(line.fold.angle, math.pi / 2, abs_tol=1e-6)
    yield from ui.key("Z", oskey=True)
    yield
    assert ui.garment().pieces[0].lines[0].fold.direction == "mountain"

    # Make Piece creates a new piece and selects it; one undo step removes it.
    with ui.context():
        bpy.ops.designblender.line_to_piece()
    assert len(ui.garment().pieces) == 2
    assert state.selection == {ui.garment().pieces[1].id}
    yield from ui.key("Z", oskey=True)
    yield
    assert len(ui.garment().pieces) == 1


def test_notch_hover_place_drag_and_delete(ui):
    ui.create(BOX)
    root = state.root(bpy.context)
    garment = store.load(root)
    lines.add_line(garment, garment.pieces[0].id, [(-0.1, 0.0), (0.1, 0.0)])
    store.save(root, garment, undo_message="add internal line")
    state.garment(bpy.context)

    ui.tool("notch")
    ui.move((0.0, 0.05))
    yield
    # Hover over bottom outline edge: shows notch_place hover hit.
    ui.move((-0.1, -0.1))
    yield
    yield
    assert state.hover is not None and state.hover.kind == "notch_place", state.hover
    ui.screenshot("notch_hover")

    # Click to place a notch on the outline edge (1/4 along 0.4 m edge).
    yield from ui.click((-0.1, -0.1))
    piece = ui.garment().pieces[0]
    assert len(piece.notches) == 1
    notch_id = piece.notches[0].id
    assert math.isclose(piece.notches[0].position, 0.25, abs_tol=0.02)

    # Click to place a second notch on the internal line edge.
    yield from ui.click((0.0, 0.0))
    assert len(ui.garment().pieces[0].notches) == 2

    # Drag the first notch along the bottom edge to x=0.1 (position 0.75).
    yield from ui.drag((-0.1, -0.1), (0.1, -0.1))
    notch = next(n for n in ui.garment().pieces[0].notches if n.id == notch_id)
    assert math.isclose(notch.position, 0.75, abs_tol=0.03)
    ui.screenshot("notch_after_drag")

    # Undo moves the notch back in one step.
    yield from ui.key("Z", oskey=True)
    yield
    notch = next(n for n in ui.garment().pieces[0].notches if n.id == notch_id)
    assert math.isclose(notch.position, 0.25, abs_tol=0.02)

    # Select the notch in Edit Shape and delete it with X.
    ui.tool("edit_shape")
    yield
    yield from ui.click((-0.1, -0.1))
    assert state.selection == {notch_id}, state.selection
    yield from ui.key("X")
    assert all(n.id != notch_id for n in ui.garment().pieces[0].notches)
    assert len(ui.garment().pieces[0].notches) == 1


def test_click_again_selects_piece_under_line_and_drag_uses_piece(ui):
    ui.create(BOX)
    root = state.root(bpy.context)
    garment = store.load(root)
    piece = garment.pieces[0]
    line_id = lines.add_line(garment, piece.id, [(-.19, -.09), (.19, .14)])
    store.save(root, garment, undo_message="add line")
    ui.tool("edit_piece")
    yield
    yield from ui.click((0, .025))
    assert state.selection == {line_id}
    yield from ui.click((0, .025))
    assert state.selection == {piece.id}, state.selection
    yield from ui.drag((0, .025), (.05, .075), ctrl=True)
    close(ui.garment().pieces[0].layout.position, np.array(piece.layout.position) + (.05, .05), 1e-3)
    yield from ui.key("Z", oskey=True)
    yield
    close(ui.garment().pieces[0].layout.position, piece.layout.position)


def test_line_cancel_redo_and_linked_notch_preview_cancel(ui):
    ui.create(BOX)
    before = state.root(bpy.context)[store.PROPERTY]
    ui.tool("draw_line")
    yield
    yield from ui.click((-.12, -.05))
    yield from ui.click((.1, .08))
    yield from ui.key("ESC")
    assert state.root(bpy.context)[store.PROPERTY] == before
    assert state.overlay is None and state._preview is None
    yield from ui.click((-.12, -.05))
    yield from ui.click((.1, .08))
    yield from ui.key("RET")
    saved = state.root(bpy.context)[store.PROPERTY]
    yield from ui.key("Z", oskey=True)
    yield
    assert state.root(bpy.context)[store.PROPERTY] == before
    yield from ui.key("Z", oskey=True, shift=True)
    yield
    assert state.root(bpy.context)[store.PROPERTY] == saved

    root = state.root(bpy.context)
    garment = store.load(root)
    piece = garment.pieces[0]
    partner = editing.duplicate_pieces(garment, [piece.id], (.05, 0))[0]
    from samples import pair_up
    pair_up(garment)
    editing._mirror_geometry(garment, piece)
    notch_id = lines.add_notch(garment, partner.outline[0].id, .25)
    store.save(root, garment, undo_message="paired notch")
    state.garment(bpy.context)
    ui.tool("notch")
    yield
    curve = editing.to_table(partner, editing.edge_curve(partner, partner.outline[0]))
    start, end = curve[0] * .75 + curve[-1] * .25, curve[0] * .25 + curve[-1] * .75
    ui.move(start)
    yield
    ui.send("LEFTMOUSE", "PRESS")
    yield
    ui.move(end)
    yield
    assert state._preview is not None
    assert all(abs(p.notches[0].position - .75) < .02 for p in ui.garment().pieces)
    before = root[store.PROPERTY]
    yield from ui.key("ESC")
    ui.send("LEFTMOUSE", "RELEASE")
    yield
    assert root[store.PROPERTY] == before
    assert state._preview is None
    yield from ui.drag(start, end)
    assert all(abs(p.notches[0].position - .75) < .02 for p in ui.garment().pieces)
    yield from ui.key("Z", oskey=True)
    yield
    assert all(abs(p.notches[0].position - .25) < .02 for p in ui.garment().pieces)
    yield from ui.key("Z", oskey=True, shift=True)
    yield
    assert all(abs(p.notches[0].position - .75) < .02 for p in ui.garment().pieces)


def test_internal_shape_invoked_before_first_click(ui):
    ui.create(BOX)
    ui.tool("edit_piece")
    ui.move((-.12, -.06))
    yield
    with ui.context():
        result = bpy.ops.designblender.draw_line_shape("INVOKE_DEFAULT", shape="RECTANGLE")
    assert result == {"RUNNING_MODAL"}, result
    yield
    yield from ui.click((-.12, -.06))
    yield from ui.click((.08, .08))
    assert len(ui.garment().pieces[0].lines) == 1
