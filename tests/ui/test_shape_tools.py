# SPDX-License-Identifier: Apache-2.0
"""Shape tools driven through Blender's real window event queue."""
import bpy

from designblender.blender import pattern_editor, state, store
from designblender.core import document, editing, lines, shaping
from panel_helpers import click_property, find_property

BOX = ((-.2, -.15), (.2, .2))


def create(ui):
    ui.create(BOX)
    ui.area.spaces.active.show_region_ui = False
    with ui.context():
        bpy.ops.designblender.frame_pattern(everything=True)
        bpy.ops.view2d.zoom_out()


def saved():
    return state.root(bpy.context)[store.PROPERTY]


def start_drag(ui, a, b):
    ui.move(a)
    yield
    ui.send("LEFTMOUSE", "PRESS")
    yield
    ui.move(b)
    yield


def end_drag(ui):
    ui.send("LEFTMOUSE", "RELEASE")
    yield


def undo_redo(ui, before):
    after = saved()
    assert after != before
    yield from ui.key("Z", oskey=True)
    yield
    assert saved() == before
    yield from ui.key("Z", oskey=True, shift=True)
    yield
    assert saved() == after


def slash(ui):
    root = state.root(bpy.context)
    garment = store.load(root)
    p = garment.pieces[0]
    bottom, top = p.outline[0], p.outline[2]
    lid = lines.add_line(garment, p.id, [(bottom.id, .35), (top.id, .65)])
    store.save(root, garment, undo_message="slash line")
    state.garment(bpy.context)
    return lid


def test_shape_dart_hover_preview_typed_undo_redo_escape(ui):
    create(ui)
    ui.area.spaces.active.show_region_ui = False
    ui.tool("dart")
    ui.move((.1, .05))
    yield
    ui.move((0, -.15))
    yield
    assert state.hover is not None and state.hover.kind == "dart_place"
    with ui.context():
        drawing = pattern_editor.build(ui.garment(), set(), state.hover, lambda v: state.format_length(bpy.context, v))
    assert len(drawing.labels) >= 3  # name plus distances to both ends
    ui.screenshot("shape_dart_hover")
    before = saved()
    yield from start_drag(ui, (0, -.15), (.02, -.04))
    assert state._preview is not None
    assert len(ui.garment().pieces[0].outline) == 7
    ui.screenshot("shape_dart_preview")
    yield from ui.key("ESC")
    yield from end_drag(ui)
    assert saved() == before and state._preview is None and state.overlay is None
    yield from start_drag(ui, (0, -.15), (.02, -.04))
    yield from ui.type("4x11")
    yield from end_drag(ui)
    assert len(ui.garment().seams) == 1
    assert len(ui.garment().pieces[0].outline) == 7
    ui.screenshot("shape_dart_result")
    yield from undo_redo(ui, before)


def test_shape_diamond_preview_result_undo_redo_escape(ui):
    create(ui)
    ui.tool("dart")
    yield
    before = saved()
    yield from start_drag(ui, (0, .02), (.025, .09))
    assert state._preview is not None
    assert ui.garment().pieces[0].lines[0].hole
    ui.screenshot("shape_diamond_preview")
    yield from ui.key("ESC")
    yield from end_drag(ui)
    assert saved() == before
    yield from start_drag(ui, (0, .02), (.025, .09))
    yield from end_drag(ui)
    assert len(ui.garment().seams) == 1
    ui.screenshot("shape_diamond_result")
    yield from undo_redo(ui, before)


def test_shape_spread_end_middle_typed_undo_redo_escape(ui):
    for position, both in (((-.06, -.12), False), ((-.06, .025), True)):
        create(ui)
        slash(ui)
        ui.tool("spread")
        yield
        before = saved()
        yield from start_drag(ui, position, (position[0] - .04, position[1]))
        assert state._preview is not None
        ui.screenshot("shape_spread_both_preview" if both else "shape_spread_end_preview")
        yield from ui.key("ESC")
        yield from end_drag(ui)
        assert saved() == before
        yield from start_drag(ui, position, (position[0] - .04, position[1]))
        yield from ui.type("4")
        yield from end_drag(ui)
        p = ui.garment().pieces[0]
        assert not p.lines
        assert len(p.outline) == (8 if both else 7), len(p.outline)
        ui.screenshot("shape_spread_both_result" if both else "shape_spread_end_result")
        yield from undo_redo(ui, before)


def test_shape_offset_hem_outline_and_line_preview_undo_redo_escape(ui):
    create(ui)
    ui.tool("offset")
    bpy.context.scene.designblender_shape.move_outline = False
    yield
    before = saved()
    yield from start_drag(ui, (0, -.15), (0, -.12))
    assert state._preview is not None
    assert len(ui.garment().pieces[0].lines) == 1
    ui.screenshot("shape_offset_hem_preview")
    yield from ui.key("ESC")
    yield from end_drag(ui)
    assert saved() == before
    yield from start_drag(ui, (0, -.15), (0, -.12))
    yield from end_drag(ui)
    assert ui.garment().pieces[0].lines[0].closed
    ui.screenshot("shape_offset_hem_result")
    yield from undo_redo(ui, before)

    # O toggles to moving the outline during the same mouse gesture.
    before = saved()
    yield from start_drag(ui, (0, -.15), (0, -.18))
    yield from ui.key("O")
    assert state._preview is not None
    ui.screenshot("shape_offset_outline_preview")
    yield from ui.type("2")
    yield from end_drag(ui)
    assert len(ui.garment().pieces[0].lines) == 1
    assert shaping._piece_area(ui.garment().pieces[0]) > .4 * .35
    ui.screenshot("shape_offset_outline_result")
    yield from undo_redo(ui, before)

    # Offset a selected internal line on its signed left side.
    create(ui)
    root = state.root(bpy.context)
    g = store.load(root)
    lines.add_line(g, g.pieces[0].id, [(-.12, 0), (.12, 0)])
    store.save(root, g, undo_message="line")
    before = saved()
    yield from start_drag(ui, (0, 0), (0, -.04))
    yield from ui.type("-3")
    assert state._preview is not None
    ui.screenshot("shape_offset_line_preview")
    yield from end_drag(ui)
    p = ui.garment().pieces[0]
    assert len(p.lines) == 2
    a = editing.to_table(p, p.points[p.lines[1].edges[0].start])
    assert abs(a[1] + .03) < 1e-5, a
    ui.screenshot("shape_offset_line_result")
    yield from undo_redo(ui, before)


def test_shape_refused_preview_recovers_and_escape_leaves_document(ui):
    create(ui)
    ui.tool("dart")
    yield
    before = saved()
    yield from start_drag(ui, (0, -.15), (.02, .16))
    yield from ui.type("4x80")
    assert state._preview is None
    assert state.overlay and "piece" in state.overlay.labels[0][1].lower()
    ui.screenshot("shape_refused_preview")
    for _ in range(4):
        yield from ui.key("BACK_SPACE")
    ui.move((.02, -.04))
    yield
    assert state._preview is not None
    yield from ui.key("ESC")
    yield from end_drag(ui)
    assert saved() == before


def test_shape_cut_context_menu_mouse_selection_undo_redo_escape(ui):
    create(ui)
    lid = slash(ui)
    ui.tool("edit_piece")
    yield
    yield from ui.click((-.06, .025))
    assert state.selection == {lid}, state.selection
    before = saved()
    yield from ui.key("RIGHTMOUSE")
    ui.screenshot("shape_cut_preview")
    yield from ui.key("ESC")
    assert saved() == before
    yield from ui.key("RIGHTMOUSE")
    yield from ui.key("RET")
    yield
    assert len(ui.garment().pieces) == 2
    assert len(ui.garment().seams) == 1
    ui.screenshot("shape_cut_result")
    yield from undo_redo(ui, before)
    document.validate(ui.garment())


def open_shape_panel(ui):
    ui.area.spaces.active.show_region_ui = True
    yield
    region = next(r for r in ui.area.regions if r.type == "UI")
    region.active_panel_category = "Pattern"
    yield
    ui.at = region.x + 80, region.y + 80
    for _ in range(35):
        ui.send("WHEELUPMOUSE", "PRESS")
        yield
    # The Shape header follows the selected line's fold and Make Piece controls.
    _, y = yield from find_property(ui, region, "fold_angle")
    ui.at = (region.x + 30, y - 108)
    ui.send("MOUSEMOVE", "NOTHING")
    yield
    yield from ui.key("LEFTMOUSE")
    return region


def close_shape_panel(ui, region):
    _, y = yield from find_property(ui, region, lambda path: "designblender.dart_tool" in path)
    ui.at = region.x + 30, y + 25
    ui.send("MOUSEMOVE", "NOTHING")
    yield
    yield from ui.key("LEFTMOUSE")


def test_shape_panel_cut_button(ui):
    create(ui)
    lid = slash(ui)
    ui.tool("edit_piece")
    yield
    yield from ui.click((-.06, .025))
    assert state.selection == {lid}
    region = yield from open_shape_panel(ui)
    ui.screenshot("shape_panel")
    before = saved()
    yield from click_property(ui, region, "cut()")
    assert len(ui.garment().pieces) == 2
    assert len(ui.garment().seams) == 1
    ui.screenshot("shape_panel_cut_result")
    ui.move((-.06, .025))
    yield
    yield from undo_redo(ui, before)
    # Selecting the seam closes the Line panel; the join row is below Cut.
    state.selection.clear()
    state.selection.add(ui.garment().seams[0].id)
    yield
    yield
    ui.at = region.x + 80, region.y + 80
    for _ in range(25):
        ui.send("WHEELDOWNMOUSE", "PRESS")
        yield
    yield from click_property(ui, region, "keep_join_line")
    assert bpy.context.scene.designblender_shape.keep_join_line
    ui.screenshot("join_panel")
    before = saved()
    yield from click_property(ui, region, "join_pieces()", x_fraction=.25)
    assert len(ui.garment().pieces) == 1
    assert len(ui.garment().pieces[0].lines) == 1
    assert state.selection == {ui.garment().pieces[0].id}
    ui.screenshot("join_panel_result")
    ui.move((-.06, .025))
    yield
    yield from undo_redo(ui, before)
    bpy.context.scene.designblender_shape.keep_join_line = False
    yield from close_shape_panel(ui, region)


def test_shape_cut_gap_lets_a_dart_pick_either_new_edge(ui):
    create(ui)
    lid = slash(ui)
    ui.tool('edit_piece')
    yield
    yield from ui.click((-.06, .025))
    assert state.selection == {lid}
    before = saved()
    yield from ui.key('RIGHTMOUSE')
    yield from ui.key('RET')
    yield
    garment = ui.garment()
    seam = garment.seams[-1]
    owners = garment.edge_owners()
    ui.tool('dart')
    for number, span in enumerate(seam.a + seam.b):
        piece, edge = owners[span.edge]
        curve = editing.edge_curve(piece, edge)
        ui.move(editing.to_table(piece, (curve[0] + curve[-1]) / 2))
        yield
        assert state.hover is not None and state.hover.kind == 'dart_place'
        assert state.hover.id == span.edge, 'the dart chose the other side of the cut'
        ui.screenshot(f'cut-gap-edge-{number + 1}')
    yield from undo_redo(ui, before)
