# SPDX-License-Identifier: Apache-2.0
"""Attachments exercised through Blender's window event queue."""
import bpy

from designblender.blender import attachment_tools, pattern_editor, state, store
from designblender.core import attachments, document, editing, lines, sewing
from panel_helpers import find_property
from test_fabric_panels import _open_sidebar, _find_slider, _drag_slider
from test_shape_tools import start_drag, end_drag, undo_redo

BOX = ((-.2, -.15), (.2, .2))


def saved():
    return state.root(bpy.context)[store.PROPERTY]


def create(ui, hold=True):
    ui.create(BOX)
    root = state.root(bpy.context)
    g = store.load(root)
    if hold:
        attachments.add_attachment(g, [g.pieces[0].outline[0].id], "waist")
    store.save(root, g, undo_message="Ready attachment")
    with ui.context():
        bpy.ops.designblender.frame_pattern(everything=True)
        bpy.ops.view2d.zoom_out()
    return state.garment(bpy.context)


def click_pixel(ui, x, y, **modifiers):
    ui.at = (round(x), round(y))
    ui.send("MOUSEMOVE", "NOTHING")
    yield
    ui.send("LEFTMOUSE", "PRESS", **modifiers)
    yield
    ui.send("LEFTMOUSE", "RELEASE", **modifiers)
    yield
    yield


def test_attachment_sidebar_create_fields_undo_redo_and_escape(ui):
    g = create(ui, hold=False)
    ui.tool("edit_shape")
    yield
    yield from ui.click((0, -.15))
    assert state.selection == {g.pieces[0].outline[0].id}
    sidebar = yield from _open_sidebar(ui)
    ui.screenshot("attachment_sidebar_initial")
    # Attachment follows Seam Allowance in the Pattern tab.
    top = sidebar.y + sidebar.height
    yield from click_pixel(ui, sidebar.x + 22, top - 494)
    ui.at = (sidebar.x + 80, sidebar.y + 80)
    for _ in range(25):
        ui.send("WHEELDOWNMOUSE", "PRESS")
        yield
    yield
    ui.screenshot("attachment_sidebar_open")
    # Choose Hips in the region menu, then create with the actual sidebar button.
    yield from click_pixel(ui, *(yield from find_property(ui, sidebar, 'new_region')))
    yield from ui.key("HOME")
    for _ in range(4):
        yield from ui.key("DOWN_ARROW")
    yield from ui.key("RET")
    assert bpy.context.scene.designblender_attachment.new_region == "hips"
    before = saved()
    yield from click_pixel(ui, *(yield from find_property(ui, sidebar, 'add_attachment()')))
    assert len(ui.garment().attachments) == 1
    held = ui.garment().attachments[0]
    assert held.region == "hips"
    yield from undo_redo(ui, before)
    ui.tool("attachment")
    yield
    yield from ui.click((0, -.13))
    assert state.selection == {held.id}
    ui.at = (sidebar.x + 80, sidebar.y + 80)
    for _ in range(25):
        ui.send("WHEELDOWNMOUSE", "PRESS")
        yield
    yield

    def field_drag(name, read):
        before = saved()
        original = read()
        _, y = yield from find_property(ui, sidebar, name)
        pos = yield from _find_slider(ui, sidebar, read, y, y - 1)
        assert pos is not None, f"Could not find attachment {name}"
        assert saved() == before, f"Esc probing {name} failed to restore exact JSON"
        yield from _drag_slider(ui, *pos)
        assert read() != original, f"Dragging {name} did not change the field"
        yield from undo_redo(ui, before)
        committed = saved()
        yield from _drag_slider(ui, *pos, cancel=True)
        assert saved() == committed, f"Esc on attachment {name} failed to restore exact JSON"

    with ui.context():
        bpy.ops.designblender.frame_pattern(everything=True)
        bpy.ops.view2d.zoom_out()
    yield
    yield from field_drag("width", lambda: ui.garment().attachments[0].width)
    # Change the selected attachment's region through its separate menu.
    yield from click_pixel(ui, *(yield from find_property(ui, sidebar, 'region')))
    yield from ui.key("HOME")
    yield from ui.key("RET")
    assert ui.garment().attachments[0].region == "neck"
    before = saved()
    _, y = yield from find_property(ui, sidebar, 'automatic')
    yield from click_pixel(ui, sidebar.x + 25, y)
    assert ui.garment().attachments[0].stiffness is not None
    yield from undo_redo(ui, before)
    ui.at = (sidebar.x + 80, sidebar.y + 80)
    for _ in range(25):
        ui.send("WHEELDOWNMOUSE", "PRESS")
        yield
    yield
    yield from field_drag("stiffness", lambda: ui.garment().attachments[0].stiffness)
    before = saved()
    _, y = yield from find_property(ui, sidebar, 'enabled')
    yield from click_pixel(ui, sidebar.x + 25, y)
    assert not ui.garment().attachments[0].enabled
    yield from undo_redo(ui, before)
    ui.screenshot("attachment_fields_disabled")
    before = saved()
    yield from click_pixel(ui, *(yield from find_property(ui, sidebar, 'delete_attachments()')))
    assert ui.garment().attachments == []
    yield from undo_redo(ui, before)
    # Leave the additional panel closed for tests with fixed sidebar positions.
    _, y = yield from find_property(ui, sidebar, 'new_region')
    yield from click_pixel(ui, sidebar.x + 22, y + 30)
    ui.screenshot("attachment_sidebar_closed")


def test_attachment_mouse_picking_preserves_edges_pieces_and_seams(ui):
    g = create(ui)
    a = g.attachments[0]
    root = state.root(bpy.context)
    g = store.load(root)
    p = g.pieces[0]
    seam = sewing.add_seam(g, [document.Span(p.outline[0].id)], [document.Span(p.outline[2].id)])
    lines.add_line(g, p.id, [(-.15, -.09), (.15, -.09)])
    store.save(root, g, undo_message="Seam beside held band")
    ui.tool("attachment")
    yield
    yield from ui.click((0, -.13))
    assert state.selection == {a.id}, state.selection
    ui.screenshot("attachment_selected_band")
    ui.tool("edit_seam")
    yield
    yield from ui.click((0, -.15))
    assert state.selection == {seam.id}
    ui.tool("edit_shape")
    yield
    yield from ui.click((0, -.15))
    assert state.selection == {g.pieces[0].outline[0].id}
    yield from ui.click((0, -.13))
    assert state.selection == {a.id}
    ui.tool("edit_piece")
    yield
    yield from ui.click((0, -.13))
    assert state.selection == {g.pieces[0].id}
    ui.tool("attachment")
    yield
    yield from ui.click((0, -.13))
    before = saved()
    yield from ui.key("X")
    assert ui.garment().attachments == []
    yield from undo_redo(ui, before)


def test_attachment_split_merge_dart_cancel_undo_redo(ui):
    g = create(ui)
    ui.tool("edit_shape")
    yield
    before = saved()
    yield from ui.click((0, -.15), ctrl=True)
    assert len(ui.garment().attachments[0].spans) == 2
    yield from undo_redo(ui, before)
    ui.tool("edit_shape")
    yield
    yield from ui.click((0, -.15))
    before = saved()
    yield from ui.key("X")
    assert len(ui.garment().attachments[0].spans) == 1
    yield from undo_redo(ui, before)
    # Return to the original edge for a dart crossing the held line.
    yield from ui.key("Z", oskey=True)
    yield
    yield from ui.key("Z", oskey=True)
    yield
    assert len(ui.garment().pieces[0].outline) == 4
    ui.tool("dart")
    yield
    before = saved()
    yield from start_drag(ui, (0, -.15), (0, -.04))
    assert state._preview is not None
    yield from ui.key("ESC")
    yield from end_drag(ui)
    assert saved() == before
    yield from start_drag(ui, (0, -.15), (0, -.04))
    yield from ui.type("4x11")
    yield from end_drag(ui)
    assert len(ui.garment().attachments[0].spans) == 2
    yield from undo_redo(ui, before)
    ui.screenshot("attachment_dart")


def test_attachment_duplicate_and_piece_delete_undo_redo(ui):
    g = create(ui)
    ui.tool("edit_piece")
    yield
    yield from ui.click((0, .05))
    before = saved()
    ui.move((0, 0))
    yield
    yield from ui.key("D", shift=True)
    ui.move((.1, 0))
    yield
    yield from ui.type("50")
    yield from ui.key("RET")
    assert len(ui.garment().attachments) == 2
    yield from undo_redo(ui, before)
    # Undo prunes the copy's transient selection; select it again after redo.
    with ui.context():
        bpy.ops.designblender.frame_pattern(everything=True)
    yield
    copy = ui.garment().pieces[-1]
    center = editing.to_table(copy, (0, .05))
    yield from ui.click(center)
    assert state.selection == {copy.id}, state.selection
    before = saved()
    yield from ui.key("X")
    assert len(ui.garment().attachments) == 1
    yield from undo_redo(ui, before)


def test_attachment_spread_cut_and_line_delete_with_mouse_undo_redo_escape(ui):
    from test_shape_tools import slash
    create(ui)
    slash(ui)
    ui.tool("spread")
    yield
    before = saved()
    yield from start_drag(ui, (-.06, .025), (-.10, .025))
    assert len(ui.garment().attachments[0].spans) == 3
    yield from ui.key("ESC")
    yield from end_drag(ui)
    assert saved() == before
    yield from start_drag(ui, (-.06, .025), (-.10, .025))
    yield from ui.type("4")
    yield from end_drag(ui)
    assert len(ui.garment().attachments[0].spans) == 3
    yield from undo_redo(ui, before)
    ui.screenshot("attachment_spread")

    create(ui)
    lid = slash(ui)
    root = state.root(bpy.context)
    g = store.load(root)
    p = g.pieces[0]
    line = next(l for l in p.lines if l.id == lid)
    held = attachments.add_attachment(g, [e.id for e in line.edges], "other")
    old_edge = held.spans[0].edge
    store.save(root, g, undo_message="Held slash")
    ui.tool("edit_piece")
    yield
    yield from ui.click((-.06, .025))
    assert state.selection == {lid}
    before = saved()
    yield from ui.key("RIGHTMOUSE")
    yield from ui.key("ESC")
    assert saved() == before
    yield from ui.key("RIGHTMOUSE")
    yield from ui.key("RET")
    yield
    assert len(ui.garment().pieces) == 2
    remapped = next(a for a in ui.garment().attachments if a.id == held.id)
    assert remapped.spans[0].edge != old_edge
    assert remapped.spans[0].start > remapped.spans[0].end
    yield from undo_redo(ui, before)
    ui.screenshot("attachment_cut_reversed")

    create(ui, hold=False)
    lid = slash(ui)
    root = state.root(bpy.context)
    g = store.load(root)
    line = g.pieces[0].lines[0]
    attachments.add_attachment(g, [e.id for e in line.edges], "other")
    store.save(root, g, undo_message="Held line")
    ui.tool("edit_piece")
    yield
    yield from ui.click((-.06, .025))
    assert state.selection == {lid}
    before = saved()
    yield from ui.key("X")
    assert ui.garment().attachments == []
    yield from undo_redo(ui, before)


def test_attachment_curved_internal_mirrored_and_disabled_bands_screenshot(ui):
    ui.create(((-.3, -.2), (-.02, .2)), ((.02, -.2), (.3, .2)))
    root = state.root(bpy.context)
    g = store.load(root)
    left, right = g.pieces
    left.name, right.name = "Curved waistband", "Mirrored / disabled"
    editing.set_curved(g, left.outline[2].id, True)
    editing.set_handles(g, left.outline[2].id, (-.08, .04), (.08, .04))
    a = attachments.add_attachment(g, [left.outline[2].id], "waist")
    lid = lines.add_line(g, left.id, [(-.26, 0), (-.06, 0)])
    internal = next(l for l in left.lines if l.id == lid)
    b = attachments.add_attachment(g, [e.id for e in internal.edges], "chest")
    b.width = .02
    right.points = {pid: (-x, y) for pid, (x, y) in right.points.items()}
    c = attachments.add_attachment(g, [right.outline[2].id], "hips")
    c.enabled = False
    sewing.add_seam(g, [document.Span(left.outline[1].id)], [document.Span(right.outline[1].id)])
    store.save(root, g, undo_message="Attachment drawing examples")
    ui.tool("attachment")
    yield
    with ui.context():
        bpy.ops.designblender.frame_pattern(everything=True)
        bpy.ops.view2d.zoom_out()
    yield
    yield from ui.click((-.16, .215))
    assert state.selection == {a.id}
    yield from ui.click((-.16, .012))
    assert state.selection == {b.id}
    yield from ui.click((.16, .185))
    assert state.selection == {c.id}
    ui.screenshot("attachment_curved_internal_mirrored_disabled")
