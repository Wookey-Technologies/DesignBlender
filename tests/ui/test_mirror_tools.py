# SPDX-License-Identifier: Apache-2.0
"""Mirror controls driven by real mouse and keyboard events."""
import bpy
import numpy as np

from designblender.blender import pattern_editor, shape_object, state, store
from designblender.core import document, editing, lines, placement
from panel_helpers import click_property
from test_shape_tools import saved, undo_redo

LEFT = ((-.25, -.15), (-.05, .15))
RIGHT = ((.05, -.15), (.25, .15))


def assert_mirrored(ui):
    g = ui.garment()
    document.validate(g)
    pair = g.pairs[0]
    a, b = g.piece(pair.a), g.piece(pair.b)
    for pid, xy in a.points.items():
        np.testing.assert_allclose(b.points[pair.match[pid]], np.array(xy) * (-1, 1), atol=1e-9)


def open_panel(ui):
    ui.area.spaces.active.show_region_ui = True
    yield
    sidebar = next(r for r in ui.area.regions if r.type == "UI")
    sidebar.active_panel_category = "Pattern"
    yield
    yield
    # Keep the full patterns beside the sidebar in screenshots.
    with ui.context():
        bpy.ops.designblender.frame_pattern(everything=True)
        bpy.ops.view2d.zoom_out()
        bpy.ops.view2d.zoom_out()
        bpy.ops.view2d.zoom_out()
        bpy.ops.view2d.zoom_out()
        bpy.ops.view2d.zoom_out()
        bpy.ops.view2d.pan(deltax=sidebar.width // 2 - 25, deltay=0)
    yield
    return sidebar


def panel_click(ui, sidebar, dx, dy):
    scale = bpy.context.preferences.system.ui_scale
    ui.at = (round(sidebar.x + dx * scale), round(sidebar.y + sidebar.height - dy * scale))
    ui.send("MOUSEMOVE", "NOTHING")
    yield
    ui.send("LEFTMOUSE", "PRESS")
    yield
    ui.send("LEFTMOUSE", "RELEASE")
    yield


def pair_button(source):
    return lambda path: "designblender.pair_pieces(" in path and source.id in path


def test_mirror_copy_alt_d_linked_edits_undo_redo(ui):
    g = ui.create(LEFT)
    a = g.pieces[0]
    root = state.root(bpy.context)
    a.name, a.grain, a.placement = "Left Front", .3, document.Placement(location=(.2, 0, .8))
    editing.set_curved(g, a.outline[1].id, True)
    lines.add_line(g, a.id, [(-.2, -.05), (-.12, .07)])
    lines.add_notch(g, a.outline[2].id, .3)
    store.save(root, g, undo_message="Mirror setup")
    shape_object.sync(root, g)
    with ui.context():
        bpy.ops.ed.undo_push(message="Placed mirror source")
    ui.tool("edit_piece")
    yield
    yield from ui.click((-.17, .04))
    assert state.selection == {a.id}
    before = saved()
    yield from ui.key("D", alt=True)
    assert len(ui.garment().pieces) == 2
    b = ui.garment().pieces[1]
    assert state.selection == {b.id}
    assert b.name == "Right Front"
    assert b.placement.location == (-.2, 0, .8)
    assert_mirrored(ui)
    with ui.context():
        bpy.ops.designblender.frame_pattern(everything=True)
        bpy.ops.view2d.zoom_out()
        bpy.ops.view2d.zoom_out()
    yield
    ui.screenshot("mirror_copy")
    after = saved()
    yield from ui.key("Z", oskey=True)
    yield
    assert saved() == before
    assert shape_object.read(shape_object.find(state.root(bpy.context))).pieces == [a.id]
    yield from ui.key("Z", oskey=True, shift=True)
    yield
    assert saved() == after
    assert shape_object.read(shape_object.find(state.root(bpy.context))).pieces == [a.id, b.id]

    # Move a corner, split the opposite edge, then add a dart from either side.
    ui.tool("edit_shape")
    yield
    before = saved()
    yield from ui.drag((-.25, -.15), (-.27, -.14))
    assert_mirrored(ui)
    assert saved() != before
    yield from undo_redo(ui, before)
    before = saved()
    yield from ui.click((.15, .15), ctrl=True)
    assert [len(p.outline) for p in ui.garment().pieces] == [5, 5]
    assert_mirrored(ui)
    yield from undo_redo(ui, before)
    ui.tool("dart")
    yield
    before = saved()
    yield from ui.drag((-.15, -.145), (-.15, -.07))
    assert len(ui.garment().seams) == 2
    assert_mirrored(ui)
    yield from undo_redo(ui, before)
    ui.tool("edit_piece")
    yield
    yield from ui.click((.17, .05))
    yield from open_panel(ui)
    ui.screenshot("mirror_partner_panel")


def test_mirror_copy_panel_button_and_refusal(ui):
    ui.create(LEFT)
    ui.tool("edit_piece")
    yield
    yield from ui.click((-.15, .05))
    sidebar = yield from open_panel(ui)
    before = saved()
    yield from click_property(ui, sidebar, "mirror_copy()")
    assert len(ui.garment().pieces) == 2
    assert state.selection == {ui.garment().pieces[1].id}
    assert_mirrored(ui)
    ui.move((0, .2))
    yield
    yield from undo_redo(ui, before)
    # Alt+D on a paired piece reports a warning and leaves everything alone.
    yield from ui.click((.1, .05))
    assert state.selection == {ui.garment().pieces[1].id}
    before = saved()
    yield from ui.key("D", alt=True)
    assert saved() == before


def test_mirror_keep_either_shape_and_rematch_buttons(ui):
    for side in (0, 1):
        g = ui.create(LEFT, RIGHT)
        root = state.root(bpy.context)
        b = g.pieces[1]
        b.points[b.outline[2].start] = (.12, .17)
        store.save(root, g, undo_message="Independent shapes")
        ui.area.spaces.active.show_region_ui = False
        ui.tool("edit_piece")
        yield
        # The view may have been panned by the preceding sidebar.
        with ui.context():
            bpy.ops.designblender.frame_pattern(everything=True)
            bpy.ops.view2d.zoom_out()
            bpy.ops.view2d.zoom_out()
        yield
        yield from ui.click((-.15, .05))
        yield from ui.click((.15, .05), shift=True)
        assert len(state.selection) == 2
        sidebar = yield from open_panel(ui)
        source = ui.garment().pieces[side]
        before_points = dict(source.points)
        before = saved()
        yield from click_property(ui, sidebar, pair_button(source))
        assert_mirrored(ui)
        assert ui.garment().piece(source.id).points == before_points
        ui.move((0, .2))
        yield
        yield from undo_redo(ui, before)
        # Select one side and turn shape off, then select both to re-match.
        yield from ui.click((-.15, .05))
        yield from click_property(ui, sidebar, "designblender_mirror.shape")
        assert not ui.garment().pairs[0].shape
        yield from ui.click((.15, .05), shift=True)
        yield
        ui.screenshot("mirror_rematch_choices")
        before = saved()
        # With an existing pair there is no Mirror Copy button above these.
        yield from click_property(ui, sidebar, pair_button(source))
        assert_mirrored(ui)
        ui.move((0, .2))
        yield
        yield from undo_redo(ui, before)


def test_mirror_pair_panel_and_toggles_undo_redo(ui):
    g = ui.create(LEFT, RIGHT)
    root = state.root(bpy.context)
    for p, location in zip(g.pieces, ((.2, 0, .8), (.4, .1, .9))):
        p.placement = document.Placement(location=location)
    store.save(root, g)
    obj = shape_object.sync(root, g)
    shape_object.move(obj, shape_object.read(obj).positions + (0, 0, .1))
    with ui.context():
        bpy.ops.ed.undo_push(message="Placed independent pieces")
    ui.tool("edit_piece")
    yield
    yield from ui.click((-.15, .05))
    yield from ui.click((.15, .05), shift=True)
    sidebar = yield from open_panel(ui)
    ui.screenshot("mirror_pair_choices")
    before = saved()
    yield from click_property(ui, sidebar, pair_button(g.pieces[0]))
    assert len(ui.garment().pairs) == 1
    assert not ui.garment().pairs[0].placement
    assert_mirrored(ui)
    ui.move((0, .2))
    yield
    yield from undo_redo(ui, before)
    yield from ui.click((-.15, .05))
    assert len(state.selection) == 1
    yield
    ui.screenshot("mirror_links")

    before = saved()
    yield from click_property(ui, sidebar, "designblender_mirror.shape")
    assert not ui.garment().pairs[0].shape
    assert not ui.garment().pairs[0].match
    ui.move((0, .2))
    yield
    yield from undo_redo(ui, before)
    # A shape edit while unlinked stays on one side. Re-enable from that side.
    ui.area.spaces.active.show_region_ui = False
    ui.tool("edit_shape")
    yield
    before_edit = saved()
    yield from ui.drag((-.25, .15), (-.27, .17))
    assert saved() != before_edit
    ui.tool("edit_piece")
    yield
    yield from ui.click((-.15, .05))
    sidebar = yield from open_panel(ui)
    before = saved()
    yield from click_property(ui, sidebar, "designblender_mirror.shape")
    assert ui.garment().pairs[0].shape
    assert_mirrored(ui)
    g = ui.garment()
    target = g.pieces[1]
    shape = shape_object.read(shape_object.find(state.root(bpy.context)))
    own = shape.vertex_piece == shape.pieces.index(target.id)
    np.testing.assert_allclose(shape.positions[own], placement.positions(g, target, shape.rest[own]), atol=1e-7)
    ui.screenshot("mirror_rematched")
    ui.move((0, .2))
    yield
    yield from undo_redo(ui, before)

    # The two link toggles are independent, and unpair keeps both shapes.
    # Turning placement on mirrors the selected source and resets the
    # partner's 3D shape. Undo restores its previous placement and drape.
    before = saved()
    # Capture the hand-edited mesh as this toggle's undo baseline.
    with ui.context():
        bpy.context.view_layer.update()
        bpy.ops.ed.undo_push(message="Mirror placement baseline")
    old_shape = shape_object.read(shape_object.find(state.root(bpy.context)))
    yield from click_property(ui, sidebar, "designblender_mirror.placement")
    assert ui.garment().pairs[0].shape and ui.garment().pairs[0].placement
    assert ui.garment().pieces[1].placement.location == (-.2, 0, .8)
    after = saved()
    ui.move((0, .2))
    yield
    yield from ui.key("Z", oskey=True)
    yield
    assert saved() == before
    restored = shape_object.read(shape_object.find(state.root(bpy.context)))
    np.testing.assert_array_equal(restored.positions, old_shape.positions)
    yield from ui.key("Z", oskey=True, shift=True)
    yield
    assert saved() == after
    before = saved()
    yield from click_property(ui, sidebar, "designblender_mirror.placement")
    assert ui.garment().pairs[0].shape and not ui.garment().pairs[0].placement
    ui.move((0, .2))
    yield
    yield from undo_redo(ui, before)
    shapes = [dict(p.points) for p in ui.garment().pieces]
    before = saved()
    yield from click_property(ui, sidebar, "unpair()")
    assert not ui.garment().pairs
    assert [p.points for p in ui.garment().pieces] == shapes
    ui.move((0, .2))
    yield
    yield from undo_redo(ui, before)
