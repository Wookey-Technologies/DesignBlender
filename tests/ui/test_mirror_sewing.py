# SPDX-License-Identifier: Apache-2.0
"""Mirror sewing through the window event queue, including shared Undo."""
import bpy

from designblender.blender import fabric_panels, state, store
from designblender.core import document, lines, mirror_sewing, mirroring, sewing, sizes, symmetry
from panel_helpers import find_property
from test_fabric_panels import _drag_slider, _find_slider, _open_sidebar
from test_shape_tools import saved, start_drag, undo_redo


def create(ui, current="Base"):
    g = ui.create(((-.3, -.1), (-.2, .1)), ((.05, -.1), (.25, .1)))
    root = state.root(bpy.context)
    mirroring.mirror_copy(g, [g.pieces[0].id])
    symmetry.make_symmetric(g, g.pieces[1].id)
    sizes.from_percent(g, {"Small": 90, "Large": 110})
    sizes.switch(g, current)
    root.location, root.rotation_euler, root.scale = (.7, -.2, .4), (.3, -.2, .6), (1.3, .8, 1.1)
    bpy.context.view_layer.update()
    store.save(root, g)
    bpy.context.scene.designblender_mirror_sewing = True
    with ui.context():
        bpy.ops.designblender.frame_pattern(everything=True)
        bpy.ops.view2d.zoom_out()
        bpy.ops.ed.undo_push(message="Ready mirror sewing")
    return g


def at(ui, piece, edge, fraction):
    return sewing.place_position(ui.garment(), (ui.garment().pieces[piece].outline[edge].id, fraction))


def check(ui, count=2):
    g = ui.garment()
    sizes.validate(g)
    for size in g.sizes:
        view = sizes.at_size(g, size.name)
        document.validate(view)
        assert len(view.seams) == count, (size.name, len(g.pieces), view.seams, bpy.context.scene.designblender_mirror_sewing)
        if count == 2:
            assert len(mirror_sewing.with_images(view, [view.seams[0].id])) == 2


def test_mirror_sewing_preview_switch_escape_all_sizes_and_transformed_garment(ui):
    assert bpy.context.scene.designblender_mirror_sewing
    for current in ("Base", "Small", "Large"):
        create(ui, current)
        ui.tool("sew")
        yield
        before = saved()
        yield from ui.click(at(ui, 0, 1, .2))
        ui.move(at(ui, 1, 1, .2))
        yield
        both = len(state.overlay.lines)
        assert both > 0
        ui.screenshot("mirror_sewing_preview_" + current)
        yield from ui.key("M")
        assert not bpy.context.scene.designblender_mirror_sewing
        assert len(state.overlay.lines) < both
        yield from ui.key("M")
        assert len(state.overlay.lines) == both
        yield from ui.key("ESC")
        assert saved() == before and state.overlay is None
        yield from ui.click(at(ui, 0, 1, .2))
        yield from ui.click(at(ui, 1, 1, .2))
        check(ui)
        yield from undo_redo(ui, before)
        # Switching off in the tool creates exactly the one chosen seam.
        with ui.context():
            bpy.ops.ed.undo()
        yield
        yield from ui.click(at(ui, 0, 1, .2))
        yield from ui.key("M")
        yield from ui.click(at(ui, 1, 1, .2))
        check(ui, 1)
        bpy.context.scene.designblender_mirror_sewing = True


def test_mirror_sewing_partial_internal_lines_gathers_and_undo(ui):
    create(ui, "Large")
    root = state.root(bpy.context)
    g = store.load(root)
    back = g.pieces[1]
    line_id = lines.add_line(g, back.id, [(.09, -.08), (.09, .08)])
    line = next(l for l in g.piece(back.id).lines if l.id == line_id)
    store.save(root, g)
    with ui.context():
        bpy.ops.ed.undo_push(message="Internal sewing lines")
    ui.tool("sew_part")
    yield
    before = saved()
    yield from ui.click(at(ui, 0, 1, .1), ctrl=True)
    ui.move(at(ui, 0, 1, .5))
    yield
    yield from ui.click(at(ui, 0, 1, .5), ctrl=True)
    yield from ui.click(sewing.place_position(ui.garment(), (line.edges[0].id, .1)), ctrl=True)
    ui.move(sewing.place_position(ui.garment(), (line.edges[0].id, .95)), ctrl=True)
    yield
    ui.screenshot("mirror_sewing_internal_preview")
    yield from ui.click(sewing.place_position(ui.garment(), (line.edges[0].id, .95)), ctrl=True)
    check(ui)
    a, b = ui.garment().seams[0].a, ui.garment().seams[0].b
    assert abs(sewing.side_length(ui.garment(), a) - sewing.side_length(ui.garment(), b)) > .01
    yield from undo_redo(ui, before)


def test_mirror_sewing_slide_reverse_delete_escape_and_undo(ui):
    create(ui)
    ui.tool("sew")
    yield
    yield from ui.click(at(ui, 0, 1, .2))
    yield from ui.click(at(ui, 1, 1, .2))
    ui.tool("edit_seam")
    yield
    before = saved()
    yield from start_drag(ui, at(ui, 0, 1, 1), at(ui, 0, 1, .65))
    ui.screenshot("mirror_sewing_slide_preview")
    g = ui.garment()
    assert len(mirror_sewing.with_images(g, [g.seams[0].id])) == 2
    yield from ui.key("ESC")
    ui.send("LEFTMOUSE", "RELEASE")
    yield
    assert saved() == before
    yield from ui.drag(at(ui, 0, 1, 1), at(ui, 0, 1, .65), ctrl=True)
    check(ui)
    assert ui.garment().seams[0].a[0].end < .8
    yield from undo_redo(ui, before)
    before = saved()
    yield from ui.key("F")
    check(ui)
    yield from undo_redo(ui, before)
    before = saved()
    yield from ui.key("X")
    check(ui, 0)
    yield from undo_redo(ui, before)


def test_mirror_sewing_copy_fold_and_zipper_fields_undo_escape(ui):
    g = ui.create(((-.3, -.1), (-.2, .1)), ((.05, -.1), (.25, .1)))
    root = state.root(bpy.context)
    symmetry.make_symmetric(g, g.pieces[1].id)
    sewing.add_seam(g, [document.Span(g.pieces[0].outline[1].id)], [document.Span(g.pieces[1].outline[1].id)])
    sizes.from_percent(g, {"Small": 90, "Large": 110})
    store.save(root, g)
    bpy.context.scene.designblender_mirror_sewing = True
    state.selection.clear()
    state.selection.add(g.pieces[0].id)
    ui.tool("edit_piece")
    with ui.context():
        bpy.ops.designblender.frame_pattern(everything=True)
        bpy.ops.view2d.zoom_out()
        bpy.ops.ed.undo_push(message="Sewn mirror source")
    yield
    yield from ui.click((-.25, 0))
    assert state.selection == {g.pieces[0].id}
    ui.screenshot("mirror_sewing_copy_source")
    before = saved()
    yield from ui.key("D", alt=True)
    assert len(ui.garment().pieces) == 3, (state.selection, bpy.context.scene.designblender_mirror_sewing)
    check(ui)
    yield from undo_redo(ui, before)
    state.selection.clear()
    state.selection.add(ui.garment().seams[0].id)
    ui.tool("edit_seam")
    with ui.context():
        bpy.ops.designblender.toggle_zipper('EXEC_DEFAULT', True)
    yield
    sidebar = yield from _open_sidebar(ui)
    with ui.context():
        bpy.ops.designblender.frame_pattern(everything=True)
        bpy.ops.view2d.zoom_out()
        bpy.ops.view2d.zoom_out()
    ui.screenshot("mirror_sewing_options")
    for group, field, delta in (("zipper", "closed", -30), ("seam", "angle", 30)):
        settings = getattr(bpy.context.scene, "designblender_" + group)
        read = lambda: getattr(settings, field)
        before = saved()
        _, y = yield from find_property(ui, sidebar, field)
        pos = yield from _find_slider(ui, sidebar, read, y, y - 1, dx=delta)
        assert pos is not None, (group, field)
        assert saved() == before
        yield from _drag_slider(ui, *pos, dx=delta)
        changed = ui.garment()
        if group == "zipper":
            assert changed.seams[0].zipper.closed < 1
            assert changed.seams[0].zipper == changed.seams[1].zipper
        else:
            assert changed.seams[0].fold.angle > 0
            assert changed.seams[0].fold == changed.seams[1].fold
        yield from undo_redo(ui, before)
        committed = saved()
        yield from _drag_slider(ui, *pos, dx=-20, cancel=True)
        assert saved() == committed
    fabric_panels._forget_field_edit()


def test_mirror_sewing_topstitch_and_attachment_creation_share_one_undo(ui):
    create(ui, "Small")
    ui.tool("edit_shape")
    yield
    yield from ui.click(at(ui, 0, 0, .5))
    before = saved()
    with ui.context():
        bpy.ops.designblender.add_stitch('EXEC_DEFAULT', True)
    yield
    for size in ui.garment().sizes:
        row, = sizes.at_size(ui.garment(), size.name).stitches
        assert len(row.spans) == 2
    yield from undo_redo(ui, before)
    yield from ui.click(at(ui, 0, 2, .5))
    before = saved()
    with ui.context():
        bpy.ops.designblender.add_attachment('EXEC_DEFAULT', True, region="waist")
    yield
    for size in ui.garment().sizes:
        held, = sizes.at_size(ui.garment(), size.name).attachments
        assert len(held.spans) == 2
    ui.screenshot("mirror_sewing_held_bands")
    yield from undo_redo(ui, before)
    state.selection.clear()
    state.selection.add(ui.garment().attachments[0].id)
    before = saved()
    with ui.context():
        bpy.ops.designblender.delete_attachments('EXEC_DEFAULT', True)
    yield
    assert not ui.garment().attachments
    yield from undo_redo(ui, before)
