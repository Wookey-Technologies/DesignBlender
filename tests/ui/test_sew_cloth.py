# SPDX-License-Identifier: Apache-2.0
"""Sewing on the displayed cloth through Blender's window event queue."""

import bpy
import numpy as np
from mathutils import Vector

import odd_avatars
from designblender.blender import hidden_pieces, pattern_editor, select_tools, sew_cloth, shape_object, state, store
from designblender.core import sewing
from test_cloth_drag import move
from test_select_cloth import panels, ready, show, view


def _click(ui, point, **keys):
    move(ui, point, **keys)
    yield
    yield from ui.key("LEFTMOUSE", **keys)


def _shirt(ui, form):
    for obj in bpy.context.scene.objects:
        obj.hide_set(obj != form)
    bpy.context.scene.designblender.body = form
    bpy.context.view_layer.update()
    with ui.context():
        assert bpy.ops.designblender.add_starter(kind="shirt") == {"FINISHED"}
    root = state.root(bpy.context)
    garment = store.load(root)
    mesh, positions, _ = shape_object.starting_shape(root, garment)
    by = {piece.name: piece for piece in garment.pieces}
    # Open the front and back of one sleeve and half the neck (including the button band).
    starts = [by[name].outline[i].id for name, i in (("Left Front", 3), ("Back", 5), ("Left Front", 6))]
    joins = [seam for seam in garment.seams if seam.a[0].edge in starts]
    assert len(joins) == 3
    for seam in joins:
        garment.seams.remove(seam)
    store.save(root, garment)
    # Give the sleeve room beside the armhole.
    for name in ("Left Sleeve", "Left Cuff"):
        positions[mesh.vertex_piece == mesh.pieces.index(by[name].id), 0] += .065
    shape_object.move(shape_object.find(root), positions)
    return joins, mesh, positions


def _place(span):
    return span.edge, .7 * span.start + .3 * span.end


def _world(mesh, positions, span):
    edge, fraction = _place(span)
    path = positions[mesh.edge_vertices[edge]]
    along = np.linspace(0, 1, len(path))
    return np.array([np.interp(fraction, along, axis) for axis in path.T])


def _turn(ui, front, stand):
    with ui.context():
        region = bpy.context.region_data
        # Look over the left front to pick the lower edge of the stand.
        eye = Vector((0, -1 if front else 1, .2 if stand else .1))
        region.view_rotation = eye.to_track_quat("Z", "Y")
        region.update()
    yield


def _sew_shirt(ui, joins, mesh, positions):
    for name, seam in zip(("sleeve_front", "sleeve_back", "collar"), joins):
        if name == "collar":
            # Expose the button overlap before picking the short end.
            other = next(p for p in ui.garment().pieces if p.name == "Right Collar Stand")
            hidden_pieces.choose(state.root(bpy.context), [other.id])
            yield
        for side in (seam.a, seam.b):
            for span in side:
                behind = name == "sleeve_back" or (name == "collar" and span is seam.a[-1])
                yield from _turn(ui, not behind, name == "collar" and side is seam.b)
                point = _world(mesh, positions, span)
                move(ui, point)
                yield
                if span is seam.b[-1]:
                    ui.screenshot("sew_cloth_" + name)
                    assert state.overlay.sides == [seam.a, seam.b], (name, state.overlay.sides)
                yield from ui.key("LEFTMOUSE", shift=span is not side[-1])
        created = ui.garment().seams[-1]
        assert (created.a, created.b) == (seam.a, seam.b), (name, created)
        assert state.selection == {created.id} and state.overlay is None


def test_sew_cloth_sleeve_and_collar_match_pattern(ui):
    form = odd_avatars.skin(odd_avatars.person())
    form_name = form.name
    cursor = bpy.context.scene.cursor.location.copy()
    bpy.context.scene.cursor.location = (0, 0, 0)
    guides = bpy.context.scene.designblender_placement.show_guides
    bpy.context.scene.designblender_placement.show_guides = False
    try:
        joins, mesh, positions = _shirt(ui, form)
        ui.tool("sew")
        with ui.context():
            bpy.ops.designblender.frame_pattern(everything=True)
        yield from ready(ui)
        before = state.root(bpy.context)[store.PROPERTY]
        for seam in joins:
            for side in (seam.a, seam.b):
                for span in side:
                    yield from ui.click(sewing.place_position(ui.garment(), _place(span)), shift=span is not side[-1])
            created = ui.garment().seams[-1]
            assert (created.a, created.b) == (seam.a, seam.b), created
        flat = state.root(bpy.context)[store.PROPERTY]
        view(ui, (.15, 0, 1.315), .75, perspective="PERSP")
        yield
        ui.screenshot("sew_cloth_from_pattern")
        assert any(key[2:] == (created.id, "path") for key in select_tools._batches)
        with ui.context():
            for _ in joins:
                bpy.ops.ed.undo()
        yield
        assert state.root(bpy.context)[store.PROPERTY] == before
        ui.tool("sew_cloth")
        yield from ready(ui)
        yield from _sew_shirt(ui, joins, mesh, positions)
        assert state.root(bpy.context)[store.PROPERTY] == flat
        ui.area.ui_type = pattern_editor.TREE_TYPE
        yield
        assert state.selection == {ui.garment().seams[-1].id}
        ui.screenshot("sew_pattern_from_cloth")
    finally:
        bpy.context.scene.designblender.body = None
        bpy.context.scene.cursor.location = cursor
        bpy.context.scene.designblender_placement.show_guides = guides
        bpy.data.objects.remove(bpy.data.objects[form_name], do_unlink=True)


def test_sew_cloth_partial_direction_snap_type_and_cancel(ui):
    g, mesh, positions = panels(gap=.1)
    g.seams.clear()
    # A stretched second panel. Matching lengths must still use the pattern.
    positions[mesh.vertex_piece == 1, 1] *= 1.2
    show(g, mesh, positions)
    view(ui, (.05, 0, 0), 1.45)
    ui.tool("sew_part_cloth")
    yield from ready(ui)
    yield from _click(ui, (0, -.298, 0))
    yield from _click(ui, (0, -.1, 0))
    move(ui, (.1, -.358, 0))
    yield
    preview = state.overlay
    assert preview.snapped
    label = sew_cloth._label(bpy.context, g, preview.sides, preview.point, preview.typed, preview.snapped)
    assert g.pieces[0].name in label and g.pieces[1].name in label and "Snapped" in label, label
    ui.screenshot("sew_cloth_second_start")
    yield from _click(ui, (.1, -.36, 0))
    move(ui, (.1, -.118, 0))
    yield
    ui.screenshot("sew_cloth_partial")
    assert state.overlay.snapped
    yield from ui.key("LEFTMOUSE")
    seam, = ui.garment().seams
    assert len(seam.a) == len(seam.b) == 1
    assert seam.a[0].start == 0 and seam.b[0].start == 1
    assert abs(seam.a[0].end - 1/3) < .01
    assert abs(sewing.side_length(g, seam.a) - sewing.side_length(g, seam.b)) < 1e-6
    yield from ui.key("Z", ctrl=True)
    yield
    assert not ui.garment().seams
    yield from _click(ui, (0, -.294, 0), ctrl=True)
    move(ui, (0, .1, 0))
    yield
    yield from ui.type("25")
    yield from ui.key("RET")
    first, = state.overlay.sides
    assert 0 < first[0].start < .03
    assert abs(sewing.side_length(g, first) - .25) < 1e-6
    yield from _click(ui, (.1, .2, 0))
    yield from ui.key("BACK_SPACE")
    yield from ui.key("ESC")
    assert not ui.garment().seams and state.overlay is None


def test_sew_cloth_back_to_first_path_from_another_piece(ui):
    g, mesh, positions = panels(gap=.1)
    g.seams.clear()
    show(g, mesh, positions)
    view(ui)
    ui.tool("sew_part_cloth")
    yield from ready(ui)
    yield from _click(ui, (0, -.2, 0))
    yield from _click(ui, (0, 0, 0))
    yield from _click(ui, (.1, -.1, 0))
    yield from ui.key("BACK_SPACE")
    yield from ui.key("BACK_SPACE")
    assert state.overlay.point[0] == g.pieces[0].outline[1].id
    yield from _click(ui, (0, .1, 0))
    assert abs(state.overlay.lengths[0] - .3) < .005
    yield from ui.key("ESC")


def test_sew_cloth_repick_first_direction(ui):
    g, mesh, positions = panels(gap=.1)
    g.seams.clear()
    show(g, mesh, positions)
    view(ui)
    ui.tool("sew_cloth")
    yield from ready(ui)
    yield from _click(ui, (0, .2, 0))
    assert state.overlay.sides[0][0].start == 1
    yield from ui.key("BACK_SPACE")
    yield from _click(ui, (0, -.2, 0))
    assert state.overlay.sides[0][0].start == 0
    yield from ui.key("ESC")


def test_sew_cloth_finish_line_at_outline(ui):
    from designblender.blender.delaunay import cdt
    from designblender.core import document, editing, lines, meshing

    g = document.new_garment("Attached line")
    piece = editing.add_rectangle(g, "Panel", (-.2, -.15), (.2, .15))
    lines.add_line(g, piece.id, [(0, -.1), (piece.outline[2].id, .5)])
    mesh = meshing.build(g, cdt)
    show(g, mesh, np.column_stack((mesh.rest, np.zeros(len(mesh.rest)))))
    view(ui)
    ui.tool("sew_part_cloth")
    yield from ready(ui)
    yield from _click(ui, (0, -.05, 0))
    yield from _click(ui, (0, .15, 0))
    [span], = state.overlay.sides
    assert span.edge == piece.lines[0].edges[0].id and span.end == 1, span
    yield from ui.key("ESC")


def test_sew_cloth_occlusion_and_backspace(ui):
    g, mesh, positions = panels(gap=.1)
    g.seams.clear()
    positions[mesh.vertex_piece == 1] += (-.2, 0, .0005)
    root = show(g, mesh, positions)
    view(ui)
    ui.tool("sew_cloth")
    yield from ready(ui)
    yield from _click(ui, (0, 0, 0))
    assert state.overlay is None and sew_cloth._hover is None, "picked through the other panel"
    hidden_pieces.choose(root, [g.pieces[1].id])
    with ui.context():
        bpy.ops.mesh.primitive_plane_add(size=.2, location=(0, 0, .1))
    blocker = bpy.context.object
    bpy.context.scene.designblender.body = blocker
    try:
        yield
        yield from _click(ui, (0, 0, 0), ctrl=True)
        assert state.overlay is None, "picked through the body"
        yield from _click(ui, (-.3, -.3, 0), shift=True)
        yield from _click(ui, (0, -.2, 0), shift=True)
        yield from ui.key("BACK_SPACE")
        yield from ui.key("RET")
        yield from _click(ui, (0, 0, 0))
        assert not ui.garment().seams and len(state.overlay.sides) == 1
        assert len(state.overlay.sides[0]) == 1
        yield from ui.key("ESC")
        assert state.overlay is None
        blocker.hide_set(True)
        yield
        yield from _click(ui, (0, 0, 0))
        assert state.overlay.sides[0][0].edge == g.pieces[0].outline[1].id
        yield from ui.key("ESC")
    finally:
        bpy.context.scene.designblender.body = None
        bpy.data.objects.remove(blocker, do_unlink=True)


def test_sew_cloth_mirrored_corner_to_internal_line(ui):
    from designblender.blender.delaunay import cdt
    from designblender.core import document, editing, lines, meshing, mirroring, sizes

    g = document.new_garment("Mirrored panels")
    left = editing.add_rectangle(g, "Left", (-.48, -.24), (-.02, .24))
    lines.add_line(g, left.id, [(-.22, -.14), (-.22, .14)])
    mirroring.mirror_copy(g, [left.id])
    sizes.from_percent(g, {"Small": 90})
    mesh = meshing.build(g, cdt)
    positions = np.column_stack((mesh.rest, np.zeros(len(mesh.rest))))
    for index, pid in enumerate(mesh.pieces):
        own = mesh.vertex_piece == index
        positions[own, :2] = editing.to_table(g.piece(pid), mesh.rest[own])
    positions[:, 2] = .06 * np.cos(positions[:, 0] * 9)
    show(g, mesh, positions)
    bpy.context.scene.designblender_mirror_sewing = True
    view(ui, distance=1.5)
    ui.tool("sew_part_cloth")
    yield from ready(ui)
    yield from _click(ui, (-.15, -.24, 0))
    yield from _click(ui, (-.02, -.12, 0))
    yield from _click(ui, (-.22, -.14, 0))
    move(ui, (-.22, .11, 0))
    yield
    assert len(state.overlay.mirror) == 2
    yield from ui.key("M")
    assert not state.overlay.mirror
    yield from ui.key("M")
    ui.screenshot("sew_cloth_mirror")
    yield from ui.key("LEFTMOUSE")
    for name in ("Base", "Small"):
        first, other = sizes.at_size(ui.garment(), name).seams
        assert [s.edge for s in first.a] == [e.id for e in left.outline[:2]]
        assert first.b[0].edge == left.lines[0].edges[0].id
        assert other.b[0].edge == g.pairs[0].match[first.b[0].edge]
    yield from ui.key("Z", ctrl=True)
    yield
    assert not ui.garment().seams
