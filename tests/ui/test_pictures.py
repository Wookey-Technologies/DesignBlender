# SPDX-License-Identifier: Apache-2.0
import math
from pathlib import Path
import tempfile

import bpy
import numpy as np

import picture_samples as samples
from designblender.blender import pattern_editor, pictures, state, store
from designblender.core import curves, editing
from designblender.core import pictures as core


def _add(ui, seen=samples.seen_from_above):
    """Choose a photograph as the file browser would. Returns where sheet places are on the table."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder, "pattern.png")
        samples.photograph(path, seen)
        with ui.context():
            assert bpy.ops.designblender.add_picture("EXEC_DEFAULT", True, filepath=str(path)) == {"FINISHED"}
        _item().image.pack()
    return lambda points: core.project(core.matrix(pictures.placement(_item())), seen(points))


def _item():
    return pictures.active(state.root(bpy.context))


def _start(ui, name):
    """Press a button of the panel, then point at the canvas."""
    with ui.context():
        assert getattr(bpy.ops.designblender, name)("INVOKE_DEFAULT") == {"RUNNING_MODAL"}


def _undo(ui):
    with ui.context():
        bpy.ops.ed.undo()


def _distance(piece, point):
    """How far a place on the table is from the piece's outline."""
    nearest = []
    for edge in piece.outline:
        path = curves.flatten(editing.to_table(piece, editing.edge_curve(piece, edge)), 0.0001)
        for a, b in zip(path[:-1], path[1:]):
            along = np.clip(np.dot(point - a, b - a) / np.dot(b - a, b - a), 0.0, 1.0)
            nearest.append(math.dist(point, a + along * (b - a)))
    return min(nearest)


def test_picture_set_size_straighten_and_trace(ui):
    place = _add(ui)
    yield
    ui.screenshot("picture_added")
    # Mark the test square roughly, zoom in, put one mark right, then type its size.
    a, b = place(samples.SQUARE[:2])
    _start(ui, "size_picture")
    yield from ui.click(a + (0.02, 0.01))
    yield from ui.click(b)
    ui.screenshot("picture_size_marks")
    ui.move(a)
    yield
    before = pattern_editor.pixel_size(ui.region)
    for _ in range(20):
        ui.send("WHEELUPMOUSE", "PRESS")
        yield
    assert pattern_editor.pixel_size(ui.region) < before * 0.3
    x, y = pattern_editor.to_region(ui.region, a)  # zooming goes to the pointer
    assert max(abs(ui.region.x + x - ui.at[0]), abs(ui.region.y + y - ui.at[1])) < 12, (x, y, ui.at)
    yield from ui.click(a)
    ui.screenshot("picture_size_zoomed")
    yield from ui.type("10")
    ui.screenshot("picture_size_typed")
    yield from ui.key("RET")
    assert abs(math.dist(*place(samples.SQUARE[:2])) - 0.1) < 0.0003, math.dist(*place(samples.SQUARE[:2]))
    # The whole picture is in view again.
    for corner in core.outline(pictures.placement(_item())):
        x, y = pattern_editor.to_region(ui.region, corner)
        assert 0 <= x <= ui.region.width and 0 <= y <= ui.region.height
    _start(ui, "straighten_picture")
    for end in place(samples.GRAIN):
        yield from ui.click(end)
    ui.screenshot("picture_straighten")
    yield from ui.key("RET")
    low, high = place(samples.GRAIN)
    assert abs(low[0] - high[0]) < 0.001
    _undo(ui)
    yield
    low, high = place(samples.GRAIN)
    assert abs(low[0] - high[0]) > 0.005
    with ui.context():
        bpy.ops.ed.redo()
    yield

    _item().locked = True
    saved = tuple(pictures.placement(_item()).warp), tuple(_item().position), _item().width
    ui.tool("draw_piece")
    yield
    for corner in place(samples.FRONT):
        yield from ui.click(corner)
    ui.screenshot("picture_tracing")
    yield from ui.click(place(samples.FRONT)[0])
    ui.tool("edit_curve")
    yield
    piece = ui.garment().pieces[0]
    # Pull both handles of each curved edge onto the drawn line's own.
    for edge, curve in ((piece.outline[2], samples.ARMHOLE), (piece.outline[4], samples.NECK)):
        goal = place(curve)
        yield from ui.drag((goal[0] + goal[3]) / 2, place(samples.along(curve, 3))[1], ctrl=True)
        # Bending moves both handles, so a second look puts both right.
        for index in (1, 2, 1, 2):
            owner, current = ui.garment().edge_owners()[edge.id]
            now = editing.to_table(owner, editing.edge_curve(owner, current))
            yield from ui.drag(now[index], goal[index], ctrl=True)
    state.selection.clear()
    ui.move(place([(0.4, 0.5)])[0])
    yield
    ui.screenshot("picture_traced")
    # The traced piece matches the paper, measured from the paper's own sizes.
    away = [_distance(ui.garment().pieces[0], p) for p in place(samples.outline())]
    assert max(away) < 0.0015, max(away)
    piece = ui.garment().pieces[0]
    corners = [editing.to_table(piece, piece.points[edge.start]) for edge in piece.outline]
    for i, (p, q) in enumerate(zip(corners, np.roll(corners, -1, axis=0))):
        paper = math.dist(samples.FRONT[i], samples.FRONT[(i + 1) % 6])
        assert abs(math.dist(p, q) - paper) < 0.0025, (i, math.dist(p, q), paper)
    assert saved == (tuple(pictures.placement(_item()).warp), tuple(_item().position), _item().width)


def test_locked_picture_stays_out_of_the_way(ui):
    ui.create(((-0.2, -0.1), (0.0, 0.1)), ((0.1, -0.1), (0.3, 0.1)))
    _add(ui)
    yield
    item = _item()
    item.locked = True
    where = pictures.placement(item)
    ui.tool("edit_piece")
    yield
    yield from ui.click((-0.1, 0.0))
    assert state.selection == {ui.garment().pieces[0].id}
    yield from ui.click((0.05, 0.0))  # only the picture is here
    assert not state.selection
    yield from ui.drag((-0.1, 0.0), (-0.1, 0.05), ctrl=True)
    assert abs(ui.garment().pieces[0].layout.position[1] - 0.05) < 0.003
    text = state.root(bpy.context)[store.PROPERTY]
    # With the Pictures tool, a lock also protects it, and the selected piece.
    ui.tool("pictures")
    yield
    yield from ui.drag((0.05, 0.0), (0.2, 0.2))
    for key in ("G", "X", "DEL"):
        yield from ui.key(key)
    assert pictures.placement(_item()) == where
    assert state.root(bpy.context)[store.PROPERTY] == text
    with ui.context():
        for name in ("size_picture", "straighten_picture", "flatten_picture", "remove_picture"):
            assert not getattr(bpy.ops.designblender, name).poll()
    ui.screenshot("picture_locked")


def test_pictures_tool_moves_turns_resizes_and_removes(ui):
    ui.create(((-0.1, -0.1), (0.1, 0.1)))
    _add(ui)
    yield
    document = state.root(bpy.context)[store.PROPERTY]
    ui.tool("pictures")
    yield
    ui.screenshot("picture_handles")
    first = pictures.placement(_item())
    yield from ui.drag(first.position, np.add(first.position, (0.1, 0.05)))
    np.testing.assert_allclose(_item().position, np.add(first.position, (0.1, 0.05)), atol=0.003)
    _undo(ui)
    yield
    assert pictures.placement(_item()) == first
    with ui.context():
        bpy.ops.designblender.frame_pattern(everything=True)
    yield
    # A corner keeps the opposite one in place, and the proportions.
    corners = core.box(first)
    yield from ui.drag(corners[2], corners[0] + (corners[2] - corners[0]) * 0.7)
    now = core.box(pictures.placement(_item()))
    np.testing.assert_allclose(now[0], corners[0], atol=1e-5)
    assert abs(_item().width / first.width - 0.7) < 0.01
    # The round handle turns it about the middle.
    middle = now.mean(axis=0)
    top = (now[2] + now[3]) / 2
    handle = top + (0.0, 2.5 * pattern_editor.snap_distance(bpy.context, ui.region))
    yield from ui.drag(handle, middle + (0.25, 0.0), shift=True)
    assert abs(_item().rotation + math.pi / 2) < 1e-5, _item().rotation
    # Keys take typed values. Esc puts the picture back.
    before = pictures.placement(_item())
    yield from ui.key("G")
    ui.move(middle + (0.2, 0.2))
    yield
    assert pictures.visible(state.root(bpy.context))[0][1] != before
    yield from ui.key("ESC")
    assert pictures.placement(_item()) == pictures.visible(state.root(bpy.context))[0][1] == before
    ui.move(middle + (0.2, 0.0))
    yield
    yield from ui.key("R")
    ui.move(middle + (0.2, 0.02))
    yield
    yield from ui.type("90")
    yield from ui.key("RET")
    assert abs(_item().rotation) < 1e-5, _item().rotation
    yield from ui.key("X")
    assert len(state.root(bpy.context).designblender_pictures) == 0
    _undo(ui)
    yield
    assert len(state.root(bpy.context).designblender_pictures) == 1
    assert state.root(bpy.context)[store.PROPERTY] == document


def test_picture_keys_near_the_middle_change_nothing_until_the_mouse_moves(ui):
    _add(ui)
    yield
    ui.tool("pictures")
    yield
    before = pictures.placement(_item())
    middle, pixel = np.array(before.position), pattern_editor.pixel_size(ui.region)

    def shown():
        return pictures.visible(state.root(bpy.context))[0][1]

    for key in ("S", "R"):
        for away in (0.0, 3.0, 60.0):
            ui.move(middle + (0.0, away * pixel))
            yield
            yield from ui.key(key)
            assert shown() == before, (key, away, shown())
            yield from ui.key("RET")
            np.testing.assert_allclose((_item().width, _item().rotation), (before.width, before.rotation), atol=1e-7)
            np.testing.assert_allclose(_item().position, before.position, atol=1e-6)
        # From the middle outward there is no jump, and then it follows the pointer.
        ui.move(middle)
        yield
        yield from ui.key(key)
        last = shown()
        for away in range(2, 42, 2):
            ui.move(middle + (0.0, away * pixel))
            yield
            now = shown()
            assert abs(now.width / last.width - 1.0) < 0.35 and abs(now.rotation - last.rotation) < 0.2, (key, away)
            last = now
        if key == "S":
            assert last.width > before.width * 2.0
        else:
            ui.move(middle + (-40.0 * pixel, 0.0))
            yield
            assert abs(shown().rotation - math.pi / 2) < 0.1, shown().rotation
        yield from ui.key("ESC")
        assert shown() == before
    # A typed factor works from the middle too.
    ui.move(middle)
    yield
    yield from ui.key("S")
    yield from ui.type("2")
    yield from ui.key("RET")
    assert abs(_item().width / before.width - 2.0) < 1e-6


def test_picture_correct_perspective(ui):
    place = _add(ui, samples.seen_at_an_angle)
    yield
    _start(ui, "flatten_picture")
    for index in (2, 0, 3, 1):  # in any order
        yield from ui.click(place(samples.CORNERS)[index])
    ui.screenshot("picture_perspective_marks")
    yield from ui.key("RET")  # no size yet
    assert pictures.placement(_item()).warp == core.FLAT
    yield from ui.type("42x59.4")
    ui.screenshot("picture_perspective_typed")
    yield from ui.key("RET")
    ui.screenshot("picture_perspective_corrected")
    corners = place(samples.CORNERS)
    np.testing.assert_allclose(corners - corners[0], samples.CORNERS, atol=0.002)
    for part in (samples.SQUARE, samples.FRONT):
        sides = np.hypot(*(place(part) - np.roll(place(part), 1, axis=0)).T)
        np.testing.assert_allclose(sides, np.hypot(*(part - np.roll(part, 1, axis=0)).T), atol=0.0015)
    _undo(ui)
    yield
    assert pictures.placement(_item()).warp == core.FLAT
    # Backspace takes back a mark, then closes the tool.
    _start(ui, "flatten_picture")
    yield from ui.click((0.0, 0.0))
    yield from ui.key("BACK_SPACE")
    yield from ui.key("BACK_SPACE")
    assert state.overlay is None


def test_picture_panel(ui):
    ui.create(((-0.2, -0.1), (0.0, 0.1)))
    _add(ui)
    _item().name = "Front, photographed"
    _add(ui, samples.seen_at_an_angle)
    _item().visible = False
    state.root(bpy.context).designblender_active_picture = 0
    ui.area.spaces.active.show_region_ui = True
    yield
    side = next(r for r in ui.area.regions if r.type == "UI")
    side.active_panel_category = "Pattern"
    yield
    ui.at = (ui.region.x + 300, ui.region.y + 600)
    ui.send("MOUSEMOVE", "NOTHING")
    yield
    with ui.context():
        bpy.ops.wm.call_panel(name="DESIGNBLENDER_PT_pictures", keep_open=True)
    yield
    yield
    ui.screenshot("picture_panel")
    yield from ui.key("ESC")
