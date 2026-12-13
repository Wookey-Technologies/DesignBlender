# SPDX-License-Identifier: Apache-2.0
import math

import bpy

from designblender.blender import state
from designblender.core import sewing
from designblender.core.document import Span

LEFT = ((-0.2, -0.1), (-0.05, 0.1))
RIGHT = ((0.05, -0.1), (0.2, 0.15))


def edges(ui):
    """IDs of the bottom, right, top and left edges of both pieces."""
    return [[e.id for e in p.outline] for p in ui.create(LEFT, RIGHT).pieces]


def test_sew_two_edges(ui):
    left, right = edges(ui)
    ui.tool("sew")
    yield
    yield from ui.click((-0.05, -0.06))
    ui.move((0.05, -0.06))
    yield
    ui.screenshot("sew")
    yield from ui.click((0.05, -0.06))
    seam, = ui.garment().seams
    assert (seam.a, seam.b) == ([Span(left[1])], [Span(right[3], 1.0, 0.0)]), seam
    assert state.selection == {seam.id}
    ui.move((0.0, 0.0))
    yield
    ui.screenshot("seam")
    # The same edges again are refused.
    yield from ui.click((-0.05, -0.06))
    yield from ui.click((0.05, -0.06))
    assert len(ui.garment().seams) == 1
    yield from ui.key("Z", ctrl=True)
    yield
    assert ui.garment().seams == []


def test_sew_several_edges_to_one(ui):
    left, right = edges(ui)
    ui.tool("sew")
    yield
    yield from ui.click((-0.05, -0.06), shift=True)
    yield from ui.click((-0.08, 0.1), shift=True)
    yield from ui.click((-0.2, 0.0), shift=True)
    yield from ui.key("BACK_SPACE")
    yield from ui.key("RET")
    yield from ui.click((0.05, -0.06))
    seam, = ui.garment().seams
    assert seam.a == [Span(left[1]), Span(left[2])], seam.a
    assert seam.b == [Span(right[3], 1.0, 0.0)]


def test_select_reverse_toggle_and_delete_seam(ui):
    left, right = edges(ui)
    ui.tool("sew")
    yield
    yield from ui.click((-0.05, -0.06))
    yield from ui.click((0.05, -0.06))
    ui.tool("edit_seam")
    yield
    yield from ui.click((0.0, 0.0))
    assert state.selection == set()
    yield from ui.click((0.05, 0.02))
    seam, = ui.garment().seams
    assert state.selection == {seam.id}
    yield from ui.key("F")
    assert ui.garment().seams[0].b == [Span(right[3])]
    with ui.context():
        bpy.ops.designblender.toggle_seam()
    assert not ui.garment().seams[0].enabled
    yield from ui.key("X")
    assert ui.garment().seams == []


def test_escape_leaves_no_seam(ui):
    edges(ui)
    ui.tool("sew")
    yield
    yield from ui.click((-0.05, -0.06))
    yield from ui.key("ESC")
    assert ui.garment().seams == [] and state.overlay is None


def test_sew_part_and_snap_to_first_side_and_undo(ui):
    left, right = edges(ui)
    ui.tool("sew_part")
    yield
    # Click near bottom-right corner of LEFT: snaps to the corner point.
    yield from ui.click((-0.05, -0.098))
    ui.move((-0.05, 0.05))
    yield
    assert state.overlay is not None
    ui.screenshot("sew_part_first")
    yield from ui.click((-0.05, 0.05))
    # Start second side near bottom-left corner of RIGHT: snaps to corner.
    yield from ui.click((0.05, -0.098))
    # Move near 15 cm up (y=0.05): snaps to first side's exact length.
    ui.move((0.05, 0.052))
    yield
    ui.screenshot("sew_part_second")
    yield from ui.click((0.05, 0.052))
    garment = ui.garment()
    seam, = garment.seams
    assert len(seam.a) == 1 and seam.a[0].edge == left[1]
    assert math.isclose(seam.a[0].start, 0.0, abs_tol=1e-6)
    assert math.isclose(seam.a[0].end, 0.75, abs_tol=0.02)
    assert len(seam.b) == 1 and seam.b[0].edge == right[3]
    assert math.isclose(seam.b[0].start, 1.0, abs_tol=1e-6)
    len_a = sewing.side_length(garment, seam.a)
    len_b = sewing.side_length(garment, seam.b)
    assert math.isclose(len_a, len_b, abs_tol=1e-6), (len_a, len_b)
    assert state.selection == {seam.id}
    yield from ui.key("Z", ctrl=True)
    yield
    assert ui.garment().seams == []


def test_sew_part_typing_second_length_keeps_the_first_label(ui):
    edges(ui)
    ui.tool("sew_part")
    yield
    yield from ui.click((-.05, -.05))
    yield from ui.click((-.05, .05))
    first = state.overlay.labels[0][1]
    assert first == state.format_length(bpy.context, sewing.side_length(ui.garment(), state.overlay.sides[0]))
    yield from ui.click((.05, -.1))
    for digit in "0.5":
        yield from ui.type(digit)
        assert state.overlay.labels[0][1] == first, state.overlay.labels
    yield from ui.key("ESC")


def test_sew_part_past_halfway_typed_length_ctrl_back_and_esc(ui):
    left, right = edges(ui)
    ui.tool("sew_part")
    yield
    # Start mid-edge on LEFT right side, leave upward, then go past halfway around top to left edge.
    yield from ui.click((-0.05, -0.05))
    ui.move((-0.05, 0.05))
    yield
    ui.move((-0.125, 0.1))
    yield
    yield from ui.click((-0.2, -0.05))
    # Start second side, then step back with Backspace.
    yield from ui.click((0.05, -0.1))
    yield from ui.key("BACK_SPACE")
    # Click near bottom-left corner with Ctrl held so it does not snap to the corner.
    yield from ui.click((0.05, -0.095), ctrl=True)
    ui.move((0.05, 0.0))
    yield
    # Type an exact length of 30 cm (wraps around top-left corner onto top edge).
    yield from ui.type("30")
    yield from ui.key("RET")
    garment = ui.garment()
    seam, = garment.seams
    assert [s.edge for s in seam.a] == [left[1], left[2], left[3]], seam.a
    assert seam.b[0].edge == right[3] and seam.b[0].start < 0.995, seam.b
    assert math.isclose(sewing.side_length(garment, seam.b), 0.30, abs_tol=1e-6)
    # Step back from second side into first side, then cancel with Esc.
    yield from ui.click((-0.05, -0.05))
    yield from ui.click((-0.05, 0.05))
    yield from ui.key("BACK_SPACE")
    yield from ui.key("ESC")
    assert len(ui.garment().seams) == 1 and state.overlay is None


def test_drag_seam_end_esc_and_undo(ui):
    left, right = edges(ui)
    ui.tool("sew")
    yield
    yield from ui.click((-0.05, -0.06))
    yield from ui.click((0.05, -0.06))
    ui.tool("edit_seam")
    yield
    ui.move((0.0, 0.0))
    yield
    ui.screenshot("seam_selected_handles")
    # Drag end handle of side a around the top-right corner, then cancel with Esc.
    ui.move((-0.05, 0.1))
    yield
    ui.send("LEFTMOUSE", "PRESS")
    yield
    ui.move((-0.08, 0.1))
    yield
    ui.move((-0.125, 0.1))
    yield
    ui.screenshot("seam_drag_preview")
    yield from ui.key("ESC")
    seam, = ui.garment().seams
    assert seam.a == [Span(left[1])] and seam.b == [Span(right[3], 1.0, 0.0)]

    # Drag end handle of side a around the corner onto the top edge and commit.
    yield from ui.drag((-0.05, 0.1), (-0.125, 0.1))
    seam, = ui.garment().seams
    assert [s.edge for s in seam.a] == [left[1], left[2]], seam.a
    assert math.isclose(seam.a[0].start, 0.0, abs_tol=1e-6)
    assert math.isclose(seam.a[1].end, 0.5, abs_tol=0.03)
    assert seam.b == [Span(right[3], 1.0, 0.0)], "other side stays unchanged"
    ui.screenshot("seam_after_drag")
    # One undo step restores it.
    yield from ui.key("Z", ctrl=True)
    yield
    seam, = ui.garment().seams
    assert seam.a == [Span(left[1])] and seam.b == [Span(right[3], 1.0, 0.0)]

    # Drag start handle of side b upward to shorten side b, then undo in one step.
    yield from ui.drag((0.05, -0.1), (0.05, 0.0))
    seam, = ui.garment().seams
    assert seam.a == [Span(left[1])], "side a stays unchanged"
    assert len(seam.b) == 1 and seam.b[0].edge == right[3]
    assert math.isclose(seam.b[0].start, 0.6, abs_tol=0.03)
    assert math.isclose(seam.b[0].end, 0.0, abs_tol=1e-6)
    yield from ui.key("Z", ctrl=True)
    yield
    seam, = ui.garment().seams
    assert seam.b == [Span(right[3], 1.0, 0.0)]
