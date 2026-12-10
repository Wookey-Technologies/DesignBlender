# SPDX-License-Identifier: Apache-2.0
import bpy

from designblender.blender import state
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
    yield from ui.key("Z", oskey=True)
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
