# SPDX-License-Identifier: Apache-2.0
import math

import numpy as np

from designblender.core import editing, picking


def corners(ui, piece=-1):
    piece = ui.garment().pieces[piece]
    return editing.to_table(piece, [piece.points[e.start] for e in piece.outline])


def close(a, b, tolerance=0.002):
    assert np.allclose(a, b, atol=tolerance), f"{a} is not {b}"


def test_draw_piece_with_clicks(ui):
    ui.tool("draw_piece")
    yield
    for corner in [(-0.2, -0.1), (0.1, -0.1), (0.1, 0.1), (0.0, 0.13)]:
        yield from ui.click(corner)
    ui.move((-0.15, 0.1))
    yield
    ui.screenshot("draw_piece")
    yield from ui.click((-0.2, -0.1))
    close(corners(ui), [(-0.2, -0.1), (0.1, -0.1), (0.1, 0.1), (0.0, 0.13)])
    assert ui.garment().pieces[0].name == "Piece 1"


def test_typed_length_angle_steps_and_enter(ui):
    ui.tool("draw_piece")
    yield
    yield from ui.click((-0.1, 0.0))
    ui.move((0.1, 0.006), shift=True)
    yield
    yield from ui.type("12.5")
    ui.move((0.1, 0.006), shift=True)
    yield
    ui.send("LEFTMOUSE", "PRESS", shift=True)
    yield
    ui.send("LEFTMOUSE", "RELEASE", shift=True)
    yield
    yield from ui.click((0.05, 0.15))
    yield from ui.key("RET")
    points = corners(ui)
    close(points[1] - points[0], (0.125, 0.0), 1e-9)
    assert len(points) == 3


def test_backspace_and_escape(ui):
    ui.tool("draw_piece")
    yield
    yield from ui.click((0.0, 0.0))
    yield from ui.click((0.1, 0.05))
    yield from ui.key("BACK_SPACE")
    yield from ui.click((0.1, -0.05))
    yield from ui.click((0.05, 0.12))
    yield from ui.key("RET")
    close(corners(ui), [(0.0, 0.0), (0.1, -0.05), (0.05, 0.12)])
    yield from ui.click((-0.1, 0.0))
    yield from ui.key("ESC")
    assert len(ui.garment().pieces) == 1


def test_crossed_outline_is_refused(ui):
    ui.tool("draw_piece")
    yield
    for corner in [(0.0, 0.0), (0.1, 0.1), (0.1, 0.03), (0.0, 0.07)]:
        yield from ui.click(corner)
    yield from ui.key("RET")
    assert ui.garment() is None
    yield from ui.key("ESC")


def test_rectangle_by_dragging_then_undo(ui):
    ui.tool("rectangle_piece")
    yield
    yield from ui.drag((-0.1, -0.1), (0.1, 0.05))
    close(picking.piece_bounds(ui.garment().pieces[0]), [(-0.1, -0.1), (0.1, 0.05)])
    yield from ui.drag((0.15, -0.1), (0.2, 0.0), ctrl=True)
    assert [p.name for p in ui.garment().pieces] == ["Piece 1", "Piece 2"]
    yield from ui.key("Z", oskey=True)
    yield
    assert len(ui.garment().pieces) == 1


def test_rectangle_typed_size(ui):
    ui.tool("rectangle_piece")
    yield
    yield from ui.click((-0.1, -0.1))
    ui.move((0.05, 0.05))
    yield
    yield from ui.type("20x10")
    yield from ui.key("RET")
    low, high = picking.piece_bounds(ui.garment().pieces[0])
    close(high - low, (0.2, 0.1), 1e-9)


def test_circle_from_center(ui):
    ui.tool("ellipse_piece")
    yield
    yield from ui.drag((0.0, 0.0), (0.1, 0.03), shift=True, alt=True)
    close(picking.piece_bounds(ui.garment().pieces[0]), [(-0.1, -0.1), (0.1, 0.1)])
    piece = ui.garment().pieces[0]
    close(math.hypot(*editing.edge_curve(piece, piece.outline[0])[0]), 0.1)
