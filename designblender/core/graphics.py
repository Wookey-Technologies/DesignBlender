# SPDX-License-Identifier: Apache-2.0
"""Artwork in a piece's own flat frame."""

import copy
import math
import re

import numpy as np

from . import curves, editing, picking, polylines
from .document import Graphic
from .editing import EditError, _rotation, _vec


def find(garment, graphic_id):
    for piece in garment.pieces:
        for graphic in piece.graphics:
            if graphic.id == graphic_id:
                return piece, graphic
    raise EditError(f"Unknown graphic {graphic_id}")


def _check_image(image):
    if image is not None and (not isinstance(image, str) or not re.fullmatch(r"image-[1-9][0-9]*", image)):
        raise EditError("Graphic image must be an image key")


def add_graphic(garment, piece_id, image=None, name="Graphic", aspect=1.0):
    """Add centered artwork fitting within 60 percent of the piece's bounds."""
    _check_image(image)
    piece = garment.piece(piece_id)
    boxes = [curves.bounds(editing.edge_curve(piece, e)) for e in piece.outline]
    low, high = np.min([b[0] for b in boxes], axis=0), np.max([b[1] for b in boxes], axis=0)
    if not math.isfinite(aspect) or aspect <= 0:
        raise EditError("Image proportions must be positive")
    width = min((high[0] - low[0]) * 0.6, (high[1] - low[1]) * 0.6 * aspect)
    graphic = Graphic(garment.new_id("graphic"), name, image, _vec((low + high) / 2), 0.0,
                      float(width), float(width / aspect))
    piece.graphics.append(graphic)
    return graphic


def set_graphic(garment, graphic_id, **values):
    """Set artwork fields without changing its piece's linked partner."""
    _, graphic = find(garment, graphic_id)
    allowed = {"name", "image", "visible", "position", "rotation", "width", "height"}
    if values.keys() - allowed:
        raise EditError("Unknown graphic field")
    if "image" in values:
        _check_image(values["image"])
    if 'visible' in values and type(values['visible']) is not bool:
        raise EditError('Graphic visibility must be true or false')
    for key in ("width", "height", "rotation"):
        if key in values and (not math.isfinite(values[key]) or (key != "rotation" and values[key] <= 0)):
            raise EditError(f"Graphic {key} must be {'finite' if key == 'rotation' else 'positive'}")
    if "position" in values:
        values["position"] = _vec(values["position"])
        if not all(math.isfinite(v) for v in values["position"]):
            raise EditError("Graphic position must be finite")
    for key, value in values.items():
        setattr(graphic, key, value)


def reorder_graphic(garment, graphic_id, index):
    piece, graphic = find(garment, graphic_id)
    piece.graphics.remove(graphic)
    piece.graphics.insert(max(0, min(index, len(piece.graphics))), graphic)


def duplicate_graphic(garment, graphic_id):
    piece, graphic = find(garment, graphic_id)
    duplicate = copy.deepcopy(graphic)
    duplicate.id = garment.new_id("graphic")
    piece.graphics.insert(piece.graphics.index(graphic) + 1, duplicate)
    return duplicate


def delete_graphic(garment, graphic_id):
    piece, graphic = find(garment, graphic_id)
    piece.graphics.remove(graphic)


def corners(graphic):
    """Local corners, counterclockwise from the image's bottom left."""
    offsets = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * (graphic.width / 2, graphic.height / 2)
    return offsets @ _rotation(graphic.rotation).T + graphic.position


def uv(graphic, points):
    """Image coordinates, with the top at V = 1."""
    return (np.asarray(points) - graphic.position) @ _rotation(graphic.rotation) / (graphic.width, graphic.height) + 0.5


def on_cloth(piece, local):
    table = editing.to_table(piece, local)
    if not polylines.contains(picking.path_polyline(piece, piece.outline), [table])[0]:
        return False
    return not any(polylines.contains(picking.path_polyline(piece, line.edges), [table])[0]
                   for line in piece.lines if line.hole)


def top_piece(garment, pointer):
    """The top piece under a table point, looking through holes."""
    return next((piece for piece in reversed(garment.pieces)
                 if on_cloth(piece, editing.to_local(piece, pointer))), None)


def pick(garment, pointer):
    """The top graphic at a table point on cloth, or None."""
    piece = top_piece(garment, pointer)
    if piece is not None:
        local = editing.to_local(piece, pointer)
        for graphic in reversed(piece.graphics):
            if np.all((uv(graphic, local) >= 0) & (uv(graphic, local) <= 1)):
                return piece, graphic
    return None


def reframe(piece, origin, angle):
    """Convert artwork to a new local frame without moving it on the cloth."""
    from . import buttons
    buttons.reframe(piece, origin, angle)
    from . import steam
    steam.transform(piece, _rotation(-angle), offset=-np.asarray(origin) @ _rotation(angle))
    piece.print_x, piece.print_y = _vec((np.array([piece.print_x, piece.print_y]) - origin) @ _rotation(angle))
    for graphic in piece.graphics:
        graphic.position = _vec((np.array(graphic.position) - origin) @ _rotation(angle))
        graphic.rotation = math.remainder(graphic.rotation - angle, math.tau)


def transform(piece, matrix, pivot=(0.0, 0.0), offset=(0.0, 0.0), *, side=None):
    """Transform artwork with cloth. Uneven scale stretches each side by its own direction.

    A rectangle cannot represent shear: its width and height use the lengths
    of the transformed side vectors; its turn follows the width direction.
    """
    from . import buttons
    buttons.transform(piece, matrix, pivot, offset, side=side)
    from . import steam
    steam.transform(piece, matrix, pivot, offset, side=side)
    for graphic in piece.graphics:
        own_matrix, own_pivot, own_offset = matrix, pivot, offset
        if side is not None and graphic.position[0] * side < 0:
            flip = np.diag([-1.0, 1.0])
            own_matrix, own_pivot, own_offset = flip @ matrix @ flip, flip @ pivot, flip @ offset
        position = own_matrix @ (np.array(graphic.position) - own_pivot) + own_pivot + own_offset
        if side is not None and abs(graphic.position[0]) < 1e-12:
            position[0] = 0
        graphic.position = _vec(position)
        axes = own_matrix @ _rotation(graphic.rotation)
        graphic.width *= float(np.linalg.norm(axes[:, 0]))
        graphic.height *= float(np.linalg.norm(axes[:, 1]))
        graphic.rotation = math.atan2(axes[1, 0], axes[0, 0])


def transfer(garment, graphic_id, piece_id):
    """Hand artwork to another piece, preserving its position and turn on the table."""
    source, graphic = find(garment, graphic_id)
    target = garment.piece(piece_id)
    if source is target:
        return
    graphic.position = _vec(editing.to_local(target, editing.to_table(source, graphic.position)))
    graphic.rotation = math.remainder(graphic.rotation + source.layout.rotation - target.layout.rotation, math.tau)
    source.graphics.remove(graphic)
    target.graphics.append(graphic)


def overlaps(piece, graphic):
    """Whether the rectangle covers any cloth, including around cutouts."""
    def area(edges):
        path = uv(graphic, editing.to_local(piece, picking.path_polyline(piece, edges)))
        for axis, bound, sign in ((0, 0, 1), (0, 1, -1), (1, 0, 1), (1, 1, -1)):
            clipped = []
            for a, b in zip(path, np.roll(path, -1, axis=0)):
                inside_a, inside_b = sign * (a[axis] - bound) >= 0, sign * (b[axis] - bound) >= 0
                if inside_a:
                    clipped.append(a)
                if inside_a != inside_b:
                    clipped.append(a + (b - a) * ((bound - a[axis]) / (b[axis] - a[axis])))
            path = np.array(clipped).reshape(-1, 2)
        return abs(float(np.sum(path[:, 0] * np.roll(path[:, 1], -1) - path[:, 1] * np.roll(path[:, 0], -1)))) / 2
    return area(piece.outline) - sum(area(line.edges) for line in piece.lines if line.hole) > 1e-12


def split(garment, source, target):
    """Keep the complete image on each cut half that overlaps it."""
    from . import buttons
    buttons.split(garment, source, target)
    originals = source.graphics
    target.graphics = []
    source.graphics = []
    for graphic in originals:
        retained = overlaps(source, graphic)
        if retained:
            source.graphics.append(graphic)
        if overlaps(target, graphic):
            other = copy.deepcopy(graphic) if retained else graphic
            if retained:
                other.id = garment.new_id("graphic")
            target.graphics.append(other)


from .sizes import bind as _bind_sizes
_bind_sizes(globals(), geometry=('set_graphic',), shared=('add_graphic', 'duplicate_graphic', 'delete_graphic', 'transfer'))
