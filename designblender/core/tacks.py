# SPDX-License-Identifier: Apache-2.0
"""Threads that hold a point of cloth to another point, or to the body."""

import copy
import math

import numpy as np

from . import buttons, cloth_scale
from .document import BodyPoint, DocumentError, Tack, TackPoint, validate
from .editing import EditError


def minimum_distance(pieces):
    """Separation of the ends of a tack within one piece, in meters."""
    return .005 * cloth_scale.pattern_unit(pieces)


def _finite(value, size):
    return (isinstance(value, (list, tuple)) and len(value) == size
            and all(type(v) in (int, float) and math.isfinite(v) for v in value))


def point_problems(piece, point):
    if not isinstance(point.id, str) or not point.id.startswith('tackpoint-'):
        yield 'must be a tack point ID'
    if not _finite(point.position, 2):
        yield 'position must be a finite 2D point'
    elif not buttons.on_cloth(piece, point.position):
        yield 'must lie inside its piece and outside its holes'


def problems(tack):
    if not isinstance(tack.id, str) or not tack.id.startswith('tack-'):
        yield 'must be a tack ID'
    if type(tack.length) not in (int, float) or not math.isfinite(tack.length) or tack.length < 0:
        yield 'length must be zero or more'
    if (tack.b is None) == (tack.body is None):
        yield 'must hold to one other point of cloth, or to the body'
    if tack.side not in ('front', 'back'):
        yield 'side must be front or back'
    if tack.body is not None:
        body = tack.body
        if not isinstance(body, BodyPoint) or not isinstance(body.mesh, str) or not body.mesh:
            yield 'needs the body it was placed on'
        elif (len(body.vertices) != 3 or any(type(v) is not int or v < 0 for v in body.vertices)
                or not _finite(body.weights, 3) or min(body.weights) < -1e-6
                or max(body.weights) > 1 + 1e-6 or abs(sum(body.weights) - 1) > 1e-6
                or not _finite(body.position, 3)):
            yield 'has an invalid place on the body'


def link_problems(garment):
    """Every tack point belongs to one tack, so neither can be left behind."""
    points = [point.id for piece in garment.pieces for point in piece.tack_points]
    used = [end for tack in garment.tacks for end in (tack.a, tack.b) if end is not None]
    for end in sorted(set(used) - set(points)):
        yield f'{end} is missing from its piece'
    for end in sorted({e for e in used if used.count(e) > 1}):
        yield f'{end} is used by more than one tack end'
    for end in sorted(set(points) - set(used)):
        yield f'{end} has no tack'


def find(garment, tack_id):
    for tack in garment.tacks:
        if tack.id == tack_id:
            return tack
    raise EditError(f'Unknown tack {tack_id}')


def ends(garment, tack):
    """(piece, tack point) for each end on cloth: one for a tack to the body."""
    where = {point.id: (piece, point) for piece in garment.pieces for point in piece.tack_points}
    return [where[end] for end in (tack.a, tack.b) if end is not None]


def _length(value):
    if isinstance(value, bool):
        raise EditError('Tack length must be zero or more')
    try:
        value = float(value)
    except (TypeError, ValueError):
        value = math.nan
    if not math.isfinite(value) or value < 0:
        raise EditError('Tack length must be zero or more')
    return value


def _side(value):
    if value not in ('front', 'back'):
        raise EditError('Choose the front or the back of the cloth')
    return value


def _add(garment, piece_id, position, other_piece_id, other_position, body, length, side):
    def end(pid, where):
        try:
            where = tuple(float(v) for v in where)
        except (TypeError, ValueError):
            where = ()
        piece = garment.piece(pid)
        if not _finite(where, 2) or not buttons.on_cloth(piece, where):
            raise EditError('Place tacks inside the piece and outside its holes')
        point = TackPoint(garment.new_id('tackpoint'), where)
        piece.tack_points.append(point)
        return point.id

    if (other_piece_id is None) == (body is None):
        raise EditError('Choose another point of cloth, or a place on the body')
    first = end(piece_id, position)
    second = None if other_piece_id is None else end(other_piece_id, other_position)
    tack = Tack(garment.new_id('tack'), first, second, copy.deepcopy(body), _length(length),
                _side(side))
    places = [(piece.id, point.position) for piece, point in ends(garment, tack)]
    if len(places) == 2 and places[0][0] == places[1][0]:
        minimum = minimum_distance(garment.pieces)
        if math.dist(places[0][1], places[1][1]) < minimum:
            raise EditError(f'Choose two points at least {minimum * 1000:g} mm apart to tack together')
    garment.tacks.append(tack)
    return tack


def add(garment, piece_id, position, other_piece_id=None, other_position=None, *, body=None, length=0.0,
        side='front'):
    """Tack a flat point to another flat point, or to a BodyPoint.

    Like a pin, a tack is not repeated onto symmetric or linked cloth.
    """
    work = copy.deepcopy(garment)
    _add(work, piece_id, position, other_piece_id, other_position, body, length, side)
    try:
        validate(work)
    except DocumentError as error:
        raise EditError(str(error)) from error
    return _add(garment, piece_id, position, other_piece_id, other_position, body, length, side)


def set_length(garment, tack_id, length):
    """Leave this much thread between the two ends, in meters."""
    find(garment, tack_id).length = _length(length)


def set_side(garment, tack_id, side):
    """Choose the side of the cloth that the two ends meet on."""
    find(garment, tack_id).side = _side(side)


def set_body(garment, tack_id, body):
    """Give a tack to the body its place on another body."""
    tack = find(garment, tack_id)
    if tack.body is None:
        raise EditError('This tack holds two points of cloth')
    work = copy.copy(tack)
    work.body = body
    errors = list(problems(work))
    if errors:
        raise EditError('; '.join(errors))
    tack.body = copy.deepcopy(body)


def delete(garment, tack_ids):
    wanted = frozenset(tack_ids)
    garment.tacks[:] = [tack for tack in garment.tacks if tack.id not in wanted]
    reconcile(garment)


def reconcile(garment):
    """Drop a tack that lost an end, then any end that lost its tack."""
    points = {point.id for piece in garment.pieces for point in piece.tack_points}
    garment.tacks[:] = [tack for tack in garment.tacks
                        if tack.a in points and (tack.b is None or tack.b in points)]
    used = {end for tack in garment.tacks for end in (tack.a, tack.b)}
    for piece in garment.pieces:
        piece.tack_points[:] = [point for point in piece.tack_points if point.id in used]


def place(body, vertices):
    """Where a BodyPoint is now, from the same mesh's current vertices."""
    return np.asarray(body.weights) @ np.asarray(vertices)[list(body.vertices)]


from .sizes import bind as _bind_sizes
_bind_sizes(globals(), shared=('add', 'set_length', 'set_side', 'set_body', 'delete'))
