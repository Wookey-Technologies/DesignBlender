# SPDX-License-Identifier: Apache-2.0
"""Local rest size, stored independently of the cloth mesh."""

import copy
import math
import re

import numpy as np

from . import sizes
from .document import Steam
from .editing import EditError


def problems(field):
    if field is None:
        return
    if not math.isfinite(field.cell) or field.cell <= 0:
        yield 'Steam cell size must be positive'
    if abs(np.linalg.det(field.axes)) < 1e-12:
        yield 'Steam frame must have two directions'
    for key, value in field.values.items():
        if not re.fullmatch(r'-?(?:0|[1-9][0-9]*),-?(?:0|[1-9][0-9]*)', key):
            yield 'Steam has an invalid cell'
        if not math.isfinite(value) or not -20 <= value <= 40:
            yield 'Steam must be between -20% and 40%'


def grid(piece):
    if piece.steam is not None:
        return copy.deepcopy(piece.steam)
    diagonal = np.linalg.norm(np.ptp(list(piece.points.values()), axis=0))
    return Steam(cell=float(np.clip(diagonal / 100, .001, .01)
                            if diagonal < 1 else max(.01, diagonal / 200)))


def nodes(field, indexes):
    return np.asarray(indexes) * field.cell @ np.asarray(field.axes) + field.origin


def coordinates(field, points):
    return (np.asarray(points) - field.origin) @ np.linalg.inv(field.axes) / field.cell


def sample(field, points):
    points = np.asarray(points)
    if field is None or not field.values:
        return np.zeros(points.shape[:-1])
    xy = coordinates(field, points).reshape(-1, 2)
    low = np.floor(xy).astype(np.int64)
    u = xy - low
    result = np.zeros(len(xy))
    for x, y in ((0, 0), (1, 0), (0, 1), (1, 1)):
        weight = (u[:, 0] if x else 1-u[:, 0]) * (u[:, 1] if y else 1-u[:, 1])
        values = [field.values.get(f'{i+x},{j+y}', 0) for i, j in low]
        result += weight * values
    return np.clip(result, -20, 40).reshape(points.shape[:-1])


def base_points(garment, piece, points):
    if garment.size_base is None or garment.current_size == garment.base_size:
        return np.asarray(points)
    ids = list(piece.points)
    return sizes._field([piece.points[i] for i in ids],
                        [garment.size_base.points[i] for i in ids], np.asarray(points))


def vertex_values(garment, mesh):
    result = np.zeros(len(mesh.rest))
    for i, pid in enumerate(mesh.pieces):
        piece = garment.piece(pid)
        if piece.steam is not None:
            own = mesh.vertex_piece == i
            result[own] = sample(piece.steam, base_points(garment, piece, mesh.rest[own]))
    return result


def triangle_values(garment, mesh):
    return vertex_values(garment, mesh)[mesh.triangles].mean(axis=1)


def transform(piece, matrix, pivot=(0, 0), offset=(0, 0), *, side=None):
    if piece.steam is None:
        return
    field = copy.deepcopy(piece.steam)
    field.origin = tuple(np.asarray(matrix) @ (np.array(field.origin)-pivot) + pivot + offset)
    field.axes = tuple(map(tuple, np.asarray(field.axes) @ np.asarray(matrix).T))
    piece.steam = field
    if side is not None:
        symmetrize(piece)


def mirror(garment, piece):
    from .editing import linked_partner
    link = linked_partner(garment, piece)
    if link:
        other = link[1]
        other.steam = copy.deepcopy(piece.steam)
        transform(other, np.diag([-1., 1.]))


def symmetrize(piece):
    if piece.steam is None:
        return
    if piece.steam.origin != (0, 0) or not np.array_equal(piece.steam.axes, np.eye(2)):
        rebase(piece, copy.deepcopy(piece))
        if piece.steam is None:
            return
    field = piece.steam
    indexes = np.array([tuple(map(int, key.split(','))) for key in field.values])
    if not len(indexes):
        return
    positions = nodes(field, indexes) * (-1, 1)
    for ij, value in zip(np.rint(coordinates(field, positions)).astype(int), list(field.values.values())):
        key = f'{ij[0]},{ij[1]}'
        if abs(value) > abs(field.values.get(key, 0)):
            field.values[key] = value


def rebase(piece, source):
    if source.steam is None or not source.steam.values:
        return
    from dataclasses import replace
    field = grid(replace(piece, steam=None))
    ids = list(piece.points)
    before, after = [source.points[i] for i in ids], [piece.points[i] for i in ids]
    indexes = np.array([tuple(map(int, key.split(','))) for key in source.steam.values])
    support = np.concatenate([indexes + shift for shift in ((-1, -1), (1, 1))])
    moved = sizes._field(before, after, nodes(source.steam, support))
    xy = coordinates(field, moved)
    low, high = np.floor(xy.min(axis=0)).astype(int), np.ceil(xy.max(axis=0)).astype(int)
    indexes = np.array([(i, j) for i in range(low[0], high[0]+1) for j in range(low[1], high[1]+1)])
    original = sizes._field(after, before, nodes(field, indexes))
    field.values = {f'{i},{j}': round(float(value), 6)
                    for (i, j), value in zip(indexes, sample(source.steam, original)) if abs(value) >= 1e-6}
    piece.steam = field if field.values else None


def clip(piece):
    if piece.steam is None or not piece.steam.values:
        return
    from . import editing, picking, polylines
    field = copy.deepcopy(piece.steam)
    keys = list(field.values)
    indexes = [tuple(map(int, key.split(','))) for key in keys]
    points = nodes(field, indexes)
    margin = field.cell * np.linalg.norm(field.axes, axis=1).max() * 1.5
    def inside(edges):
        path = editing.to_local(piece, picking.path_polyline(piece, edges))
        return (polylines.contains(path, points),
                polylines.distance_to_segments(points, path[:-1], path[1:]))
    own, distance = inside(piece.outline)
    keep = own | (distance <= margin)
    for line in piece.lines:
        if line.hole:
            own, distance = inside(line.edges)
            keep &= ~own | (distance <= margin)
    field.values = {key: field.values[key] for key, retain in zip(keys, keep) if retain}
    piece.steam = field if field.values else None


def join(piece, other):
    if other.steam is None:
        return
    if piece.steam is None:
        piece.steam = copy.deepcopy(other.steam)
        return
    a, b = piece.steam, other.steam
    indexes = np.array([tuple(map(int, key.split(','))) for key in b.values])
    if not len(indexes):
        return
    xy = coordinates(a, nodes(b, indexes))
    low, high = np.floor(xy.min(axis=0)).astype(int)-1, np.ceil(xy.max(axis=0)).astype(int)+1
    indexes = np.array([(i, j) for i in range(low[0], high[0]+1) for j in range(low[1], high[1]+1)])
    for ij, value in zip(indexes, sample(b, nodes(a, indexes))):
        key = f'{ij[0]},{ij[1]}'
        if abs(value) > abs(a.values.get(key, 0)):
            a.values[key] = round(float(value), 6)


def paint(garment, stamps, strength, limit=40, smooth=False):
    """Apply weighted grid nodes already mapped into the base size's frame."""
    if not math.isfinite(strength) or not math.isfinite(limit) or not 0 <= limit <= 40:
        raise EditError('Use a finite Strength and a Limit from 0% to 40%')
    stamps = {pid: (field, dict(weights)) for pid, (field, weights) in stamps.items()}
    for pair in garment.pairs:
        if pair.shape and pair.a in stamps and pair.b in stamps:
            first, weights = stamps[pair.a]
            second, other = stamps.pop(pair.b)
            indexes = [tuple(map(int, key.split(','))) for key in other]
            reflected = coordinates(first, nodes(second, indexes) * (-1, 1))
            for ij, weight in zip(np.rint(reflected).astype(int), other.values()):
                key = f'{ij[0]},{ij[1]}'
                weights[key] = max(weights.get(key, 0), weight)
    for pid, (field, weights) in stamps.items():
        piece = garment.piece(pid)
        if piece.state != 'active':
            raise EditError('Make frozen cloth active before steaming it')
        piece.steam = copy.deepcopy(field)
        weights = dict(weights)
        if piece.symmetry and weights:
            indexes = np.array([tuple(map(int, key.split(','))) for key in weights])
            reflected = nodes(piece.steam, indexes) * (-1, 1)
            for ij, weight in zip(np.rint(coordinates(piece.steam, reflected)).astype(int), list(weights.values())):
                key = f'{ij[0]},{ij[1]}'
                weights[key] = max(weights.get(key, 0), weight)
        for key, weight in weights.items():
            old = piece.steam.values.get(key, 0)
            delta = abs(strength) * float(np.clip(weight, 0, 1))
            value = math.copysign(max(0, abs(old)-delta), old) if smooth else np.clip(
                old + math.copysign(delta, strength), -min(20, limit), limit)
            value = round(float(value), 6)
            if value:
                piece.steam.values[key] = value
            else:
                piece.steam.values.pop(key, None)
        mirror(garment, piece)
        if not piece.steam.values:
            piece.steam = None


def clear(garment, piece_ids=None):
    for piece in garment.pieces:
        if piece_ids is None or piece.id in piece_ids:
            piece.steam = None
            mirror(garment, piece)


sizes.bind(globals(), shared=('paint', 'clear'))
