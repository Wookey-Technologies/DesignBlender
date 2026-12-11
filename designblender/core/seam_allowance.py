# SPDX-License-Identifier: Apache-2.0
"""Cutting lines derived from the sew outline. All distances are meters."""

import dataclasses
import math

import numpy as np

from . import curves, editing, polylines, shaping
from .editing import EditError, edge_curve

TOLERANCE = .00001
_MAX_SAMPLES = 16384
_KEPT = 256
_recent = {}  # piece shape: cutting line or the reason there is none, oldest first


def amount(piece, edge):
    return piece.seam_allowance if edge.seam_allowance is None else edge.seam_allowance


def has_allowance(piece):
    return any(amount(piece, edge) > 0 for edge in piece.outline)


def _value(value, optional=False):
    if optional and value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)) or not math.isfinite(value) or value < 0:
        raise EditError('Seam allowance must be a finite nonnegative number')
    return float(value)


def set_pieces(garment, piece_ids, value):
    """Change piece defaults and their shape-linked partners, keeping overrides."""
    value = _value(value)
    targets = [garment.piece(pid) for pid in dict.fromkeys(piece_ids)]
    for piece in targets:
        piece.seam_allowance = value
        link = editing.linked_partner(garment, piece)
        if link:
            link[1].seam_allowance = value


def set_edges(garment, edge_ids, value):
    """Set outline overrides (None resets to the piece), including their images."""
    value = _value(value, True)
    targets = [editing._find_edge(garment, eid) for eid in dict.fromkeys(edge_ids)]
    if any(path is not piece.outline for piece, path, _ in targets):
        raise EditError('Seam allowance is only allowed on outline edges')
    for piece, path, i in targets:
        path[i].seam_allowance = value
        edge = path[i]
        if piece.symmetry is not None:
            image = piece.symmetry[edge.id]
            next(e for e in piece.outline if e.id == image).seam_allowance = value
        link = editing.linked_partner(garment, piece)
        if link:
            pair, partner = link
            image = editing._partner_ids(pair, piece)[edge.id]
            next(e for e in partner.outline if e.id == image).seam_allowance = value


def _too_large(edge, reason):
    return EditError(f'{edge.id}: seam allowance is too large ({reason}); reduce it on this edge')


def _split_controls(c):
    left, right = [c[0]], [c[-1]]
    while len(c) > 1:
        c = (c[:-1] + c[1:]) / 2
        left.append(c[0])
        right.append(c[-1])
    return np.array(left), np.array(right[::-1])


def _direction_controls(c):
    # Remove zero endpoint speeds before bounding derivatives of the unit tangent.
    power = np.polynomial.polynomial.polyder(curves._power_basis(c))
    size = max(np.linalg.norm(power, axis=1).max(), 1e-30)
    while len(power) > 1 and np.linalg.norm(power[0]) < size * 1e-14:
        power = power[1:]
    while len(power) > 1 and np.linalg.norm(power.sum(axis=0)) < size * 1e-14:
        power = np.column_stack([np.polynomial.polynomial.polydiv(power[:, k], [1., -1.])[0]
                                 for k in (0, 1)])
    if len(power) == 1:
        return power
    if len(power) == 2:
        return np.array([power[0], power.sum(axis=0)])
    return np.array([power[0], power[0] + power[1] / 2, power.sum(axis=0)])


def _offset_edge(piece, edge, distance, winding):
    c = edge_curve(piece, edge)
    if curves.is_line(c) or distance == 0:
        return curves.flatten(c, TOLERANCE) if distance == 0 else curves.offset_samples(c, distance, winding)[1]
    direction = _direction_controls(c)
    output = []

    def point(p, r):
        length = float(np.linalg.norm(r))
        if length < 1e-30:
            raise _too_large(edge, 'the curve has no tangent')
        return p + distance * winding * np.array([r[1], -r[0]]) / length

    def sample(part, r, depth):
        if len(output) >= _MAX_SAMPLES or depth > 30:
            raise _too_large(edge, 'the curve cannot be drawn accurately')
        # A bound on q''/8 bounds the error between the true offset and its chord.
        axis = r.sum(axis=0)
        norm = np.linalg.norm(axis)
        lower = float((r @ (axis / norm)).min()) if norm else 0
        bend = float(np.linalg.norm(6 * np.diff(part, n=2, axis=0), axis=1).max())
        d1 = float(np.linalg.norm((len(r) - 1) * np.diff(r, axis=0), axis=1).max(initial=0))
        d2 = float(np.linalg.norm((len(r) - 1) * (len(r) - 2) * np.diff(r, n=2, axis=0), axis=1).max(initial=0))
        bound = (bend + distance * (2 * d2 / lower + 6 * (d1 / lower) ** 2)) / 8 if lower > 0 else math.inf
        if bound <= TOLERANCE:
            a, b = point(part[0], r[0]), point(part[-1], r[-1])
            if np.dot(b - a, r[0] + r[-1]) <= 0:
                raise _too_large(edge, 'the inside curve folds back')
            output.append(a)
            return
        left, right = curves.split(part, .5)
        rleft, rright = _split_controls(r)
        sample(left, rleft, depth + 1)
        sample(right, rright, depth + 1)

    sample(c, direction, 0)
    output.append(point(c[-1], direction[-1]))
    return np.array(output)


def _intersection(first, second):
    a, b, c, d = first[:-1], first[1:], second[:-1], second[1:]
    i, j = polylines.candidates(a, b, c, d)
    r, s, q = b[i] - a[i], d[j] - c[j], c[j] - a[i]
    denom = polylines._cross(r, s)
    valid = np.abs(denom) > 1e-12 * np.linalg.norm(r, axis=1) * np.linalg.norm(s, axis=1)
    safe = np.where(valid, denom, 1)
    t, u = polylines._cross(q, s) / safe, polylines._cross(q, r) / safe
    valid &= (t >= -1e-10) & (t <= 1 + 1e-10) & (u >= -1e-10) & (u <= 1 + 1e-10)
    hits = np.flatnonzero(valid)
    if not len(hits):
        return None
    k = min(hits, key=lambda k: (len(first) - 1 - i[k] - t[k]) / len(first) + (j[k] + u[k]) / len(second))
    return int(i[k]), int(j[k]), a[i[k]] + np.clip(t[k], 0, 1) * r[k]


def cutting_line(piece):
    """Return a closed local polyline within 0.05 mm of the cutting line.

    Corners use tangent miters, capped at four times the larger allowance.
    Parallel offsets step across the corner. Unsafe offsets name an edge and
    leave the document unchanged. The sew outline remains the cloth boundary.
    Drawing asks for the same lines again and again, so recent ones are kept.
    """
    key = (piece.name, piece.seam_allowance, tuple(dataclasses.astuple(e) for e in piece.outline),
           tuple((e.start, tuple(piece.points[e.start])) for e in piece.outline))
    result = _recent.pop(key, None)
    if result is None:
        try:
            result = _cutting_line(piece)
            result.flags.writeable = False
        except EditError as error:
            result = str(error)
    _recent[key] = result
    while len(_recent) > _KEPT:
        del _recent[next(iter(_recent))]
    if isinstance(result, str):
        raise EditError(result)
    return result


def _cutting_line(piece):
    _value(piece.seam_allowance)
    edges = piece.outline
    distances = [_value(amount(piece, e)) for e in edges]
    if max(distances) > 1e50:
        raise _too_large(edges[int(np.argmax(distances))], 'the cutting line cannot be drawn accurately')
    area = shaping._path_signed_area(piece, edges)
    if not area:
        raise EditError(f'{piece.name}: the sew outline has no area')
    winding = 1 if area > 0 else -1
    paths = [_offset_edge(piece, e, d, winding) for e, d in zip(edges, distances)]
    starts = [0] * len(edges)
    stops = [len(p) - 1 for p in paths]
    corners = []
    for j, edge in enumerate(edges):
        i = (j - 1) % len(edges)
        a, b = paths[i][-1], paths[j][0]
        if np.linalg.norm(a - b) < 1e-12:
            corners.append(np.array([(a + b) / 2]))
            continue
        u, v = curves.tangent(edge_curve(piece, edges[i]), 1), curves.tangent(edge_curve(piece, edge), 0)
        cross = float(polylines._cross(u, v))
        if abs(cross) < 1e-7:
            corners.append(np.array([a, b]))
            continue
        t, s = float(polylines._cross(b - a, v) / cross), float(polylines._cross(b - a, u) / cross)
        cap = shaping.MITER_LIMIT * max(distances[i], distances[j])
        p = a + t * u
        corner = np.array(piece.points[edge.start])
        if u @ v < 0 and cross * winding > 0 and np.linalg.norm(p - corner) > cap + 1e-12:
            corners.append(np.array([a + np.clip(t, 0, cap) * u, b + np.clip(s, -cap, 0) * v]))
            continue
        # Intersect the offsets and their forward/backward tangent extensions.
        # One curve can need trimming while its neighbor needs extending.
        reach = max(abs(t), abs(s), max(distances[i], distances[j]), 1e-8) * 2
        first = np.vstack([paths[i], a + reach * u])
        second = np.vstack([b - reach * v, paths[j]])
        hit = _intersection(first, second)
        if hit is not None:
            x, y, p = hit
            stops[i], starts[j] = min(x, len(paths[i]) - 1), y
        corners.append(p[None])
    chunks, owners = [], []
    for i, edge in enumerate(edges):
        if starts[i] > stops[i] + 1:
            raise _too_large(edge, 'the edge disappears')
        # Straight edges meet the corner directly; curves keep their offset ends.
        interior = paths[i][starts[i]:stops[i] + 1]
        if curves.is_line(edge_curve(piece, edge)):
            interior = np.empty((0, 2))
        chunk = np.vstack([corners[i], interior])
        chunks.append(chunk)
        owners.extend([i] * len(chunk))
    path = np.vstack(chunks)
    owners = np.array(owners)
    keep = np.r_[True, np.linalg.norm(np.diff(path, axis=0), axis=1) > 1e-12]
    path, owners = path[keep], owners[keep]
    if np.linalg.norm(path[0] - path[-1]) < 1e-12:
        path, owners = path[:-1], owners[:-1]
    if len(path) < 3 or not np.isfinite(path).all():
        raise _too_large(edges[int(np.argmax(distances))], 'the cutting line disappears')
    # Use segment-relative predicates: drafting's area slack hides tiny miters.
    a, b = path, np.roll(path, -1, axis=0)
    slack = 1e-12 * max(1, float(np.ptp(path, axis=0).max()))
    i, j = polylines.candidates(a, b, a, b, slack)
    mask = (j > i + 1) & ~((i == 0) & (j == len(path) - 1))
    i, j = i[mask], j[mask]
    bad = polylines.segment_distance(a[i], b[i], a[j], b[j]) <= slack
    sides = [polylines._cross(b[i] - a[i], p - a[i]) for p in (a[j], b[j])]
    other = [polylines._cross(b[j] - a[j], p - a[j]) for p in (a[i], b[i])]
    bad |= ((sides[0] > 0) != (sides[1] > 0)) & ((other[0] > 0) != (other[1] > 0))
    u, v = b - a, np.roll(b - a, -1, axis=0)
    reversals = (np.abs(polylines._cross(u, v)) < 1e-12 * np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)) & ((u * v).sum(axis=1) < 0)
    if bad.any() or reversals.any():
        touched = np.r_[owners[i[bad]], owners[j[bad]], owners[reversals]]
        index = max(touched, key=lambda k: distances[k])
        raise _too_large(edges[index], 'the cutting line crosses itself')
    path = np.vstack([path, path[0]])
    sew = np.vstack([*(curves.flatten(edge_curve(piece, e), TOLERANCE)[:-1] for e in edges),
                     [piece.points[edges[0].start]]])
    # Test vertices and segment middles in both directions, allowing sampling error.
    sew_tests = np.vstack([sew[:-1], (sew[:-1] + sew[1:]) / 2])
    outside = ~polylines.contains(path, sew_tests)
    if (polylines.distance_to_segments(sew_tests[outside], path[:-1], path[1:]) > 2 * TOLERANCE).any():
        raise _too_large(edges[int(np.argmax(distances))], 'the cutting line cuts into the piece')
    cut_tests = np.vstack([path[:-1], (path[:-1] + path[1:]) / 2])
    inside = polylines.contains(sew, cut_tests)
    if (polylines.distance_to_segments(cut_tests[inside], sew[:-1], sew[1:]) > 2 * TOLERANCE).any():
        raise _too_large(edges[int(np.argmax(distances))], 'the cutting line cuts into the piece')
    return path


def notch_position(piece, edge, fraction, path=None):
    """Place an outline notch on the cutting line along its outward normal."""
    c = edge_curve(piece, edge)
    t = float(curves.fraction_to_t(c, fraction))
    p, u = curves.evaluate(c, t), curves.tangent(c, t)
    if edge not in piece.outline or not has_allowance(piece):
        return p
    path = cutting_line(piece) if path is None else path
    winding = 1 if shaping._path_signed_area(piece, piece.outline) > 0 else -1
    normal = winding * np.array([u[1], -u[0]])
    a, v = path[:-1], np.diff(path, axis=0)
    denom = polylines._cross(normal, v)
    safe = np.where(np.abs(denom) > 1e-15, denom, 1)
    distance = polylines._cross(a - p, v) / safe
    along = polylines._cross(a - p, normal) / safe
    valid = (np.abs(denom) > 1e-15) & (distance >= -TOLERANCE) & (along >= -1e-9) & (along <= 1 + 1e-9)
    if not valid.any():
        raise _too_large(edge, 'a notch cannot reach the cutting line')
    return p + max(0, float(distance[valid].min())) * normal
