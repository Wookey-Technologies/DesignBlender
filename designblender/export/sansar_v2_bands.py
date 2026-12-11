# SPDX-License-Identifier: Apache-2.0
"""Area covered by held bands, clipped against flat pattern triangles."""

import math

import numpy as np

from ..core import curves
from ..core.editing import edge_curve


def _arc(center, width, start, sweep):
    # Round boundaries stay within 0.1 micrometer of the held span.
    step = 2 * math.acos(max(-1, 1 - min(1e-7 / width, 1)))
    count = max(2, math.ceil(sweep / step))
    theta = np.linspace(start, start + sweep, count + 1)
    return center + width * np.column_stack((np.cos(theta), np.sin(theta)))


def _bands(path, width):
    directions = np.diff(path, axis=0)
    angles = np.arctan2(directions[:, 1], directions[:, 0])
    normals = width * np.column_stack((-np.sin(angles), np.cos(angles)))
    for a, b, n in zip(path[:-1], path[1:], normals):
        yield np.array([a - n, b - n, b + n, a + n])
    for point, before, after in zip(path[1:-1], angles[:-1], angles[1:]):
        turn = math.remainder(after - before, math.tau)
        if abs(turn) > 1e-12:
            start = before - math.pi / 2 if turn > 0 else after + math.pi / 2
            yield np.vstack((point, _arc(point, width, start, abs(turn))))
    yield _arc(path[0], width, angles[0] + math.pi / 2, math.pi)
    yield _arc(path[-1], width, angles[-1] - math.pi / 2, math.pi)


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _events(polygons, low, high):
    a = np.concatenate(polygons)
    b = np.concatenate([np.roll(p, -1, axis=0) for p in polygons])
    direction = b - a
    events = [a[:, 0], np.array([low, high])]
    # Between vertices and edge crossings the union's vertical length is linear.
    for start in range(0, len(a), 128):
        d = direction[start:start + 128, None]
        delta = a[None] - a[start:start + 128, None]
        denominator = _cross(d, direction[None])
        nonparallel = np.abs(denominator) > 1e-20
        safe = np.where(nonparallel, denominator, 1)
        t, u = _cross(delta, direction[None]) / safe, _cross(delta, d) / safe
        hit = nonparallel & (t > 0) & (t < 1) & (u > 0) & (u < 1)
        x = a[start:start + 128, None, 0] + t * d[..., 0]
        events.append(x[hit])
    return np.unique(np.clip(np.concatenate(events), low, high))


def _section(polygon, x):
    a, b = polygon, np.roll(polygon, -1, axis=0)
    dx = b[:, 0] - a[:, 0]
    hit = (x[:, None] > np.minimum(a[:, 0], b[:, 0])) & (x[:, None] < np.maximum(a[:, 0], b[:, 0]))
    y = a[:, 1] + (x[:, None] - a[:, 0]) * (b[:, 1] - a[:, 1]) / np.where(dx != 0, dx, 1)
    return np.min(np.where(hit, y, np.inf), axis=1), np.max(np.where(hit, y, -np.inf), axis=1)


def _covered(triangle, polygons):
    low, high = triangle[:, 0].min(), triangle[:, 0].max()
    events = _events([triangle, *polygons], low, high)
    widths = np.diff(events)
    mids = events[:-1] + widths / 2
    area = 0.0
    for start in range(0, len(mids), 128):
        x = mids[start:start + 128]
        bottom, top = _section(triangle, x)
        sections = [_section(p, x) for p in polygons]
        lower = np.maximum(np.column_stack([s[0] for s in sections]), bottom[:, None])
        upper = np.minimum(np.column_stack([s[1] for s in sections]), top[:, None])
        order = np.argsort(lower, axis=1)
        lower, upper = np.take_along_axis(lower, order, axis=1), np.take_along_axis(upper, order, axis=1)
        previous = np.column_stack((np.full(len(x), -np.inf), np.maximum.accumulate(upper, axis=1)[:, :-1]))
        length = np.maximum(0, upper - np.maximum(lower, previous)).sum(axis=1)
        area += float(np.dot(length, widths[start:start + 128]))
    return area


def coverage(garment, mesh, attachment):
    """Fraction of each pattern triangle covered by the union of a band's spans."""
    corners = mesh.rest[mesh.triangles]
    result = np.zeros(len(corners))
    owners = garment.edge_owners()
    bands, filled = {}, set()
    for span in attachment.spans:
        piece, edge = owners[span.edge]
        if piece.id not in mesh.pieces or piece.state == 'off':
            continue
        index = mesh.pieces.index(piece.id)
        if index in filled:
            continue
        curve = edge_curve(piece, edge)
        low, high = curves.fraction_to_t(curve, sorted((span.start, span.end)))
        path = curves.flatten(curves.subcurve(curve, low, high), min(1e-6, attachment.width / 1000))
        own = mesh.triangle_piece == index
        if (np.linalg.norm(corners[own] - path[0], axis=2) <= attachment.width).all():
            result[own] = 1
            bands.pop(index, None)
            filled.add(index)
        else:
            bands.setdefault(index, []).extend(_bands(path, attachment.width))
    for piece, polygons in bands.items():
        lows, highs = np.array([p.min(axis=0) for p in polygons]), np.array([p.max(axis=0) for p in polygons])
        for i in np.flatnonzero(mesh.triangle_piece == piece):
            tri = corners[i]
            overlap = (highs >= tri.min(axis=0)).all(axis=1) & (lows <= tri.max(axis=0)).all(axis=1)
            selected = [p for p, use in zip(polygons, overlap) if use]
            if selected:
                area = abs(_cross(tri[1] - tri[0], tri[2] - tri[0])) / 2
                result[i] = np.clip(_covered(tri, selected) / area, 0, 1)
    return result
