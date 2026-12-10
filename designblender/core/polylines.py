# SPDX-License-Identifier: Apache-2.0
"""Planar polyline predicates. Distances use the coordinates' units.

Paths include both ends; repeat the first point to close a path. Only
`self_intersects(..., closed=True)` closes an unclosed list of corners.
"""

import numpy as np


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def contains(polygon, points):
    """Even-odd containment, with the same boundary convention as picking."""
    points = np.asarray(points, float)
    a, b = np.asarray(polygon, float)[:-1], np.asarray(polygon, float)[1:]
    a, b = a[a[:, 1] != b[:, 1]], b[a[:, 1] != b[:, 1]]
    p = points.reshape(-1, 2)
    result = np.empty(len(p), bool)
    batch = max(1, 262144 // max(1, len(a)))
    for start in range(0, len(p), batch):
        q = p[start:start + batch, None, :]
        spans = (a[:, 1] > q[..., 1]) != (b[:, 1] > q[..., 1])
        x = a[:, 0] + (q[..., 1] - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
        result[start:start + len(q)] = np.count_nonzero(spans & (x > q[..., 0]), axis=1) % 2
    return result.reshape(points.shape[:-1])


def point_segment_distance(point, a, b):
    """Distance to a closed segment; inputs broadcast, including zero length segments."""
    point, a, b = np.asarray(point), np.asarray(a), np.asarray(b)
    d = b - a
    size = (d * d).sum(axis=-1)
    dot = ((point - a) * d).sum(axis=-1)
    t = np.clip(np.divide(dot, size, out=np.zeros_like(dot, dtype=float), where=size > 1e-30), 0, 1)
    gap = point - a - t[..., None] * d
    return np.hypot(gap[..., 0], gap[..., 1])


def distance_to_segments(points, a, b):
    """Minimum distance from each point to any segment (infinity for no segments)."""
    return point_segment_distance(np.asarray(points)[:, None], np.asarray(a)[None],
                                  np.asarray(b)[None]).min(axis=1, initial=np.inf)


def candidates(a, b, c, d, margin=0):
    """Indices of segment pairs whose bounding boxes overlap within margin."""
    low, high = np.minimum(a, b) - margin, np.maximum(a, b) + margin
    other_low, other_high = np.minimum(c, d), np.maximum(c, d)
    rows, columns = [], []
    batch = max(1, 262144 // max(1, len(c)))
    for start in range(0, len(a), batch):
        i, j = np.nonzero(((low[start:start + batch, None] <= other_high)
                          & (other_low <= high[start:start + batch, None])).all(axis=2))
        rows.append(i + start)
        columns.append(j)
    return np.concatenate(rows) if rows else np.empty(0, int), np.concatenate(columns) if columns else np.empty(0, int)


def segment_distance(a, b, c, d):
    """Distance between paired closed segments, zero for crossing or overlap."""
    u, v, w = b - a, d - c, c - a
    denom = _cross(u, v)
    nonparallel = np.abs(denom) > 1e-12 * np.maximum(np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1), 1e-30)
    safe = np.where(nonparallel, denom, 1)
    t, s = _cross(w, v) / safe, _cross(w, u) / safe
    crossing = nonparallel & (t >= 0) & (t <= 1) & (s >= 0) & (s <= 1)
    distance = np.minimum.reduce([point_segment_distance(a, c, d), point_segment_distance(b, c, d),
                                  point_segment_distance(c, a, b), point_segment_distance(d, a, b)])
    return np.where(crossing, 0, distance)


def collide(first, second, margin=1e-9, allowed_points=()):
    """Whether paths cross or come within margin, except at shared allowed endpoints."""
    a, b = np.asarray(first, float)[:-1], np.asarray(first, float)[1:]
    c, d = np.asarray(second, float)[:-1], np.asarray(second, float)[1:]
    i, j = candidates(a, b, c, d, margin)
    a, b, c, d = a[i], b[i], c[j], d[j]
    bad = segment_distance(a, b, c, d) <= margin
    for point in allowed_points:
        a_hit, b_hit = np.linalg.norm(a - point, axis=1) <= 1e-9, np.linalg.norm(b - point, axis=1) <= 1e-9
        c_hit, d_hit = np.linalg.norm(c - point, axis=1) <= 1e-9, np.linalg.norm(d - point, axis=1) <= 1e-9
        u, v = np.where(a_hit[:, None], b - a, a - b), np.where(c_hit[:, None], d - c, c - d)
        overlap = (np.abs(_cross(u, v)) <= 1e-12 * np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)) & ((u * v).sum(axis=1) > 0)
        bad &= ~((a_hit | b_hit) & (c_hit | d_hit) & ~overlap)
    return bool(bad.any())


def self_intersects(polyline, closed=False, margin=0, groups=None):
    """Crossings, touches and reversals, using drafting's relative tolerance.

    With a margin, nonneighboring segments must also stay apart. Groups label
    the curve each segment approximates; same and adjacent curves may come closer.
    """
    a = np.asarray(polyline, float)
    a, b = (a, np.roll(a, -1, axis=0)) if closed else (a[:-1], a[1:])
    size = float(np.ptp(polyline, axis=0).max())
    slack = 1e-9 * size * size
    i, j = candidates(a, b, a, b, max(margin, 1e-9 * size))
    keep = j > i
    i, j = i[keep], j[keep]
    neighbors = (j == i + 1) | (closed & (i == 0) & (j == len(a) - 1))
    u, v = (b - a)[i[neighbors]], (b - a)[j[neighbors]]
    if ((np.abs(_cross(u, v)) <= slack) & ((u * v).sum(axis=1) < 0)).any():
        return True
    if margin:
        ni, nj = i[neighbors], j[neighbors]
        wrap = closed & (ni == 0) & (nj == len(a) - 1)
        ni, nj = np.where(wrap, nj, ni), np.where(wrap, ni, nj)
        near = np.minimum(point_segment_distance(a[ni], a[nj], b[nj]),
                          point_segment_distance(b[nj], a[ni], b[ni])) <= margin
        if (near & ((u * v).sum(axis=1) < 0)).any():
            return True
    i, j = i[~neighbors], j[~neighbors]
    if margin:
        remote = np.ones(len(i), bool) if groups is None else (np.abs(groups[j] - groups[i]) > 1)
        if groups is not None and closed:
            remote &= np.abs(groups[j] - groups[i]) != np.max(groups)
        if (segment_distance(a[i[remote]], b[i[remote]], a[j[remote]], b[j[remote]]) <= margin).any():
            return True
    p, q, r, s = a[i], b[i], a[j], b[j]
    sides = [_cross(q - p, r - p), _cross(q - p, s - p), _cross(s - r, p - r), _cross(s - r, q - r)]
    d1, d2, d3, d4 = [np.where(np.abs(side) <= slack, 0, side) for side in sides]
    boxes = ((np.minimum(p, q) <= np.maximum(r, s) + 1e-9 * size)
             & (np.minimum(r, s) <= np.maximum(p, q) + 1e-9 * size)).all(axis=1)
    return bool((boxes & (d1 * d2 <= 0) & (d3 * d4 <= 0)).any())
