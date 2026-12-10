# SPDX-License-Identifier: Apache-2.0
"""Geometry helpers for tools that place points: snapping and shape checks."""

import math

import numpy as np

ANGLE_STEP = math.radians(15)


def snap_direction(origin, position, step=ANGLE_STEP):
    """Move a position onto the nearest direction from origin that is a multiple of step."""
    arm = np.subtract(position, origin)
    angle = round(math.atan2(arm[1], arm[0]) / step) * step
    direction = np.array([math.cos(angle), math.sin(angle)])
    return origin + direction * max(0.0, float(arm @ direction))


def at_distance(origin, position, distance):
    """The point at a distance from origin, in the direction of a position."""
    arm = np.subtract(position, origin)
    size = float(np.hypot(*arm))
    direction = arm / size if size > 0 else np.array([1.0, 0.0])
    return origin + direction * distance


def snap_to_points(position, points, radius):
    """Return (position, snapped). Snaps to the nearest point in reach.

    Failing that, lines the position up with points that nearly share its X or
    Y, which is how opposite corners of a piece are kept level.
    """
    position = np.asarray(position, dtype=float)
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if not len(points):
        return position, False
    offsets = points - position
    distances = np.hypot(offsets[:, 0], offsets[:, 1])
    nearest = int(distances.argmin())
    if distances[nearest] <= radius:
        return points[nearest].copy(), True
    result, snapped = position.copy(), False
    for axis in (0, 1):
        nearest = int(np.abs(offsets[:, axis]).argmin())
        if abs(offsets[nearest, axis]) <= radius:
            result[axis] = points[nearest, axis]
            snapped = True
    return result, snapped


def crosses_itself(polygon):
    """Whether a closed outline touches or crosses itself.

    `polygon` lists the corners once, without repeating the first at the end.
    """
    a = np.asarray(polygon, dtype=float)
    b = np.roll(a, -1, axis=0)
    n = len(a)
    size = float(np.ptp(a, axis=0).max())
    slack = 1e-9 * size * size

    def side(p, q, r):
        """Twice the signed area of triangle pqr, with near zero made zero."""
        value = (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0])
        return np.where(np.abs(value) <= slack, 0.0, value)

    i, j = np.triu_indices(n, 1)
    neighbors = (j - i == 1) | ((i == 0) & (j == n - 1))
    # Neighbors share a corner; they only overlap by doubling straight back.
    first, second = np.where((i == 0) & (j == n - 1), j, i), np.where((i == 0) & (j == n - 1), i, j)
    u, v = (b - a)[first[neighbors]], (b - a)[second[neighbors]]
    turn = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    if ((np.abs(turn) <= slack) & ((u * v).sum(axis=1) < 0)).any():
        return True

    i, j = i[~neighbors], j[~neighbors]
    p, q, r, s = a[i], b[i], a[j], b[j]
    d1, d2, d3, d4 = side(p, q, r), side(p, q, s), side(r, s, p), side(r, s, q)
    # With boxes overlapping, this also covers touching and lying on a line.
    boxes = ((np.minimum(p, q) <= np.maximum(r, s) + 1e-9 * size)
             & (np.minimum(r, s) <= np.maximum(p, q) + 1e-9 * size)).all(axis=1)
    return bool((boxes & (d1 * d2 <= 0) & (d3 * d4 <= 0)).any())
