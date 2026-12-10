# SPDX-License-Identifier: Apache-2.0
"""Shapes for drawing the held bands of attachments on flat cloth.

Cloth is an array of triangles, shaped (n, 3, 2). Everything is clipped to it,
so a band stops at outlines and holes without any special cases.
"""

import numpy as np

_ROUND = 16  # sides of the circle at the end of a line
_DASH = 0.0075  # m


def _cross(u, v):
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def _counterclockwise(triangles):
    """Triangles with the same winding, without those that have no area."""
    triangles = np.array(triangles, dtype=float).reshape(-1, 3, 2)
    area = _cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    triangles[area < 0] = triangles[area < 0][:, ::-1]
    return triangles[np.abs(area) > 1e-14]


def _near(shapes, triangles):
    """Index pairs of shapes and triangles whose bounding boxes meet."""
    low, high = shapes.min(axis=1)[:, None], shapes.max(axis=1)[:, None]
    return np.nonzero(((triangles.max(axis=1) >= low) & (triangles.min(axis=1) <= high)).all(axis=2))


def _sides(points, triangles, k):
    """How far the points of each shape are inside edge k of its triangle, times the edge's length."""
    a, b = triangles[:, k, None], triangles[:, (k + 1) % 3, None]
    return _cross(b - a, points - a)


def clip_triangles(triangles, cloth):
    """The parts of triangles that are on the cloth, as more triangles."""
    triangles, cloth = _counterclockwise(triangles), _counterclockwise(cloth)
    i, j = _near(triangles, cloth)
    shapes, cloth = triangles[i], cloth[j]
    for k in range(3):
        # Cut every polygon along one line. A polygon with fewer corners than
        # the widest one repeats its last corner.
        inside = _sides(shapes, cloth, k)
        after, inside_after = np.roll(shapes, -1, axis=1), np.roll(inside, -1, axis=1)
        crosses = (inside >= 0) != (inside_after >= 0)
        step = np.where(crosses, inside / np.where(crosses, inside - inside_after, 1.0), 0.0)
        corners = np.stack([shapes, shapes + step[..., None] * (after - shapes)], axis=2)
        corners = corners.reshape(len(shapes), 2 * shapes.shape[1], 2)
        wanted = np.stack([inside >= 0, crosses], axis=2).reshape(len(shapes), 2 * shapes.shape[1])
        count = wanted.sum(axis=1)
        order = np.argsort(~wanted, axis=1, kind="stable")[:, :shapes.shape[1] + 1]
        order = np.where(np.arange(order.shape[1]) < count[:, None], order,
                         np.take_along_axis(order, np.maximum(count - 1, 0)[:, None], axis=1))
        shapes = np.take_along_axis(corners, order[..., None], axis=1)[count > 0]
        cloth = cloth[count > 0]
    n = shapes.shape[1]
    fans = [shapes[:, [0, c, c + 1]] for c in range(1, n - 1)]
    return _counterclockwise(np.concatenate(fans))


def clip_segments(segments, cloth):
    """The parts of (n, 2, 2) segments that are on the cloth."""
    segments, cloth = np.asarray(segments, dtype=float).reshape(-1, 2, 2), _counterclockwise(cloth)
    i, j = _near(segments, cloth)
    segments, cloth = segments[i], cloth[j]
    low, high = np.zeros(len(segments)), np.ones(len(segments))
    for k in range(3):
        a, b = _sides(segments, cloth, k).T
        crosses = (a >= 0) != (b >= 0)
        at = np.where(crosses, a / np.where(crosses, a - b, 1.0), 0.0)
        low = np.where(crosses & (a < 0), np.maximum(low, at), low)
        high = np.where(crosses & (a >= 0), np.minimum(high, at), high)
        high = np.where((a < 0) & (b < 0), -1.0, high)
    kept = high - low > 1e-9
    start, arm = segments[kept, 0], segments[kept, 1] - segments[kept, 0]
    return np.stack([start + low[kept, None] * arm, start + high[kept, None] * arm], axis=1)


def is_on(point, cloth):
    """Whether a point is on the cloth."""
    cloth = _counterclockwise(cloth)
    points = np.broadcast_to(np.asarray(point, dtype=float), (len(cloth), 1, 2))
    return bool(np.all([_sides(points, cloth, k)[:, 0] >= 0 for k in range(3)], axis=0).any())


def band(path, width, cloth):
    """Triangles covering the cloth within `width` of a polyline. They may overlap."""
    path = np.asarray(path, dtype=float)
    path = path[np.append(True, np.any(np.diff(path, axis=0) != 0, axis=1))]
    if len(path) < 2:
        return np.empty((0, 3, 2))
    a, b = path[:-1], path[1:]
    arm = (b - a) / np.linalg.norm(b - a, axis=1)[:, None]
    side = width * np.column_stack([-arm[:, 1], arm[:, 0]])
    parts = [np.stack([a - side, b - side, b + side], axis=1), np.stack([a - side, b + side, a + side], axis=1)]
    # A slight bend leaves a thin gap on its outside. Sharp bends and ends get a circle.
    slight = np.einsum("ij,ij->i", arm[:-1], arm[1:]) > np.cos(2 * np.pi / _ROUND)
    joint, before, after = b[:-1][slight], side[:-1][slight], side[1:][slight]
    parts += [np.stack([joint, joint + sign * before, joint + sign * after], axis=1) for sign in (-1, 1)]
    angles = np.arange(_ROUND + 1) * 2 * np.pi / _ROUND
    circle = width * np.column_stack([np.cos(angles), np.sin(angles)])
    for point in (path[0], path[-1], *b[:-1][~slight]):
        parts.append(np.stack([np.broadcast_to(point, (_ROUND, 2)), point + circle[:-1], point + circle[1:]], axis=1))
    return clip_triangles(np.concatenate(parts), cloth)


def rails(path, offset, cloth):
    """Dashes along both sides of a polyline, and the middle of each side."""
    path = np.asarray(path, dtype=float)
    along = np.append(0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
    if along[-1] == 0:
        return np.empty((0, 2, 2)), []
    count = 2 * int(np.clip(np.ceil(along[-1] / (2 * _DASH)), 2, 100))
    at = np.linspace(0, along[-1], count + 1)
    centers = np.column_stack([np.interp(at, along, path[:, k]) for k in (0, 1)])
    arm = np.gradient(centers, axis=0)
    size = np.linalg.norm(arm, axis=1)[:, None]
    side = offset * np.column_stack([-arm[:, 1], arm[:, 0]]) / np.where(size == 0, 1.0, size)
    lines = [centers - side, centers + side]
    dashes = np.concatenate([np.stack([line[:-1:2], line[1::2]], axis=1) for line in lines])
    return clip_segments(dashes, cloth), [line[count // 2] for line in lines]
