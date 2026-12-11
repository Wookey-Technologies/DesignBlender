# SPDX-License-Identifier: Apache-2.0
"""Where a reference picture lies on the pattern table.

Places in the picture are fractions of its width and height, from its lower
left corner. Places on the table are in meters.
"""

import math
from dataclasses import dataclass, replace

import numpy as np

FLAT = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)

# Correcting a photo stretches the parts far from the camera without limit.
# Leave out what is this many times farther away than the marked rectangle.
_FARTHEST = 4.0


class PictureError(ValueError):
    """The marks can't be used. The message says why."""


@dataclass(frozen=True)
class Placement:
    position: tuple = (0.0, 0.0)  # table meters, the middle of an uncorrected picture
    rotation: float = 0.0  # radians
    width: float = 1.0  # meters, before the correction
    aspect: float = 1.0  # height over width
    warp: tuple = FLAT  # 3 x 3 matrix by rows that corrects perspective


def matrix(placement):
    """The 3 x 3 matrix that takes places in the picture to the table."""
    c, s = math.cos(placement.rotation) * placement.width, math.sin(placement.rotation) * placement.width
    x, y = placement.position
    return (np.array([[c, -s, x], [s, c, y], [0.0, 0.0, 1.0]])
            @ np.reshape(placement.warp, (3, 3)) @ _centered(placement.aspect))


def _centered(aspect):
    return np.array([[1.0, 0.0, -0.5], [0.0, aspect, -0.5 * aspect], [0.0, 0.0, 1.0]])


def project(transform, points):
    points = np.atleast_2d(points)
    result = np.column_stack((points, np.ones(len(points)))) @ transform.T
    return result[:, :2] / result[:, 2:]


def outline(placement):
    """Corners of the visible part of the picture on the table, counterclockwise."""
    transform = matrix(placement)
    corners = np.array([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
    nearness = corners @ transform[2, :2] + transform[2, 2] - 1.0 / _FARTHEST
    kept = []
    for i in range(4):
        a, b, near_a, near_b = corners[i], corners[(i + 1) % 4], nearness[i], nearness[(i + 1) % 4]
        if near_a >= 0.0:
            kept.append(a)
        if (near_a >= 0.0) != (near_b >= 0.0):
            kept.append(a + (b - a) * near_a / (near_a - near_b))
    return project(transform, kept)


def box(placement):
    """Corners of the smallest box around the picture that is turned like it."""
    c, s = math.cos(placement.rotation), math.sin(placement.rotation)
    turn = np.array([[c, -s], [s, c]])
    own = outline(placement) @ turn
    (x0, y0), (x1, y1) = own.min(axis=0), own.max(axis=0)
    return np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]) @ turn.T


def contains(placement, point):
    x, y, farness = np.linalg.inv(matrix(placement)) @ (*point, 1.0)
    return bool(0.0 < farness <= _FARTHEST and 0.0 <= x <= farness and 0.0 <= y <= farness)


def moved(placement, offset):
    x, y = np.add(placement.position, offset)
    return replace(placement, position=(float(x), float(y)))


def turned(placement, angle, pivot):
    c, s = math.cos(angle), math.sin(angle)
    x, y = np.array([[c, -s], [s, c]]) @ np.subtract(placement.position, pivot) + pivot
    return replace(placement, position=(float(x), float(y)),
                   rotation=math.remainder(placement.rotation + angle, math.tau))


def resized(placement, factor, pivot):
    x, y = np.subtract(placement.position, pivot) * factor + pivot
    return replace(placement, position=(float(x), float(y)), width=placement.width * factor)


def sized(placement, a, b, length):
    """Resize the picture so that two marks on the table end up `length` apart."""
    now = math.dist(a, b)
    if now < 1e-6:
        raise PictureError("Put the two marks farther apart")
    if not length > 0.0:
        raise PictureError("The distance must be more than zero")
    return resized(placement, length / now, np.add(a, b) / 2.0)


def slant(a, b, axis=None):
    """Angle from a line to level (axis 0) or plumb (axis 1), and that axis.

    Without an axis, use the nearer one.
    """
    if math.dist(a, b) < 1e-6:
        raise PictureError("Put the two marks farther apart")
    x, y = np.subtract(b, a)
    if axis is None:
        axis = 0 if abs(x) >= abs(y) else 1
    return -math.remainder(math.atan2(y, x) - axis * math.pi / 2.0, math.pi), axis


def straightened(placement, a, b, axis=None):
    """Turn the picture about `b` so that the line through two marks is level or plumb."""
    return turned(placement, slant(a, b, axis)[0], b)


def rectangle(marks):
    """Four marks in order around: lower left, lower right, upper right, upper left."""
    marks = np.array(marks, dtype=float)
    away = marks - marks.mean(axis=0)
    marks = marks[np.argsort(np.arctan2(away[:, 1], away[:, 0]))]
    sides = np.roll(marks, -1, axis=0) - marks
    lengths = np.hypot(*sides.T)
    following = np.roll(sides, -1, axis=0)
    turns = sides[:, 0] * following[:, 1] - sides[:, 1] * following[:, 0]
    if lengths.min() < 1e-6 or np.any(turns < 0.01 * lengths * np.roll(lengths, -1)):
        raise PictureError("Mark the four corners of a rectangle")
    return np.roll(marks, -int(np.argmax(sides[:, 0] / lengths)), axis=0)


def flattened(placement, marks, width, height):
    """Correct perspective so that four marks become a level rectangle of this size."""
    if not (width > 0.0 and height > 0.0):
        raise PictureError("The sides must be longer than zero")
    marks = rectangle(marks)
    middle = marks.mean(axis=0)
    half = np.array([width, height]) / 2.0
    target = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)]) * half
    # Solve near zero and at unit size, where the numbers keep their precision.
    reach = np.abs(marks - middle).max()
    rows, values = [], []
    for (x, y), goal in zip((marks - middle) / reach, target / reach):
        rows += [(x, y, 1, 0, 0, 0, -x * goal[0], -y * goal[0]), (0, 0, 0, x, y, 1, -x * goal[1], -y * goal[1])]
        values += list(goal)
    solved = np.append(np.linalg.solve(np.array(rows, dtype=float), values), 1.0).reshape(3, 3)
    grow, center = np.diag([reach, reach, 1.0]), np.array([[1, 0, -middle[0]], [0, 1, -middle[1]], [0, 0, 1.0]])
    # From the picture to the table with the rectangle's middle at zero.
    full = grow @ solved @ np.linalg.inv(grow) @ center @ matrix(placement)
    full = full @ np.linalg.inv(_centered(placement.aspect))
    place = np.linalg.solve(full, (0.0, 0.0, 1.0))
    full *= place[2]  # distance from the camera is 1 at the rectangle's middle
    scale = math.sqrt(abs(np.linalg.det(full[:2, :2])))
    warp = np.diag([1.0 / scale, 1.0 / scale, 1.0]) @ full
    return replace(placement, position=(float(middle[0]), float(middle[1])), rotation=0.0, width=scale,
                   warp=tuple(float(v) for v in warp.ravel()))
