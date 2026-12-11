# SPDX-License-Identifier: Apache-2.0
"""Photographs of a paper pattern with known measurements, for tests and the guide."""

import math

import bpy
import numpy as np

SIZE = 1200, 1600  # pixels
SHEET = 0.42, 0.594  # an A2 page, in meters from its lower left corner
CORNERS = np.array([(0.0, 0.0), (0.42, 0.0), (0.42, 0.594), (0.0, 0.594)])

# Half of a sleeveless front, without seam allowance.
FRONT = np.array([(0.04, 0.06), (0.26, 0.06), (0.285, 0.27), (0.225, 0.46), (0.125, 0.49), (0.04, 0.40)])
ARMHOLE = np.array([(0.285, 0.27), (0.205, 0.285), (0.215, 0.38), (0.225, 0.46)])
NECK = np.array([(0.125, 0.49), (0.12, 0.43), (0.095, 0.40), (0.04, 0.40)])
GRAIN = np.array([(0.14, 0.14), (0.14, 0.34)])
SQUARE = np.array([(0.30, 0.04), (0.40, 0.04), (0.40, 0.14), (0.30, 0.14)])  # 10 cm test square


def along(curve, count=24):
    t = np.linspace(0.0, 1.0, count)[:, None]
    a, b, c, d = curve
    return a * (1 - t) ** 3 + 3 * b * t * (1 - t) ** 2 + 3 * c * t * t * (1 - t) + d * t ** 3


def outline():
    """The sewing line of the front as a closed path in sheet meters."""
    return np.concatenate((FRONT[:2], along(ARMHOLE), along(NECK), FRONT[:1]))


def seen_from_above(points):
    """Places in the photo, as fractions, of places on the sheet: straight down, slightly turned."""
    angle = math.radians(4.0)
    x, y = (np.atleast_2d(points) - np.array(SHEET) / 2).T
    x, y = x * math.cos(angle) - y * math.sin(angle), x * math.sin(angle) + y * math.cos(angle)
    return np.column_stack((0.5 + x / 0.54, 0.5 + y / 0.72))


def seen_at_an_angle(points):
    """The same from a camera that leans toward the far end of the sheet."""
    turn, tilt, distance = math.radians(-7.0), math.radians(33.0), 0.86
    x, y = (np.atleast_2d(points) - np.array(SHEET) / 2).T
    x, y = x * math.cos(turn) - y * math.sin(turn), x * math.sin(turn) + y * math.cos(turn)
    depth = distance + y * math.sin(tilt)
    return np.column_stack((0.5 + 1.3 * x / depth, 0.48 + 1.3 * y * math.cos(tilt) / depth * SIZE[0] / SIZE[1]))


def _writing():
    """The words "10 cm" inside the test square."""
    def arc(x, y, across, up, start, stop):
        angles = np.radians(np.linspace(start, stop, 13))
        return np.column_stack((x + across * np.cos(angles), y + up * np.sin(angles)))
    strokes = [np.array([(0, 9), (3, 12), (3, 0)]), arc(10, 6, 3.5, 6, 0, 360), arc(22, 3.5, 3, 3.5, 50, 310),
               np.array([(28, 0), (28, 7)]), np.concatenate((arc(30.5, 4.5, 2.5, 2.5, 180, 0), [(33, 0)])),
               np.concatenate((arc(35.5, 4.5, 2.5, 2.5, 180, 0), [(38, 0)]))]
    return [stroke * 0.0016 + (0.320, 0.080) for stroke in strokes]


def _darkness(places, path, width):
    """How much of each place a pen line covers, with soft edges."""
    result = np.zeros(len(places))
    for a, b in zip(path[:-1], path[1:]):
        near = np.all((places > np.minimum(a, b) - width) & (places < np.maximum(a, b) + width), axis=1)
        along_line = np.clip(((places[near] - a) @ (b - a)) / np.dot(b - a, b - a), 0.0, 1.0)
        away = np.hypot(*(places[near] - a - along_line[:, None] * (b - a)).T)
        result[near] = np.maximum(result[near], np.clip((width - away) / (width * 0.5), 0.0, 1.0))
    return result


def photograph(path, seen=seen_from_above):
    """Save a picture of the sheet on a wooden table. `seen` places it in the picture."""
    width, height = SIZE
    # Both ways of seeing are projective, so four corners give the way back.
    rows, values = [], []
    for (u, v), (x, y) in zip(seen(CORNERS), CORNERS):
        rows += [(u, v, 1, 0, 0, 0, -u * x, -v * x), (0, 0, 0, u, v, 1, -u * y, -v * y)]
        values += [x, y]
    back = np.append(np.linalg.solve(rows, values), 1.0).reshape(3, 3)
    u, v = np.meshgrid((np.arange(width) + 0.5) / width, (np.arange(height) + 0.5) / height)
    places = np.column_stack((u.ravel(), v.ravel(), np.ones(width * height))) @ back.T
    places = places[:, :2] / places[:, 2:]

    grain = np.sin(places[:, 0] * 260 + 3 * np.sin(places[:, 1] * 9)) * 0.03
    boards = np.where(np.abs((places[:, 0] + 0.07) % 0.15) < 0.0015, 0.6, 1.0)
    colors = np.array([0.46, 0.32, 0.21]) * (1.0 + grain[:, None]) * boards[:, None]
    paper = np.all((places >= 0.0) & (places <= SHEET), axis=1)
    light = 0.97 - 0.12 * (1.0 - v.ravel()) - 0.05 * u.ravel()
    colors[paper] = np.array([0.97, 0.95, 0.89]) * light[paper, None]

    tip = GRAIN[1]
    arrow = [GRAIN, np.array([tip + (-0.007, -0.014), tip, tip + (0.007, -0.014)])]
    thin = [np.concatenate((SQUARE, SQUARE[:1])), *arrow, *_writing()]
    ink = np.zeros(len(places))
    for line, pen in [(outline(), 0.0012), *((line, 0.0008) for line in thin)]:
        ink = np.maximum(ink, _darkness(places, line, pen))
    colors = colors * (1.0 - ink[:, None]) + np.array([0.10, 0.10, 0.14]) * ink[:, None]

    image = bpy.data.images.new("Photograph", width, height)
    image.pixels.foreach_set(np.column_stack((colors, np.ones(len(colors)))).astype(np.float32).ravel())
    image.filepath_raw, image.file_format = str(path), "JPEG" if str(path).endswith(".jpg") else "PNG"
    image.save()
    bpy.data.images.remove(image)
