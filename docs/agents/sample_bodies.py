# SPDX-License-Identifier: Apache-2.0
"""Make the four-legged body for the tail band in docs/guide/agents.md."""

from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
import odd_avatars


def _field(shape, points):
    """Negative inside the round limbs or head. Sample them directly, without Blender's remesh."""
    field = np.full(points.shape[:-1], np.inf)
    for start, end, r, s in shape.limbs:
        a, b = np.round([start, end], 6)
        axis = b - a
        t = np.clip(((points - a) * axis).sum(-1) / (axis * axis).sum(), 0, 1)
        delta = points - a - t[..., None] * axis
        field = np.minimum(field, (delta * delta).sum(-1) - (r + t * (s - r)) ** 2)
    for center, radii in shape.balls:
        center, radii = np.round([center, radii], 6)
        delta = (points - center) / radii
        field = np.minimum(field, ((delta * delta).sum(-1) - 1) * radii.min() ** 2)
    # Round before deciding which grid edges cross the skin.
    return field.round(10)


def animal():
    """Return the animal mesh object and the landmarks from the same shape."""
    shape = odd_avatars.four_legs()
    step = .016
    # Leave empty space on every side so rolling the grid adds no crossings.
    grid = np.mgrid[-56:60, -13:14, -3:76].transpose(1, 2, 3, 0)
    field = _field(shape, grid * step)
    cells, hits = [], []
    for axis, direction in enumerate(np.eye(3, dtype=int)):
        other = np.roll(field, -1, axis)
        crossing = (field < 0) != (other < 0)
        a, b = field[crossing], other[crossing]
        hits.append(grid[crossing] + (a / (a - b))[:, None] * direction)
        # Walk around the edge, facing out of the animal.
        u, v = np.roll(direction, 1), np.roll(direction, 2)
        corners = grid[crossing, None] - [u + v, v, (0, 0, 0), u]
        corners[a >= 0] = corners[a >= 0, ::-1]
        cells.append(corners)

    # Average the edge hits in each cell, in a fixed order.
    _, indices, counts = np.unique(np.concatenate(cells).reshape(-1, 3), axis=0,
                                   return_inverse=True, return_counts=True)
    points = np.zeros((len(counts), 3))
    faces = indices.reshape(-1, 4)
    np.add.at(points, faces, np.concatenate(hits)[:, None, :])
    points = (points * step / counts[:, None]).round(6)
    mesh = bpy.data.meshes.new("Animal")
    mesh.from_pydata(points.tolist(), [], faces.tolist())
    obj = bpy.data.objects.new("Animal", mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj, shape.parts


if __name__ == "__main__":
    folder = Path("build")
    folder.mkdir(exist_ok=True)
    obj, _ = animal()
    bpy.data.libraries.write(str((folder / "animal.blend").resolve()), {obj})
