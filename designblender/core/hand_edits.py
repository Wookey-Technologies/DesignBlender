# SPDX-License-Identifier: Apache-2.0
"""Fit changes made by hand to a new drape of the same cloth."""

import numpy as np


def _normals(positions, triangles):
    points = positions[triangles]
    face = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    result = np.zeros_like(positions)
    np.add.at(result, triangles.ravel(), np.repeat(face, 3, axis=0))
    return result / np.maximum(np.linalg.norm(result, axis=1)[:, None], 1e-30)


def turns(edges, triangles, before, after, known=None):
    """The rotation of the cloth around each vertex, from one drape to the other.

    It fits the edges at a vertex and its surface direction, so it needs no
    pattern axes and is the same on both sides of a seam. Edges and triangles
    with a vertex outside `known` say nothing.
    """
    if known is not None:
        edges, triangles = edges[known[edges].all(axis=1)], triangles[known[triangles].all(axis=1)]
    a, b = edges.T
    old, new = before[b] - before[a], after[b] - after[a]
    product = new[:, :, None] * old[:, None, :]
    total = np.zeros((len(before), 3, 3))
    size = np.zeros(len(before))
    for end in (a, b):
        np.add.at(total, end, product)
        np.add.at(size, end, np.linalg.norm(old, axis=1) * np.linalg.norm(new, axis=1))
    # Edges alone cannot tell the front of flat cloth from its back.
    n, m = _normals(after, triangles), _normals(before, triangles)
    total += size[:, None, None] * n[:, :, None] * m[:, None, :]
    total[size <= 0] = np.eye(3)
    u, _, v = np.linalg.svd(total)
    u[:, :, 2] *= np.sign(np.linalg.det(u) * np.linalg.det(v))[:, None]
    return u @ v


def spread(values, known, edges, rounds=40):
    """Fade values smoothly into the vertices that have none, over a few rows of cloth."""
    if known.all():
        return values
    result = np.where(known[:, None], values, 0.)
    a, b = edges[~known[edges].all(axis=1)].T
    count = np.bincount(np.r_[a, b], minlength=len(values))
    free = np.flatnonzero(~known & (count > 0))
    for _ in range(rounds):
        total = np.zeros_like(result)
        np.add.at(total, a, result[b])
        np.add.at(total, b, result[a])
        result[free] = total[free] / count[free, None]
    return result
