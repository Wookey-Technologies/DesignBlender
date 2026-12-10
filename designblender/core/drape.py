# SPDX-License-Identifier: Apache-2.0
"""Carries a garment's 3D shape over to a new mesh after a pattern edit.

Pattern positions link the two meshes. A new vertex inside the old pattern
keeps its exact place on the old cloth. One outside it, where the piece grew,
continues the shape of the nearest cloth.
"""

from dataclasses import dataclass

import numpy as np

_NEIGHBORS = 16  # old vertices that decide how the cloth continues past an edge


@dataclass
class Shape:
    """A garment mesh in 3D that remembers its pattern."""

    pieces: list  # piece IDs; vertex_piece indexes into this
    vertex_piece: np.ndarray  # (n,)
    rest: np.ndarray  # (n, 2) position in the piece's own frame
    triangles: np.ndarray  # (m, 3)
    positions: np.ndarray  # (n, 3) world, meters


def transfer(shape, mesh):
    """Positions for a new GarmentMesh, and the IDs of pieces with no old shape.

    Vertices of those pieces are NaN and need a starting position.
    """
    result = np.full((len(mesh.rest), 3), np.nan)
    missing = []
    for index, piece in enumerate(mesh.pieces):
        new = mesh.vertex_piece == index
        triangles = np.empty((0, 3), int)
        if piece in shape.pieces:
            old = shape.vertex_piece == shape.pieces.index(piece)
            triangles = shape.triangles[old[shape.triangles[:, 0]]]
            flat = shape.rest[triangles]
            a, b = flat[:, 1] - flat[:, 0], flat[:, 2] - flat[:, 0]
            triangles = triangles[np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) > 1e-20]
        if len(triangles) == 0:
            missing.append(piece)
        else:
            result[new] = _carry(shape, triangles, mesh.rest[new])
    return result, missing


def _carry(shape, triangles, points):
    found, weights = _locate(shape.rest, triangles, points)
    result = np.empty((len(points), 3))
    inside = found >= 0
    corners = shape.positions[triangles[found[inside]]]
    result[inside] = (weights[inside][:, :, None] * corners).sum(axis=1)
    if not inside.all():
        used = np.unique(triangles)
        result[~inside] = _continue(shape.rest[used], shape.positions[used], points[~inside])
    return result


def _locate(rest, triangles, points):
    """The triangle holding each point, or -1, and the corner weights.

    Triangles are sorted into square cells so that each point is tested only
    against the few that could hold it.
    """
    a, b, c = (rest[triangles[:, k]] for k in range(3))
    u, v = b - a, c - a
    doubled = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    low, high = np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c)
    size = (high - low).max() * 1.01
    origin = low.min(axis=0) - size
    # No triangle is wider than a cell, so it touches at most two each way.
    width = int((high[:, 0].max() - origin[0]) / size) + 3

    def cell(p):
        return np.floor((p - origin) / size).astype(int)

    first, last = cell(low), cell(high)
    keys, owners = [], []
    for dx in (0, 1):
        for dy in (0, 1):
            at = first + (dx, dy)
            touches = (at <= last).all(axis=1)
            keys.append((at[:, 1] * width + at[:, 0])[touches])
            owners.append(np.flatnonzero(touches))
    keys, owners = np.concatenate(keys), np.concatenate(owners)
    order = np.argsort(keys, kind="stable")
    keys, owners = keys[order], owners[order]

    at = cell(points)
    within = (at[:, 0] >= 0) & (at[:, 0] < width)
    wanted = np.where(within, at[:, 1] * width + at[:, 0], -1)
    start, stop = np.searchsorted(keys, wanted), np.searchsorted(keys, wanted, side="right")
    count = stop - start
    point = np.repeat(np.arange(len(points)), count)
    offset = np.arange(len(point)) - np.repeat(np.cumsum(count) - count, count)
    triangle = owners[np.repeat(start, count) + offset]

    d = points[point] - a[triangle]
    second = (d[:, 0] * v[triangle, 1] - d[:, 1] * v[triangle, 0]) / doubled[triangle]
    third = (u[triangle, 0] * d[:, 1] - u[triangle, 1] * d[:, 0]) / doubled[triangle]
    weights = np.column_stack([1 - second - third, second, third])
    # Keep each point's best triangle; the slack covers points on an edge.
    worst = weights.min(axis=1)
    order = np.lexsort((worst, point))
    final = order[np.flatnonzero(np.diff(point[order], append=-1))] if len(order) else order
    final = final[worst[final] >= -1e-3]
    found, result = np.full(len(points), -1), np.zeros((len(points), 3))
    found[point[final]], result[point[final]] = triangle[final], weights[final]
    return found, result


def _continue(rest, positions, points):
    """Extend the cloth past its edge from the vertices nearest each point."""
    result = np.empty((len(points), 3))
    k = min(_NEIGHBORS, len(rest))
    for start in range(0, len(points), 512):
        chunk = points[start:start + 512]
        distance = ((chunk[:, None] - rest[None]) ** 2).sum(axis=2)
        near = np.argpartition(distance, k - 1, axis=1)[:, :k]
        closest = distance.argmin(axis=1)
        # The best linear map from pattern to 3D around the nearest vertex.
        flat = rest[near] - rest[closest][:, None]
        solid = positions[near] - positions[closest][:, None]
        square = np.einsum("nki,nkj->nij", flat, flat)
        square += np.eye(2) * (1e-9 * np.trace(square, axis1=1, axis2=2)[:, None, None] + 1e-30)
        mixed = np.einsum("nki,nkj->nij", flat, solid)
        linear = np.linalg.solve(square, mixed)
        step = chunk - rest[closest]
        result[start:start + 512] = positions[closest] + np.einsum("ni,nij->nj", step, linear)
    return result
