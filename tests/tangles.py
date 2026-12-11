# SPDX-License-Identifier: Apache-2.0
"""Count cloth edge/triangle crossings, excluding pairs with shared points."""
from functools import lru_cache
import math

import numpy as np


@lru_cache(maxsize=1)
def edges(triangles, count):
    faces = np.frombuffer(triangles, dtype=np.int64).reshape(-1, 3)
    ends = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    codes = np.unique(ends.min(axis=1) * count + ends.max(axis=1))
    return np.column_stack([codes // count, codes % count])


def bins(low, high, cell, origin, widths):
    """Put bounded boxes in grid cells; keep very large boxes separately."""
    first = np.floor(low / cell).astype(np.int64)
    sizes = np.floor(high / cell).astype(np.int64) - first + 1
    counts = np.prod(np.minimum(sizes, 513), axis=1)
    small = counts <= 512
    ids = np.repeat(np.flatnonzero(small), counts[small])
    offset = np.arange(len(ids)) - np.repeat(np.cumsum(counts[small]) - counts[small], counts[small])
    x, y, _ = sizes[ids].T
    keys = first[ids] + np.column_stack([offset % x, offset // x % y, offset // x // y])
    if widths is not None:
        keys -= origin
        keys = (keys[:, 0] * widths[1] + keys[:, 1]) * widths[2] + keys[:, 2]
        return keys, ids, np.flatnonzero(~small)
    # Very distant boxes may need more than one integer for an exact key.
    return np.ascontiguousarray(keys).view("V24").ravel(), ids, np.flatnonzero(~small)


def pairs(edge_low, edge_high, face_low, face_high, cell):
    """Yield each possible edge/face pair once."""
    origin = np.floor(face_low.min(axis=0) / cell).astype(np.int64)
    widths = np.floor(face_high.max(axis=0) / cell).astype(np.int64) - origin + 1
    if math.prod(map(int, widths)) > np.iinfo(np.int64).max:
        widths = None
    edge_keys, edge_ids, wide_edges = bins(edge_low, edge_high, cell, origin, widths)
    face_keys, face_ids, wide_faces = bins(face_low, face_high, cell, origin, widths)
    order = np.argsort(face_keys)
    face_keys, face_ids = face_keys[order], face_ids[order]
    first = np.searchsorted(face_keys, edge_keys, side="left")
    counts = np.searchsorted(face_keys, edge_keys, side="right") - first
    edge = np.repeat(edge_ids, counts)
    offset = np.arange(len(edge)) - np.repeat(np.cumsum(counts) - counts, counts)
    face = face_ids[np.repeat(first, counts) + offset]
    count = len(face_low)
    unique = np.unique(edge * count + face)
    for start in range(0, len(unique), 100000):
        yield unique[start:start + 100000]
    # These pairs cannot occur in the grid or in the other large-box group.
    for edge in wide_edges:
        yield edge * count + np.arange(count)
    if len(wide_faces):
        small = np.setdiff1d(np.arange(len(edge_low)), wide_edges)
        for start in range(0, len(small), max(1, 100000 // len(wide_faces))):
            ids = small[start:start + max(1, 100000 // len(wide_faces))]
            yield (ids[:, None] * count + wide_faces).ravel()


def crossings(positions, triangles):
    """Count transverse crossings; touching and coplanar cloth do not count.

    Each undirected edge is tested once against each triangle. A crossing on
    a triangle boundary can count on both faces, so this is not a knot count.
    """
    points, faces = np.asarray(positions, float), np.asarray(triangles, int)
    if not len(faces):
        return 0
    edge_ids = edges(faces.astype(np.int64, copy=False).tobytes(), len(points))
    corners = points[faces]
    low, high = corners.min(axis=1), corners.max(axis=1)
    ends = points[edge_ids]
    edge_low, edge_high = ends.min(axis=1), ends.max(axis=1)
    cell = max(float(np.median(np.linalg.norm(corners[:, 1:] - corners[:, :1], axis=2))), 1e-8)
    count = 0
    for batch in pairs(edge_low, edge_high, low, high, cell):
        edge, face = batch // len(faces), batch % len(faces)
        possible = ((high[face] >= edge_low[edge]).all(axis=1)
                    & (low[face] <= edge_high[edge]).all(axis=1)
                    & ~(faces[face, :, None] == edge_ids[edge, None, :]).any(axis=(1, 2)))
        edge, face = edge[possible], face[possible]
        p, q = ends[edge, 0], ends[edge, 1]
        tri = corners[face]
        u, v = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        normal = np.cross(u, v)
        before = np.einsum("ij,ij->i", p - tri[:, 0], normal)
        after = np.einsum("ij,ij->i", q - tri[:, 0], normal)
        through = before * after < 0
        tri, u, v, normal = tri[through], u[through], v[through], normal[through]
        fraction = before[through] / (before[through] - after[through])
        hit = p[through] + fraction[:, None] * (q[through] - p[through]) - tri[:, 0]
        area = np.einsum("ij,ij->i", normal, normal)
        s = np.einsum("ij,ij->i", np.cross(hit, v), normal)
        t = np.einsum("ij,ij->i", np.cross(u, hit), normal)
        tolerance = area * 1e-10
        count += np.count_nonzero((s >= -tolerance) & (t >= -tolerance) &
                                  (s + t <= area + tolerance))
    return int(count)
