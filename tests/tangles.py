# SPDX-License-Identifier: Apache-2.0
"""Count cloth edge/triangle crossings, excluding pairs with shared points."""
from itertools import product
import math

import numpy as np


def crossings(positions, triangles):
    """Count transverse crossings; touching and coplanar cloth do not count.

    Each undirected edge is tested once against each triangle. A crossing on
    a triangle boundary can count on both faces, so this is not a knot count.
    """
    points, faces = np.asarray(positions, float), np.asarray(triangles, int)
    if not len(faces):
        return 0
    edges = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]],
                                               faces[:, [2, 0]]]), axis=1), axis=0)
    corners = points[faces]
    low, high = corners.min(axis=1), corners.max(axis=1)
    cell = max(float(np.median(np.linalg.norm(corners[:, 1:] - corners[:, :1], axis=2))), 1e-8)

    def cells(lo, hi):
        a, b = np.floor(lo / cell).astype(int), np.floor(hi / cell).astype(int)
        if math.prod(int(y) - int(x) + 1 for x, y in zip(a, b)) > 512:
            return None
        return product(*(range(x, y + 1) for x, y in zip(a, b)))

    bins, wide = {}, []
    for f, (lo, hi) in enumerate(zip(low, high)):
        keys = cells(lo, hi)
        if keys is None:
            wide.append(f)
        else:
            for key in keys:
                bins.setdefault(key, []).append(f)
    count = 0
    for a, b in edges:
        p, q = points[[a, b]]
        lo, hi = np.minimum(p, q), np.maximum(p, q)
        keys = cells(lo, hi)
        ids = np.arange(len(faces)) if keys is None else np.array(
            sorted(set(wide).union(*(bins.get(key, ()) for key in keys))), dtype=int)
        possible = ((high[ids] >= lo).all(axis=1) & (low[ids] <= hi).all(axis=1) &
                    ~((faces[ids] == a) | (faces[ids] == b)).any(axis=1))
        tri = corners[ids[possible]]
        u, v = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        normal = np.cross(u, v)
        before = np.einsum("ij,ij->i", p - tri[:, 0], normal)
        after = np.einsum("ij,ij->i", q - tri[:, 0], normal)
        through = before * after < 0
        tri, u, v, normal = tri[through], u[through], v[through], normal[through]
        fraction = before[through] / (before[through] - after[through])
        hit = p + fraction[:, None] * (q - p) - tri[:, 0]
        area = np.einsum("ij,ij->i", normal, normal)
        s = np.einsum("ij,ij->i", np.cross(hit, v), normal)
        t = np.einsum("ij,ij->i", np.cross(u, hit), normal)
        tolerance = area * 1e-10
        count += np.count_nonzero((s >= -tolerance) & (t >= -tolerance) &
                                  (s + t <= area + tolerance))
    return int(count)
