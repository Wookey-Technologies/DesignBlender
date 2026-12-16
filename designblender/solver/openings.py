# SPDX-License-Identifier: Apache-2.0
"""Let edges that used to be sewn come apart.

Sewn edges end up at exactly the same place. Contact can't tell which side of
each other such points are on, so after a seam is turned off or a zipper is
opened they would stay stuck together.
"""

import numpy as np

_STEP = 0.02  # of the cloth's own spacing, moved by each side
_SAME = 1e-6  # m


def separate(positions, triangles, seams, fixed, unit=1.):
    """Return positions with unsewn points that coincide moved slightly apart.

    `seams` holds the (a, b) vertex pairs that are still sewn. Points sewn to
    each other move together, each group toward its own cloth. `fixed` points
    stay. Returns `positions` itself when nothing coincides.
    """
    positions = np.asarray(positions, float)
    used = np.unique(triangles)
    keys = np.round(positions[used] / (_SAME * unit)).astype(np.int64)
    _, place, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    place = place.ravel()
    shared = np.flatnonzero(counts[place] > 1)
    if not len(shared):
        return positions
    parent = {}

    def root(v):
        while parent.setdefault(v, v) != v:
            v = parent[v]
        return v

    for a, b in seams:
        for x, y in zip(np.asarray(a).tolist(), np.asarray(b).tolist()):
            parent[root(x)] = root(y)
    # A tight fold can put both ends of a cloth edge in the same cell.
    # They belong to one triangle, so pulling them apart can pierce the fold.
    cells = np.empty(len(positions), dtype=int)
    cells[used] = place
    for k in range(3):
        a, b = triangles[:, k], triangles[:, k - 1]
        same = cells[a] == cells[b]
        for x, y in zip(a[same].tolist(), b[same].tolist()):
            parent[root(x)] = root(y)
    places = {}
    for i in shared:
        vertex = int(used[i])
        places.setdefault(int(place[i]), {}).setdefault(root(vertex), []).append(vertex)
    places = [groups for groups in places.values() if len(groups) > 1]
    if not places:
        return positions

    # The way from each point to the middle of its own neighboring cloth.
    arm, reach, faces = np.zeros_like(positions), np.zeros(len(positions)), np.zeros(len(positions))
    for k in range(3):
        corner = triangles[:, k]
        for other in (triangles[:, k - 1], triangles[:, k - 2]):
            step = positions[other] - positions[corner]
            np.add.at(arm, corner, step)
            np.add.at(reach, corner, np.linalg.norm(step, axis=1))
        np.add.at(faces, corner, 2)
    result = positions.copy()
    for groups in places:
        ways = {g: arm[v].sum(axis=0) / faces[v].sum() for g, v in groups.items()}
        middle = np.mean(list(ways.values()), axis=0)
        for group, vertices in groups.items():
            way = ways[group] - middle
            size, spacing = np.linalg.norm(way), reach[vertices].sum() / faces[vertices].sum()
            if size > 1e-3 * spacing and not fixed[vertices].any():
                result[vertices] += way / size * spacing * _STEP
    return result
