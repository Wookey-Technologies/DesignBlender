# SPDX-License-Identifier: Apache-2.0
"""A smaller manifold surface for the numerical pattern solve."""

import heapq

import numpy as np


def _cluster(points, faces, fixed, spacing, boundary, euler):
    """Try a fast grid reduction; accept only a consistently wound manifold."""
    cells = np.floor((points - points.min(axis=0)) / spacing).astype(np.int64)
    cells[fixed, 0] = np.arange(len(points))[fixed] + int(cells[:, 0].max()) + 1
    _, inverse = np.unique(cells, axis=0, return_inverse=True)
    count = np.bincount(inverse)
    representative = np.full(len(count), len(points), int)
    np.minimum.at(representative, inverse, np.arange(len(points)))
    reduced = points.copy()
    for k in range(3):
        reduced[representative, k] = np.bincount(inverse, points[:, k]) / count
    mapping = representative[inverse]
    output = mapping[faces]
    keep = (output[:, 0] != output[:, 1]) & (output[:, 1] != output[:, 2]) & (output[:, 2] != output[:, 0])
    output = output[keep]
    if not len(output):
        return None
    old = points[faces[keep]]
    new = reduced[output]
    old_n = np.cross(old[:, 1] - old[:, 0], old[:, 2] - old[:, 0])
    new_n = np.cross(new[:, 1] - new[:, 0], new[:, 2] - new[:, 0])
    if (np.sum(old_n * new_n, axis=1) <= .5 * np.linalg.norm(old_n, axis=1) * np.linalg.norm(new_n, axis=1)).any():
        return None
    _, first = np.unique(np.sort(output, axis=1), axis=0, return_index=True)
    output = output[np.sort(first)]
    directed = output[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    edges, edge_inverse, counts = np.unique(np.sort(directed, axis=1), axis=0, return_inverse=True, return_counts=True)
    if counts.max() > 2 or not np.array_equal(edges[counts == 1], boundary):
        return None
    if len(np.unique(output)) - len(edges) + len(output) != euler:
        return None
    order = np.argsort(edge_inverse, kind="stable")
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    twice = counts == 2
    a, b = order[starts[twice]], order[starts[twice] + 1]
    if (directed[a] != directed[b, ::-1]).any():
        return None
    # One corner fan per vertex; this also catches pinched clusters.
    parent = np.arange(3 * len(output))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return int(i)

    for x, y in zip(a, b):
        i, k = divmod(int(x), 3)
        j, l = divmod(int(y), 3)
        parent[root(3 * i + k)] = root(3 * j + (l + 1) % 3)
        parent[root(3 * i + (k + 1) % 3)] = root(3 * j + l)
    if len({root(i) for i in range(len(parent))}) != len(np.unique(output)):
        return None
    return reduced, output


def coarsen(vertices, triangles, protected=(), target=2500):
    """Collapse short interior edges, preserving boundaries and marked seams.

    The link test preserves topology. Local face tests reject flipped and
    thin triangles. Vertex numbers stay stable, including protected vertices.
    """
    if len(triangles) <= max(8000, target):
        return vertices, triangles
    points, faces = vertices.copy(), triangles.copy()
    used = np.ones(len(faces), bool)
    present = np.ones(len(points), bool)
    incident = [set() for _ in points]
    for i, face in enumerate(faces):
        for vertex in face:
            incident[int(vertex)].add(i)
    edges, counts = np.unique(np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1),
                              axis=0, return_counts=True)
    fixed = np.zeros(len(points), bool)
    fixed[edges[counts == 1].ravel()] = True
    fixed[list(protected)] = True
    # Keep exact developments fast and exact, including a dense cylinder or cone.
    a, b, c = (points[faces[:, k]] for k in range(3))
    angles = np.zeros(len(points))
    for k, (u, v) in enumerate(((b - a, c - a), (c - b, a - b), (a - c, b - c))):
        value = np.arctan2(np.linalg.norm(np.cross(u, v), axis=1), np.sum(u * v, axis=1))
        np.add.at(angles, faces[:, k], value)
    interior = (~fixed) & (angles > 0)
    curvature = np.abs(angles[interior] - 2 * np.pi)
    # A cone has one concentrated tip; cutting it opens an exact development.
    if len(curvature) <= 4 or np.partition(curvature, -4)[:-4].sum() < .05:
        return vertices, triangles
    fixed[angles == 0] = True
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2
    spacing = float(np.sqrt(2 * area / target))
    clustered = _cluster(points, faces, fixed, spacing, edges[counts == 1], len(np.unique(faces)) - len(edges) + len(faces))
    if clustered is not None and len(clustered[1]) < len(faces) * .6:
        return clustered
    candidates = edges[~fixed[edges].any(axis=1)]
    lengths = np.sum((points[candidates[:, 0]] - points[candidates[:, 1]])**2, axis=1)
    queue = [(float(length), int(a), int(b)) for length, (a, b) in zip(lengths, candidates)]
    heapq.heapify(queue)
    count = len(faces)
    while count > target and queue:
        length, a, b = heapq.heappop(queue)
        if not present[a] or not present[b]:
            continue
        shared = incident[a] & incident[b]
        if len(shared) != 2:
            continue
        current = float(np.sum((points[a] - points[b])**2))
        if current > length * 1.01:
            heapq.heappush(queue, (current, a, b))
            continue
        near_a = set(faces[list(incident[a])].ravel()) - {a}
        near_b = set(faces[list(incident[b])].ravel()) - {b}
        opposite = set(faces[list(shared)].ravel()) - {a, b}
        if near_a & near_b != opposite:
            continue
        affected = np.array(sorted((incident[a] | incident[b]) - shared), int)
        before = faces[affected]
        after = np.where(before == b, a, before)
        middle = (points[a] + points[b]) / 2
        old = points[before]
        new = points[after].copy()
        new[after == a] = middle
        old_normal = np.cross(old[:, 1] - old[:, 0], old[:, 2] - old[:, 0])
        normal = np.cross(new[:, 1] - new[:, 0], new[:, 2] - new[:, 0])
        old_area, area = np.linalg.norm(old_normal, axis=1), np.linalg.norm(normal, axis=1)
        longest = np.max(np.sum((new - np.roll(new, 1, axis=1))**2, axis=2), axis=1)
        if ((area < old_area * .1).any()
                or (np.sum(normal * old_normal, axis=1) < .5 * old_area * area).any()
                or (longest > area * 40).any()):
            continue
        touched = incident[a] | incident[b]
        for i in touched:
            for vertex in faces[i]:
                incident[int(vertex)].discard(i)
        for i in shared:
            used[i] = False
        faces[affected] = after
        for i, face in zip(affected, after):
            for vertex in face:
                incident[int(vertex)].add(int(i))
        points[a] = middle
        present[b] = False
        count -= 2
        for vertex in near_a | near_b:
            vertex = int(vertex)
            if vertex != a and present[vertex] and not fixed[vertex]:
                u, v = sorted((a, vertex))
                heapq.heappush(queue, (float(np.sum((points[u] - points[v])**2)), u, v))
    return points, faces[used]
