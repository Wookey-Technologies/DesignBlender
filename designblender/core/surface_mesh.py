# SPDX-License-Identifier: Apache-2.0
"""A smaller manifold surface for the numerical pattern solve."""

import heapq

import numpy as np


def _frame(vertices, used):
    """A repeatable proper frame from the shape and stable vertex numbers."""
    center = vertices[used].mean(axis=0)
    cloud = vertices[used] - center
    _, values, axes = np.linalg.svd(cloud, full_matrices=False)
    # Equal principal lengths still need a frame that turns with the body.
    groups = np.split(np.arange(3), np.flatnonzero(np.abs(np.diff(values)) > values[0] * 1e-8) + 1)
    for group in groups:
        if len(group) == 1:
            continue
        projection = cloud @ axes[group].T @ axes[group]
        for index in group:
            lengths = np.linalg.norm(projection, axis=1)
            anchor = np.flatnonzero(lengths >= lengths.max() * (1 - 1e-8))[0]
            if lengths[anchor] < values[0] * 1e-12:
                break
            direction = projection[anchor] / lengths[anchor]
            axes[index] = direction
            projection -= (projection @ direction)[:, None] * direction
    for axis in axes[:2]:
        along = cloud @ axis
        anchor = np.flatnonzero(np.abs(along) >= np.abs(along).max() * (1 - 1e-8))[0]
        if along[anchor] < 0:
            axis *= -1
    axes[2] = np.cross(axes[0], axes[1])
    return center, axes


def _coarse(vertices, triangles):
    points = vertices[triangles]
    normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-30)
    edges = np.sort(triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    _, inverse, count = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(inverse, kind="stable")
    start = np.r_[0, np.cumsum(count)[:-1]][count == 2]
    a, b = order[start] // 3, order[start + 1] // 3
    cosine = (normals[a] * normals[b]).sum(axis=1)
    return len(cosine) > 0 and np.quantile(cosine, .1) < np.cos(np.radians(25))


def _rounded(vertices, triangles, normals, seams):
    """Round a private copy, keeping every free edge and marked cut exact."""
    original, used = vertices, np.unique(triangles)
    vertices, triangles, normals = vertices.copy(), triangles.copy(), normals.copy()
    marked = {tuple(sorted(e)) for e in seams}
    for _ in range(2 if len(triangles) <= 128 else 1):
        edges, count = np.unique(np.sort(triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1),
                                 axis=0, return_counts=True)
        middle = {tuple(e): len(vertices) + i for i, e in enumerate(edges)}
        fixed = {tuple(e) for e in edges[count == 1]} | (marked & set(middle))
        locked = {a for e in fixed for a in e} | {middle[e] for e in fixed}
        vertices = np.r_[vertices, vertices[edges].mean(axis=1)]
        new_normals = normals[edges].sum(axis=1)
        new_normals /= np.maximum(np.linalg.norm(new_normals, axis=1)[:, None], 1e-30)
        # Interpolate the ease offset so drawn seams stay exact after rounding.
        for edge in marked & set(middle):
            new_normals[middle[edge] - len(normals)] = normals[list(edge)].mean(axis=0)
        normals = np.r_[normals, new_normals]
        faces = []
        for a, b, c in triangles:
            ab, bc, ca = [middle[tuple(sorted(e))] for e in ((a, b), (b, c), (c, a))]
            faces.extend(((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)))
        triangles = np.array(faces, int)
        marked = {tuple(sorted(e)) for a, b in marked if (a, b) in middle
                  for e in ((a, middle[a, b]), (middle[a, b], b))}
        edges = np.unique(np.sort(triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
        a, b = edges.T
        degree = np.bincount(edges.ravel(), minlength=len(vertices))
        moving = degree > 0
        moving[list(locked)] = False
        # The reverse pass counters the shrink of ordinary neighbor averaging.
        for _ in range(12):
            for amount in (.5, -.53):
                average = np.column_stack([np.bincount(a, vertices[b, k], minlength=len(vertices))
                                           + np.bincount(b, vertices[a, k], minlength=len(vertices)) for k in range(3)])
                delta = average / np.maximum(degree[:, None], 1) - vertices
                vertices[moving] += amount * delta[moving]
    # Restore size from the real body's original samples, in its own frame.
    a, b = original[used], vertices[used]
    matrix = np.linalg.lstsq(b - b.mean(axis=0), a - a.mean(axis=0), rcond=None)[0]
    scale = max(1., float(np.linalg.svd(matrix, compute_uv=False).max()))
    return vertices, triangles, normals, marked, scale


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
