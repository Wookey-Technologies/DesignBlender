# SPDX-License-Identifier: Apache-2.0
"""Free boundary triangle flattening, using only small arrays and sparse products."""

from collections import deque
from dataclasses import dataclass

import numpy as np


class FlattenError(ValueError):
    pass


@dataclass
class Flat:
    points: np.ndarray
    stretch: np.ndarray
    mean_stretch: float
    flipped: bool


def triangle_frames(vertices, triangles):
    """Each triangle's intrinsic coordinates and area-weighted gradients."""
    a, b, c = (vertices[triangles[:, i]] for i in range(3))
    ab, ac = b - a, c - a
    length = np.linalg.norm(ab, axis=1)
    x = np.sum(ab * ac, axis=1) / length
    y = np.linalg.norm(np.cross(ab, ac), axis=1) / length
    if (length <= 1e-12).any() or (y <= 1e-12).any():
        raise FlattenError("The selection has zero area or very thin triangles; clean the mesh first")
    gradient = np.zeros((len(triangles), 3, 2))
    gradient[:, :, 0] = np.column_stack([-1 / length, 1 / length, np.zeros(len(x))])
    gradient[:, :, 1] = np.column_stack([(x / length - 1) / y, -x / (length * y), 1 / y])
    return gradient, length * y / 2


def _unfold(vertices, triangles):
    """Develop a face tree. Developable disks are already exact at this step."""
    owners = {}
    for i, face in enumerate(triangles):
        for a, b in zip(face, np.roll(face, -1)):
            owners.setdefault(tuple(sorted((int(a), int(b)))), []).append(i)
    result = np.full((len(vertices), 2), np.nan)
    a, b, c = triangles[0]
    length = np.linalg.norm(vertices[b] - vertices[a])
    x = np.dot(vertices[b] - vertices[a], vertices[c] - vertices[a]) / length
    height = np.linalg.norm(np.cross(vertices[b] - vertices[a], vertices[c] - vertices[a])) / length
    result[[a, b, c]] = [(0, 0), (length, 0), (x, height)]
    queue, seen = deque([0]), {0}
    while queue:
        i = queue.popleft()
        face = triangles[i]
        for a, b in zip(face, np.roll(face, -1)):
            for j in owners[tuple(sorted((int(a), int(b))))]:
                if j in seen:
                    continue
                seen.add(j)
                queue.append(j)
                other = triangles[j]
                k = next(k for k in range(3) if other[k] == b)
                start, end, third = other[k], other[(k + 1) % 3], other[(k + 2) % 3]
                if np.isfinite(result[third]).all():
                    continue
                edge = result[end] - result[start]
                size = np.linalg.norm(edge)
                if size < 1e-14:
                    continue
                direction = edge / size
                solid = vertices[end] - vertices[start]
                solid_size = np.linalg.norm(solid)
                d = vertices[third] - vertices[start]
                along = d @ solid / solid_size
                up = np.linalg.norm(np.cross(solid, d)) / solid_size
                result[third] = result[start] + along * direction + up * np.array([-direction[1], direction[0]])
    if not np.isfinite(result).all():
        raise FlattenError("The surface is not one connected piece")
    return result


def _cg(product, rhs, initial, diagonal, fixed, steps=240):
    """Jacobi preconditioned conjugate gradients; fixed entries are zero."""
    x = initial.copy()
    x[fixed] = 0
    r = rhs - product(x)
    r[fixed] = 0
    z = r / np.maximum(diagonal, 1e-20)
    p, rz = z.copy(), float(np.sum(r * z))
    threshold = max(rz * 1e-16, 1e-26)
    for _ in range(steps):
        if rz <= threshold:
            break
        q = product(p)
        q[fixed] = 0
        pq = float(np.sum(p * q))
        if pq <= 1e-30:
            break
        alpha = rz / pq
        x += alpha * p
        r -= alpha * q
        z = r / np.maximum(diagonal, 1e-20)
        next_rz = float(np.sum(r * z))
        p = z + (next_rz / rz) * p
        rz = next_rz
    return x


def distortion(vertices, triangles, points):
    """Worst principal length error per face, weighted mean, and orientation."""
    gradient, area = triangle_frames(vertices, triangles)
    jacobian = np.einsum("tki,tkj->tji", gradient, points[triangles])
    singular = np.linalg.svd(jacobian, compute_uv=False)
    error = np.abs(singular - 1).max(axis=1)
    return error, float(error @ area / area.sum()), bool((np.linalg.det(jacobian) <= 1e-10).any())


def flatten(vertices, triangles, iterations=16, accuracy=1e-7):
    """LSCM followed by local/global ARAP, with extra weight on boundary lengths.

    The linear solves are matrix free. No dense vertex by vertex matrix is
    allocated. World coordinates are normalized before solving.
    """
    vertices, triangles = np.asarray(vertices, float), np.asarray(triangles, int)
    scale = float(np.ptp(vertices, axis=0).max())
    if not scale > 1e-10:
        raise FlattenError("The selected surface has no size")
    v = (vertices - vertices.mean(axis=0)) / scale
    gradient, area = triangle_frames(v, triangles)
    n = len(v)
    ids = triangles.ravel()

    def scatter(values):
        return np.column_stack([np.bincount(ids, values[:, :, k].ravel(), minlength=n) for k in range(2)])

    def jacobian(uv):
        return np.einsum("tki,tkj->tji", gradient, uv[triangles])

    uv = _unfold(v, triangles)
    error, mean, flipped = distortion(v, triangles, uv)
    if error.max() < accuracy and not flipped:
        return Flat(uv * scale, error, mean, False)

    # Cauchy-Riemann equations with two boundary positions fixed.
    edges, inverse, count = np.unique(np.sort(triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1),
                                      axis=0, return_inverse=True, return_counts=True)
    boundary = edges[count == 1]
    if not len(boundary):
        raise FlattenError("Cut the closed surface open before flattening")
    rim = np.unique(boundary)
    first = int(rim[np.argmax(np.linalg.norm(v[rim] - v[rim].mean(axis=0), axis=1))])
    second = int(rim[np.argmax(np.linalg.norm(v[rim] - v[first], axis=1))])
    pins = np.zeros_like(uv)
    pins[second, 0] = max(np.linalg.norm(uv[second] - uv[first]), np.linalg.norm(v[second] - v[first]))
    fixed = [first, second]

    def conformal(positions):
        j = jacobian(positions)
        residual = np.column_stack([j[:, 0, 0] - j[:, 1, 1], j[:, 1, 0] + j[:, 0, 1]]) * area[:, None]
        gx, gy = gradient[:, :, 0], gradient[:, :, 1]
        return scatter(np.stack([gx * residual[:, :1] + gy * residual[:, 1:],
                                 -gy * residual[:, :1] + gx * residual[:, 1:]], axis=2))

    diagonal = np.bincount(ids, (area[:, None] * (gradient**2).sum(axis=2)).ravel(), minlength=n)[:, None]
    if n <= 300:
        normal = np.zeros((2 * n, 2 * n))
        for i in range(3):
            for j in range(3):
                gx, gy = gradient[:, i, 0], gradient[:, i, 1]
                hx, hy = gradient[:, j, 0], gradient[:, j, 1]
                same, mixed = area * (gx * hx + gy * hy), area * (gy * hx - gx * hy)
                a, b = 2 * triangles[:, i], 2 * triangles[:, j]
                for row, col, value in ((a, b, same), (a + 1, b + 1, same),
                                        (a, b + 1, mixed), (a + 1, b, -mixed)):
                    np.add.at(normal, (row, col), value)
        free = np.ones(2 * n, bool)
        free[np.array(fixed)[:, None] * 2 + (0, 1)] = False
        rhs = -conformal(pins).ravel()[free]
        solution = np.zeros(2 * n)
        try:
            solution[free] = np.linalg.solve(normal[np.ix_(free, free)], rhs)
            uv = solution.reshape(n, 2) + pins
        except np.linalg.LinAlgError:
            uv = _cg(conformal, -conformal(pins), uv - pins, diagonal, fixed, steps=600) + pins
    else:
        uv = _cg(conformal, -conformal(pins), uv - pins, diagonal, fixed, steps=600) + pins
    uv -= uv[0]

    # Match boundary lengths closely so independently flattened neighbors sew.
    ba, bb = boundary.T
    lengths = np.linalg.norm(v[bb] - v[ba], axis=1)
    weight = 12.0 * np.clip(np.median(lengths) / lengths, 1, 1000)
    raw_weights = -area[:, None] * np.sum(gradient[:, [0, 1, 2]] * gradient[:, [1, 2, 0]], axis=2)
    weights = np.bincount(inverse, raw_weights.ravel(), minlength=len(edges))
    weights[count == 1] += weight
    ea, eb = edges.T
    diagonal = np.bincount(edges.ravel(), np.repeat(weights, 2), minlength=n)[:, None]

    def laplacian(positions):
        difference = weights[:, None] * (positions[ea] - positions[eb])
        return np.column_stack([np.bincount(ea, difference[:, k], minlength=n)
                                - np.bincount(eb, difference[:, k], minlength=n) for k in range(2)])

    inverse = None
    if n <= 300:
        normal = np.zeros((n, n))
        for a, b, value in ((ea, ea, weights), (eb, eb, weights), (ea, eb, -weights), (eb, ea, -weights)):
            np.add.at(normal, (a, b), value)
        try:
            inverse = np.linalg.inv(normal[1:, 1:])
        except np.linalg.LinAlgError:
            pass

    for _ in range(iterations):
        u, _, vh = np.linalg.svd(jacobian(uv))
        rotation = u @ vh
        bad = np.linalg.det(rotation) < 0
        u[bad, :, -1] *= -1
        rotation = u @ vh
        rhs = scatter(np.einsum("tki,tji,t->tkj", gradient, rotation, area))
        d = uv[ba] - uv[bb]
        desired = (weight * lengths)[:, None] * d / np.maximum(np.linalg.norm(d, axis=1)[:, None], 1e-20)
        for k in range(2):
            rhs[:, k] += np.bincount(ba, desired[:, k], minlength=n) - np.bincount(bb, desired[:, k], minlength=n)
        if inverse is None:
            uv = _cg(laplacian, rhs, uv, diagonal, [0])
        else:
            uv[1:] = inverse @ rhs[1:]
    error, mean, flipped = distortion(v, triangles, uv)
    return Flat(uv * scale, error, mean, flipped)


def outline_crosses(points):
    """Whether a closed polygon has crossing or touching non-neighbor edges."""
    points = np.asarray(points, float)
    size = float(np.ptp(points, axis=0).max())
    if size <= 0:
        return True
    p = (points - points.min(axis=0)) / size
    n = len(p)
    b = np.roll(p, -1, axis=0)
    # Boundary sizes are small; vectorize all candidates for each segment.
    for i in range(n):
        j = np.arange(i + 2, n - (i == 0))
        if not len(j):
            continue
        low, high = np.minimum(p[i], b[i]), np.maximum(p[i], b[i])
        near = ((np.maximum(p[j], b[j]) >= low - 1e-10) & (np.minimum(p[j], b[j]) <= high + 1e-10)).all(axis=1)
        j = j[near]
        if not len(j):
            continue
        d, e, offset = b[i] - p[i], b[j] - p[j], p[j] - p[i]
        cross = lambda x, y: x[..., 0] * y[..., 1] - x[..., 1] * y[..., 0]
        den = cross(d, e)
        nonparallel = np.abs(den) > 1e-12
        t = np.divide(cross(offset, e), den, out=np.zeros(len(j)), where=nonparallel)
        s = np.divide(cross(offset, d), den, out=np.zeros(len(j)), where=nonparallel)
        if (nonparallel & (t >= -1e-9) & (t <= 1 + 1e-9) & (s >= -1e-9) & (s <= 1 + 1e-9)).any():
            return True
        if ((~nonparallel) & (np.abs(cross(offset, d)) < 1e-12)).any():
            return True
    return False
