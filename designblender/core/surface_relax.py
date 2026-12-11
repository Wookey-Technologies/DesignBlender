# SPDX-License-Identifier: Apache-2.0
"""Spread flattening strain while keeping both sides of each cut together."""

import numpy as np

from . import flatten


def relax(positions, charts, limit, steps=240, scale=1., *, balanced=False, face_weights=None):
    offsets = np.r_[0, np.cumsum([len(c.source) for c in charts])]
    n = int(offsets[-1])
    vertices = np.concatenate([positions[c.source] for c in charts])
    triangles = np.concatenate([c.triangles + o for c, o in zip(charts, offsets)])
    uv = np.concatenate([c.flat.points - c.flat.points[0] for c in charts])
    gradient, area = flatten.triangle_frames(vertices, triangles)
    if balanced:
        # A short cut face must meet the same stretch bound as a broad face.
        area = np.maximum(area, np.median(area))
    if face_weights is not None:
        area = area * face_weights
    ids = triangles.ravel()

    def scatter(values):
        return np.column_stack([np.bincount(ids, values[:, :, k].ravel(), minlength=n) for k in range(2)])

    def jacobian(points):
        return np.einsum('tki,tkj->tji', gradient, points[triangles])

    edges, inverse, count = np.unique(
        np.sort(triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1),
        axis=0, return_inverse=True, return_counts=True)
    weights = np.bincount(inverse, (-area[:, None] * np.sum(
        gradient[:, [0, 1, 2]] * gradient[:, [1, 2, 0]], axis=2)).ravel(), minlength=len(edges))
    border = edges[count == 1]
    ba, bb = border.T
    source = np.concatenate([c.source for c in charts])
    _, groups, copies = np.unique(np.sort(source[border], axis=1), axis=0,
                                  return_inverse=True, return_counts=True)
    boundary_weight = np.where(copies[groups] == 2, 2., 0.)
    weights[count == 1] += boundary_weight
    ea, eb = edges.T
    diagonal = np.bincount(edges.ravel(), np.repeat(weights, 2), minlength=n)[:, None]

    def product(points):
        d = weights[:, None] * (points[ea] - points[eb])
        return np.column_stack([np.bincount(ea, d[:, k], minlength=n)
                                - np.bincount(eb, d[:, k], minlength=n) for k in range(2)])

    inverses = []
    for low, high in zip(offsets, offsets[1:]):
        if high - low > 1200:
            inverses = []
            break
        own = (ea >= low) & (eb < high)
        a, b, w = ea[own] - low, eb[own] - low, weights[own]
        matrix = np.zeros((high - low, high - low))
        for row, col, value in ((a, a, w), (b, b, w), (a, b, -w), (b, a, -w)):
            np.add.at(matrix, (row, col), value)
        try:
            inverses.append(np.linalg.inv(matrix[1:, 1:]))
        except np.linalg.LinAlgError:
            inverses = []
            break

    def solve(rhs):
        if not inverses:
            return flatten._cg(product, rhs, uv, diagonal, offsets[:-1], steps=160)
        result = np.zeros_like(rhs)
        for low, high, matrix in zip(offsets, offsets[1:], inverses):
            result[low + 1:high] = matrix @ rhs[low + 1:high]
        return result

    history = []
    for iteration in range(steps):
        u, singular, vh = np.linalg.svd(jacobian(uv))
        # Leave room below the requested bound for matching and curve fitting.
        desired = (u * np.clip(singular, (1 - limit * .7) / scale, (1 + limit * .7) / scale)[:, None, :]) @ vh
        rhs = scatter(np.einsum('tki,tji,t->tkj', gradient, desired, area))
        d = uv[ba] - uv[bb]
        length = np.linalg.norm(d, axis=1)
        target = (np.bincount(groups, length) / copies)[groups]
        force = (boundary_weight * target / np.maximum(length, 1e-20))[:, None] * d
        for k in range(2):
            rhs[:, k] += np.bincount(ba, force[:, k], minlength=n) - np.bincount(bb, force[:, k], minlength=n)
        following = solve(rhs)
        residual = following - uv
        history.append((uv.copy(), residual))
        if len(history) > 6:
            history.pop(0)
        if len(history) > 2:
            dx = np.column_stack([(b[0] - a[0]).ravel() for a, b in zip(history, history[1:])])
            dr = np.column_stack([(b[1] - a[1]).ravel() for a, b in zip(history, history[1:])])
            matrix = dr.T @ dr
            regularizer = max(float(np.trace(matrix)) * 1e-6, 1e-20)
            coefficient = np.linalg.solve(matrix + np.eye(len(matrix)) * regularizer, dr.T @ residual.ravel())
            accelerated = following - ((dx + dr) @ coefficient).reshape(uv.shape)
            if (np.linalg.det(jacobian(accelerated)) > 0).all():
                following = accelerated
        uv = following
        if iteration % 10 == 9:
            length = np.linalg.norm(uv[ba] - uv[bb], axis=1)
            target = (np.bincount(groups, length) / copies)[groups]
            seam_error = np.max(np.abs(length / np.maximum(target, 1e-20) - 1), initial=0)
            error, _, flipped = flatten.distortion(vertices, triangles, uv * scale)
            if not flipped and error.max() < limit * .995 and seam_error < .003:
                break
    for chart, low, high in zip(charts, offsets, offsets[1:]):
        points = uv[low:high]
        error, mean, flipped = flatten.distortion(positions[chart.source], chart.triangles, points)
        chart.flat = flatten.Flat(points, error, mean, flipped)
