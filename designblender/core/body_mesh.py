# SPDX-License-Identifier: Apache-2.0
"""Improve the private cut mesh without moving any drawn edge."""

import numpy as np


def improve(vertices, triangles, fixed):
    """Flip skinny diagonals on almost flat patches; keep all cut vertices."""
    faces = np.asarray(triangles, int).copy()
    for _ in range(8):
        owners = {}
        for i, face in enumerate(faces):
            for k in range(3):
                a, b, c = map(int, np.roll(face, -k))
                owners.setdefault(tuple(sorted((a, b))), []).append((i, a, b, c))
        changed, used = False, set()
        for edge, sides in owners.items():
            if edge in fixed or len(sides) != 2:
                continue
            i, a, b, c = sides[0]
            j, _, _, d = sides[1]
            if i in used or j in used or c == d or tuple(sorted((c, d))) in owners:
                continue
            before = vertices[[[a, b, c], [b, a, d]]]
            after = vertices[[[c, a, d], [c, d, b]]]
            old = np.cross(before[:, 1] - before[:, 0], before[:, 2] - before[:, 0])
            new = np.cross(after[:, 1] - after[:, 0], after[:, 2] - after[:, 0])
            normal = old.sum(axis=0)
            if (new @ normal <= .995 * np.linalg.norm(new, axis=1) * np.linalg.norm(normal)).any():
                continue

            def quality(p, n):
                return np.linalg.norm(n, axis=1) / np.sum((p - np.roll(p, 1, axis=1))**2, axis=(1, 2))

            if quality(after, new).min() > quality(before, old).min() * 1.1:
                faces[i], faces[j] = (c, a, d), (c, d, b)
                changed = True
                used.update((i, j))
        if not changed:
            break
    return faces


def ease_normals(vertices, triangles, normals, room):
    """Spread an outward offset through tight folds so that Ease does not turn faces inside out."""
    from .body_surface import SurfaceError

    normals = normals.copy()
    edges = np.unique(np.sort(triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
    a, b = edges.T
    degree = np.maximum(np.bincount(edges.ravel(), minlength=len(vertices)), 1)
    p = vertices[triangles]
    original = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    for _ in range(25):
        p = (vertices + room * normals)[triangles]
        offset = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        if ((offset * original).sum(axis=1) > 0).all():
            return normals
        average = np.column_stack([np.bincount(a, weights=normals[b, k], minlength=len(vertices))
                                   + np.bincount(b, weights=normals[a, k], minlength=len(vertices)) for k in range(3)])
        following = normals + average / degree[:, None]
        lengths = np.linalg.norm(following, axis=1)
        valid = lengths > 1e-8
        normals[valid] = following[valid] / lengths[valid, None]
    raise SurfaceError('Ease reaches a narrow fold in this region. Lower Ease or draw a line around a smaller region')
