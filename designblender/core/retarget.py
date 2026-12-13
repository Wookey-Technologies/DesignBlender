# SPDX-License-Identifier: Apache-2.0
"""Corresponding body sections and cloth clearance for Move to Body."""

import numpy as np

from . import measure, placement


def _landmarks(vertices, triangles, guides):
    """Sample the skin, not the clearance built into placement guides."""
    marks = []
    for name, location, rotation, length, _, _ in guides:
        origin = np.asarray(location)
        axes = placement.rotation_matrix(rotation)
        if name == 'Torso':
            levels = [.04, .22, .42, .62]
        elif name == 'Neck':
            levels = [.68]
        else:
            levels = [.18, .45, .72, .98]
        for level in levels:
            center = origin + level * length * axes[:, 2]
            cut = measure.body_girth(vertices, triangles, center, axes[:, 2], center)
            xy = (cut.loop - center) @ axes[:, :2]
            lo, hi = xy.min(0), xy.max(0)
            mid = (lo + hi) / 2
            ring = mid + (hi - lo) / 2 * np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])
            marks.extend(center + ring @ axes[:, :2].T)
        if name == 'Neck':
            top = vertices[:, 2].max()
            for level in [.4, .8]:
                center = origin + [0, 0, level * (top - origin[2])]
                loop = measure.body_girth(vertices, triangles, center, [0, 0, 1], center).loop
                marks.extend([loop[loop[:, i].argmin()] for i in range(2)])
                marks.extend([loop[loop[:, i].argmax()] for i in range(2)])
            marks.append([*origin[:2], top])
    return np.array(marks)


def _warp(source, target, points):
    """Smooth radial basis interpolation with an exact affine term."""
    radius = np.ptp(source, axis=0).max() * .025

    def basis(p):
        r = np.sqrt(((p[:, None] - source) ** 2).sum(2) + radius ** 2)
        return np.column_stack((r, p, np.ones(len(p))))

    system = np.zeros((len(source) + 4,) * 2)
    system[:-4] = basis(source)
    system[-4:, :-4] = system[:-4, -4:].T
    system[:-4, :-4] -= np.eye(len(source)) * radius * .15
    weights = np.linalg.solve(system, np.vstack((target, np.zeros((4, 3)))))
    return np.vstack([basis(points[i:i + 1024]) @ weights for i in range(0, len(points), 1024)])


def _torso_girth(body, level):
    vertices, triangles, guides = body
    _, base, _, length, *_ = guides[0]
    center = np.array(base) + [0, 0, level * length]
    return measure.body_girth(vertices, triangles, center, [0, 0, 1], center).tape_length


def _shape_girth(body, point, axis):
    vertices, triangles, _ = body
    try:
        return measure.body_girth(vertices, triangles, point, axis, point).tape_length
    except measure.MeasureError:
        # The center of loose cloth can lie beyond the tip of a limb.
        center = (vertices.min(0) + vertices.max(0)) / 2
        return measure.body_girth(vertices, triangles, center, axis, point).tape_length


def correspondence(old_body, new_body, points, grade, center):
    """Map a cloud of cloth points and anchors in the two bodies' local axes."""
    old, _, guides = old_body
    new, _, other = new_body
    if guides and other:
        try:
            a, b = (_landmarks(*body) for body in (old_body, new_body))
        except measure.MeasureError:
            pass  # A guide crosses a gap. Use the whole shape instead.
        else:
            mapped = _warp(a, b, points)
            factor = 1.
            if grade:
                # Measure the same section on both torsos, above the
                # crotch and below the armpits, even for long trousers.
                _, base, _, length, *_ = guides[0]
                level = np.clip((center[2] - base[2]) / length, .15, .62)
                factor = _torso_girth(new_body, level) / _torso_girth(old_body, level)
            return mapped, 'guides', factor

    # The box gives a first guess even with no corresponding limbs.
    # The surface distances below then restore the cloth's original ease.
    extent = np.ptp(old, axis=0)
    scale = np.ptp(new, axis=0) / extent
    offset = new.min(0) - old.min(0) * scale
    factor = 1.
    if grade:
        axis = np.eye(3)[extent.argmax()]
        factor = _shape_girth(new_body, center * scale + offset, axis) / _shape_girth(old_body, center, axis)
    return points * scale + offset, 'shape', factor


def _smooth(points, size):
    """Nearby folds need the same correction, even across a seam."""
    # Average the vectors at grid corners, then interpolate them back.
    u = (points - points.min(0)) / size
    base = np.floor(u).astype(int)
    offsets = np.indices((2, 2, 2)).reshape(3, -1).T
    corners = base[:, None] + offsets
    weights = (1 - np.abs(u[:, None] - corners)).prod(axis=2)
    _, index = np.unique(corners.reshape(-1, 3), axis=0, return_inverse=True)
    index = index.ravel()
    total = np.bincount(index, weights.ravel()).clip(1e-12)

    def smooth(values):
        sums = np.array([np.bincount(index, (v[:, None] * weights).ravel()) for v in values.T])
        return np.einsum("ij,ijk->ik", weights, (sums / total).T[index].reshape(len(u), 8, 3))

    return smooth


def clearance(points, faces, mapped, before, after, margin):
    """Keep the old gap, sharing adjustments across neighboring folds."""
    # Closed seams have separate vertices that must move together.
    xyz, keep, index = np.unique(points, axis=0, return_index=True, return_inverse=True)
    index = index.ravel()
    start = mapped[keep]
    triangles = index[faces]
    gap = np.maximum(before(xyz)[0], 0)
    moved = _fit(start.copy(), triangles, gap, after, margin)
    hit = after.crossings(moved, triangles)
    if len(hit):
        # A new protrusion may go right through the garment. If it meets
        # the cloth near an opening, try sliding the rim past it.
        candidate = _slide(start, triangles, hit)
        if candidate is not None:
            retry = _fit(candidate, triangles, gap, after, margin)
            if not len(after.crossings(retry, triangles)):
                moved = retry
    return moved[index]


def _slide(start, triangles, hit):
    edges = triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    edges, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    border = edges[counts == 1]
    if not len(border):
        return
    patch = start[triangles[hit]].reshape(-1, 3)
    center = patch.mean(0)
    rim = start[np.unique(border)]
    near = rim[np.linalg.norm(rim - center, axis=1).argmin()]
    # Fit a plane to the nearby edge.
    span = np.ptp(start, axis=0).max()
    ring = rim[np.linalg.norm(rim - near, axis=1) < span * .38]
    if len(ring) < 5:
        return
    normal = np.linalg.svd(ring - ring.mean(0), full_matrices=False)[2][-1]
    if (start.mean(0) - near) @ normal < 0:
        normal *= -1
    depth = (patch - near) @ normal
    step = depth.max() + span * .055
    if step > span * .44:
        return
    delta = start - near
    weight = np.exp(-np.sum(delta ** 2, axis=1) / (.25 * span) ** 2)
    return start + step * weight[:, None] * normal


def _fit(moved, triangles, gap, after, margin):
    spacing = np.median(np.linalg.norm(moved[triangles[:, 1]] - moved[triangles[:, 0]], axis=1))
    if not spacing > 0:
        raise ValueError("Rebuild the collapsed cloth mesh before moving it")
    # First match the distance to the skin. Correct remaining hits on
    # successively finer grids so a tight fold can clear a sharp corner.
    for size in (2.5, 1.5):
        smooth = _smooth(moved, size * spacing)
        for _ in range(5):
            distance, normal = after(moved)
            correction = (gap - distance)[:, None] * normal
            moved += .55 * smooth(correction)

    for size in (1., .6, .35):
        smooth = _smooth(moved, size * spacing)
        for _ in range(5):
            d, n = after(moved)
            overlap = after.crossings(moved, triangles)
            if not len(overlap) and d.min() > 0:
                return moved
            push = np.maximum(margin - d, 0)
            hit = triangles[overlap]
            np.maximum.at(push, hit.ravel(), margin)
            correction = push[:, None] * n
            moved += 1.1 * smooth(correction)
    return moved
