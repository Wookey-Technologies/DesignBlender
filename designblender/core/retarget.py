# SPDX-License-Identifier: Apache-2.0
"""Corresponding body sections and cloth clearance for Move to Body."""

import numpy as np

from . import body_guides, checks, measure, placement


def similarity(old_vertices, new_vertices):
    """Recover an applied turn and uniform scale from corresponding vertices."""
    if old_vertices.shape != new_vertices.shape:
        return None
    a, b = old_vertices.astype(float), new_vertices.astype(float)
    x, y = a - a.mean(0), b - b.mean(0)
    u, _, vt = np.linalg.svd(y.T @ x)
    rotation = u @ vt
    scale = np.linalg.norm(y) / np.linalg.norm(x)
    if (np.linalg.det(rotation) < 0 or
            np.abs(scale * x @ rotation.T - y).max() > 2e-6 * np.ptp(y, axis=0).max()):
        return None
    if abs(scale - 1) < 1e-6:
        scale = 1.
    return rotation, scale, b.mean(0) - scale * rotation @ a.mean(0)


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


def _posed_sections(vertices, triangles, upper):
    """Keep a measured torso when the full standing guide fit failed."""
    v, t, bottom, height, cut, slices = body_guides._sections(vertices, triangles)
    i, _, x, left, right, legs = body_guides._find_legs_and_crotch(slices, bottom, height)
    # A horizontal thigh joins the pelvis in the same slice. Start the
    # torso just above it, where the section no longer reaches the knee.
    bounds = body_guides._loop_bounds
    while i < len(slices) and any(bounds(loop)[3] > .3 * height for loop in slices[i][1]):
        i += 1
    if i >= len(slices) or not slices[i][1]:
        raise body_guides.GuideError("Cannot find a torso above the legs")
    # We match the skin at each height. The torso can bend between cuts.
    info = body_guides._analyze_torso_and_neck(slices, i, x, bottom, height, straight=False)
    torso = body_guides._fit_torso(info, 0)
    cx, cy, cz = torso[1]
    if upper:
        if info['z_armpit'] - cz < .2 * torso[3]:
            return [torso], None
        neck = body_guides._fit_neck(info, cut, 0)
        arms = [body_guides._fit_arm(name, side, slices, info, v, t, height, 0, legs)
                for name, side in (("Left Arm", 1.), ("Right Arm", -1.))]
        return [torso, neck, *arms], None
    ankle = body_guides._find_ankle_z(left, bottom, height)
    shins = [bounds(loop)[:2] for leg in (left, right) for z, loop in leg
             if ankle < z < bottom + .2 * height]
    if not shins:
        raise body_guides.GuideError("Cannot find the lower legs")
    spread, forward = np.median(np.abs(np.array(shins) - [cx, cy]), axis=0)
    if forward > .14 * height:
        # Confirm that both thighs cross a vertical cut between waist and shins.
        cy = bounds(info['central'][info['indices'][5]])[1]
        middle = [cx, cy - forward / 2, cz]
        thighs = [measure.body_girth(v, t, middle, [0, 1, 0], [cx + side * spread, middle[1], cz]).loop
                  for side in (-1, 1)]
        if thighs[0][:, 0].max() < cx < thighs[1][:, 0].min():
            hip = np.mean([bounds(loop, 0, 2)[1] for loop in thighs])
            if ankle < hip < cz:
                return [torso], (cx, cy, hip, spread, forward, ankle, height)
    raise body_guides.GuideError("Cannot follow the limbs from the torso")


def _seat(points, guides, seat):
    """Bend the cloth around two round corners from waist to thigh to shin."""
    cx, cy, hip, spread, forward, ankle, height = seat
    _, base, _, length, *_ = guides[0]
    _, origin, rotation, leg, *_ = guides[4]
    foot = origin + placement.rotation_matrix(rotation)[:, 2] * leg
    x, y, z = (points - base).T
    radius = min(.35 * forward, .1 * height)
    waist = .35 * length
    path = hip - ankle + forward + waist + (np.pi - 4) * radius
    distance = (waist - z) * path / (base[2] + waist - foot[2])
    start = waist - radius
    end = start + np.pi / 2 * radius
    straight = forward - 2 * radius
    a = np.clip((distance - start) / radius, 0, np.pi / 2)
    b = np.clip((distance - end - straight) / radius, 0, np.pi / 2)
    along = np.clip(distance - end, 0, straight)
    down = np.maximum(distance - end - straight - np.pi / 2 * radius, 0)
    center_y = cy - radius * (1 - np.cos(a) + np.sin(b)) - along
    center_z = hip + waist - np.minimum(distance, start) - radius * (np.sin(a) + 1 - np.cos(b)) - down
    # Rotate each section with the path. Spread the two legs gradually
    # below the crotch so a shared seam moves as one.
    depth = y - np.interp(z, [foot[2] - base[2], 0], [foot[1] - base[1], 0])
    half = origin[0] - base[0]
    side = np.clip(x / half, -1, 1) * np.clip((-z / leg - .05) / .4, 0, 1)
    return np.column_stack((cx + x + side * (spread - half),
                            center_y + depth * np.cos(a - b), center_z - depth * np.sin(a - b)))


def _joined_arms(points, source, target):
    """Fit the outside of a torso whose arms merge into the same skin."""
    levels = [.1, .23, .45, .62, .72, .9, 1., 1.08]
    _, base, _, height, *_ = source[2][0]
    level = (points[:, 2] - base[2]) / height

    def sections(vertices, triangles, guides):
        _, origin, _, length, *_ = guides[0]
        rows = []
        for f in levels:
            center = np.array(origin) + [0, 0, f * length]
            loop = measure.body_girth(vertices, triangles, center, [0, 0, 1], center).loop
            rows.append(body_guides._loop_bounds(loop)[:3])
        return [np.interp(level, levels, values) for values in np.array(rows).T]

    x, y, width = sections(*source)
    u, v, span = sections(*target)
    lateral = points[:, 0] - x
    inside = np.clip(lateral, -width / 2, width / 2)
    # Leave the sleeves loose outside the shared section.
    _, origin, _, length, *_ = target[2][0]
    return np.column_stack((u + inside * span / width + .6 * (lateral - inside),
                            points[:, 1] - y + v, origin[2] + level * length))


def correspondence(old_body, new_body, points, grade, center):
    """Map a cloud of cloth points and anchors in the two bodies' local axes."""
    old, _, guides = old_body
    new, _, other = new_body
    if guides:
        try:
            _, base, _, length, *_ = guides[0]
            seat = None
            if not other:
                other, seat = _posed_sections(*new_body[:2], center[2] > base[2])
                new_body = (*new_body[:2], other)
            if seat:
                mapped = _seat(points, guides, seat)
                method = 'seated'
            elif len(other) == 1:
                mapped = _joined_arms(points, old_body, new_body)
                method = 'torso'
            else:
                # A seated wearer's shirt needs only the torso, head and arms.
                a = _landmarks(*old_body[:2], guides[:len(other)])
                mapped = _warp(a, _landmarks(*new_body), points)
                method = 'guides'
            level = np.clip((center[2] - base[2]) / length, .15, .62)
            factor = _torso_girth(new_body, level) / _torso_girth(old_body, level) if grade else 1.
            return mapped, method, factor
        except (body_guides.GuideError, measure.MeasureError):
            pass  # A guide crosses a gap. Use the whole shape instead.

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


def clearance(points, faces, mapped, before, after, margin, factor=1.):
    """Keep the old gap, sharing adjustments across neighboring folds."""
    # Closed seams have separate vertices that must move together.
    xyz, keep, index = np.unique(points, axis=0, return_index=True, return_inverse=True)
    index = index.ravel()
    start = mapped[keep]
    triangles = index[faces]
    gap = factor * np.maximum(before(xyz)[0], 0)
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

    def clear(p):
        return (not len(after.crossings(p, triangles)) and after(p)[0].min() >= 0
                and not checks.check_cloth_crossings(p, triangles).count)

    # Pulling loose cloth toward the skin can fold a cuff through itself.
    # Keep a good start, or try restoring less of the original ease.
    if not clear(moved):
        if clear(start):
            return start[index]
        extra = np.maximum(after(start)[0] - gap, 0)
        for fraction in (.5, 1.):
            retry = _fit(start.copy(), triangles, gap + fraction * extra, after, margin)
            if clear(retry):
                return retry[index]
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
