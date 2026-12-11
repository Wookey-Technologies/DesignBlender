# SPDX-License-Identifier: Apache-2.0
"""Surface boundary cleanup and panel shape measurements."""

import math

import numpy as np

from . import measure


def smooth_boundary(vertices, triangles, normals, loops, seams, fixed=()):
    result = vertices.copy()
    incident = [[] for _ in vertices]
    for i, face in enumerate(triangles):
        for a in face:
            incident[a].append(i)
    protected = {a for edge in seams for a in edge} | set(fixed)
    original = vertices[triangles]
    reference = np.cross(original[:, 1] - original[:, 0], original[:, 2] - original[:, 0])
    for loop in loops:
        p = vertices[loop]
        length = np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1)
        broad_in, broad_out = p - np.roll(p, 3, axis=0), np.roll(p, -3, axis=0) - p
        incoming, outgoing = p - np.roll(p, 1, axis=0), np.roll(p, -1, axis=0) - p

        def cosine(a, b):
            return (a * b).sum(axis=1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-20)

        fixed = ((cosine(broad_in, broad_out) < math.cos(math.radians(55)))
                 & (cosine(incoming, outgoing) < math.cos(math.radians(55))))
        fixed |= np.isin(loop, list(protected))
        for _ in range(8):
            p = result[loop]
            delta = (np.roll(p, 1, axis=0) + np.roll(p, -1, axis=0)) / 2 - p
            delta -= normals[loop] * (delta * normals[loop]).sum(axis=1)[:, None]
            candidate = p + .45 * delta
            travel = candidate - vertices[loop]
            distance = np.linalg.norm(travel, axis=1)
            candidate = vertices[loop] + travel * np.minimum(1, .65 * np.median(length) / np.maximum(distance, 1e-20))[:, None]
            proposed = result.copy()
            for k, a in enumerate(loop):
                if fixed[k]:
                    continue
                tri = vertices[triangles[incident[a]]]
                q, _ = measure.tri_closest_features(candidate[k], *tri.transpose(1, 0, 2))
                proposed[a] = q[np.argmin(np.sum((q - candidate[k])**2, axis=1))]
            # Keep every triangle facing the same way while moving its border.
            alpha = np.ones(len(vertices))
            for _ in range(16):
                trial = result + alpha[:, None] * (proposed - result)
                pts = trial[triangles]
                normal = np.cross(pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0])
                bad = (normal * reference).sum(axis=1) < .12 * (reference**2).sum(axis=1)
                if not bad.any():
                    result = trial
                    break
                alpha[np.unique(triangles[bad])] *= .5
    return result


def _simplify(points, tolerance):
    if len(points) < 3:
        return points
    d = points[-1] - points[0]
    t = np.clip((points - points[0]) @ d / max(float(d @ d), 1e-30), 0, 1)
    error = np.linalg.norm(points - points[0] - t[:, None] * d, axis=1)
    k = int(error.argmax())
    if error[k] <= tolerance:
        return points[[0, -1]]
    return np.r_[_simplify(points[:k + 1], tolerance)[:-1], _simplify(points[k:], tolerance)]


def shape(points):
    """Fullness, useful width, and total turning, ignoring sub-face noise."""
    points = np.asarray(points, float)
    size = float(np.linalg.norm(np.ptp(points, axis=0)))
    if size <= 1e-12:
        return 0., 0., math.inf
    area = abs(float(np.sum(points[:, 0] * np.roll(points[:, 1], -1)
                            - points[:, 1] * np.roll(points[:, 0], -1)))) / 2
    ordered = sorted(set(map(tuple, points)))

    def cross(a, b, c):
        u, v = np.subtract(b, a), np.subtract(c, a)
        return u[0] * v[1] - u[1] * v[0]

    halves = []
    for samples in (ordered, ordered[::-1]):
        half = []
        for p in samples:
            while len(half) > 1 and cross(half[-2], half[-1], p) <= 0:
                half.pop()
            half.append(p)
        halves.extend(half[:-1])
    hull = np.array(halves)
    hull_area = abs(float(np.sum(hull[:, 0] * np.roll(hull[:, 1], -1)
                                - hull[:, 1] * np.roll(hull[:, 0], -1)))) / 2 if len(hull) else 0
    split = int(np.linalg.norm(points - points[0], axis=1).argmax())
    coarse = np.r_[_simplify(points[:split + 1], size * .015)[:-1],
                   _simplify(np.r_[points[split:], points[:1]], size * .015)[:-1]]
    d = np.roll(coarse, -1, axis=0) - coarse
    before = np.roll(d, 1, axis=0)
    turning = np.abs(np.arctan2(before[:, 0] * d[:, 1] - before[:, 1] * d[:, 0], (before * d).sum(axis=1))).sum()
    perimeter = np.linalg.norm(d, axis=1).sum()
    return area / max(hull_area, 1e-30), 2 * area / max(perimeter * size, 1e-30), float(turning)


def neck_width(points):
    """Smallest waist relative to the wider material on both sides of it."""
    points = np.asarray(points, float)
    centered = points - points.mean(axis=0)
    _, _, axes = np.linalg.svd(centered, full_matrices=False)
    narrowest = 1.
    for axis in axes:
        height = centered @ axis
        across = centered @ np.array([-axis[1], axis[0]])
        following = np.roll(height, -1)
        other = np.roll(across, -1)
        low, high = float(height.min()), float(height.max())
        widths = []
        for station in np.linspace(low, high, 23)[1:-1]:
            crosses = ((height <= station) & (following > station)) | ((following <= station) & (height > station))
            t = (station - height[crosses]) / (following[crosses] - height[crosses])
            hits = across[crosses] + t * (other[crosses] - across[crosses])
            widths.append(float(np.ptp(hits)) if len(hits) else 0.)
        for k in range(3, len(widths) - 3):
            shoulders = min(max(widths[:k - 1]), max(widths[k + 2:]))
            if shoulders > 1e-12:
                narrowest = min(narrowest, widths[k] / shoulders)
    return narrowest


def good_shape(points):
    fullness, width, turning = shape(points)
    return fullness >= .62 and width >= .065 and turning <= math.pi * 4 and neck_width(points) >= .55


def frame(vertices, loops):
    center = vertices.mean(axis=0)
    _, _, axes = np.linalg.svd(vertices - center, full_matrices=False)
    openings = np.array([p.mean(axis=0) for p in loops])
    if len(loops) in (3, 4):
        lengths = np.array([np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1).sum() for p in loops])
        order = np.argsort(lengths)
        transverse = openings[order[1]] - openings[order[0]] if len(loops) == 3 else openings[order[2]] - openings[order[1]]
        axis = openings[order[-1]] - openings[order[:2]].mean(axis=0) if len(loops) == 3 else openings[order[0]] - openings[order[-1]]
        axis /= max(float(np.linalg.norm(axis)), 1e-30)
        transverse -= axis * (transverse @ axis)
        transverse /= max(float(np.linalg.norm(transverse)), 1e-30)
        axes = np.array([axis, transverse, np.cross(axis, transverse)])
    return center, axes, openings


def _rounded_frame(vertices, loops):
    center, axes, openings = frame(vertices, loops)
    if len(loops) == 4:
        lengths = [np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1).sum() for p in loops]
        # The matching openings define the cross direction, regardless of size.
        _, a, b = min((abs(math.log(lengths[a] / lengths[b])), a, b)
                      for a in range(4) for b in range(a))
        ends = sorted((i for i in range(4) if i not in (a, b)), key=lambda i: lengths[i])
        axis = openings[ends[0]] - openings[ends[1]]
        axis /= max(np.linalg.norm(axis), 1e-30)
        across = openings[a] - openings[b]
        across -= axis * (across @ axis)
        across /= max(np.linalg.norm(across), 1e-30)
        axes = np.array([axis, across, np.cross(axis, across)])
    return center, axes, openings


def _symmetries(vertices):
    center = vertices.mean(axis=0)
    cloud = vertices - center
    size = float(np.linalg.norm(np.ptp(cloud, axis=0)))
    _, _, axes = np.linalg.svd(cloud, full_matrices=False)
    planes = []
    for axis in axes:
        samples = cloud[::max(1, len(cloud) // 256)]
        reflected = samples - 2 * (samples @ axis)[:, None] * axis
        error = np.linalg.norm(reflected[:, None] - cloud, axis=2).min(axis=1)
        if error.max() < size * .01:
            planes.append((center, axis))
    return planes

