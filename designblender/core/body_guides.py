# SPDX-License-Identifier: Apache-2.0
"""Fit cylindrical and conical placement guides to a standing human body mesh.

The mesh is assumed to be closed, in world space, standing upright with Z up,
feet at the bottom, and centered near X = 0 (left at +X). Which of +Y and -Y
it faces is not assumed. All thresholds scale with the body's height.
"""

import math

import numpy as np

CLEARANCE_FRACTION = 0.02  # cloth clearance as a fraction of body height
GUIDE_NAMES = ("Torso", "Neck", "Left Arm", "Right Arm", "Left Leg", "Right Leg")


class GuideError(ValueError):
    """The mesh does not look like a standing human body."""

    def __init__(self, message, *, missed=None, guide=None):
        super().__init__(message.format(guide=guide))
        self.message = message
        self.guide = guide
        self.missed = missed

    def for_facing(self, facing_y):
        # Guide names use +X for left. Report the wearer's side instead.
        guide = self.guide
        if facing_y > 0 and guide in GUIDE_NAMES[2:]:
            side, limb = guide.split()
            guide = ("Right" if side == "Left" else "Left") + " " + limb
        return self.message.format(guide=guide)


# --- Quaternions and frames ---------------------------------------------------


def matrix_to_quat(rot):
    """Convert a 3x3 right-handed rotation matrix to a unit (w, x, y, z) tuple."""
    r = np.asarray(rot, dtype=float)
    trace = r[0, 0] + r[1, 1] + r[2, 2]
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        q = (0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s)
    elif r[0, 0] >= r[1, 1] and r[0, 0] >= r[2, 2]:
        s = 2.0 * math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2])
        q = ((r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s)
    elif r[1, 1] >= r[2, 2]:
        s = 2.0 * math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2])
        q = ((r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s)
    else:
        s = 2.0 * math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1])
        q = ((r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s)
    norm = math.hypot(*q)
    sign = -1.0 if q[0] < 0.0 else 1.0
    return tuple(float(sign * c / norm) + 0.0 for c in q)


def _limb_rotation(axis):
    """Quaternion with local +Z along `axis` and local +X closest to world +Y."""
    z_axis = np.asarray(axis, dtype=float)
    z_axis = z_axis / np.linalg.norm(z_axis)
    x_vec = np.array([0.0, 1.0, 0.0]) - z_axis[1] * z_axis
    if np.linalg.norm(x_vec) < 1e-6:
        x_vec = np.array([1.0, 0.0, 0.0]) - z_axis[0] * z_axis
    x_axis = x_vec / np.linalg.norm(x_vec)
    return matrix_to_quat(np.column_stack([x_axis, np.cross(z_axis, x_axis), z_axis]))


def _plane_basis(normal):
    """Two unit vectors orthogonal to `normal`."""
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    ref = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = ref - np.dot(ref, n) * n
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1)


# --- Plane slicing and 2D loop merging ----------------------------------------


def _slice_plane(vertices, triangles, normal, offset, eps, tri_bounds=None):
    """Cut the welded mesh with dot(p, normal) = offset and return closed 3D loops."""
    if tri_bounds is not None:
        tris = triangles[(tri_bounds[0] <= offset) & (tri_bounds[1] >= offset)]
        if len(tris) == 0:
            return []
    else:
        tris = triangles

    c = np.where((d := vertices @ normal - offset) == 0.0, eps, d)
    above = c[tris] > 0.0
    count = above.sum(axis=1)
    mask = (count == 1) | (count == 2)
    if not np.any(mask):
        return []

    tri, ab = tris[mask], above[mask]
    lone = np.where((ab.sum(axis=1) == 1)[:, None], ab, ~ab).argmax(axis=1)
    ar = np.arange(len(tri))
    i0, i1, i2 = tri[ar, lone], tri[ar, (lone + 1) % 3], tri[ar, (lone + 2) % 3]

    c0 = c[i0]
    p1 = vertices[i0] + (c0 / (c0 - c[i1]))[:, None] * (vertices[i1] - vertices[i0])
    p2 = vertices[i0] + (c0 / (c0 - c[i2]))[:, None] * (vertices[i2] - vertices[i0])

    nv = len(vertices)
    e1 = np.minimum(i0, i1).astype(np.int64) * nv + np.maximum(i0, i1)
    e2 = np.minimum(i0, i2).astype(np.int64) * nv + np.maximum(i0, i2)

    adj, pts = {}, {}
    for a, b, pa, pb in zip(e1.tolist(), e2.tolist(), p1, p2):
        if a != b:
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)
            pts[a], pts[b] = pa, pb

    visited, loops = set(), []
    for start in adj:
        if start in visited:
            continue
        loop, cur, prev = [], start, None
        while True:
            visited.add(cur)
            loop.append(pts[cur])
            nxt = next((n for n in adj[cur] if n != prev), None)
            if nxt is None or nxt in visited:
                if nxt == start and len(loop) >= 3:
                    loops.append(np.asarray(loop, dtype=float))
                break
            prev, cur = cur, nxt
    return loops


def _points_in_polygon(points, poly):
    """Vectorized ray-casting test for (m, 2) points inside a (k, 2) polygon."""
    px, py = points[:, 0], points[:, 1]
    x1, y1 = poly[:, 0], poly[:, 1]
    x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
    inside = np.zeros(len(points), dtype=bool)
    for i in range(len(poly)):
        yi, yj = y1[i], y2[i]
        if yi != yj:
            cond = (yi > py) != (yj > py)
            if np.any(cond):
                inside[cond] ^= px[cond] < x1[i] + (py[cond] - yi) * (x2[i] - x1[i]) / (yj - yi)
    return inside


def _segments_intersect(poly_a, poly_b):
    """True if any edge of 2D polygon A crosses any edge of 2D polygon B."""
    da, db = np.roll(poly_a, -1, axis=0) - poly_a, np.roll(poly_b, -1, axis=0) - poly_b
    denom = da[:, None, 0] * db[None, :, 1] - da[:, None, 1] * db[None, :, 0]
    diff = poly_b[None, :, :] - poly_a[:, None, :]
    t_num = diff[:, :, 0] * db[None, :, 1] - diff[:, :, 1] * db[None, :, 0]
    u_num = diff[:, :, 0] * da[:, None, 1] - diff[:, :, 1] * da[:, None, 0]
    valid = np.abs(denom) > 1e-12
    t = np.divide(t_num, denom, out=np.full_like(denom, -1.0), where=valid)
    u = np.divide(u_num, denom, out=np.full_like(denom, -1.0), where=valid)
    return bool(np.any((t >= 0.0) & (t <= 1.0) & (u >= 0.0) & (u <= 1.0)))


def _cluster_loops(loops, e1, e2, min_span):
    """Merge nested or intersecting loops on a plane into outer point sets."""
    kept, proj, bboxes = [], [], []
    for lp in loops:
        uv = np.column_stack([lp @ e1, lp @ e2])
        lo, hi = uv.min(axis=0), uv.max(axis=0)
        if max(hi - lo) >= min_span:
            kept.append(lp)
            proj.append(uv)
            bboxes.append((lo[0], lo[1], hi[0], hi[1]))

    n = len(kept)
    if n <= 1:
        return kept

    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        x0a, y0a, x1a, y1a = bboxes[i]
        for j in range(i + 1, n):
            x0b, y0b, x1b, y1b = bboxes[j]
            if x1a < x0b or x1b < x0a or y1a < y0b or y1b < y0a:
                continue
            if (np.any(_points_in_polygon(proj[i], proj[j]))
                    or np.any(_points_in_polygon(proj[j], proj[i]))
                    or _segments_intersect(proj[i], proj[j])):
                parent[find(j)] = find(i)

    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    regions = []
    for indices in groups.values():
        if len(indices) == 1:
            regions.append(kept[indices[0]])
            continue
        outer = []
        for idx in indices:
            inside_any = np.any([_points_in_polygon(proj[idx], proj[o]) for o in indices if o != idx], axis=0)
            if not np.all(inside_any):
                outer.append(kept[idx][~inside_any])
        regions.append(np.vstack(outer if outer else [kept[i] for i in indices]))
    return regions


def _region_slicer(verts, tris, normal, e1, e2, height):
    """Return a function that slices and clusters closed regions along `normal`."""
    eps, min_span = 1e-11 * height, 0.004 * height
    if np.count_nonzero(normal) == 1:
        axis_idx = int(np.argmax(np.abs(normal)))
        proj = verts[:, axis_idx] * normal[axis_idx]
    else:
        proj = verts @ normal
    tri_s = proj[tris]
    bounds = (tri_s.min(axis=1), tri_s.max(axis=1))
    return lambda offset: _cluster_loops(
        _slice_plane(verts, tris, normal, float(offset), eps, tri_bounds=bounds), e1, e2, min_span
    )


def _loop_bounds(pts, a=0, b=1):
    """Return (center_a, center_b, span_a, span_b) of points on axes (a, b)."""
    pa, pb = pts[:, a], pts[:, b]
    a0, a1, b0, b1 = float(pa.min()), float(pa.max()), float(pb.min()), float(pb.max())
    return 0.5 * (a0 + a1), 0.5 * (b0 + b1), a1 - a0, b1 - b0


def _nearest_region(regions, target, max_dist):
    """Closest region to `target` in XY within `max_dist`, or None."""
    scored = [(math.hypot(_loop_bounds(r)[0] - target[0], _loop_bounds(r)[1] - target[1]), r) for r in regions]
    best = min(scored, key=lambda item: item[0], default=(max_dist, None))
    return best[1] if best[0] < max_dist else None


# --- Linear cone and guide fitting --------------------------------------------


def _fit_cone_radii(positions, radii, clearance):
    """Tightest linear cone R(u) = (1 - u) * r0 + u * r1 >= r + clearance."""
    u = np.asarray(positions, dtype=float)
    y = np.asarray(radii, dtype=float) + float(clearance)
    if len(u) == 0:
        raise GuideError("Not enough cross-sections to fit a guide radius")

    lower = max(float(clearance), 0.25 * float(y.min()))
    x, h = np.r_[u, 0.0, 1.0], np.r_[y, lower, lower]
    i, j = np.triu_indices(len(x), 1)
    keep = np.abs(x[j] - x[i]) >= 1e-9
    i, j = i[keep], j[keep]
    slope = (h[j] - h[i]) / (x[j] - x[i])
    r0 = h[i] - slope * x[i]
    candidates = np.column_stack([np.r_[y.max(), r0], np.r_[y.max(), r0 + slope]])
    valid = (candidates.min(axis=1) >= lower - 1e-9) & np.all(
        candidates[:, :1] * (1.0 - u) + candidates[:, 1:] * u >= y - 1e-9, axis=1
    )
    best = candidates[valid][np.argmin(candidates[valid].mean(axis=1))]
    return float(max(best[0], lower)), float(max(best[1], lower))


def _binned_radii(points, origin, axis, length, n_bins=24):
    """Perpendicular max radius of 3D points along [0, length], binned in u."""
    rel = points - origin
    s = rel @ axis
    mask = (s >= -0.02 * length) & (s <= 1.02 * length)
    if not np.any(mask):
        return np.array([]), np.array([])
    rel, s = rel[mask], np.clip(s[mask], 0.0, length)
    dist = np.linalg.norm(rel - np.outer(s, axis), axis=1)
    bins = np.minimum((s / length * n_bins).astype(int), n_bins - 1)
    pairs = [
        (float(s[k] / length), float(dist[k]))
        for b in range(n_bins)
        if len(idx := np.flatnonzero(bins == b))
        for k in (idx[int(np.argmax(dist[idx]))],)
    ]
    return np.asarray([p[0] for p in pairs]), np.asarray([p[1] for p in pairs])


def _fit_line_3d(points, prefer_dir):
    """Fit a 3D line through points, oriented to have positive dot with prefer_dir."""
    pts = np.asarray(points, dtype=float)
    center = pts.mean(axis=0)
    _, _, vh = np.linalg.svd(pts - center, full_matrices=False)
    direction = vh[0] if np.dot(vh[0], prefer_dir) >= 0.0 else -vh[0]
    return center, direction / np.linalg.norm(direction)


def _make_guide(name, points, origin, axis, length, clearance, n_bins, vertical=False):
    """Fit cone radii around `points` and return one guide tuple."""
    us, rs = _binned_radii(points, origin, axis, length, n_bins=n_bins)
    r_start, r_end = _fit_cone_radii(us, rs, clearance)
    rot = (1.0, 0.0, 0.0, 0.0) if vertical else _limb_rotation(axis)
    loc = (float(origin[0]) + 0.0, float(origin[1]) + 0.0, float(origin[2]) + 0.0)
    return (name, loc, rot, float(length), r_start, r_end)


def _fit_vertical(name, parts, z_bot, z_top, clearance, n_bins, cx=None):
    """Fit a vertical guide from z_bot to z_top around a list of point arrays."""
    if z_top - z_bot <= 0.0:
        raise GuideError(f"{name} has no height")
    if not parts:
        raise GuideError(f"No {name.lower()} cross-sections found")
    all_pts = np.vstack(parts)
    if cx is None:
        cx = 0.5 * (float(all_pts[:, 0].min()) + float(all_pts[:, 0].max()))
    cy = 0.5 * (float(all_pts[:, 1].min()) + float(all_pts[:, 1].max()))
    return _make_guide(name, all_pts, np.array([cx, cy, z_bot]), np.array([0.0, 0.0, 1.0]),
                       z_top - z_bot, clearance, n_bins, vertical=True)


# --- Validation and vertex welding --------------------------------------------


def _weld_vertices(verts, tris, height):
    """Weld coincident vertices once at startup by rounding to a tiny fraction of height."""
    q = np.rint((verts - verts.min(axis=0)) / (2e-6 * height)).astype(np.int64)
    sy, sz = int(q[:, 1].max()) + 1, int(q[:, 2].max()) + 1
    keys = (q[:, 0] * sy + q[:, 1]) * sz + q[:, 2]
    _, first, inv = np.unique(keys, return_index=True, return_inverse=True)
    if len(first) == len(verts):
        return verts, tris
    verts, tris = verts[first], inv[tris]
    tris = tris[(tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 2] != tris[:, 0])]
    if len(tris) < 12:
        raise GuideError("Mesh has too few triangles after welding vertices")
    return verts, tris


def _validate_mesh(vertices, triangles):
    try:
        raw_v, raw_t = np.asarray(vertices), np.asarray(triangles)
    except (ValueError, TypeError) as exc:
        raise GuideError("Mesh vertices and triangles must be regular numeric arrays") from exc
    if raw_v.ndim != 2 or raw_v.shape[1] != 3 or raw_v.dtype.kind not in ("i", "u", "f"):
        raise GuideError("Mesh vertices must be a numeric (N, 3) array")
    if raw_t.ndim != 2 or raw_t.shape[1] != 3 or raw_t.dtype.kind not in ("i", "u"):
        raise GuideError("Mesh triangles must be an integer (M, 3) array")
    if len(raw_v) < 12 or len(raw_t) < 12:
        raise GuideError("Too few faces to find a torso and limbs for human guides")
    try:
        verts = raw_v.astype(float, copy=False)
    except (ValueError, TypeError, OverflowError) as exc:
        raise GuideError("Mesh vertices must be finite numbers") from exc
    if not np.all(np.isfinite(verts)):
        raise GuideError("Mesh vertices must be finite numbers")
    if int(raw_t.min()) < 0 or int(raw_t.max()) >= len(verts):
        raise GuideError("Triangle indices are out of range")
    tris = raw_t.astype(np.int64, copy=False)

    lo, hi = verts.min(axis=0), verts.max(axis=0)
    span_x, span_y, height = hi - lo
    if min(span_x, span_y, height) <= 1e-6:
        raise GuideError("Mesh is flat or empty")
    if span_y / height > 0.65 or not (0.14 <= span_x / height <= 1.6):
        raise GuideError("Human guides need an upright torso with the shoulders across X")
    verts, tris = _weld_vertices(verts, tris, float(height))
    return verts, tris, float(lo[2]), float(height)


# --- Legs and crotch ----------------------------------------------------------


def _midline_y_ratio(pts, x_mid):
    """Ratio of front-to-back depth at x_mid to the section's full Y depth."""
    wy = float(np.ptp(pts[:, 1]))
    if wy <= 1e-9:
        return 0.0
    dx = np.abs(pts[:, 0] - x_mid)
    near = pts[dx <= max(0.03 * float(np.ptp(pts[:, 0])), 1e-4)]
    if len(near) < 2:
        near = pts[np.argsort(dx)[:min(6, len(pts))]]
    return float(np.ptp(near[:, 1])) / wy


def _find_legs_and_crotch(slices, z_min, height):
    """Locate both legs in the lower body and track them upward to the crotch."""
    shin_pairs = []
    for idx, (z, regions) in enumerate(slices):
        if not (0.08 <= (z - z_min) / height <= 0.28):
            continue
        big = [r for r in regions if max(_loop_bounds(r)[2:]) > 0.015 * height]
        if len(big) == 2:
            big.sort(key=lambda r: _loop_bounds(r)[0])
            if _loop_bounds(big[1])[0] - _loop_bounds(big[0])[0] > 0.02 * height:
                shin_pairs.append((idx, big[0], big[1]))
    if len(shin_pairs) < 4:
        raise GuideError("Human guides need two separate legs to locate the waist. Try a pose with the feet apart")

    x_mid = float(np.median([0.5 * (_loop_bounds(r)[0] + _loop_bounds(l)[0]) for _, r, l in shin_pairs]))
    seed_idx, seed_right, seed_left = shin_pairs[-1]
    right_track, left_track = {seed_idx: seed_right}, {seed_idx: seed_left}
    leg_ids = {id(seed_right), id(seed_left)}

    def record(i, r_reg, l_reg, separate=True):
        right_track[i], left_track[i] = r_reg, l_reg
        if separate:
            leg_ids.update((id(r_reg), id(l_reg)))
        return _loop_bounds(r_reg)[:2], _loop_bounds(l_reg)[:2]

    # Track downward from seed to feet.
    cur_r, cur_l = _loop_bounds(seed_right)[:2], _loop_bounds(seed_left)[:2]
    for idx in range(seed_idx - 1, -1, -1):
        regions = slices[idx][1]
        nr, nl = _nearest_region(regions, cur_r, 0.12 * height), _nearest_region(regions, cur_l, 0.12 * height)
        if nr is not None and nl is not None and nr is not nl:
            cur_r, cur_l = record(idx, nr, nl)

    # Track upward through separate legs and touching thighs until the pelvis fills in.
    cur_r, cur_l = _loop_bounds(seed_right)[:2], _loop_bounds(seed_left)[:2]
    merged_run = []
    for idx in range(seed_idx + 1, len(slices)):
        z, regions = slices[idx]
        if (z - z_min) / height > 0.65 or not regions:
            break
        merged = next((r for r in regions if r[:, 0].min() < cur_r[0] and r[:, 0].max() > cur_l[0]), None)
        if merged is None:
            nr, nl = _nearest_region(regions, cur_r, 0.08 * height), _nearest_region(regions, cur_l, 0.08 * height)
            if nr is not None and nr is nl:
                merged = nr
            elif nr is None or nl is None or _loop_bounds(nr)[0] > x_mid or _loop_bounds(nl)[0] < x_mid:
                break
            else:
                merged_run.clear()
                cur_r, cur_l = record(idx, nr, nl)
                continue

        ratio = _midline_y_ratio(merged, x_mid)
        merged_run.append((idx, ratio))
        if ratio >= 0.85:
            break
        r_half, l_half = merged[merged[:, 0] <= x_mid], merged[merged[:, 0] >= x_mid]
        if len(r_half) >= 3 and len(l_half) >= 3:
            cur_r, cur_l = record(idx, r_half, l_half, separate=False)

    if not merged_run or merged_run[-1][1] < 0.85:
        raise GuideError("Human guides could not find where the legs meet the torso at the hips")

    # Step down from the filled pelvis across the steep crotch transition.
    k = len(merged_run) - 1
    while k > 0 and merged_run[k][1] - merged_run[k - 1][1] >= 0.06:
        k -= 1
    crotch_idx = merged_run[k][0]
    z_crotch = slices[crotch_idx][0]
    if not (0.28 <= (z_crotch - z_min) / height <= 0.65):
        raise GuideError("Crotch height is outside standing body proportions")

    right_slices = [(slices[i][0], right_track[i]) for i in sorted(right_track) if i < crotch_idx]
    left_slices = [(slices[i][0], left_track[i]) for i in sorted(left_track) if i < crotch_idx]
    return crotch_idx, z_crotch, x_mid, left_slices, right_slices, leg_ids


def _find_ankle_z(leg_slices, z_min, height):
    """Find ankle height above the foot flare (or just above a capsule tip)."""
    low = [(z, max(_loop_bounds(r)[2:])) for z, r in leg_slices if (z - z_min) / height <= 0.16]
    band = [(z, d) for z, d in low if 0.04 <= (z - z_min) / height <= 0.13]
    if not low or not band:
        return z_min + 0.05 * height

    min_z, min_d = min(band, key=lambda item: item[1])
    below = [d for z, d in low if z < min_z and (z - z_min) / height <= 0.045]
    if below and max(below) > 1.15 * min_d:
        ankle_z = min_z
        for z, d in sorted(low, reverse=True):
            if z < min_z and (z - z_min) / height >= 0.045:
                if d > 1.18 * min_d:
                    break
                ankle_z = z
        return ankle_z

    shin = [d for z, d in low if 0.10 <= (z - z_min) / height <= 0.16]
    d_shin = float(np.median(shin)) if shin else min_d
    return next(
        (max(z, z_min + 0.04 * height) for z, d in sorted(low)
         if (z - z_min) / height >= 0.03 and d >= 0.75 * d_shin),
        z_min + 0.045 * height,
    )


def _fit_leg(name, leg_slices, z_crotch, z_min, height, clearance):
    """Fit one leg guide running from hip (crotch height) to ankle."""
    z_ankle = _find_ankle_z(leg_slices, z_min, height)
    if z_crotch - z_ankle < 0.15 * height:
        raise GuideError("{guide} is too short to fit a guide", guide=name)
    active = [(z, pts) for z, pts in leg_slices if z_ankle <= z <= z_crotch]
    if len(active) < 4:
        raise GuideError("Not enough slices to fit {guide}", guide=name)

    zs = np.array([z for z, _ in active])
    centers = np.array([_loop_bounds(pts)[:2] for _, pts in active])
    A = np.column_stack([zs, np.ones_like(zs)])
    ax, bx = np.linalg.lstsq(A, centers[:, 0], rcond=None)[0]
    ay, by = np.linalg.lstsq(A, centers[:, 1], rcond=None)[0]

    p_hip = np.array([ax * z_crotch + bx, ay * z_crotch + by, z_crotch])
    p_ankle = np.array([ax * z_ankle + bx, ay * z_ankle + by, z_ankle])
    vec = p_ankle - p_hip
    length = float(np.linalg.norm(vec))
    return _make_guide(name, np.vstack([pts for _, pts in active]), p_hip, vec / length, length, clearance, 24)


# --- Torso and neck -----------------------------------------------------------


def _crossing_z(zs, vals, thresh, ks, default_z):
    """Interpolated Z where `vals` first reaches `thresh` while walking `ks`."""
    prev = None
    for k in ks:
        if vals[k] >= thresh:
            if prev is not None and vals[k] != vals[prev]:
                return float(zs[prev] + (thresh - vals[prev]) / (vals[k] - vals[prev]) * (zs[k] - zs[prev]))
            return float(zs[k])
        prev = k
    return float(default_z)


def _analyze_torso_and_neck(slices, crotch_idx, x_mid, z_min, height, *, straight=True):
    """Track central body loops from crotch to head and locate neck and armpits."""
    first = min(slices[crotch_idx][1], key=lambda r: abs(_loop_bounds(r)[0] - x_mid))
    central, prev_xy = {crotch_idx: first}, _loop_bounds(first)[:2]
    for idx in range(crotch_idx + 1, len(slices)):
        regions = slices[idx][1]
        if not regions:
            continue
        spanning = [r for r in regions if r[:, 0].min() <= x_mid <= r[:, 0].max()]
        chosen = min(spanning or regions, key=lambda r: math.hypot(
            _loop_bounds(r)[0] - prev_xy[0], _loop_bounds(r)[1] - prev_xy[1]))
        cx, cy = _loop_bounds(chosen)[:2]
        if abs(cx - x_mid) <= 0.15 * height:
            central[idx], prev_xy = chosen, (cx, cy)

    indices = sorted(central)
    if len(indices) < 10:
        raise GuideError("Body above crotch is incomplete")

    zs = np.array([slices[i][0] for i in indices])
    fracs = (zs - z_min) / height
    bounds = [_loop_bounds(central[i]) for i in indices]
    wxs = np.array([b[2] for b in bounds])
    diams = np.maximum(wxs, [b[3] for b in bounds])

    neck_cands = [
        k for k in range(len(indices) - 2)
        if 0.74 <= fracs[k] <= 0.93 and float(diams[k + 1:].max()) > 1.12 * diams[k]
    ]
    if not neck_cands:
        raise GuideError("Human guides need a narrower neck below the head", guide="Neck")
    neck_k = min(neck_cands, key=lambda k: float(diams[k]))
    head_k = neck_k + 1 + int(np.argmax(diams[neck_k + 1:]))
    d_head, d_neck, w_neck = float(diams[head_k]), float(diams[neck_k]), float(wxs[neck_k])

    z_crotch = slices[crotch_idx][0]
    waist_mask = (zs >= z_crotch + 0.02 * height) & (zs <= z_crotch + 0.18 * height)
    if not np.any(waist_mask):
        raise GuideError("Torso region is too short")
    if w_neck > 0.72 * float(np.median(wxs[waist_mask])):
        raise GuideError("Human guides need a neck narrower than the torso", guide="Neck")

    sh_rel = np.where((zs > z_crotch + 0.12 * height) & (np.arange(len(indices)) < neck_k))[0]
    if len(sh_rel) == 0:
        raise GuideError("Could not find shoulders below the neck")
    sh_peak_k = int(sh_rel[np.argmax(wxs[sh_rel])])
    w_sh_peak = float(wxs[sh_peak_k])

    # Detect armpit: first look for lowered arms flanking a pure torso loop,
    # then fall back to the sharp width jump where horizontal/raised arms attach.
    armpit_k = None
    for k in range(sh_peak_k - 1, -1, -1):
        idx = indices[k]
        if slices[idx][0] <= z_crotch + 0.05 * height:
            break
        if wxs[k] >= 0.85 * w_sh_peak or wxs[k] > 0.42 * height:
            continue
        center_lp = central[idx]
        cx_c = _loop_bounds(center_lp)[0]
        sides = [
            _loop_bounds(r)[0] - cx_c for r in slices[idx][1]
            if r is not center_lp and max(_loop_bounds(r)[2:]) > 0.018 * height
            and abs(_loop_bounds(r)[0] - cx_c) > 0.5 * wxs[k]
        ]
        if any(s > 0.0 for s in sides) and any(s < 0.0 for s in sides):
            armpit_k = k + 1
            break

    if armpit_k is None:
        armpit_k = sh_peak_k
        for k in range(sh_peak_k, 0, -1):
            if (wxs[k - 1] < 0.75 * w_sh_peak
                    and wxs[k] <= 1.15 * wxs[k - 1]
                    and wxs[k] - wxs[k - 1] <= 0.03 * height):
                armpit_k = min(k + 1, sh_peak_k)
                break

    pure_loops = [central[indices[k]] for k in range(max(armpit_k, 1))]
    if len(pure_loops) < 3:
        raise GuideError("Cannot fit the arm guides. Try a pose with space between the arms and torso")

    centers_y = np.array([_loop_bounds(lp)[1] for lp in pure_loops])
    depth = float(np.median([_loop_bounds(lp)[3] for lp in pure_loops]))
    if straight and float(np.ptp(centers_y)) > 0.75 * depth:
        raise GuideError("The torso bends too far for a straight standing guide")

    x_torso_min, x_torso_max = float(min(lp[:, 0].min() for lp in pure_loops)), float(max(lp[:, 0].max() for lp in pure_loops))
    w_torso = x_torso_max - x_torso_min
    upper_pure = pure_loops[-min(3, len(pure_loops)):]
    x_chest_min, x_chest_max = float(min(lp[:, 0].min() for lp in upper_pure)), float(max(lp[:, 0].max() for lp in upper_pure))

    z_neck_start = _crossing_z(zs, wxs, 0.5 * (w_neck + w_torso), range(neck_k, armpit_k - 1, -1), zs[max(neck_k - 1, 0)])
    z_neck_end = _crossing_z(zs, diams, d_neck + 0.30 * (d_head - d_neck), range(neck_k, head_k + 1), zs[min(neck_k + 1, head_k)])
    if z_neck_end - z_neck_start < 0.015 * height:
        z_neck_end = min(float(zs[head_k]), z_neck_start + 0.025 * height)
    z_shoulder_top = next((float(zs[k]) for k in range(neck_k, armpit_k - 1, -1) if wxs[k] >= 0.9 * w_torso), z_neck_start)

    return {
        "central": central, "indices": indices, "zs": zs, "z_crotch": z_crotch,
        "armpit_k": armpit_k, "z_armpit": float(zs[armpit_k]), "z_shoulder_top": z_shoulder_top,
        "z_neck_start": z_neck_start, "z_neck_end": z_neck_end,
        "cx_torso": 0.5 * (x_torso_min + x_torso_max),
        "half_w_upper": 0.5 * (x_chest_max - x_chest_min),
        "x_chest_min": x_chest_min, "x_chest_max": x_chest_max,
    }


def _fit_torso(info, clearance):
    """Fit vertical Torso guide from crotch to neck base, excluding the arms."""
    z_bot, z_top, cx, half_w = info["z_crotch"], info["z_neck_start"], info["cx_torso"], info["half_w_upper"]
    parts = []
    for k, idx in enumerate(info["indices"]):
        if z_bot - 1e-6 <= info["zs"][k] <= z_top + 1e-6:
            pts = info["central"][idx]
            if k >= info["armpit_k"]:
                pts = pts[np.abs(pts[:, 0] - cx) <= half_w]
            if len(pts):
                parts.append(pts)
    return _fit_vertical("Torso", parts, z_bot, z_top, clearance, n_bins=28, cx=cx)


def _fit_neck(info, slice_z, clearance):
    """Fit vertical Neck guide from neck base to below the chin/jaw."""
    z_bot, z_top, cx_ref = info["z_neck_start"], info["z_neck_end"], info["cx_torso"]
    parts = [
        min(regs, key=lambda r: abs(_loop_bounds(r)[0] - cx_ref))
        for z in np.linspace(z_bot, z_top, 12) if (regs := slice_z(z))
    ]
    return _fit_vertical("Neck", parts, z_bot, z_top, clearance, n_bins=12)


# --- Arms (all poses via unified seeding + perpendicular slicing) -------------


def _walk_arm_seed(steps, seed_region, seed_coord, axes, max_step, height):
    """Follow one arm's cross-sections along a sequence of (coord, regions) slices."""
    ca, cb, sa, sb = _loop_bounds(seed_region, *axes)
    prev_ab, prev_span = (ca, cb), max(sa, sb)
    make_pt = (lambda c, a, b: np.array([a, b, c])) if axes == (0, 1) else (lambda c, a, b: np.array([c, a, b]))
    track = [make_pt(seed_coord, ca, cb)]

    for coord, regions in steps:
        near = [
            (math.hypot(a - prev_ab[0], b - prev_ab[1]), a, b, max(da, db))
            for r in regions for a, b, da, db in (_loop_bounds(r, *axes),)
            if math.hypot(a - prev_ab[0], b - prev_ab[1]) < max_step
        ]
        if not near or (len(near) >= 2 and all(sp < 0.025 * height for _, _, _, sp in near)):
            break
        _, a, b, span = min(near, key=lambda item: item[0])
        if span > 1.8 * prev_span and span > 0.09 * height:
            break
        prev_ab, prev_span = (a, b), span
        track.append(make_pt(coord, a, b))
    return track


def _arm_seed_from_z(slices, info, side, height, leg_ids):
    """Track separate arm loops downward from the armpit in Z slices."""
    central = info["central"]
    armpit_idx = info["indices"][info["armpit_k"]]
    z_floor = slices[0][0] + 0.24 * height

    for idx in range(armpit_idx - 1, max(armpit_idx - 10, -1), -1):
        z, regions = slices[idx]
        center_lp = central.get(idx)
        if z < info["z_crotch"] or center_lp is None:
            break
        cx_c, _, wx_c, _ = _loop_bounds(center_lp)
        cands = [
            r for r in regions
            if r is not center_lp and id(r) not in leg_ids
            and side * (_loop_bounds(r)[0] - cx_c) > 0.5 * wx_c
            and max(_loop_bounds(r)[2:]) > 0.015 * height
        ]
        if cands:
            seed = max(cands, key=lambda r: max(_loop_bounds(r)[2:]))
            steps = [
                (slices[j][0], [r for r in slices[j][1] if r is not central.get(j) and id(r) not in leg_ids])
                for j in range(idx - 1, -1, -1) if slices[j][0] >= z_floor
            ]
            return _walk_arm_seed(steps, seed, z, (0, 1), 0.032 * height, height)
    return []


def _arm_seed_from_x(verts, tris, info, side, height):
    """Slice outward from the torso edge with X planes to find an arm track."""
    x_start = info["x_chest_max"] if side > 0 else info["x_chest_min"]
    x_end = float(verts[:, 0].max()) if side > 0 else float(verts[:, 0].min())
    reach = side * (x_end - x_start)
    if reach < 0.06 * height:
        return []

    slice_at = _region_slicer(
        verts, tris, np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), height
    )
    z_sh = 0.5 * (info["z_armpit"] + info["z_shoulder_top"])
    xs = x_start + side * np.linspace(0.015 * height, reach - 0.01 * height, 24)

    for i, x in enumerate(xs):
        valid = [
            r for r in slice_at(x)
            if info["z_armpit"] - 0.12 * height <= _loop_bounds(r, 1, 2)[1] <= info["z_shoulder_top"] + 0.08 * height
            and max(_loop_bounds(r, 1, 2)[2:]) < 0.18 * height
        ]
        if valid:
            seed = min(valid, key=lambda r: abs(_loop_bounds(r, 1, 2)[1] - z_sh))
            steps = (
                (float(xj), [
                    r for r in slice_at(xj)
                    if r[:, 2].mean() > info["z_crotch"] - 0.20 * height
                    and max(_loop_bounds(r, 1, 2)[2:]) < 0.18 * height
                ])
                for xj in xs[i + 1:]
            )
            return _walk_arm_seed(steps, seed, float(x), (1, 2), 0.05 * height, height)
    return []


def _trace_oblique_arm(verts, tris, seed_pt, direction, cx_torso, side, height):
    """Slice perpendicular to `direction`, tracking backward to shoulder and forward to hand."""
    u = direction / np.linalg.norm(direction)
    e1, e2 = _plane_basis(u)
    slice_at = _region_slicer(verts, tris, u, e1, e2, height)
    step, s_seed = 0.012 * height, float(seed_pt @ u)

    def find_near(regions, target, max_dist):
        found = []
        for pts in regions:
            uv = np.column_stack([pts @ e1, pts @ e2])
            uv_c = 0.5 * (uv.min(axis=0) + uv.max(axis=0))
            r_max = float(np.linalg.norm(uv - uv_c, axis=1).max())
            c3 = float(pts[0] @ u) * u + uv_c[0] * e1 + uv_c[1] * e2
            d = float(np.linalg.norm(c3 - target))
            if d < max_dist:
                found.append((d, c3, r_max, pts))
        found.sort(key=lambda item: item[0])
        return found

    seed_near = find_near(slice_at(s_seed), seed_pt, 0.06 * height)
    if not seed_near:
        return [], None, s_seed
    _, c_seed, r_seed, pts_seed = seed_near[0]

    # Trace forward toward hand/fingers, disallowing sideways jumps or torso merges.
    forward, prev_c, s_split, s_tip = [], c_seed, None, s_seed
    for k in range(1, 55):
        s = s_seed + k * step
        near = find_near(slice_at(s), prev_c + step * u, 0.028 * height)
        if not near:
            break
        small = [item for item in near if item[2] < 0.045 * height]
        if s_split is not None or len(small) >= 2:
            if not small:
                break
            if s_split is None:
                s_split = s
            s_tip, prev_c = s, np.mean([item[1] for item in small], axis=0)
            continue
        _, c3, r_max, pts = near[0]
        if r_max > max(0.065 * height, 1.85 * r_seed):
            break
        s_tip, prev_c = s, c3
        forward.append((s, c3, r_max, pts))

    # Trace backward toward shoulder, stopping where the section starts growing into the torso.
    backward, prev_c, prev_r = [], c_seed, r_seed
    for k in range(1, 40):
        s = s_seed - k * step
        max_shift = min(0.025 * height, max(0.45 * prev_r, 0.012 * height))
        near = find_near(slice_at(s), prev_c - step * u, max_shift)
        if not near:
            break
        _, c3, r_max, pts = near[0]
        if r_max > 1.20 * prev_r or r_max > 1.85 * r_seed or r_max > 0.085 * height:
            break
        if side * (pts[:, 0].min() if side > 0 else pts[:, 0].max()) < side * cx_torso:
            break
        backward.append((s, c3, r_max, pts))
        prev_c, prev_r = c3, r_max

    backward.reverse()
    return backward + [(s_seed, c_seed, r_seed, pts_seed)] + forward, s_split, s_tip


def _find_wrist_s(arm_slices, s_split, s_tip, height):
    """Find the wrist coordinate s along the arm (before the hand flare/fingers)."""
    s0 = arm_slices[0][0]
    total = max(s_tip - s0, 1e-6)
    ss = np.array([item[0] for item in arm_slices])
    rs = np.array([item[2] for item in arm_slices])
    s_lo, s_hi = s0 + 0.55 * total, min(s_split if s_split is not None else s_tip, s0 + 0.90 * total)
    window = np.where((ss >= s_lo) & (ss <= s_hi))[0]
    if len(window) == 0:
        return s0 + 0.82 * total
    min_idx = int(window[np.argmin(rs[window])])
    after = rs[min_idx + 1:]
    if (len(after) > 0 and float(after.max()) > 1.15 * float(rs[min_idx])) or s_split is not None:
        return float(ss[min_idx])
    if total < 0.22 * height:
        return float(ss[-1])
    return float(min(ss[-1], s0 + 0.84 * total))


def _arm_line(arm_slices, s_split, s_tip, prefer, height):
    """Trim arm slices at the wrist and fit the shoulder-to-wrist axis."""
    s_wrist = _find_wrist_s(arm_slices, s_split, s_tip, height)
    kept = [item for item in arm_slices if item[0] <= s_wrist + 1e-6]
    if len(kept) < 3:
        kept = arm_slices
    centers = np.array([item[1] for item in kept])
    line_origin, direction = _fit_line_3d(centers, prefer)
    return kept, centers, line_origin, direction


def _fit_arm(name, side, slices, info, verts, tris, height, clearance, leg_ids):
    """Fit one arm guide from shoulder to wrist in any standing arm pose."""
    z_track = _arm_seed_from_z(slices, info, side, height, leg_ids)
    x_track = _arm_seed_from_x(verts, tris, info, side, height)
    span = lambda tr: float(np.linalg.norm(tr[-1] - tr[0])) if len(tr) >= 2 else 0.0
    track = z_track if span(z_track) >= span(x_track) else x_track
    if len(track) < 3 or span(track) < 0.08 * height:
        raise GuideError("Cannot find the {guide} guide. Try spreading the arms", guide=name)

    pts_track = np.asarray(track, dtype=float)
    n_fit = max(3, int(round(0.75 * len(pts_track))))
    prefer = pts_track[n_fit - 1] - pts_track[0]
    if np.linalg.norm(prefer) < 1e-6:
        raise GuideError("Could not determine direction for {guide}", guide=name)
    _, u_arm = _fit_line_3d(pts_track[:n_fit], prefer)

    arm_slices, s_split, s_tip = _trace_oblique_arm(
        verts, tris, pts_track[len(pts_track) // 3], u_arm, info["cx_torso"], side, height)
    if len(arm_slices) < 4:
        raise GuideError("Cannot follow the {guide} guide from the shoulder. Try straightening the arm", guide=name)

    kept, centers, line_origin, u_refined = _arm_line(arm_slices, s_split, s_tip, u_arm, height)
    if float(np.dot(u_arm, u_refined)) < math.cos(math.radians(4.0)):
        arm_slices2, s_split2, s_tip2 = _trace_oblique_arm(
            verts, tris, kept[len(kept) // 3][1], u_refined, info["cx_torso"], side, height)
        if len(arm_slices2) >= 4:
            kept, centers, line_origin, u_refined = _arm_line(arm_slices2, s_split2, s_tip2, u_refined, height)

    t_vals = (centers - line_origin) @ u_refined
    p_sep = line_origin + float(t_vals.min()) * u_refined
    p_wrist = line_origin + float(t_vals.max()) * u_refined

    # Extrapolate slightly into the shoulder joint without crossing into the chest.
    back = 0.45 * float(kept[0][2])
    x_limit = info["cx_torso"] + side * info["half_w_upper"]
    if abs(u_refined[0]) > 1e-6 and side * u_refined[0] > 0.0:
        back = min(back, max(0.0, (p_sep[0] - x_limit) / u_refined[0]))
    if u_refined[2] < -1e-6:
        back = min(back, max(0.0, (info["z_shoulder_top"] - p_sep[2]) / (-u_refined[2])))

    p_shoulder = p_sep - back * u_refined
    length = float(np.linalg.norm(p_wrist - p_shoulder))
    if length < 0.08 * height:
        raise GuideError("{guide} is too short to fit a guide", guide=name)
    return _make_guide(name, np.vstack([item[3] for item in kept]), p_shoulder, u_refined, length, clearance, 22)


# --- Public entry point -------------------------------------------------------


def check_starter_fit(vertices, triangles, guides):
    """Require upper-body coverage before using optional guides for a starter.

    Guides can still be useful for hand placement when a whole human pattern
    cannot follow them. `guides` contains the tuples returned by `fit`.
    """
    from .placement import rotation_matrix

    verts, tris = np.asarray(vertices, float), np.asarray(triangles, int)
    height = float(np.ptp(verts[:, 2]))
    points = verts[tris].mean(axis=1)
    upper = (points[:, 2] >= guides[0][1][2]) & (points[:, 2] <= guides[1][1][2])
    points = points[upper]
    distance = np.full(len(points), np.inf)
    for name, loc, rot, length, r0, r1 in guides[:4]:
        axis = rotation_matrix(rot)[:, 2]
        rel = points - loc
        # Hands beyond the wrist don't need extra openings. Keep the fitted
        # taper and sleeve length, allowing one wrist diameter for the hand.
        reach = length + 2 * r1 if name.endswith(" Arm") else length
        along = np.clip(rel @ axis, 0.0, reach)
        radius = r0 + (r1 - r0) * np.minimum(along / length, 1.0)
        distance = np.minimum(distance, np.linalg.norm(rel - along[:, None] * axis, axis=1) - radius)
    corners = verts[tris[upper]]
    area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    # Another clearance outside the fitted envelopes allows small skin details,
    # but not branches that need their own pattern openings.
    outside = distance > CLEARANCE_FRACTION * height
    if float(area[outside].sum()) > 0.01 * float(area.sum()):
        raise GuideError("Body extends past the torso and arm guides. Check the pose or add an opening",
                         missed=points[outside])


def _sections(vertices, triangles):
    """Horizontal cuts shared by standing guides and drape transfer."""
    verts, tris, z_min, height = _validate_mesh(vertices, triangles)
    slice_z = _region_slicer(
        verts, tris, np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), height
    )
    slices = [(float(z), slice_z(z)) for z in z_min + np.linspace(0.01, 0.99, 100) * height]
    return verts, tris, z_min, height, slice_z, slices


def fit(vertices, triangles):
    """Fit placement guides to a standing body mesh.

    Returns a list of (name, location, rotation, length, start_radius, end_radius)
    for Torso, Neck, Left Arm, Right Arm, Left Leg, and Right Leg.
    """
    verts, tris, z_min, height, slice_z, slices = _sections(vertices, triangles)
    clearance = CLEARANCE_FRACTION * height
    crotch_idx, z_crotch, x_mid, left_leg, right_leg, leg_ids = _find_legs_and_crotch(slices, z_min, height)
    info = _analyze_torso_and_neck(slices, crotch_idx, x_mid, z_min, height)

    return [
        _fit_torso(info, clearance),
        _fit_neck(info, slice_z, clearance),
        _fit_arm("Left Arm", 1.0, slices, info, verts, tris, height, clearance, leg_ids),
        _fit_arm("Right Arm", -1.0, slices, info, verts, tris, height, clearance, leg_ids),
        _fit_leg("Left Leg", left_leg, z_crotch, z_min, height, clearance),
        _fit_leg("Right Leg", right_leg, z_crotch, z_min, height, clearance),
    ]
