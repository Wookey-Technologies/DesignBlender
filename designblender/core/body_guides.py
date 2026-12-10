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


# --- Quaternions and frames ---------------------------------------------------


def _matrix_to_quat(rot):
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
    q = tuple(c / norm for c in q)
    if q[0] < 0.0:
        q = tuple(-c for c in q)
    return tuple(float(c) + 0.0 for c in q)


def _limb_rotation(axis):
    """Quaternion with local +Z along `axis` and local +X closest to world +Y."""
    z_axis = np.asarray(axis, dtype=float)
    z_axis = z_axis / np.linalg.norm(z_axis)
    world_y = np.array([0.0, 1.0, 0.0])
    x_vec = world_y - np.dot(world_y, z_axis) * z_axis
    if np.linalg.norm(x_vec) < 1e-6:
        world_x = np.array([1.0, 0.0, 0.0])
        x_vec = world_x - np.dot(world_x, z_axis) * z_axis
    x_axis = x_vec / np.linalg.norm(x_vec)
    y_axis = np.cross(z_axis, x_axis)
    return _matrix_to_quat(np.column_stack([x_axis, y_axis, z_axis]))


def _plane_basis(normal):
    """Two unit vectors orthogonal to `normal`."""
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    ref = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = ref - np.dot(ref, n) * n
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    return e1, e2


def _vec3(point):
    return (float(point[0]) + 0.0, float(point[1]) + 0.0, float(point[2]) + 0.0)


# --- Plane slicing and 2D loop merging ----------------------------------------


def _slice_plane(vertices, triangles, normal, offset, eps, tri_bounds=None):
    """Cut the mesh with dot(p, normal) = offset and return closed 3D loops."""
    if tri_bounds is not None:
        lo, hi = tri_bounds
        mask_b = (lo <= offset) & (hi >= offset)
        if not np.any(mask_b):
            return []
        tris = triangles[mask_b]
    else:
        tris = triangles

    c = vertices @ normal - offset
    c = np.where(c == 0.0, eps, c)
    ct = c[tris]
    above = ct > 0.0
    count = above.sum(axis=1)
    mask = (count == 1) | (count == 2)
    if not np.any(mask):
        return []

    tri = tris[mask]
    ab = above[mask]
    lone_above = ab.sum(axis=1) == 1
    lone_idx = np.where(lone_above[:, None], ab, ~ab).argmax(axis=1)
    ar = np.arange(len(tri))
    i0 = tri[ar, lone_idx]
    i1 = tri[ar, (lone_idx + 1) % 3]
    i2 = tri[ar, (lone_idx + 2) % 3]

    c0, c1, c2 = c[i0], c[i1], c[i2]
    p1 = vertices[i0] + (c0 / (c0 - c1))[:, None] * (vertices[i1] - vertices[i0])
    p2 = vertices[i0] + (c0 / (c0 - c2))[:, None] * (vertices[i2] - vertices[i0])

    nv = len(vertices)
    e1 = np.minimum(i0, i1).astype(np.int64) * nv + np.maximum(i0, i1)
    e2 = np.minimum(i0, i2).astype(np.int64) * nv + np.maximum(i0, i2)

    adj = {}
    pts = {}
    for a, b, pa, pb in zip(e1.tolist(), e2.tolist(), p1, p2):
        if a == b:
            continue
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
        pts[a] = pa
        pts[b] = pb

    # If the mesh has unwelded seam vertices, join coincident degree-1 endpoints.
    open_nodes = [node for node, nbrs in adj.items() if len(nbrs) == 1]
    if len(open_nodes) >= 2:
        tol = max(eps * 1e6, 1e-6)
        open_nodes.sort(key=lambda n: float(pts[n][0]))
        paired = set()
        for i, a in enumerate(open_nodes):
            if a in paired:
                continue
            pa = pts[a]
            best_b, best_d = None, tol
            for j in range(i + 1, len(open_nodes)):
                b = open_nodes[j]
                if b in paired:
                    continue
                pb = pts[b]
                if pb[0] - pa[0] > tol:
                    break
                d = float(np.linalg.norm(pb - pa))
                if d < best_d:
                    best_d = d
                    best_b = b
            if best_b is not None:
                adj[a].append(best_b)
                adj[best_b].append(a)
                paired.add(a)
                paired.add(best_b)

    visited = set()
    loops = []
    for start in adj:
        if start in visited:
            continue
        loop = []
        cur = start
        prev = None
        closed = False
        while True:
            visited.add(cur)
            loop.append(pts[cur])
            nxt = None
            for n in adj[cur]:
                if n != prev:
                    nxt = n
                    break
            if nxt is None:
                break
            if nxt == start:
                closed = True
                break
            if nxt in visited:
                break
            prev, cur = cur, nxt
        if closed and len(loop) >= 3:
            loops.append(np.asarray(loop, dtype=float))
    return loops


def _points_in_polygon(points, poly):
    """Vectorized ray-casting test for (m, 2) points inside a (k, 2) polygon."""
    px, py = points[:, 0], points[:, 1]
    x1, y1 = poly[:, 0], poly[:, 1]
    x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
    inside = np.zeros(len(points), dtype=bool)
    for i in range(len(poly)):
        yi, yj = y1[i], y2[i]
        if (yi > yj) == (yj > yi):  # skip horizontal edge
            continue
        cond = (yi > py) != (yj > py)
        if not np.any(cond):
            continue
        x_cross = x1[i] + (py[cond] - yi) * (x2[i] - x1[i]) / (yj - yi)
        inside[cond] ^= px[cond] < x_cross
    return inside


def _segments_intersect(poly_a, poly_b):
    """True if any edge of 2D polygon A crosses any edge of 2D polygon B."""
    a1, a2 = poly_a, np.roll(poly_a, -1, axis=0)
    b1, b2 = poly_b, np.roll(poly_b, -1, axis=0)
    da = a2 - a1
    db = b2 - b1
    # Pairwise cross products: shape (na, nb)
    denom = da[:, None, 0] * db[None, :, 1] - da[:, None, 1] * db[None, :, 0]
    diff = b1[None, :, :] - a1[:, None, :]
    t_num = diff[:, :, 0] * db[None, :, 1] - diff[:, :, 1] * db[None, :, 0]
    u_num = diff[:, :, 0] * da[:, None, 1] - diff[:, :, 1] * da[:, None, 0]
    valid = np.abs(denom) > 1e-12
    t = np.divide(t_num, denom, out=np.full_like(denom, -1.0), where=valid)
    u = np.divide(u_num, denom, out=np.full_like(denom, -1.0), where=valid)
    return bool(np.any((t >= 0.0) & (t <= 1.0) & (u >= 0.0) & (u <= 1.0)))


def _cluster_loops(loops, e1, e2, min_span):
    """Merge nested or intersecting loops on a plane into outer point sets.

    Nested cavities (such as an open mouth inside the head) and overlapping
    closed primitives (such as merged capsules) collapse into single regions.
    """
    if not loops:
        return []
    proj = []
    bboxes = []
    kept = []
    for lp in loops:
        uv = np.column_stack([lp @ e1, lp @ e2])
        lo, hi = uv.min(axis=0), uv.max(axis=0)
        if max(hi - lo) < min_span:
            continue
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
                ra, rb = find(i), find(j)
                if ra != rb:
                    parent[rb] = ra

    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    regions = []
    for indices in groups.values():
        if len(indices) == 1:
            regions.append(kept[indices[0]])
            continue
        # Keep only outer boundary points not strictly inside another loop in the group.
        outer_parts = []
        for idx in indices:
            inside_any = np.zeros(len(proj[idx]), dtype=bool)
            for other in indices:
                if other != idx:
                    inside_any |= _points_in_polygon(proj[idx], proj[other])
            if not np.all(inside_any):
                outer_parts.append(kept[idx][~inside_any])
        if outer_parts:
            regions.append(np.vstack(outer_parts))
        else:
            regions.append(np.vstack([kept[i] for i in indices]))
    return regions


def _loop_center_xy(pts):
    return 0.5 * (pts[:, 0].min() + pts[:, 0].max()), 0.5 * (pts[:, 1].min() + pts[:, 1].max())


def _loop_size_xy(pts):
    return float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1]))


# --- Linear cone fitting ------------------------------------------------------


def _fit_cone_radii(positions, radii, clearance):
    """Tightest linear cone R(u) = (1 - u) * r0 + u * r1 >= r + clearance.

    Minimizes the average radius 0.5 * (r0 + r1) over u in [0, 1].
    """
    u = np.asarray(positions, dtype=float)
    y = np.asarray(radii, dtype=float) + float(clearance)
    if len(u) == 0:
        raise GuideError("Not enough cross-sections to fit a guide radius")
    order = np.argsort(u)
    u, y = u[order], y[order]

    y_max = float(y.max())
    best_avg = y_max
    best_pair = (y_max, y_max)

    # Build the upper convex hull of (u, y); the minimum-average-radius upper
    # tangent line passes through either one horizontal peak or two hull points.
    hull = []
    for ui, yi in zip(u.tolist(), y.tolist()):
        if hull and abs(ui - hull[-1][0]) < 1e-9:
            if yi > hull[-1][1]:
                hull[-1] = (ui, yi)
            continue
        while len(hull) >= 2:
            x0, y0 = hull[-2]
            x1, y1 = hull[-1]
            # Remove middle point if it lies on or below the chord (x0,y0)-(ui,yi).
            if (x1 - x0) * (yi - y0) - (y1 - y0) * (ui - x0) >= 0.0:
                hull.pop()
            else:
                break
        hull.append((ui, yi))

    min_allowed = max(float(clearance), 0.25 * float(y.min()))
    for i in range(len(hull) - 1):
        x0, y0 = hull[i]
        x1, y1 = hull[i + 1]
        slope = (y1 - y0) / (x1 - x0)
        r0 = y0 - slope * x0
        r1 = r0 + slope
        if r0 < min_allowed or r1 < min_allowed:
            continue
        if np.all((1.0 - u) * r0 + u * r1 >= y - 1e-9):
            avg = 0.5 * (r0 + r1)
            if avg < best_avg:
                best_avg = avg
                best_pair = (r0, r1)

    # Also test lines pinned at min_allowed at either end in case the best
    # tangent touches one end constraint and one hull vertex.
    for end_u in (0.0, 1.0):
        for ui, yi in hull:
            if abs(ui - end_u) < 1e-6:
                continue
            slope = (yi - min_allowed) / (ui - end_u)
            r0 = min_allowed - slope * end_u
            r1 = r0 + slope
            if r0 < min_allowed - 1e-9 or r1 < min_allowed - 1e-9:
                continue
            if np.all((1.0 - u) * r0 + u * r1 >= y - 1e-9):
                avg = 0.5 * (r0 + r1)
                if avg < best_avg:
                    best_avg = avg
                    best_pair = (max(r0, min_allowed), max(r1, min_allowed))

    return float(best_pair[0]), float(best_pair[1])


def _binned_radii(points, origin, axis, length, n_bins=24):
    """Perpendicular max radius of 3D points along [0, length], binned in u."""
    rel = points - origin
    s = rel @ axis
    mask = (s >= -0.02 * length) & (s <= 1.02 * length)
    if not np.any(mask):
        return np.array([]), np.array([])
    rel = rel[mask]
    s = np.clip(s[mask], 0.0, length)
    perp = rel - np.outer(s, axis)
    dist = np.linalg.norm(perp, axis=1)
    u = s / length
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    us, rs = [], []
    for i in range(n_bins):
        in_bin = (u >= edges[i]) & (u <= edges[i + 1] if i == n_bins - 1 else u < edges[i + 1])
        if np.any(in_bin):
            u_b = u[in_bin]
            d_b = dist[in_bin]
            k_max = int(np.argmax(d_b))
            us.append(float(u_b[k_max]))
            rs.append(float(d_b[k_max]))
    return np.asarray(us), np.asarray(rs)


def _fit_line_3d(points, prefer_dir):
    """Fit a 3D line through points, oriented to have positive dot with prefer_dir."""
    pts = np.asarray(points, dtype=float)
    center = pts.mean(axis=0)
    centered = pts - center
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    direction = vh[0]
    if np.dot(direction, prefer_dir) < 0.0:
        direction = -direction
    return center, direction / np.linalg.norm(direction)


# --- Validation and horizontal slicing ----------------------------------------


def _validate_mesh(vertices, triangles):
    verts = np.asarray(vertices, dtype=float)
    tris = np.asarray(triangles, dtype=int)
    if verts.ndim != 2 or verts.shape[1] != 3 or len(verts) < 12:
        raise GuideError("Mesh has too few vertices to be a standing body")
    if tris.ndim != 2 or tris.shape[1] != 3 or len(tris) < 12:
        raise GuideError("Mesh has too few triangles to be a standing body")
    if not np.all(np.isfinite(verts)):
        raise GuideError("Mesh vertices must be finite numbers")
    if tris.min() < 0 or tris.max() >= len(verts):
        raise GuideError("Triangle indices are out of range")

    lo = verts.min(axis=0)
    hi = verts.max(axis=0)
    span_x, span_y, height = hi - lo
    if height <= 1e-6 or span_x <= 1e-6 or span_y <= 1e-6:
        raise GuideError("Mesh is flat or empty")
    if span_y / height > 0.65:
        raise GuideError("Mesh is too deep for its height to be a standing body")
    if not (0.14 <= span_x / height <= 1.6):
        raise GuideError("Mesh width is outside standing body proportions")
    return verts, tris, float(lo[2]), float(hi[2]), float(height)


def _slice_z_profile(verts, tris, z_min, height, n_slices=100):
    """Take evenly spaced horizontal Z slices and return (z, regions) entries."""
    z_normal = np.array([0.0, 0.0, 1.0])
    e1 = np.array([1.0, 0.0, 0.0])
    e2 = np.array([0.0, 1.0, 0.0])
    eps = 1e-11 * height
    min_span = 0.004 * height
    tri_z = verts[tris, 2]
    bounds = (tri_z.min(axis=1), tri_z.max(axis=1))

    zs = z_min + np.linspace(0.01, 0.99, n_slices) * height
    slices = []
    for z in zs:
        loops = _slice_plane(verts, tris, z_normal, float(z), eps, tri_bounds=bounds)
        regions = _cluster_loops(loops, e1, e2, min_span)
        slices.append((float(z), regions))
    return slices


# --- Legs and crotch ----------------------------------------------------------


def _find_legs_and_crotch(slices, z_min, height):
    """Locate both legs in the lower body and track them upward to the crotch."""
    # In the lower shin (10% to 28% of height), arms never reach this low,
    # so a standing body must have exactly two main leg loops.
    shin_pairs = []
    for idx, (z, regions) in enumerate(slices):
        frac = (z - z_min) / height
        if not (0.10 <= frac <= 0.28):
            continue
        # Keep loops larger than tiny stray artifacts.
        big = [r for r in regions if max(_loop_size_xy(r)) > 0.015 * height]
        if len(big) == 2:
            big.sort(key=lambda r: _loop_center_xy(r)[0])
            x_r, _ = _loop_center_xy(big[0])
            x_l, _ = _loop_center_xy(big[1])
            if x_l - x_r > 0.02 * height:
                shin_pairs.append((idx, big[0], big[1]))

    if len(shin_pairs) < 4:
        raise GuideError("Could not find two separate legs in the lower body")

    x_mid = float(np.median([
        0.5 * (_loop_center_xy(r)[0] + _loop_center_xy(l)[0])
        for _, r, l in shin_pairs
    ]))

    seed_idx, seed_right, seed_left = shin_pairs[-1]
    right_track = {seed_idx: seed_right}
    left_track = {seed_idx: seed_left}

    def match_nearest(regions, target_xy, max_dist):
        best, best_d = None, max_dist
        for r in regions:
            c = _loop_center_xy(r)
            d = math.hypot(c[0] - target_xy[0], c[1] - target_xy[1])
            if d < best_d:
                best_d = d
                best = r
        return best

    # Track downward from seed to feet.
    cur_r, cur_l = _loop_center_xy(seed_right), _loop_center_xy(seed_left)
    for idx in range(seed_idx - 1, -1, -1):
        _, regions = slices[idx]
        nr = match_nearest(regions, cur_r, 0.12 * height)
        nl = match_nearest(regions, cur_l, 0.12 * height)
        if nr is not None and nl is not None and nr is not nl:
            right_track[idx] = nr
            left_track[idx] = nl
            cur_r, cur_l = _loop_center_xy(nr), _loop_center_xy(nl)

    # Track upward from seed until the two leg loops merge at the crotch.
    cur_r, cur_l = _loop_center_xy(seed_right), _loop_center_xy(seed_left)
    crotch_idx = None
    for idx in range(seed_idx + 1, len(slices)):
        z, regions = slices[idx]
        if (z - z_min) / height > 0.65:
            break
        if not regions:
            break
        # Check if a single region spans across both leg centers (crotch merged).
        merged = None
        for r in regions:
            x0, x1 = r[:, 0].min(), r[:, 0].max()
            if x0 < cur_r[0] and x1 > cur_l[0]:
                merged = r
                break
        if merged is not None:
            crotch_idx = idx
            break
        nr = match_nearest(regions, cur_r, 0.08 * height)
        nl = match_nearest(regions, cur_l, 0.08 * height)
        if nr is None or nl is None or nr is nl:
            # One loop swallowed both legs.
            if nr is not None and nr is nl:
                crotch_idx = idx
            break
        # Reject jumping onto an outer hanging arm.
        if _loop_center_xy(nr)[0] > x_mid or _loop_center_xy(nl)[0] < x_mid:
            break
        right_track[idx] = nr
        left_track[idx] = nl
        cur_r, cur_l = _loop_center_xy(nr), _loop_center_xy(nl)

    if crotch_idx is None:
        raise GuideError("Legs do not merge into a torso")
    z_crotch = slices[crotch_idx][0]
    frac_crotch = (z_crotch - z_min) / height
    if not (0.28 <= frac_crotch <= 0.65):
        raise GuideError("Crotch height is outside standing body proportions")

    right_slices = [(slices[i][0], right_track[i]) for i in sorted(right_track)]
    left_slices = [(slices[i][0], left_track[i]) for i in sorted(left_track)]
    return crotch_idx, z_crotch, x_mid, left_slices, right_slices


def _find_ankle_z(leg_slices, z_min, height):
    """Find ankle height above the foot flare (or just above a capsule tip)."""
    low = [(z, max(_loop_size_xy(r))) for z, r in leg_slices if (z - z_min) / height <= 0.16]
    if not low:
        return z_min + 0.05 * height

    band = [(z, d) for z, d in low if 0.04 <= (z - z_min) / height <= 0.13]
    if not band:
        return z_min + 0.05 * height

    min_z, min_d = min(band, key=lambda item: item[1])
    below = [d for z, d in low if z < min_z and (z - z_min) / height <= 0.045]
    if below and max(below) > 1.15 * min_d:
        # Foot flares out below the ankle; walk down from narrowest point to ankle bone.
        ankle_z = min_z
        for z, d in sorted(low, reverse=True):
            if z < min_z and (z - z_min) / height >= 0.045:
                if d <= 1.18 * min_d:
                    ankle_z = z
                else:
                    break
        return ankle_z

    # Rounded capsule leg without protruding feet: stop above the end-cap taper.
    shin = [d for z, d in low if 0.10 <= (z - z_min) / height <= 0.16]
    d_shin = float(np.median(shin)) if shin else min_d
    ankle_z = z_min + 0.045 * height
    for z, d in sorted(low):
        if (z - z_min) / height >= 0.03 and d >= 0.75 * d_shin:
            ankle_z = max(z, z_min + 0.04 * height)
            break
    return ankle_z


def _fit_leg(name, leg_slices, z_crotch, z_min, height, clearance):
    """Fit one leg guide running from hip (crotch height) to ankle."""
    z_ankle = _find_ankle_z(leg_slices, z_min, height)
    if z_crotch - z_ankle < 0.15 * height:
        raise GuideError(f"{name} is too short to fit a guide")

    active = [(z, pts) for z, pts in leg_slices if z_ankle <= z <= z_crotch]
    if len(active) < 4:
        raise GuideError(f"Not enough slices to fit {name}")

    # Linear fit of (x(z), y(z)) along z gives exact hip-to-ankle axis.
    zs = np.array([z for z, _ in active])
    centers = np.array([_loop_center_xy(pts) for _, pts in active])
    A = np.column_stack([zs, np.ones_like(zs)])
    ax, bx = np.linalg.lstsq(A, centers[:, 0], rcond=None)[0]
    ay, by = np.linalg.lstsq(A, centers[:, 1], rcond=None)[0]

    p_hip = np.array([ax * z_crotch + bx, ay * z_crotch + by, z_crotch])
    p_ankle = np.array([ax * z_ankle + bx, ay * z_ankle + by, z_ankle])
    vec = p_ankle - p_hip
    length = float(np.linalg.norm(vec))
    axis = vec / length

    all_pts = np.vstack([pts for _, pts in active])
    us, rs = _binned_radii(all_pts, p_hip, axis, length, n_bins=24)
    r_start, r_end = _fit_cone_radii(us, rs, clearance)
    return (name, _vec3(p_hip), _limb_rotation(axis), length, r_start, r_end)


# --- Torso and neck -----------------------------------------------------------


def _track_central_loops(slices, crotch_idx, x_mid, height):
    """Track the central body loop from crotch up to top of head."""
    central = {}
    first_regions = slices[crotch_idx][1]
    cur = min(first_regions, key=lambda r: abs(_loop_center_xy(r)[0] - x_mid))
    central[crotch_idx] = cur
    prev_xy = _loop_center_xy(cur)

    for idx in range(crotch_idx + 1, len(slices)):
        _, regions = slices[idx]
        if not regions:
            continue
        # Prefer a loop spanning across x_mid; otherwise nearest to previous center.
        spanning = [r for r in regions if r[:, 0].min() <= x_mid <= r[:, 0].max()]
        candidates = spanning if spanning else regions
        chosen = min(candidates, key=lambda r: math.hypot(
            _loop_center_xy(r)[0] - prev_xy[0], _loop_center_xy(r)[1] - prev_xy[1]))
        c = _loop_center_xy(chosen)
        if abs(c[0] - x_mid) > 0.15 * height:
            continue
        central[idx] = chosen
        prev_xy = c
    return central


def _analyze_torso_and_neck(slices, crotch_idx, x_mid, z_min, height):
    """Find head peak, neck constriction, neck bounds, and armpit transition."""
    central = _track_central_loops(slices, crotch_idx, x_mid, height)
    indices = sorted(central)
    if len(indices) < 10:
        raise GuideError("Body above crotch is incomplete")

    zs = np.array([slices[i][0] for i in indices])
    fracs = (zs - z_min) / height
    wxs = np.array([_loop_size_xy(central[i])[0] for i in indices])
    wys = np.array([_loop_size_xy(central[i])[1] for i in indices])
    diams = np.maximum(wxs, wys)

    # Find the narrowest neck slice that sits below a wider head peak.
    neck_k = None
    best_neck_d = float("inf")
    for k in range(len(indices) - 2):
        if not (0.74 <= fracs[k] <= 0.93):
            continue
        head_above = float(diams[k + 1:].max())
        if head_above > 1.12 * diams[k] and diams[k] < best_neck_d:
            best_neck_d = float(diams[k])
            neck_k = k
    if neck_k is None:
        raise GuideError("Mesh has no neck constriction below the head")

    head_k = neck_k + 1 + int(np.argmax(diams[neck_k + 1:]))
    d_head = float(diams[head_k])
    d_neck = float(diams[neck_k])
    w_neck = float(wxs[neck_k])

    # Waist / lower torso reference width (pure torso, always below armpits).
    z_crotch = slices[crotch_idx][0]
    waist_mask = (zs >= z_crotch + 0.02 * height) & (zs <= z_crotch + 0.18 * height)
    if not np.any(waist_mask):
        raise GuideError("Torso region is too short")
    w_waist = float(np.median(wxs[waist_mask]))
    if w_neck > 0.72 * w_waist:
        raise GuideError("Neck is not narrower than the torso")

    # Shoulder peak between waist and neck.
    sh_mask = (zs > z_crotch + 0.12 * height) & (np.arange(len(indices)) < neck_k)
    if not np.any(sh_mask):
        raise GuideError("Could not find shoulders below the neck")
    sh_rel = np.where(sh_mask)[0]
    sh_peak_k = int(sh_rel[np.argmax(wxs[sh_rel])])
    w_sh_peak = float(wxs[sh_peak_k])
    if w_sh_peak < 1.15 * w_waist:
        raise GuideError("Mesh has no shoulders or arms")

    # Detect armpit: walk down from shoulder peak until the central loop returns
    # to pure torso width (whether flanked by lowered arms or below T-pose arms).
    torso_ref = float(np.percentile(wxs[waist_mask], 85))
    armpit_k = None
    for k in range(sh_peak_k - 1, -1, -1):
        idx = indices[k]
        z = slices[idx][0]
        if z <= z_crotch + 0.05 * height:
            break
        if wxs[k] > 1.35 * torso_ref:
            continue
        center_lp = central[idx]
        side_loops = [
            r for r in slices[idx][1]
            if r is not center_lp and max(_loop_size_xy(r)) > 0.02 * height
            and abs(_loop_center_xy(r)[0] - x_mid) > 0.45 * w_waist
        ]
        left_side = any(_loop_center_xy(r)[0] > x_mid for r in side_loops)
        right_side = any(_loop_center_xy(r)[0] < x_mid for r in side_loops)
        if left_side and right_side:
            armpit_k = k + 1
            break

    if armpit_k is None:
        # T-pose (or raised arms): no arm loops below armpit. Find where width
        # drops back to pure torso width below the shoulder peak.
        armpit_k = sh_peak_k
        for k in range(sh_peak_k, 0, -1):
            if wxs[k - 1] <= 1.28 * torso_ref:
                armpit_k = k
                break

    # Pure torso slices strictly below armpit_k.
    pure_ks = list(range(0, max(armpit_k, 1)))
    if len(pure_ks) < 3:
        raise GuideError("Not enough pure torso slices below the armpits")

    pure_loops = [central[indices[k]] for k in pure_ks]
    x_torso_min = float(min(lp[:, 0].min() for lp in pure_loops))
    x_torso_max = float(max(lp[:, 0].max() for lp in pure_loops))
    w_torso = x_torso_max - x_torso_min
    cx_torso = 0.5 * (x_torso_min + x_torso_max)
    half_w_torso = 0.5 * w_torso
    upper_pure = pure_loops[-min(3, len(pure_loops)):]
    x_chest_min = float(min(lp[:, 0].min() for lp in upper_pure))
    x_chest_max = float(max(lp[:, 0].max() for lp in upper_pure))
    half_w_upper = 0.5 * (x_chest_max - x_chest_min)

    # Neck base (also torso top): stepping down from neck_k where width crosses
    # halfway between neck width and pure torso width.
    w_neck_thresh = 0.5 * (w_neck + w_torso)
    z_neck_start = zs[max(neck_k - 1, 0)]
    for k in range(neck_k, armpit_k - 1, -1):
        if wxs[k] >= w_neck_thresh:
            if k < neck_k and wxs[k] != wxs[k + 1]:
                t = (w_neck_thresh - wxs[k + 1]) / (wxs[k] - wxs[k + 1])
                z_neck_start = float(zs[k + 1] + t * (zs[k] - zs[k + 1]))
            else:
                z_neck_start = float(zs[k])
            break

    # Neck top: stepping up from neck_k where diameter rises 30% toward the head.
    d_neck_thresh = d_neck + 0.30 * (d_head - d_neck)
    z_neck_end = zs[min(neck_k + 1, head_k)]
    for k in range(neck_k, head_k + 1):
        if diams[k] >= d_neck_thresh:
            if k > neck_k and diams[k] != diams[k - 1]:
                t = (d_neck_thresh - diams[k - 1]) / (diams[k] - diams[k - 1])
                z_neck_end = float(zs[k - 1] + t * (zs[k] - zs[k - 1]))
            else:
                z_neck_end = float(zs[k])
            break

    if z_neck_end - z_neck_start < 0.015 * height:
        z_neck_end = min(float(zs[head_k]), z_neck_start + 0.025 * height)

    # Shoulder top: highest slice before neck base where width still exceeds torso width.
    z_shoulder_top = z_neck_start
    for k in range(neck_k, armpit_k - 1, -1):
        if wxs[k] >= 0.9 * w_torso:
            z_shoulder_top = float(zs[k])
            break

    return {
        "central": central,
        "indices": indices,
        "zs": zs,
        "z_crotch": z_crotch,
        "armpit_k": armpit_k,
        "z_armpit": float(zs[armpit_k]),
        "z_shoulder_top": z_shoulder_top,
        "z_neck_start": z_neck_start,
        "z_neck_end": z_neck_end,
        "z_neck_min": float(zs[neck_k]),
        "cx_torso": cx_torso,
        "half_w_torso": half_w_torso,
        "half_w_upper": half_w_upper,
        "x_torso_min": x_torso_min,
        "x_torso_max": x_torso_max,
        "x_chest_min": x_chest_min,
        "x_chest_max": x_chest_max,
    }


def _fit_torso(info, clearance):
    """Fit vertical Torso guide from crotch to neck base, excluding the arms."""
    central = info["central"]
    indices = info["indices"]
    zs = info["zs"]
    z_bot = info["z_crotch"]
    z_top = info["z_neck_start"]
    armpit_k = info["armpit_k"]
    cx = info["cx_torso"]
    half_w = info["half_w_upper"]

    length = z_top - z_bot
    if length <= 0.0:
        raise GuideError("Torso has no height")

    torso_parts = []
    for k, idx in enumerate(indices):
        z = zs[k]
        if z < z_bot - 1e-6 or z > z_top + 1e-6:
            continue
        pts = central[idx]
        if k >= armpit_k:
            # Above the armpits, arms merge into the slice; keep only the torso width.
            pts = pts[np.abs(pts[:, 0] - cx) <= half_w]
        if len(pts) > 0:
            torso_parts.append(pts)

    if not torso_parts:
        raise GuideError("No torso points found")
    all_pts = np.vstack(torso_parts)
    cy = 0.5 * (float(all_pts[:, 1].min()) + float(all_pts[:, 1].max()))

    origin = np.array([cx, cy, z_bot])
    axis = np.array([0.0, 0.0, 1.0])
    us, rs = _binned_radii(all_pts, origin, axis, length, n_bins=28)
    r_start, r_end = _fit_cone_radii(us, rs, clearance)
    return ("Torso", _vec3(origin), (1.0, 0.0, 0.0, 0.0), float(length), r_start, r_end)


def _fit_neck(info, verts, tris, height, clearance):
    """Fit vertical Neck guide from neck base to below the chin/jaw."""
    z_bot = info["z_neck_start"]
    z_top = info["z_neck_end"]
    cx_ref = info["cx_torso"]
    length = z_top - z_bot
    if length <= 0.0:
        raise GuideError("Neck has no height")

    # Slice the neck densely so both ends of the cone are well constrained.
    z_normal = np.array([0.0, 0.0, 1.0])
    e1 = np.array([1.0, 0.0, 0.0])
    e2 = np.array([0.0, 1.0, 0.0])
    eps = 1e-11 * height
    min_span = 0.004 * height
    tri_z = verts[tris, 2]
    bounds = (tri_z.min(axis=1), tri_z.max(axis=1))

    neck_parts = []
    for z in np.linspace(z_bot, z_top, 12):
        loops = _slice_plane(verts, tris, z_normal, float(z), eps, tri_bounds=bounds)
        regions = _cluster_loops(loops, e1, e2, min_span)
        if not regions:
            continue
        chosen = min(regions, key=lambda r: abs(_loop_center_xy(r)[0] - cx_ref))
        neck_parts.append(chosen)

    if not neck_parts:
        raise GuideError("No neck cross-sections found")

    all_pts = np.vstack(neck_parts)
    cx = 0.5 * (float(all_pts[:, 0].min()) + float(all_pts[:, 0].max()))
    cy = 0.5 * (float(all_pts[:, 1].min()) + float(all_pts[:, 1].max()))

    origin = np.array([cx, cy, z_bot])
    axis = np.array([0.0, 0.0, 1.0])
    us, rs = _binned_radii(all_pts, origin, axis, length, n_bins=12)
    r_start, r_end = _fit_cone_radii(us, rs, clearance)
    return ("Neck", _vec3(origin), (1.0, 0.0, 0.0, 0.0), float(length), r_start, r_end)


# --- Arms (all poses via unified seeding + perpendicular slicing) -------------


def _arm_seed_from_z(slices, info, side, height):
    """Track separate arm loops downward from the armpit in Z slices."""
    cx_torso = info["cx_torso"]
    half_w = info["half_w_torso"]
    central = info["central"]
    armpit_idx = info["indices"][info["armpit_k"]]

    # Look just below the armpit for the first separate loop on `side`.
    seed_pts = None
    seed_slice = None
    for idx in range(armpit_idx - 1, max(armpit_idx - 10, -1), -1):
        z, regions = slices[idx]
        if z < info["z_crotch"]:
            break
        center_lp = central.get(idx)
        cands = [
            r for r in regions
            if r is not center_lp
            and side * (_loop_center_xy(r)[0] - cx_torso) > 0.75 * half_w
            and max(_loop_size_xy(r)) > 0.015 * height
        ]
        if cands:
            chosen = max(cands, key=lambda r: max(_loop_size_xy(r)))
            seed_pts = chosen
            seed_slice = idx
            break

    if seed_pts is None:
        return []

    track = [np.array([*_loop_center_xy(seed_pts), slices[seed_slice][0]])]
    prev = track[0]
    for idx in range(seed_slice - 1, -1, -1):
        z, regions = slices[idx]
        if (z - (slices[0][0] - 0.01 * height)) / height < 0.25:
            break
        center_lp = central.get(idx)
        near = []
        for r in regions:
            if r is center_lp:
                continue
            cx, cy = _loop_center_xy(r)
            if side * (cx - cx_torso) <= 0.5 * half_w:
                continue
            d = math.hypot(cx - prev[0], cy - prev[1])
            if d < 0.09 * height:
                near.append((d, np.array([cx, cy, z]), r))
        if not near:
            break
        if len(near) >= 2 and all(max(_loop_size_xy(r)) < 0.025 * height for _, _, r in near):
            break  # reached fingers
        near.sort(key=lambda item: item[0])
        prev = near[0][1]
        track.append(prev)
    return track


def _arm_seed_from_x(verts, tris, info, side, height):
    """Slice outward from the torso edge with X planes to find an arm track."""
    x_start = info["x_chest_max"] if side > 0 else info["x_chest_min"]
    x_end = float(verts[:, 0].max()) if side > 0 else float(verts[:, 0].min())
    reach = side * (x_end - x_start)
    if reach < 0.06 * height:
        return []

    x_normal = np.array([1.0, 0.0, 0.0])
    e1 = np.array([0.0, 1.0, 0.0])
    e2 = np.array([0.0, 0.0, 1.0])
    eps = 1e-11 * height
    min_span = 0.004 * height
    tri_x = verts[tris, 0]
    bounds = (tri_x.min(axis=1), tri_x.max(axis=1))

    z_sh = 0.5 * (info["z_armpit"] + info["z_shoulder_top"])
    xs = x_start + side * np.linspace(0.015 * height, reach - 0.01 * height, 24)

    track = []
    prev_yz = None
    for x in xs:
        loops = _slice_plane(verts, tris, x_normal, float(x), eps, tri_bounds=bounds)
        regions = _cluster_loops(loops, e1, e2, min_span)
        # Keep loops in the upper-body height band (ignore ankles/feet).
        valid = [
            r for r in regions
            if r[:, 2].mean() > info["z_crotch"] - 0.20 * height
            and max(float(np.ptp(r[:, 1])), float(np.ptp(r[:, 2]))) < 0.18 * height
        ]
        if not valid:
            if track:
                break
            continue
        if prev_yz is None:
            chosen = min(valid, key=lambda r: abs(float(r[:, 2].mean()) - z_sh))
        else:
            near = []
            for r in valid:
                cy = 0.5 * (float(r[:, 1].min()) + float(r[:, 1].max()))
                cz = 0.5 * (float(r[:, 2].min()) + float(r[:, 2].max()))
                d = math.hypot(cy - prev_yz[0], cz - prev_yz[1])
                if d < 0.10 * height:
                    near.append((d, cy, cz, r))
            if not near:
                break
            if len(near) >= 2 and all(max(float(np.ptp(r[:, 1])), float(np.ptp(r[:, 2]))) < 0.025 * height for _, _, _, r in near):
                break
            near.sort(key=lambda item: item[0])
            chosen = near[0][3]
        cy = 0.5 * (float(chosen[:, 1].min()) + float(chosen[:, 1].max()))
        cz = 0.5 * (float(chosen[:, 2].min()) + float(chosen[:, 2].max()))
        prev_yz = (cy, cz)
        track.append(np.array([float(x), cy, cz]))
    return track


def _trace_oblique_arm(verts, tris, seed_pt, direction, cx_torso, side, height):
    """Slice perpendicular to `direction`, tracking backward to shoulder and forward to hand."""
    u = direction / np.linalg.norm(direction)
    e1, e2 = _plane_basis(u)
    eps = 1e-11 * height
    min_span = 0.004 * height
    proj_v = verts @ u
    tri_s = proj_v[tris]
    bounds = (tri_s.min(axis=1), tri_s.max(axis=1))

    step = 0.012 * height
    s_seed = float(seed_pt @ u)

    def slice_at(s):
        loops = _slice_plane(verts, tris, u, s, eps, tri_bounds=bounds)
        return _cluster_loops(loops, e1, e2, min_span)

    def loop_stats(pts):
        uv = np.column_stack([pts @ e1, pts @ e2])
        uv_c = 0.5 * (uv.min(axis=0) + uv.max(axis=0))
        r_max = float(np.linalg.norm(uv - uv_c, axis=1).max())
        s_val = float(pts[0] @ u)
        c3 = s_val * u + uv_c[0] * e1 + uv_c[1] * e2
        return c3, r_max

    def find_near(regions, target, max_dist):
        found = []
        for pts in regions:
            c3, r_max = loop_stats(pts)
            d = float(np.linalg.norm(c3 - target))
            if d < max_dist:
                found.append((d, c3, r_max, pts))
        found.sort(key=lambda item: item[0])
        return found

    # Verify seed slice.
    seed_near = find_near(slice_at(s_seed), seed_pt, 0.08 * height)
    if not seed_near:
        return [], None, s_seed
    _, c_seed, r_seed, pts_seed = seed_near[0]
    seed_entry = (s_seed, c_seed, r_seed, pts_seed)

    # Trace forward toward hand/fingers.
    forward = []
    prev_c = c_seed
    s_split = None
    s_tip = s_seed
    for k in range(1, 55):
        s = s_seed + k * step
        target = prev_c + step * u
        near = find_near(slice_at(s), target, 0.08 * height)
        if not near:
            break
        s_tip = s
        if s_split is None:
            # Check for finger/thumb split: multiple compact loops near the hand.
            small = [item for item in near if item[2] < 0.045 * height]
            if len(small) >= 2:
                s_split = s
                prev_c = np.mean([item[1] for item in small], axis=0)
                continue
            _, c3, r_max, pts = near[0]
            if r_max > 0.11 * height:
                break
            forward.append((s, c3, r_max, pts))
            prev_c = c3
        else:
            # Keep advancing to find the fingertip extent.
            prev_c = np.mean([item[1] for item in near], axis=0)

    # Trace backward toward shoulder until the arm merges into the torso.
    backward = []
    prev_c = c_seed
    prev_r = r_seed
    for k in range(1, 40):
        s = s_seed - k * step
        target = prev_c - step * u
        near = find_near(slice_at(s), target, 0.09 * height)
        if not near:
            break
        _, c3, r_max, pts = near[0]
        # Stop when the loop jumps in radius (merged with torso) or crosses torso centerline.
        if r_max > max(0.085 * height, 1.75 * prev_r):
            break
        if side * (pts[:, 0].min() if side > 0 else pts[:, 0].max()) < side * cx_torso:
            break
        backward.append((s, c3, r_max, pts))
        prev_c = c3
        prev_r = max(prev_r, r_max)

    backward.reverse()
    slices_arm = backward + [seed_entry] + forward
    return slices_arm, s_split, s_tip


def _find_wrist_s(arm_slices, s_split, s_tip):
    """Find the wrist coordinate s along the arm (before the hand flare/fingers)."""
    s0 = arm_slices[0][0]
    total = max(s_tip - s0, 1e-6)
    ss = np.array([item[0] for item in arm_slices])
    rs = np.array([item[2] for item in arm_slices])

    s_lo = s0 + 0.55 * total
    s_hi = min(s_split if s_split is not None else s_tip, s0 + 0.90 * total)
    window = np.where((ss >= s_lo) & (ss <= s_hi))[0]
    if len(window) == 0:
        return s0 + 0.82 * total

    min_idx = int(window[np.argmin(rs[window])])
    r_min = float(rs[min_idx])
    after = rs[min_idx + 1:]
    has_hand_flare = (len(after) > 0 and float(after.max()) > 1.15 * r_min) or (s_split is not None)
    if has_hand_flare:
        return float(ss[min_idx])

    # Smooth capsule arm without flared hand: stop near anatomical wrist (~84% of length).
    return float(min(ss[-1], s0 + 0.84 * total))


def _fit_arm(name, side, slices, info, verts, tris, height, clearance):
    """Fit one arm guide from shoulder to wrist in any standing arm pose."""
    z_track = _arm_seed_from_z(slices, info, side, height)
    x_track = _arm_seed_from_x(verts, tris, info, side, height)

    def track_span(track):
        if len(track) < 2:
            return 0.0
        return float(np.linalg.norm(track[-1] - track[0]))

    track = z_track if track_span(z_track) >= track_span(x_track) else x_track
    if len(track) < 3 or track_span(track) < 0.08 * height:
        raise GuideError(f"Could not find {name}")

    pts_track = np.asarray(track, dtype=float)
    # Use the upper 75% of the initial track so hand curvature does not skew direction.
    n_fit = max(3, int(round(0.75 * len(pts_track))))
    prefer = pts_track[n_fit - 1] - pts_track[0]
    if np.linalg.norm(prefer) < 1e-6:
        raise GuideError(f"Could not determine direction for {name}")
    _, u_arm = _fit_line_3d(pts_track[:n_fit], prefer)
    seed_pt = pts_track[len(pts_track) // 3]

    arm_slices, s_split, s_tip = _trace_oblique_arm(
        verts, tris, seed_pt, u_arm, info["cx_torso"], side, height)
    if len(arm_slices) < 4:
        raise GuideError(f"Not enough cross-sections to fit {name}")

    s_wrist = _find_wrist_s(arm_slices, s_split, s_tip)
    kept = [item for item in arm_slices if item[0] <= s_wrist + 1e-6]
    if len(kept) < 3:
        kept = arm_slices

    # Refine axis from shoulder-to-wrist centers; re-slice once if angle changed much.
    centers = np.array([item[1] for item in kept])
    line_origin, u_refined = _fit_line_3d(centers, u_arm)
    if float(np.dot(u_arm, u_refined)) < math.cos(math.radians(4.0)):
        mid_pt = kept[len(kept) // 3][1]
        arm_slices2, s_split2, s_tip2 = _trace_oblique_arm(
            verts, tris, mid_pt, u_refined, info["cx_torso"], side, height)
        if len(arm_slices2) >= 4:
            arm_slices, s_split, s_tip = arm_slices2, s_split2, s_tip2
            s_wrist = _find_wrist_s(arm_slices, s_split, s_tip)
            kept = [item for item in arm_slices if item[0] <= s_wrist + 1e-6]
            if len(kept) < 3:
                kept = arm_slices
            centers = np.array([item[1] for item in kept])
            line_origin, u_refined = _fit_line_3d(centers, u_refined)

    # Project kept centers onto the refined axis to determine shoulder and wrist endpoints.
    t_vals = (centers - line_origin) @ u_refined
    t_sep = float(t_vals.min())
    t_wrist = float(t_vals.max())

    # Extrapolate slightly back from the armpit separation into the shoulder joint,
    # staying outside the torso half-width and below the top of the shoulders.
    r_shoulder = float(kept[0][2])
    back = 0.45 * r_shoulder
    p_sep = line_origin + t_sep * u_refined
    x_limit = info["cx_torso"] + side * 0.95 * info["half_w_torso"]
    if abs(u_refined[0]) > 1e-6 and side * u_refined[0] > 0.0:
        max_back_x = max(0.0, (p_sep[0] - x_limit) / u_refined[0])
        back = min(back, max_back_x)
    if u_refined[2] < -1e-6:
        max_back_z = max(0.0, (info["z_shoulder_top"] - p_sep[2]) / (-u_refined[2]))
        back = min(back, max_back_z)

    p_shoulder = p_sep - back * u_refined
    p_wrist = line_origin + t_wrist * u_refined
    length = float(np.linalg.norm(p_wrist - p_shoulder))
    if length < 0.08 * height:
        raise GuideError(f"{name} is too short to fit a guide")

    all_pts = np.vstack([item[3] for item in kept])
    us, rs = _binned_radii(all_pts, p_shoulder, u_refined, length, n_bins=22)
    r_start, r_end = _fit_cone_radii(us, rs, clearance)
    return (name, _vec3(p_shoulder), _limb_rotation(u_refined), length, r_start, r_end)


# --- Public entry point -------------------------------------------------------


def fit(vertices, triangles):
    """Fit placement guides to a standing body mesh.

    Returns a list of (name, location, rotation, length, start_radius, end_radius)
    for Torso, Neck, Left Arm, Right Arm, Left Leg, and Right Leg.
    """
    verts, tris, z_min, _, height = _validate_mesh(vertices, triangles)
    clearance = CLEARANCE_FRACTION * height

    slices = _slice_z_profile(verts, tris, z_min, height)
    crotch_idx, z_crotch, x_mid, left_leg, right_leg = _find_legs_and_crotch(slices, z_min, height)
    info = _analyze_torso_and_neck(slices, crotch_idx, x_mid, z_min, height)

    return [
        _fit_torso(info, clearance),
        _fit_neck(info, verts, tris, height, clearance),
        _fit_arm("Left Arm", 1.0, slices, info, verts, tris, height, clearance),
        _fit_arm("Right Arm", -1.0, slices, info, verts, tris, height, clearance),
        _fit_leg("Left Leg", left_leg, z_crotch, z_min, height, clearance),
        _fit_leg("Right Leg", right_leg, z_crotch, z_min, height, clearance),
    ]
