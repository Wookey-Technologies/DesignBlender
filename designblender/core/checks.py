# SPDX-License-Identifier: Apache-2.0
"""Garment geometry and sewing checks in 3D.

Each check returns a Finding with a plain message, an issue count and the
affected vertex (and triangle) indices to select. Must not import bpy.
"""

from dataclasses import dataclass, field

import numpy as np

from . import cloth_scale, measure, sewing
from .seam_gaps import CLOSED_MESSAGE, MAX_SEAM_GAP, SeamGaps

MAX_LENGTH_RATIO = 0.05   # 5% flat length difference across a seam


@dataclass
class Finding:
    """Result of one garment check. `skipped` means it could not run, not that it passed."""
    kind: str
    label: str
    message: str
    count: int
    vertices: np.ndarray
    triangles: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    detail: dict = field(default_factory=dict)
    skipped: bool = False


def _grid_entries(t_min, t_max, h, max_span=4):
    """Expand triangle AABBs into grid cell coords `(cx, cy, cz, tri_idx)` and overflow."""
    origin = t_min.min(0)
    c0, c1 = np.floor((t_min - origin) / h).astype(np.int64), np.floor((t_max - origin) / h).astype(np.int64)
    span = c1 - c0 + 1
    large, normal = np.flatnonzero(span.max(1) > max_span), np.flatnonzero(span.max(1) <= max_span)
    if not len(normal):
        e = np.empty(0, dtype=np.int64)
        return origin, e, e, e, np.empty(0, dtype=int), large
    sp = span[normal]
    counts = sp[:, 0] * sp[:, 1] * sp[:, 2]
    rep = np.repeat(normal, counts)
    off = np.arange(len(rep)) - np.repeat(np.cumsum(counts) - counts, counts)
    sy, sz = np.repeat(sp[:, 1], counts), np.repeat(sp[:, 2], counts)
    return origin, c0[rep, 0] + off // (sy * sz), c0[rep, 1] + (off // sz) % sy, c0[rep, 2] + off % sz, rep, large


def _volume_terms(a, b, c, origin):
    """Six times each triangle's signed volume about a point in its shell."""
    origin = np.asarray(origin, float)
    return np.einsum('ij,ij->i', a - origin, np.cross(b - origin, c - origin))


def _body_normals(verts, tris):
    """Unit face normals, edge/vertex angle-weighted pseudonormals and boundary flags."""
    nv = len(verts)
    a, b, c = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    fn = np.cross(b - a, c - a)
    fl = np.linalg.norm(fn, axis=1)
    fn_u = np.divide(fn, fl[:, None], out=np.zeros_like(fn), where=fl[:, None] > 1e-18)

    ep = np.stack([tris[:, [0, 1]], tris[:, [0, 2]], tris[:, [1, 2]]], 1).reshape(-1, 2)
    keys = np.minimum(ep[:, 0], ep[:, 1]).astype(np.int64) * nv + np.maximum(ep[:, 0], ep[:, 1])
    uniq, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    closed = bool((counts == 2).all())
    if closed and len(a) and _volume_terms(a, b, c, a[0]).sum() < 0:
        fn_u = -fn_u

    edge_b, vert_b = counts == 1, np.zeros(nv, dtype=bool)
    if not closed:
        be = uniq[edge_b]
        vert_b[be // nv] = vert_b[be % nv] = True
    edge_n = np.zeros((len(uniq), 3))
    np.add.at(edge_n, inv, np.repeat(fn_u, 3, axis=0))
    el = np.linalg.norm(edge_n, axis=1)
    edge_n = np.divide(edge_n, el[:, None], out=edge_n, where=el[:, None] > 1e-12)

    vert_n = np.zeros((nv, 3))
    for k, (u, v) in enumerate(((b - a, c - a), (a - b, c - b), (a - c, b - c))):
        ang = np.arccos(np.clip(np.sum(u * v, 1) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), 1e-30), -1, 1))
        np.add.at(vert_n, tris[:, k], ang[:, None] * fn_u)
    vl = np.linalg.norm(vert_n, axis=1)
    vert_n = np.divide(vert_n, vl[:, None], out=vert_n, where=vl[:, None] > 1e-12)
    return fn_u, edge_n, vert_n, inv.reshape(-1, 3), edge_b, vert_b, closed


def _inside_closed(ta, tb, tc, point):
    """Confirm a suspected interior point by winding around it."""
    a, b, c = ta - point, tb - point, tc - point
    la, lb, lc = (np.linalg.norm(v, axis=1) for v in (a, b, c))
    angle = np.arctan2(np.einsum('ij,ij->i', a, np.cross(b, c)),
        la*lb*lc + np.einsum('ij,ij->i', a, b)*lc
        + np.einsum('ij,ij->i', b, c)*la + np.einsum('ij,ij->i', c, a)*lb).sum()
    return abs(angle) > np.pi


def check_body_penetration(body_vertices, body_triangles, cloth_positions):
    """Find cloth vertices strictly inside the body and the deepest penetration.

    Uses exact closest-point projection with angle-weighted pseudonormals,
    with a winding check before reporting inside a closed body. Folded slivers
    from remeshing cannot turn an exterior point into an inside finding.
    Points outside the body (even
    closer than cloth thickness) are not failures. For open body meshes, face
    normals are taken as outward and points whose nearest surface point lies on
    an open boundary edge or vertex are treated as outside so cloth past open
    necklines or cuffs is not falsely flagged.
    """
    b_verts, b_tris, c_pos = np.asarray(body_vertices, float), np.asarray(body_triangles, int), np.asarray(cloth_positions, float)
    if not len(b_verts) or not len(b_tris) or not len(c_pos):
        return Finding("body_penetration", "Inside body", "No vertices inside body", 0, np.empty(0, int), detail={"deepest": 0.0})

    fn_u, edge_n, vert_n, tri_edges, edge_b, vert_b, closed = _body_normals(b_verts, b_tris)
    ta, tb, tc = b_verts[b_tris[:, 0]], b_verts[b_tris[:, 1]], b_verts[b_tris[:, 2]]
    t_min, t_max = np.minimum(np.minimum(ta, tb), tc), np.maximum(np.maximum(ta, tb), tc)
    h = max(float(np.median(t_max - t_min)) * 2.0, float((t_max.max(0) - t_min.min(0)).max()) / 24.0, 1e-3)
    origin, cx, cy, cz, rep, large = _grid_entries(t_min, t_max, h)
    cells = {}
    for x, y, z, ti in zip(cx.tolist(), cy.tolist(), cz.tolist(), rep.tolist()):
        cells.setdefault((x, y, z), []).append(ti)
    cells = {k: np.array(v, dtype=int) for k, v in cells.items()}

    def nearest_in(p, idx):
        q, feat = measure.tri_closest_features(p, ta[idx], tb[idx], tc[idx])
        d2 = np.sum((q - p) ** 2, 1)
        k = int(np.argmin(d2))
        return float(np.sqrt(d2[k])), q[k], int(feat[k]), int(idx[k])

    cand_idx = np.flatnonzero(((c_pos >= t_min.min(0)) & (c_pos <= t_max.max(0))).all(1)) if closed else np.arange(len(c_pos))
    inside, deepest = [], 0.0
    for vi in cand_idx.tolist():
        p = c_pos[vi]
        gx, gy, gz = np.floor((p - origin) / h).astype(np.int64).tolist()
        buckets = [cells[(gx + dx, gy + dy, gz + dz)] for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
                   if (gx + dx, gy + dy, gz + dz) in cells]
        if len(large):
            buckets.append(large)
        cands = np.unique(np.concatenate(buckets)) if buckets else np.empty(0, int)
        dist = float("inf")
        if len(cands):
            dist, best_q, best_f, best_t = nearest_in(p, cands)
        if dist > h:
            r = float(np.sqrt(np.sum((b_verts - p) ** 2, 1).min())) + 1e-9
            hit = np.flatnonzero(((t_min <= p + r) & (t_max >= p - r)).all(1))
            if len(hit):
                dist, best_q, best_f, best_t = nearest_in(p, hit)
        if not np.isfinite(dist) or dist <= 1e-10:
            continue
        if best_f < 3:
            vid = int(b_tris[best_t, best_f])
            if not closed and vert_b[vid]:
                continue
            normal = vert_n[vid]
        elif best_f < 6:
            eid = int(tri_edges[best_t, best_f - 3])
            if not closed and edge_b[eid]:
                continue
            normal = edge_n[eid]
        else:
            normal = fn_u[best_t]
        negative = float(np.dot(p - best_q, normal)) < -1e-10
        if closed and (negative or np.linalg.norm(normal) < .5):
            # Folded remesh slivers can give a misleading nearest normal.
            # Confirm an inside finding against the whole closed body.
            is_inside = _inside_closed(ta, tb, tc, p)
        else:
            is_inside = negative
        if is_inside:
            inside.append(vi)
            deepest = max(deepest, dist)

    msg = f"{len(inside)} vertices inside body (deepest {cloth_scale.mm(deepest)} mm)" if inside else "No vertices inside body"
    return Finding("body_penetration", "Inside body", msg, len(inside), np.array(inside, int), detail={"deepest": deepest})


# --- Cloth self-intersections -------------------------------------------------


def _plane_interval(proj, dist):
    d = np.where(np.abs(dist) <= 1e-12, 0.0, dist)
    # Include vertices on the plane as well as edges crossing it. Choosing a
    # lone signed vertex fails when an edge, or only a tip, lies on the plane.
    lo = np.min(np.where(d == 0, proj, np.inf), axis=1)
    hi = np.max(np.where(d == 0, proj, -np.inf), axis=1)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        crosses = d[:, i] * d[:, j] < 0
        t = np.divide(d[:, i], d[:, i] - d[:, j], out=np.zeros(len(d)), where=crosses)
        at = proj[:, i] + t * (proj[:, j] - proj[:, i])
        lo = np.minimum(lo, np.where(crosses, at, np.inf))
        hi = np.maximum(hi, np.where(crosses, at, -np.inf))
    return lo, hi


def _pierces(a, b):
    """Test complete edges against a face, including its boundary."""
    normal = np.cross(b[:, 1] - b[:, 0], b[:, 2] - b[:, 0])
    length = np.linalg.norm(normal, axis=1)
    # The side test measures twice an area. Cap its roundoff allowance
    # relative to the face so it does not reach past a miniature seam.
    tolerance = np.minimum(1e-12, 1e-8 * length)
    normal = np.divide(normal, length[:, None], out=np.zeros_like(normal), where=length[:, None] > 0)
    hit = np.zeros(len(a), bool)
    for k in range(3):
        p, q = a[:, k], a[:, (k + 1) % 3]
        before = np.einsum('ij,ij->i', p - b[:, 0], normal)
        after = np.einsum('ij,ij->i', q - b[:, 0], normal)
        through = (before * after < 0) & (np.abs(before) >= 1e-10) & (np.abs(after) >= 1e-10)
        fraction = np.divide(before, before - after, out=np.zeros(len(a)), where=through)
        point = p + fraction[:, None] * (q - p)
        for j in range(3):
            through &= np.einsum('ij,ij->i', np.cross(b[:, (j + 1) % 3] - b[:, j], point - b[:, j]), normal) >= -tolerance
        hit |= through
    return hit


def _coplanar_overlap(a, b, normal):
    """Positive overlap area; touching at an edge or corner is allowed."""
    result = np.zeros(len(a), bool)
    # Most coplanar candidates are neighbours on the same flat cloth.
    possible = np.ones(len(a), bool)
    for p, q in ((a, b), (b, a)):
        n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        n = normal * np.sign(np.einsum('ij,ij->i', n, normal))[:, None]
        for k in range(3):
            side = np.einsum('kij,kj->ki', np.cross((p[:, (k + 1) % 3] - p[:, k])[:, None], q - p[:, k:k + 1]), n)
            possible &= side.max(axis=1) > 0
    for index in np.flatnonzero(possible):
        drop = int(np.argmax(np.abs(normal[index])))
        axes = [(drop + 1) % 3, (drop + 2) % 3]
        p = a[index][:, axes] - a[index, 0, axes]
        q = b[index][:, axes] - a[index, 0, axes]

        def side(u, v, w):
            return (v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0])

        orientation = 1 if side(*q) >= 0 else -1
        polygon = list(p)
        for k in range(3):
            if not polygon:
                break
            previous = polygon[-1]
            before = orientation * side(q[k], q[(k + 1) % 3], previous)
            clipped = []
            for point in polygon:
                after = orientation * side(q[k], q[(k + 1) % 3], point)
                if (before < 0) != (after < 0):
                    clipped.append(previous + before / (before - after) * (point - previous))
                if after >= 0:
                    clipped.append(point)
                previous, before = point, after
            polygon = clipped
        if polygon:
            poly = np.asarray(polygon)
            area = np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1])
            result[index] = abs(area) > 1e-16
    return result


def _triangles_intersect(pos, tris, idx_a, idx_b):
    """The start surface test: edge piercing or positive coplanar area.

    Use the solver's distance, side and area tolerances. Near contact alone
    is allowed. Sewing a corner does not excuse a crossing elsewhere.
    """
    if not len(idx_a):
        return np.zeros(0, bool)
    a, b = pos[tris[idx_a]], pos[tris[idx_b]]
    hit = _pierces(a, b) | _pierces(b, a)
    normal = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])
    length = np.linalg.norm(normal, axis=1)
    normal = np.divide(normal, length[:, None], out=np.zeros_like(normal), where=length[:, None] > 0)
    distance = np.einsum('kij,kj->ki', b - a[:, 0:1], normal)
    coplanar = (np.abs(distance).max(axis=1) <= 1e-11) & (length > 0) & ~hit
    ids = np.flatnonzero(coplanar)
    hit[ids] = _coplanar_overlap(a[ids], b[ids], normal[ids])
    # Two interior mesh edges can meet along the whole crossing line. No
    # single edge pierces then; check the cloth on both sides of those edges.
    other_normal = np.cross(b[:, 1] - b[:, 0], b[:, 2] - b[:, 0])
    other_length = np.linalg.norm(other_normal, axis=1)
    other_normal = np.divide(other_normal, other_length[:, None], out=np.zeros_like(other_normal),
                             where=other_length[:, None] > 0)
    reverse = np.einsum('kij,kj->ki', a - b[:, 0:1], other_normal)
    aligned = (~hit & (np.sum(np.abs(distance) <= 1e-12, axis=1) == 2)
               & (np.sum(np.abs(reverse) <= 1e-12, axis=1) == 2))
    shared = (tris[idx_a][:, :, None] == tris[idx_b][:, None, :]).any(axis=2).sum(axis=1)
    aligned &= shared < 2
    if aligned.any():
        neighbours = {}
        for tri in tris:
            for k in range(3):
                edge = tuple(sorted((int(tri[k]), int(tri[(k + 1) % 3]))))
                neighbours.setdefault(edge, []).append(int(tri[(k + 2) % 3]))
        for i in np.flatnonzero(aligned):
            through = True
            axis = np.cross(normal[i], other_normal[i])
            pa, pb = a[i] @ axis, b[i] @ axis
            ea, eb = pa[np.abs(reverse[i]) <= 1e-12], pb[np.abs(distance[i]) <= 1e-12]
            if min(ea.max(), eb.max()) <= max(ea.min(), eb.min()) + 1e-10:
                continue
            for face, distances, origin, n in ((tris[idx_a[i]], reverse[i], b[i, 0], other_normal[i]),
                                               (tris[idx_b[i]], distance[i], a[i, 0], normal[i])):
                edge = tuple(sorted(face[np.abs(distances) <= 1e-12].tolist()))
                signed = (pos[neighbours[edge]] - origin) @ n
                through &= bool((signed > 1e-10).any() and (signed < -1e-10).any())
            if through:
                hit[i] = True
    return hit


def _vertex_groups(n, seam_chains):
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for chain in seam_chains:
        a_arr, b_arr = (chain.a, chain.b) if hasattr(chain, "a") else chain
        for u, v in zip(np.asarray(a_arr, int).tolist(), np.asarray(b_arr, int).tolist()):
            ru, rv = find(u), find(v)
            if ru != rv:
                parent[rv] = ru
    return np.array([find(i) for i in range(n)], dtype=int)


def _crossing_pairs(positions, triangles, groups=None, moving=None):
    """Grid candidates, including large facets and nearly touching boxes."""
    pos, tris = np.asarray(positions, float), np.asarray(triangles, int)
    m = len(tris)
    if m < 2 or not len(pos):
        return np.empty((0, 2), int)
    pts = pos[tris]
    edges = np.roll(pts, -1, axis=1) - pts
    area = np.linalg.norm(np.cross(edges[:, 0], -edges[:, 2]), axis=1)
    perimeter = np.linalg.norm(edges, axis=2).sum(axis=1)
    # The edge/face side tolerance can reach just past a triangle's box.
    padding = np.maximum(1e-7, np.divide(2e-12 * perimeter, area,
                         out=np.zeros(len(area)), where=area > 0))[:, None]
    t_min, t_max = pts.min(1) - padding, pts.max(1) + padding
    ia, ib = _box_pairs(t_min, t_max, groups, moving)
    pairs = []
    for start in range(0, len(ia), 32768):
        a, b = ia[start:start + 32768], ib[start:start + 32768]
        hit = _triangles_intersect(pos, tris, a, b)
        pairs.append(np.column_stack([a[hit], b[hit]]))
    return np.concatenate(pairs) if pairs else np.empty((0, 2), int)


def _box_pairs(t_min, t_max, groups=None, moving=None):
    """Find candidate face pairs for a static mesh or for a proposed move."""
    m = len(t_min)
    spans = (t_max - t_min).max(axis=1)
    spacing = (max(float(np.median(spans[groups == group])) for group in np.unique(groups)
                   if (groups == group).any()) if groups is not None else float(np.median(spans)))
    _, cx, cy, cz, rep, large = _grid_entries(t_min, t_max, max(spacing * 1.5, 1e-4))
    pair_keys = []

    def add_filtered(ia, ib):
        if not len(ia):
            return
        if groups is not None:
            keep = groups[ia] != groups[ib]
            ia, ib = ia[keep], ib[keep]
        if moving is not None:
            keep = moving[ia] | moving[ib]
            ia, ib = ia[keep], ib[keep]
        ov = ((t_min[ia] <= t_max[ib] + 1e-9) & (t_min[ib] <= t_max[ia] + 1e-9)).all(1)
        ia, ib = ia[ov], ib[ov]
        if len(ia):
            pair_keys.append(np.minimum(ia, ib).astype(np.int64) * m + np.maximum(ia, ib))

    if len(rep) and groups is not None:
        coords = np.ascontiguousarray(np.column_stack([cx, cy, cz]))
        keys = coords.view('V24').ravel()
        left, right = groups[rep] == 0, groups[rep] == 1
        own_keys, own_tri = keys[left], rep[left]
        order = np.argsort(keys[right])
        other_keys, other_tri = keys[right][order], rep[right][order]
        first = np.searchsorted(other_keys, own_keys, side='left')
        counts = np.searchsorted(other_keys, own_keys, side='right') - first
        for start in range(0, len(own_tri), 8192):
            count, begin = counts[start:start + 8192], first[start:start + 8192]
            a = np.repeat(own_tri[start:start + 8192], count)
            offset = np.arange(len(a)) - np.repeat(np.cumsum(count) - count, count)
            b = other_tri[np.repeat(begin, count) + offset]
            add_filtered(a, b)
    elif len(rep):
        nx, ny, nz = int(cx.max()) + 2, int(cy.max()) + 2, int(cz.max()) + 2
        if nx * ny * nz < (1 << 62):
            keys = (cx * ny + cy) * nz + cz
            order = np.argsort(keys, kind="mergesort")
            s_tri, change = rep[order], np.flatnonzero(np.diff(keys[order], prepend=-1))
        else:
            order = np.lexsort((cz, cy, cx))
            s_tri, scx, scy, scz = rep[order], cx[order], cy[order], cz[order]
            change = np.flatnonzero(np.concatenate(([True], (scx[1:] != scx[:-1]) | (scy[1:] != scy[:-1]) | (scz[1:] != scz[:-1]))))
        counts = np.diff(np.append(change, len(s_tri)))
        rem = np.repeat(counts, counts) - 1 - (np.arange(len(s_tri)) - np.repeat(change, counts))
        active, d = np.flatnonzero(rem > 0), 1
        while len(active):
            add_filtered(s_tri[active], s_tri[active + d])
            d += 1
            active = active[rem[active] >= d]
    for ti in large.tolist():
        hit = np.flatnonzero(((t_min <= t_max[ti] + 1e-9) & (t_max >= t_min[ti] - 1e-9)).all(1))
        hit = hit[hit != ti]
        add_filtered(np.full(len(hit), ti, int), hit)

    if not pair_keys:
        return np.empty((2, 0), int)
    uniq = np.unique(np.concatenate(pair_keys))
    return (uniq // m).astype(int), (uniq % m).astype(int)


def touching_seams(vertices, chains):
    """IDs of the sewn runs that touch these faces, once per seam."""
    points = set(vertices)
    return list(dict.fromkeys(c.seam for c in chains if hasattr(c, 'seam')
                              and (not points.isdisjoint(c.a) or not points.isdisjoint(c.b))))


def check_cloth_crossings(positions, triangles, seam_chains=(), *, moving=None):
    """Find every cloth crossing, including crossings beside a sewn corner.

    `moving` can exclude pairs of fixed triangles, as the solver does.
    Named seam chains locate a crossing without exempting sewn corners.
    """
    tris = np.asarray(triangles, int)
    pairs = _crossing_pairs(positions, tris, moving=moving)
    faces = np.unique(pairs)
    vertices = np.unique(tris[faces])
    seams = touching_seams(vertices, seam_chains) if len(faces) else []
    return Finding("cloth_crossing", "Cloth crossings",
        f"{len(faces)} crossing cloth triangles ({len(pairs)} pairs)" if len(pairs) else "No crossing cloth triangles",
        len(faces), vertices, faces, detail={"pairs": len(pairs), "face_pairs": pairs, "seams": seams})


def check_surface_crossings(positions, triangles, other_positions, other_triangles, *, moving=None, other_moving=None):
    """Find cloth piercing another surface, even with every cloth point outside."""
    pos, tris = np.asarray(positions, float), np.asarray(triangles, int)
    other_pos, other_tris = np.asarray(other_positions, float), np.asarray(other_triangles, int)
    combined = np.concatenate([tris, other_tris + len(pos)])
    groups = np.r_[np.zeros(len(tris), int), np.ones(len(other_tris), int)]
    active = (None if moving is None and other_moving is None else np.r_[
        np.ones(len(tris), bool) if moving is None else moving,
        np.zeros(len(other_tris), bool) if other_moving is None else other_moving])
    pairs = _crossing_pairs(np.concatenate([pos, other_pos]), combined, groups, active)
    if len(pairs):
        pairs[:, 1] -= len(tris)
    faces = np.unique(pairs[:, 0])
    return Finding("body_crossing", "Body crossings",
        f"{len(faces)} cloth triangles cross the body" if len(faces) else "No cloth triangles cross the body",
        len(faces), np.unique(tris[faces]), faces, detail={"pairs": len(pairs), "face_pairs": pairs})


# --- Seam checks --------------------------------------------------------------


def check_open_seams(positions, chains, max_gap=MAX_SEAM_GAP, *, triangles=(), layers=()):
    """Find open sewing groups, using the same limit as simulation and export."""
    measure = SeamGaps(chains, triangles, layers)
    gaps = measure.measure(positions, max_gap)
    seams = measure.open_seams(gaps)
    widest = gaps.widest if seams else 0.0
    v_out = np.unique(measure.pairs[gaps.distances > max_gap])
    msg = f"{len(seams)} open seam{'s' if len(seams) != 1 else ''} (widest {cloth_scale.mm(widest)} mm)" if seams else CLOSED_MESSAGE
    return Finding("open_seam", "Open seams", msg, len(seams), v_out, detail={"max_gap": widest, "seams": seams})


def check_seam_lengths(garment, chains=(), max_ratio=MAX_LENGTH_RATIO, *, allow_gathers=False):
    """Compare flat lengths. Check Garment separates known rib gathers from errors."""
    from . import starter_jacket
    mismatches, gathers = [], []
    for seam in garment.seams:
        if seam.enabled:
            la, lb = sewing.side_length(garment, seam.a), sewing.side_length(garment, seam.b)
            if (rel := abs(la - lb) / max(min(la, lb), 1e-12)) > max_ratio:
                if allow_gathers and starter_jacket.is_band_gather(garment, seam, la, lb):
                    gathers.append(seam.id)
                else:
                    mismatches.append((seam.id, la, lb, rel))
    bad_ids = {m[0] for m in mismatches}
    verts = [np.concatenate([c.a, c.b]) for c in chains if c.seam in bad_ids]
    v_out = np.unique(np.concatenate(verts)) if verts else np.empty(0, int)
    if not mismatches:
        msg = "All seam lengths match within 5%" if not gathers else "Seam lengths match apart from rib gathers"
    else:
        worst = max(mismatches, key=lambda x: x[3])
        msg = f"{len(mismatches)} seam length mismatch{'es' if len(mismatches) != 1 else ''} ({worst[1] * 100:.1f} cm vs {worst[2] * 100:.1f} cm)"
    return Finding("seam_length", "Seam lengths", msg, len(mismatches), v_out,
                   detail={"seams": mismatches, "gathers": gathers})


def check_flipped_seams(positions, triangles, chains):
    """Find seams that join the front of one piece to the back of the other.

    Rule: every cloth triangle is wound counterclockwise seen from the front,
    so its 3D cross-product normal `N` points toward the front. Along each sewn
    edge pair `(a0 -> a1)` and `(b0 -> b1)`, let `T` be the edge tangent and
    `d` point from the edge to the opposite corner of the adjacent triangle.
    Unfolding the two triangles around the seam line so their cloth lies on
    opposite sides makes their front normals align iff `(T x d) . N` has
    opposite signs on the two sides. Equal signs mean front meets back,
    regardless of the 3D fold angle.
    """
    pos, tris = np.asarray(positions, float), np.asarray(triangles, int)
    if not len(tris) or not chains:
        return Finding("flipped_seam", "Inside-out seams", "No inside-out seams", 0, np.empty(0, int), detail={"seams": []})
    fn = np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]])
    fl = np.linalg.norm(fn, axis=1)
    fn = np.divide(fn, fl[:, None], out=np.zeros_like(fn), where=fl[:, None] > 1e-18)
    edge_inc = {}
    for ti, (v0, v1, v2) in enumerate(tris.tolist()):
        for u, v, opp in ((v0, v1, v2), (v1, v2, v0), (v2, v0, v1)):
            edge_inc.setdefault((u, v) if u < v else (v, u), []).append((ti, opp))
    score, seam_verts = {}, {}
    for chain in chains:
        a, b = np.asarray(chain.a, int), np.asarray(chain.b, int)
        for a0, a1, b0, b1 in zip(a[:-1].tolist(), a[1:].tolist(), b[:-1].tolist(), b[1:].tolist()):
            inc_a = edge_inc.get((a0, a1) if a0 < a1 else (a1, a0), ())
            inc_b = edge_inc.get((b0, b1) if b0 < b1 else (b1, b0), ())
            if len(inc_a) != 1 or len(inc_b) != 1:
                continue
            (ta, ca), (tb, cb) = inc_a[0], inc_b[0]
            sa = float(np.dot(np.cross(pos[a1] - pos[a0], pos[ca] - pos[a0]), fn[ta]))
            sb = float(np.dot(np.cross(pos[b1] - pos[b0], pos[cb] - pos[b0]), fn[tb]))
            if abs(sa) > 1e-12 and abs(sb) > 1e-12:
                w = float(np.linalg.norm(pos[a1] - pos[a0]))
                score[chain.seam] = score.get(chain.seam, 0.0) + (w if sa * sb > 0 else -w)
        seam_verts.setdefault(chain.seam, []).extend((a, b))
    flipped = sorted(sid for sid, sc in score.items() if sc > 0.0)
    verts = [arr for sid in flipped for arr in seam_verts[sid]]
    v_out = np.unique(np.concatenate(verts)) if verts else np.empty(0, int)
    msg = f"{len(flipped)} inside-out seam{'s' if len(flipped) != 1 else ''}" if flipped else "No inside-out seams"
    return Finding("flipped_seam", "Inside-out seams", msg, len(flipped), v_out, detail={"seams": flipped})


def run_all(garment, mesh, positions, body_vertices=None, body_triangles=None):
    """Run the garment checks, adding a body crossing row when needed."""
    from .layers import oriented_triangles
    from .sewing import sewn_runs
    chains = sewn_runs(garment, mesh)
    moving, layers = None, ()
    limit = MAX_SEAM_GAP
    if hasattr(mesh, 'vertex_piece'):
        limit *= cloth_scale.mesh_unit(mesh)
        active = np.array([garment.piece(pid).state != 'frozen' for pid in mesh.pieces])
        moving = active[mesh.vertex_piece[mesh.triangles[:, 0]]]
        layers = np.array([garment.piece(pid).layer for pid in mesh.pieces])[mesh.vertex_piece]
    pen = (check_body_penetration(body_vertices, body_triangles, positions)
           if body_vertices is not None and body_triangles is not None
           else Finding("body_penetration", "Inside body", "No body chosen", 0, np.empty(0, int),
                        detail={"deepest": 0.0}, skipped=True))
    crossing = (check_surface_crossings(positions, mesh.triangles, body_vertices, body_triangles, moving=moving)
                if body_vertices is not None and body_triangles is not None else None)
    surface = oriented_triangles(garment, mesh) if hasattr(mesh, 'vertex_piece') else mesh.triangles
    cloth = check_cloth_crossings(positions, mesh.triangles, chains, moving=moving)
    if cloth.detail['seams']:
        locations = sewing.seam_locations(garment, chains)
        cloth.message += " at " + ", ".join(locations[sid]['name'] for sid in cloth.detail['seams'])
        cloth.detail['edges'] = list(dict.fromkeys(e for s in cloth.detail['seams'] for e in locations[s]['edges']))
    return [
        pen,
        cloth,
        check_open_seams(positions, chains, limit, triangles=mesh.triangles, layers=layers),
        check_seam_lengths(garment, chains, allow_gathers=True),
        check_flipped_seams(positions, surface, chains),
    ] + ([crossing] if crossing is not None and crossing.count else [])
