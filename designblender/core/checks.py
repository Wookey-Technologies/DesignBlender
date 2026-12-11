# SPDX-License-Identifier: Apache-2.0
"""Garment geometry and sewing checks in 3D.

Each check returns a Finding with a plain message, an issue count and the
affected vertex (and triangle) indices to select. Must not import bpy.
"""

from dataclasses import dataclass, field

import numpy as np

from . import measure, sewing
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
    if closed and float(np.sum(np.einsum("ij,ij->i", a, np.cross(b, c)))) < 0.0:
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
        if not np.isfinite(dist) or dist <= 1e-6:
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
        negative = float(np.dot(p - best_q, normal)) < -1e-6
        if closed and (negative or np.linalg.norm(normal) < .5):
            # Folded remesh slivers can give a misleading nearest normal.
            # Confirm an inside finding against the whole closed body.
            a, b, c = ta - p, tb - p, tc - p
            la, lb, lc = (np.linalg.norm(v, axis=1) for v in (a, b, c))
            angle = np.arctan2(np.einsum('ij,ij->i', a, np.cross(b, c)),
                la*lb*lc + np.einsum('ij,ij->i', a, b)*lc
                + np.einsum('ij,ij->i', b, c)*la + np.einsum('ij,ij->i', c, a)*lb).sum()
            is_inside = abs(angle) > np.pi
        else:
            is_inside = negative
        if is_inside:
            inside.append(vi)
            deepest = max(deepest, dist)

    msg = f"{len(inside)} vertices inside body (deepest {deepest * 1000:.1f} mm)" if inside else "No vertices inside body"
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


def _coplanar_overlap(a, b, normal):
    out = np.zeros(len(a), dtype=bool)
    for k in range(len(a)):
        keep = [c for c in (0, 1, 2) if c != int(np.argmax(np.abs(normal[k])))]
        p, q = a[k][:, keep], b[k][:, keep]
        dp, dq = np.roll(p, -1, 0) - p, np.roll(q, -1, 0) - q
        den = dp[:, None, 0] * dq[None, :, 1] - dp[:, None, 1] * dq[None, :, 0]
        r, ok = q[None] - p[:, None], np.abs(den) > 1e-12
        s = np.divide(r[..., 0] * dq[None, :, 1] - r[..., 1] * dq[None, :, 0], den, out=np.full_like(den, -1.0), where=ok)
        t = np.divide(r[..., 0] * dp[:, None, 1] - r[..., 1] * dp[:, None, 0], den, out=np.full_like(den, -1.0), where=ok)
        if np.any((s > 1e-7) & (s < 1 - 1e-7) & (t > 1e-7) & (t < 1 - 1e-7)):
            out[k] = True
            continue
        for tri, pts in ((p, q), (q, p)):
            u, v = tri[1] - tri[0], tri[2] - tri[0]
            if abs(det := u[0] * v[1] - u[1] * v[0]) > 1e-15:
                # Identical triangles have no corner strictly inside the other.
                samples = np.vstack([pts, pts.mean(axis=0)])
                d = samples - tri[0]
                s2, t2 = (d[:, 0] * v[1] - d[:, 1] * v[0]) / det, (u[0] * d[:, 1] - u[1] * d[:, 0]) / det
                if ((s2 > 1e-7) & (t2 > 1e-7) & (s2 + t2 < 1 - 1e-7)).any():
                    out[k] = True
                    break
    return out


def _triangles_intersect(pos, tris, idx_a, idx_b):
    """Vectorized Moller triangle-triangle intersection test."""
    result = np.zeros(len(idx_a), dtype=bool)
    if not len(idx_a):
        return result
    a, b = pos[tris[idx_a]], pos[tris[idx_b]]
    n1, n2 = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), np.cross(b[:, 1] - b[:, 0], b[:, 2] - b[:, 0])
    l1, l2 = np.linalg.norm(n1, axis=1), np.linalg.norm(n2, axis=1)
    active = np.flatnonzero((l1 > 1e-18) & (l2 > 1e-18))
    if not len(active):
        return result
    a, b, n1, n2 = a[active], b[active], n1[active] / l1[active, None], n2[active] / l2[active, None]
    eps = 1e-7
    da = np.einsum("kij,kj->ki", a - b[:, 0:1, :], n2)
    db = np.einsum("kij,kj->ki", b - a[:, 0:1, :], n1)
    keep = ~((da > eps).all(1) | (da < -eps).all(1) | (db > eps).all(1) | (db < -eps).all(1))
    if not np.any(keep):
        return result
    active, a, b, n1, n2, da, db = active[keep], a[keep], b[keep], n1[keep], n2[keep], da[keep], db[keep]
    axis = np.cross(n1, n2)
    alen = np.linalg.norm(axis, axis=1)
    # Float32 cloth on a flat body face has slightly different normals on
    # neighboring triangles. Use plane distances as well as their angle.
    cop = (np.abs(da).max(1) <= eps) & (np.abs(db).max(1) <= eps)
    non_cop = (alen > 1e-8) & ~cop
    if np.any(non_cop):
        dd = axis[non_cop] / alen[non_cop, None]
        lo1, hi1 = _plane_interval(np.einsum("kij,kj->ki", a[non_cop], dd), da[non_cop])
        lo2, hi2 = _plane_interval(np.einsum("kij,kj->ki", b[non_cop], dd), db[non_cop])
        result[active[non_cop]] = np.minimum(hi1, hi2) > np.maximum(lo1, lo2) + eps
    cop |= ~non_cop & (np.abs(da).max(1) <= 1e-6)
    if np.any(cop):
        result[active[cop]] = _coplanar_overlap(a[cop], b[cop], n1[cop])
    return result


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


def check_cloth_crossings(positions, triangles, seam_chains=()):
    """Find cloth triangles that pass through other cloth triangles.

    Triangles that share a vertex or are sewn together at a vertex do not count.
    Uses a vectorized 3D grid broad phase so 30,000 triangles finish quickly.
    """
    pos, tris = np.asarray(positions, float), np.asarray(triangles, int)
    m = len(tris)
    if m < 2 or not len(pos):
        return Finding("cloth_crossing", "Cloth crossings", "No crossing cloth triangles", 0, np.empty(0, int), detail={"pairs": 0})
    seam_chains = list(seam_chains)
    interior = set()
    if any(not hasattr(c, 'gap') for c in seam_chains):
        edges = np.sort(np.concatenate((tris[:, :2], tris[:, 1:], tris[:, [2, 0]])), axis=1)
        unique, counts = np.unique(edges, axis=0, return_counts=True)
        interior = {tuple(edge) for edge in unique[counts == 2]}
    boundary_seams = []
    for chain in seam_chains:
        sides = (chain.a, chain.b) if hasattr(chain, 'a') else chain
        if not getattr(chain, 'gap', 0) and not any(tuple(sorted((a, b))) in interior
                for side in sides for a, b in zip(side, side[1:])):
            boundary_seams.append(chain)
    tri_groups = _vertex_groups(len(pos), boundary_seams)[tris]
    pts = pos[tris]
    t_min, t_max = pts.min(1), pts.max(1)
    _, cx, cy, cz, rep, large = _grid_entries(t_min, t_max, max(float(np.median(t_max - t_min)) * 1.5, 1e-4))
    pair_keys = []

    def add_filtered(ia, ib):
        if not len(ia):
            return
        ov = ((t_min[ia] <= t_max[ib] + 1e-9) & (t_min[ib] <= t_max[ia] + 1e-9)).all(1)
        ia, ib = ia[ov], ib[ov]
        if not len(ia):
            return
        adj = (tri_groups[ia][:, :, None] == tri_groups[ib][:, None, :]).any(axis=(1, 2))
        ia, ib = ia[~adj], ib[~adj]
        if len(ia):
            pair_keys.append(np.minimum(ia, ib).astype(np.int64) * m + np.maximum(ia, ib))

    if len(rep):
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
        return Finding("cloth_crossing", "Cloth crossings", "No crossing cloth triangles", 0, np.empty(0, int), detail={"pairs": 0})
    uniq = np.unique(np.concatenate(pair_keys))
    ia, ib = (uniq // m).astype(int), (uniq % m).astype(int)
    hit = _triangles_intersect(pos, tris, ia, ib)
    if not np.any(hit):
        return Finding("cloth_crossing", "Cloth crossings", "No crossing cloth triangles", 0, np.empty(0, int), detail={"pairs": 0})
    cross_tris, pairs = np.unique(np.concatenate([ia[hit], ib[hit]])), int(hit.sum())
    return Finding("cloth_crossing", "Cloth crossings", f"{len(cross_tris)} crossing cloth triangles ({pairs} pairs)",
                   len(cross_tris), np.unique(tris[cross_tris]), cross_tris, detail={"pairs": pairs})


# --- Seam checks --------------------------------------------------------------


def check_open_seams(positions, chains, max_gap=MAX_SEAM_GAP):
    """Find open sewing groups, using the same limit as simulation and export."""
    measure = SeamGaps(chains)
    gaps = measure.measure(positions, max_gap)
    seams = measure.open_seams(gaps)
    widest = gaps.widest if seams else 0.0
    v_out = np.unique(measure.pairs[gaps.distances > max_gap])
    msg = f"{len(seams)} open seam{'s' if len(seams) != 1 else ''} (widest {widest * 1000:.1f} mm)" if seams else CLOSED_MESSAGE
    return Finding("open_seam", "Open seams", msg, len(seams), v_out, detail={"max_gap": widest, "seams": seams})


def check_seam_lengths(garment, chains=(), max_ratio=MAX_LENGTH_RATIO):
    """Find enabled seams whose flat side lengths differ by more than `max_ratio` (`|a-b|/min(a,b)`)."""
    mismatches = []
    for seam in garment.seams:
        if seam.enabled:
            la, lb = sewing.side_length(garment, seam.a), sewing.side_length(garment, seam.b)
            if (rel := abs(la - lb) / max(min(la, lb), 1e-12)) > max_ratio:
                mismatches.append((seam.id, la, lb, rel))
    bad_ids = {m[0] for m in mismatches}
    verts = [np.concatenate([c.a, c.b]) for c in chains if c.seam in bad_ids]
    v_out = np.unique(np.concatenate(verts)) if verts else np.empty(0, int)
    if not mismatches:
        msg = "All seam lengths match within 5%"
    else:
        worst = max(mismatches, key=lambda x: x[3])
        msg = f"{len(mismatches)} seam length mismatch{'es' if len(mismatches) != 1 else ''} ({worst[1] * 100:.1f} cm vs {worst[2] * 100:.1f} cm)"
    return Finding("seam_length", "Seam lengths", msg, len(mismatches), v_out, detail={"seams": mismatches})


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
    """Run all five garment checks and return their Findings in display order."""
    from .sewing import sewn_runs
    chains = sewn_runs(garment, mesh)
    pen = (check_body_penetration(body_vertices, body_triangles, positions)
           if body_vertices is not None and body_triangles is not None
           else Finding("body_penetration", "Inside body", "No body chosen", 0, np.empty(0, int),
                        detail={"deepest": 0.0}, skipped=True))
    return [
        pen,
        check_cloth_crossings(positions, mesh.triangles, chains),
        check_open_seams(positions, chains),
        check_seam_lengths(garment, chains),
        check_flipped_seams(positions, mesh.triangles, chains),
    ]
