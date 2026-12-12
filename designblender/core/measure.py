# SPDX-License-Identifier: Apache-2.0
"""Body and garment measurements in 3D: girths, surface lengths, ease and stretch.

All inputs and outputs are in meters and radians. Must not import bpy.
"""

from dataclasses import dataclass
import heapq
import math

import numpy as np


class MeasureError(ValueError):
    """The measurement could not be taken. The message says why."""


@dataclass
class GirthResult:
    """Closed section around a body part on one cutting plane."""
    loop: np.ndarray        # (k, 3) surface section loop
    length: float           # surface perimeter, meters
    tape_length: float      # convex hull perimeter in the plane, meters
    tape_loop: np.ndarray   # (h, 3) convex hull loop in the plane


@dataclass
class LengthResult:
    """Straight and surface distance between two points on a mesh."""
    straight: float         # Euclidean distance, meters
    surface: float          # geodesic surface distance, meters
    path: np.ndarray        # (k, 3) polyline along the surface


@dataclass
class GarmentGirthResult:
    """Cloth girth and ease around the same body loop on one cutting plane."""
    body: GirthResult
    sections: list          # list of (k, 3) polylines around the body loop
    length: float           # total cloth section length, meters
    ease: float | None      # garment length minus body tape length, or None
    complete: bool          # False if the cloth section is open or absent


@dataclass
class StretchResult:
    """Principal stretches from flat rest shape to 3D cloth (1.0 = unstretched)."""
    triangle_stretches: np.ndarray  # (m, 2) largest and smallest stretch per triangle
    vertex_stretch: np.ndarray      # (n,) rest-area-weighted largest stretch per vertex


def tri_closest_features(point, a, b, c):
    """Closest points on triangles `(a, b, c)` to `point`, plus feature codes.

    Feature codes: 0,1,2 = vertex a,b,c; 3,4,5 = edge ab,ac,bc; 6 = interior.
    """
    ab, ac, ap, bp, cp = b - a, c - a, point - a, point - b, point - c
    d1, d2 = np.sum(ab * ap, 1), np.sum(ac * ap, 1)
    d3, d4 = np.sum(ab * bp, 1), np.sum(ac * bp, 1)
    d5, d6 = np.sum(ab * cp, 1), np.sum(ac * cp, 1)
    vc, vb, va = d1 * d4 - d3 * d2, d5 * d2 - d1 * d6, d3 * d6 - d5 * d4
    den = va + vb + vc
    q = (a + np.divide(vb, den, out=np.zeros_like(den), where=np.abs(den) > 1e-30)[:, None] * ab
         + np.divide(vc, den, out=np.zeros_like(den), where=np.abs(den) > 1e-30)[:, None] * ac)
    feat = np.full(len(a), 6, dtype=np.int8)
    for m, code, pts in (((d1 <= 0) & (d2 <= 0), 0, a), ((d3 >= 0) & (d4 <= d3), 1, b), ((d6 >= 0) & (d5 <= d6), 2, c)):
        q[m], feat[m] = pts[m], code
    for m, code, base, edge, num, de in (
        ((vc <= 0) & (d1 >= 0) & (d3 <= 0), 3, a, ab, d1, d1 - d3),
        ((vb <= 0) & (d2 >= 0) & (d6 <= 0), 4, a, ac, d2, d2 - d6),
        ((va <= 0) & (d4 >= d3) & (d5 >= d6), 5, b, c - b, d4 - d3, (d4 - d3) + (d5 - d6)),
    ):
        if np.any(m):
            s = np.divide(num[m], de[m], out=np.zeros(m.sum()), where=de[m] != 0)
            q[m], feat[m] = base[m] + s[:, None] * edge[m], code
    return q, feat


def nearest_triangle(point, corners):
    """Nearest face index, surface point and barycentric weights on triangle corners."""
    feet, _ = tri_closest_features(point, *corners.transpose(1, 0, 2))
    face = int(np.argmin(np.linalg.norm(feet - point, axis=1)))
    tri = corners[face]
    uv = np.linalg.lstsq((tri[1:] - tri[0]).T, feet[face] - tri[0], rcond=None)[0]
    return face, feet[face], np.r_[1 - uv.sum(), uv]


def _plane_basis(normal):
    n = np.asarray(normal, dtype=float)
    norm = float(np.linalg.norm(n))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise MeasureError("Plane normal must not be zero")
    n /= norm
    ref = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = ref - np.dot(ref, n) * n
    e1 /= np.linalg.norm(e1)
    return n, e1, np.cross(n, e1)


def _clean_poly(pts, closed):
    arr = np.asarray(pts, dtype=float)
    if len(arr) < 2:
        return arr
    keep = np.ones(len(arr), dtype=bool)
    keep[1:] = np.linalg.norm(arr[1:] - arr[:-1], axis=1) > 1e-9
    arr = arr[keep]
    return arr[:-1] if closed and len(arr) > 1 and np.linalg.norm(arr[-1] - arr[0]) <= 1e-9 else arr


def _poly_len(pts, closed):
    if len(pts) < 2:
        return 0.0
    return float(np.linalg.norm((np.roll(pts, -1, 0) - pts) if closed else (pts[1:] - pts[:-1]), axis=1).sum())


def _stitch_chains(chains, tol):
    closed_out = [c for c, cl in chains if cl]
    opens = [c.copy() for c, cl in chains if not cl and len(c) >= 2]
    while opens:
        best = None
        for i, a in enumerate(opens):
            if len(a) >= 3 and (d := float(np.linalg.norm(a[0] - a[-1]))) <= tol and (best is None or d < best[0]):
                best = (d, i, 0, i, 1)
            for j in range(i + 1, len(opens)):
                b = opens[j]
                for ei, pa in ((0, a[0]), (1, a[-1])):
                    for ej, pb in ((0, b[0]), (1, b[-1])):
                        if (d := float(np.linalg.norm(pa - pb))) <= tol and (best is None or d < best[0]):
                            best = (d, i, ei, j, ej)
        if best is None:
            break
        _, i, ei, j, ej = best
        if i == j:
            closed_out.append(_clean_poly(opens.pop(i), True))
            continue
        a, b = (opens[i][::-1] if ei == 0 else opens[i]), (opens[j][::-1] if ej == 1 else opens[j])
        opens[i] = _clean_poly(np.vstack([a, b[1:] if np.linalg.norm(a[-1] - b[0]) <= 1e-9 else b]), False)
        opens.pop(j)
    return [(c, True) for c in closed_out] + [(c, False) for c in opens]


def _slice_chains(vertices, triangles, origin, normal, stitch_tol=1e-5):
    """Cut a triangle mesh with a plane, nudging on-plane vertices off cleanly."""
    verts, tris = np.asarray(vertices, float), np.asarray(triangles, int)
    if not len(verts) or not len(tris):
        return []
    d = (verts - np.asarray(origin, float)) @ normal
    eps, mask = 1e-9 * max(float(np.ptp(verts)), 1.0), None
    for sign in (1.0, -1.0):
        c = np.where(np.abs(d) <= eps, sign * eps, d)
        above = c[tris] > 0.0
        m = (above.sum(1) == 1) | (above.sum(1) == 2)
        if np.any(m):
            mask = m
            break
    if mask is None:
        return []
    tri, ab = tris[mask], above[mask]
    lone = np.where((ab.sum(1) == 1)[:, None], ab, ~ab).argmax(1)
    ar = np.arange(len(tri))
    i0, i1, i2 = tri[ar, lone], tri[ar, (lone + 1) % 3], tri[ar, (lone + 2) % 3]
    c0 = c[i0]
    p1 = verts[i0] + (c0 / (c0 - c[i1]))[:, None] * (verts[i1] - verts[i0])
    p2 = verts[i0] + (c0 / (c0 - c[i2]))[:, None] * (verts[i2] - verts[i0])
    nv = len(verts)
    e1 = np.minimum(i0, i1).astype(np.int64) * nv + np.maximum(i0, i1)
    e2 = np.minimum(i0, i2).astype(np.int64) * nv + np.maximum(i0, i2)
    segs, adj = list(zip(e1.tolist(), e2.tolist(), p1, p2)), {}
    for idx, (a, b, _, _) in enumerate(segs):
        adj.setdefault(a, []).append(idx)
        adj.setdefault(b, []).append(idx)
    used = [False] * len(segs)

    def walk(s, end):
        a, b, pa, pb = segs[s]
        head, cur, pts = (a, b, [pa, pb]) if end == 0 else (b, a, [pb, pa])
        used[s] = True
        while (nxt := next((k for k in adj[cur] if not used[k]), None)) is not None:
            used[nxt] = True
            na, nb, npa, npb = segs[nxt]
            cur, pt = (nb, npb) if na == cur else (na, npa)
            if cur == head:
                return pts, True
            pts.append(pt)
        return pts, cur == head

    raw = []
    for key, inc in adj.items():
        if len(inc) == 1 and not used[inc[0]]:
            pts, cl = walk(inc[0], 0 if segs[inc[0]][0] == key else 1)
            raw.append((_clean_poly(pts, cl), cl))
    for s in range(len(segs)):
        if not used[s]:
            pts, cl = walk(s, 0)
            raw.append((_clean_poly(pts, cl), cl))
    return _stitch_chains([(p, cl) for p, cl in raw if len(p) >= (3 if cl else 2)], stitch_tol)


def _hull_2d(pts):
    order = sorted(range(len(pts)), key=lambda i: (float(pts[i, 0]), float(pts[i, 1])))
    uniq = [order[0]]
    for i in order[1:]:
        if np.hypot(*(pts[i] - pts[uniq[-1]])) > 1e-12:
            uniq.append(i)
    if len(uniq) <= 2:
        return uniq
    cross = lambda o, a, b: ((pts[a, 0] - pts[o, 0]) * (pts[b, 1] - pts[o, 1])
                             - (pts[a, 1] - pts[o, 1]) * (pts[b, 0] - pts[o, 0]))
    chains = [[], []]
    for seq, ch in ((uniq, chains[0]), (reversed(uniq), chains[1])):
        for i in seq:
            while len(ch) >= 2 and cross(ch[-2], ch[-1], i) <= 1e-15:
                ch.pop()
            ch.append(i)
    return chains[0][:-1] + chains[1][:-1]


def _dist_to_poly(points, poly, closed):
    a, b = (poly, np.roll(poly, -1, 0)) if closed else (poly[:-1], poly[1:])
    ab = b - a
    t = np.clip(np.sum((points[:, None] - a[None]) * ab[None], 2) / np.maximum(np.sum(ab * ab, 1)[None], 1e-30), 0, 1)
    return np.linalg.norm(points[:, None] - (a[None] + t[:, :, None] * ab[None]), axis=2).min(1)


def _point_in_poly(pt, poly):
    x, y = float(pt[0]), float(pt[1])
    x0, y0 = poly[:, 0], poly[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    sp = (y >= y0) != (y >= y1)
    return bool(np.sum(x < x0[sp] + (y - y0[sp]) * (x1[sp] - x0[sp]) / (y1[sp] - y0[sp])) % 2)


def _body_loops(vertices, triangles, origin, normal):
    loops = [p for p, cl in _slice_chains(vertices, triangles, origin, normal, 1e-5)
             if cl and len(p) >= 3 and _poly_len(p, True) > 1e-6]
    if not loops:
        raise MeasureError("No closed loop found on the body at this plane")
    return loops


def _girth_from_loop(loop, origin, e1, e2):
    rel = loop - origin
    tape = loop[_hull_2d(np.column_stack([rel @ e1, rel @ e2]))]
    return GirthResult(loop, _poly_len(loop, True), _poly_len(tape, True), tape)


def body_girth(vertices, triangles, plane_point, plane_normal, seed):
    """Closed body section loop nearest `seed`, its length and convex-hull tape length."""
    origin, seed = np.asarray(plane_point, float), np.asarray(seed, float)
    normal, e1, e2 = _plane_basis(plane_normal)
    loops = _body_loops(vertices, triangles, origin, normal)
    best = min(loops, key=lambda lp: float(_dist_to_poly(seed[None], lp, True)[0]))
    return _girth_from_loop(best, origin, e1, e2)


def garment_girth(body_vertices, body_triangles, cloth_positions, cloth_triangles,
                  plane_point, plane_normal, seed, join_tolerance=0.005):
    """Cloth girth and ease around the body loop nearest `seed`.

    Joins cloth section ends within `join_tolerance` across sewn seams, ignores
    sections belonging to other body loops (such as sleeves), and sets
    `complete=False` if the section has an opening or is absent.
    """
    origin, seed = np.asarray(plane_point, float), np.asarray(seed, float)
    normal, e1, e2 = _plane_basis(plane_normal)
    loops = _body_loops(body_vertices, body_triangles, origin, normal)
    target = min(range(len(loops)), key=lambda i: float(_dist_to_poly(seed[None], loops[i], True)[0]))
    body_res = _girth_from_loop(loops[target], origin, e1, e2)
    to_2d = lambda pts: np.column_stack([(pts - origin) @ e1, (pts - origin) @ e2])
    body_2d = [to_2d(lp) for lp in loops]
    centers = [lp.mean(0) for lp in body_2d]

    selected = []
    for pts, cl in _slice_chains(cloth_positions, cloth_triangles, origin, normal, join_tolerance):
        if len(pts) < 2 or _poly_len(pts, cl) <= 1e-6:
            continue
        c2d = to_2d(pts)
        if cl and _point_in_poly(centers[target], c2d):
            selected.append((pts, True))
        elif not (cl and any(_point_in_poly(centers[k], c2d) for k in range(len(loops)) if k != target)):
            cur, nxt = (c2d, np.roll(c2d, -1, 0)) if cl else (c2d[:-1], c2d[1:])
            lens = np.linalg.norm(nxt - cur, axis=1)
            near = np.column_stack([_dist_to_poly(0.5 * (cur + nxt), b2d, True) for b2d in body_2d]).argmin(1)
            if lens[near == target].sum() > 0.5 * lens.sum():
                selected.append((pts, cl))
    if not selected:
        return GarmentGirthResult(body_res, [], 0.0, None, False)
    total = sum(_poly_len(p, cl) for p, cl in selected)
    return GarmentGirthResult(body_res, [p for p, _ in selected], total,
                              total - body_res.tape_length, all(cl for _, cl in selected))


# --- Body length (geodesic surface distance) ----------------------------------


def _vec_angle(u, v):
    lu, lv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    return 0.0 if lu <= 1e-15 or lv <= 1e-15 else math.acos(max(-1.0, min(1.0, float(np.dot(u, v)) / (lu * lv))))


def _unfold_fan(v, p0, t0, p1, t1, verts, tris, edge_tris):
    ov = verts[v]
    r0, r1 = float(np.linalg.norm(p0 - ov)), float(np.linalg.norm(p1 - ov))
    if r0 <= 1e-12 or r1 <= 1e-12:
        return None
    best = None
    for spoke in (int(x) for x in tris[t0] if x != v):
        spokes, angles, ct, cw = [spoke], [_vec_angle(p0 - ov, verts[spoke] - ov)], t0, spoke
        for _ in range(64):
            inc = edge_tris.get((min(v, cw), max(v, cw)), ())
            if len(inc) != 2:
                break
            nt = inc[1] if inc[0] == ct else inc[0]
            if nt == t1:
                tot = angles[-1] + _vec_angle(verts[cw] - ov, p1 - ov)
                if tot < math.pi - 1e-5 and (best is None or tot < best[0]):
                    best = (tot, spokes, angles)
                break
            nw = next(int(x) for x in tris[nt] if x != v and x != cw)
            angles.append(angles[-1] + _vec_angle(verts[cw] - ov, verts[nw] - ov))
            spokes.append(nw)
            ct, cw = nt, nw
    if best is None:
        return None
    tot, spokes, angles = best
    lens = [float(np.linalg.norm(verts[w] - ov)) for w in spokes]
    hull = [(r0, 0.0, -1)]
    for item in [*((L * math.cos(a), L * math.sin(a), i) for i, (L, a) in enumerate(zip(lens, angles))),
                 (r1 * math.cos(tot), r1 * math.sin(tot), len(spokes))]:
        while len(hull) >= 2 and (hull[-1][0] - hull[-2][0]) * (item[1] - hull[-2][1]) - (
                hull[-1][1] - hull[-2][1]) * (item[0] - hull[-2][0]) >= -1e-12:
            hull.pop()
        hull.append(item)
    out = []
    for (x0, y0, i0), (x1, y1, i1) in zip(hull, hull[1:]):
        for m in range(i0 + 1, i1):
            dx, dy = math.cos(angles[m]), math.sin(angles[m])
            if abs(den := (x0 - x1) * dy - (y0 - y1) * dx) <= 1e-15:
                return None
            s, w = (x0 * y1 - y0 * x1) / (den * max(lens[m], 1e-15)), spokes[m]
            out.append(("v", v) if s <= 1e-6 else ("v", w) if s >= 1 - 1e-6
                       else (("e", v, w, s) if v < w else ("e", w, v, 1 - s)))
        if i1 < len(spokes):
            out.append(("v", spokes[i1]))
    return out


def body_length(vertices, triangles, start, end):
    """Straight and geodesic surface distance between two points on a mesh.

    Starts from an A* edge path, then straightens it across triangles by
    unfolding shared edges and vertex fans until converged. This finds the
    exact polyhedral geodesic on developable surfaces such as a cylinder,
    accurate to mesh faceting (~0.2% on a 32-sided cylinder vs 5-15% for an
    edge-only shortest path).
    """
    verts, tris = np.asarray(vertices, float), np.asarray(triangles, int)
    if not len(verts) or not len(tris):
        raise MeasureError("Mesh has no triangles")
    ta, tb, tc = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    q_s, _ = tri_closest_features(np.asarray(start, float), ta, tb, tc)
    t_s = int(np.argmin(np.sum((q_s - start) ** 2, 1)))
    p_s = q_s[t_s]
    q_e, _ = tri_closest_features(np.asarray(end, float), ta, tb, tc)
    t_e = int(np.argmin(np.sum((q_e - end) ** 2, 1)))
    p_e = q_e[t_e]
    straight = float(np.linalg.norm(p_e - p_s))
    if straight <= 1e-12 or t_s == t_e:
        return LengthResult(straight, straight, np.array([p_s, p_e]))

    edge_tris, vert_tris, adj = {}, [set() for _ in range(len(verts))], [{} for _ in range(len(verts))]
    for ti, (a, b, c) in enumerate(tris.tolist()):
        vert_tris[a].add(ti); vert_tris[b].add(ti); vert_tris[c].add(ti)
        for u, w in ((a, b), (b, c), (c, a)):
            edge_tris.setdefault((u, w) if u < w else (w, u), []).append(ti)
            if w not in adj[u]:
                adj[u][w] = adj[w][u] = float(np.linalg.norm(verts[u] - verts[w]))

    goals, g_score, parent, heap = set(tris[t_e].tolist()), {}, {}, []
    for v in tris[t_s].tolist():
        g_score[v], parent[v] = float(np.linalg.norm(verts[v] - p_s)), -1
        heapq.heappush(heap, (g_score[v] + float(np.linalg.norm(verts[v] - p_e)), v))
    best_g, goal_v = float("inf"), None
    while heap:
        f, u = heapq.heappop(heap)
        if f >= best_g:
            break
        gu = g_score[u]
        if u in goals and (cand := gu + float(np.linalg.norm(p_e - verts[u]))) < best_g:
            best_g, goal_v = cand, u
        for w, elen in adj[u].items():
            if (cand := gu + elen) < g_score.get(w, float("inf")):
                g_score[w], parent[w] = cand, u
                heapq.heappush(heap, (cand + float(np.linalg.norm(verts[w] - p_e)), w))
    if goal_v is None:
        raise MeasureError("The two points are not on the same connected surface")

    v_path = []
    while goal_v != -1:
        v_path.append(goal_v)
        goal_v = parent[goal_v]
    nodes = [("p", p_s, t_s), *(("v", v) for v in reversed(v_path)), ("p", p_e, t_e)]
    pos_of = lambda n: n[1] if n[0] == "p" else verts[n[1]] if n[0] == "v" else (1 - n[3]) * verts[n[1]] + n[3] * verts[n[2]]
    tris_of = lambda n: {n[2]} if n[0] == "p" else vert_tris[n[1]] if n[0] == "v" else set(edge_tris[(n[1], n[2])])

    prev_len = float("inf")
    for _ in range(40):
        i = 1
        while i < len(nodes) - 1:
            if tris_of(nodes[i - 1]) & tris_of(nodes[i + 1]):
                nodes.pop(i)
                continue
            node, p0, p1 = nodes[i], pos_of(nodes[i - 1]), pos_of(nodes[i + 1])
            if node[0] == "e":
                u, w = node[1], node[2]
                if len(edge_tris[(u, w)]) == 2 and (L := float(np.linalg.norm(verts[w] - verts[u]))) > 1e-12:
                    ex = (verts[w] - verts[u]) / L
                    v1, v2 = p0 - verts[u], p1 - verts[u]
                    x1, x2 = float(np.dot(v1, ex)), float(np.dot(v2, ex))
                    y1, y2 = float(np.linalg.norm(v1 - x1 * ex)), float(np.linalg.norm(v2 - x2 * ex))
                    if y1 + y2 > 1e-12:
                        s = (x1 * y2 + x2 * y1) / ((y1 + y2) * L)
                        nodes[i] = ("v", u) if s <= 1e-6 else ("v", w) if s >= 1 - 1e-6 else ("e", u, w, s)
            else:
                v = node[1]
                tp, tn = next(iter(tris_of(nodes[i - 1]) & vert_tris[v]), None), next(iter(tris_of(nodes[i + 1]) & vert_tris[v]), None)
                rep = _unfold_fan(v, p0, tp, p1, tn, verts, tris, edge_tris) if tp is not None and tn is not None else None
                if rep:
                    pts_r = [p0, *(pos_of(n) for n in rep), p1]
                    if sum(float(np.linalg.norm(b - a)) for a, b in zip(pts_r, pts_r[1:])) < (
                            float(np.linalg.norm(p0 - verts[v]) + np.linalg.norm(verts[v] - p1)) - 1e-10):
                        nodes[i:i + 1] = rep
                        i += len(rep)
                        continue
            i += 1
        pts = _clean_poly([pos_of(n) for n in nodes], False)
        cur_len = _poly_len(pts, False)
        if prev_len - cur_len <= 1e-7 * max(cur_len, 1.0):
            return LengthResult(straight, cur_len, pts)
        prev_len = cur_len
    pts = _clean_poly([pos_of(n) for n in nodes], False)
    return LengthResult(straight, _poly_len(pts, False), pts)


def stretch_map(rest, triangles, positions):
    """Principal stretches per triangle and area-weighted largest stretch per vertex."""
    rest, tris, pos = np.asarray(rest, float), np.asarray(triangles, int), np.asarray(positions, float)
    n, m = len(rest), len(tris)
    if not m:
        return StretchResult(np.empty((0, 2)), np.ones(n))
    u0, u1 = rest[tris[:, 1]] - rest[tris[:, 0]], rest[tris[:, 2]] - rest[tris[:, 0]]
    det = u0[:, 0] * u1[:, 1] - u0[:, 1] * u1[:, 0]
    area = 0.5 * np.abs(det)
    valid = area > 1e-18
    inv = np.divide(1.0, det, out=np.zeros_like(det), where=valid)[:, None]
    e0, e1 = pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]]
    f0, f1 = (u1[:, 1:2] * e0 - u0[:, 1:2] * e1) * inv, (-u1[:, 0:1] * e0 + u0[:, 0:1] * e1) * inv
    c00, c01, c11 = np.sum(f0 * f0, 1), np.sum(f0 * f1, 1), np.sum(f1 * f1, 1)
    tr, disc = c00 + c11, np.sqrt(np.maximum((c00 - c11) ** 2 + 4 * c01 * c01, 0.0))
    lam1 = np.where(valid, np.sqrt(np.maximum(0.5 * (tr + disc), 0.0)), 1.0)
    lam2 = np.where(valid, np.sqrt(np.maximum(0.5 * (tr - disc), 0.0)), 1.0)
    w_sum, s_sum, w = np.zeros(n), np.zeros(n), np.where(valid, area, 0.0)
    for k in range(3):
        np.add.at(w_sum, tris[:, k], w)
        np.add.at(s_sum, tris[:, k], w * lam1)
    return StretchResult(np.column_stack([lam1, lam2]),
                         np.divide(s_sum, w_sum, out=np.ones(n), where=w_sum > 0.0))
