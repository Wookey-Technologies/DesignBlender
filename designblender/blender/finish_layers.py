# SPDX-License-Identifier: Apache-2.0
"""Clearance between sheets of a finished garment."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from mathutils.bvhtree import BVHTree

from ..core import checks, finish, simplify, surface_pattern
from . import finish_edits, finished_mesh

GAME_SHEETS = 'designblender_game_sheets'


def pieces(mesh, data):
    """Original piece of each evaluated triangle, including backs and rims."""
    attribute, ids = finish_edits.piece_map(mesh, data)
    if not ids or not attribute or attribute.domain != 'FACE' or not len(attribute.data):
        return None, ()
    own = np.empty(len(attribute.data), np.int32)
    attribute.data.foreach_get('value', own)
    if (own < 0).any() or (own >= len(ids)).any():
        return None, ()
    polygon = np.empty(len(mesh.loop_triangles), np.int32)
    mesh.loop_triangles.foreach_get('polygon_index', polygon)
    return own[polygon], tuple(ids)


@dataclass
class Sheets:
    group: np.ndarray  # piece -> sheet
    level: np.ndarray
    turned: np.ndarray
    sheet: np.ndarray  # triangle -> sheet
    weights: np.ndarray  # fabric thickness relative to the thickest cloth


def sheets(obj, faces, piece_map=None):
    """Ordinary welded panels form one sheet. A lining turns back at the weld."""
    own, ids = piece_map or pieces(obj.data, obj.data)
    text = obj.get(finished_mesh._DOCUMENT)
    if len(ids) < 2 or not text:
        return
    level, turned = finished_mesh.layer_info(text, ids)
    vertex = faces.ravel()
    owner = np.repeat(own, 3)
    order = np.argsort(vertex, kind='stable')
    a, b = order[:-1], order[1:]
    same = (vertex[a] == vertex[b]) & (owner[a] != owner[b])
    u, v = owner[a[same]], owner[b[same]]
    join = (level[u] == level[v]) & (turned[u] == turned[v])
    group = checks._vertex_groups(len(ids), [(u[join], v[join])])
    if len(np.unique(group[own])) > 1:
        weights = np.asarray(obj.data.get(finished_mesh._WEIGHTS, ()), float)
        return Sheets(group, level, turned, group[own], weights)


def _tree(points, triangles):
    if len(triangles) < len(points) // 2:
        used, local = np.unique(triangles, return_inverse=True)
        points, triangles = points[used], local.reshape(-1, 3)
    return BVHTree.FromPolygons(points.tolist(), triangles.tolist(), all_triangles=True)


def _near(points, triangles, faces, low, high):
    # A pocket usually covers only a small part of the garment.
    outside = (points < low).astype(np.int8) - (points > high)
    a, b, c = triangles[faces].T
    return faces[(np.abs(outside[a] + outside[b] + outside[c]) < 3).all(1)]


def _buried(points, triangles, inner, outer):
    # With no surface crossing, one point tests the entire enclosed patch.
    # Use the full shell here, including faces outside the patch's bounds.
    point = points[triangles[inner[0]]].mean(0)
    if checks._inside_closed(*points[triangles[outer]].transpose(1, 0, 2), point):
        # Look at the shell itself. Thickness may have been applied, or
        # only the animation probe may have its modifiers enabled.
        if (simplify.edges(triangles[outer])[2] != 2).any():
            return
        tree = _tree(points, triangles[outer])
        centers = points[triangles[inner]].mean(1)
        return outer[[tree.find_nearest(p)[2] for p in centers]]


def _flat(points, triangles):
    """A flat patch can coincide with a panel in any orientation."""
    a, b, c = points[triangles[0]]
    normal = np.cross(b - a, c - a)
    offset = points[triangles] - a
    tolerance = 8 * np.finfo(np.float32).eps * np.abs(offset).max()
    return np.abs(offset @ normal).max() <= tolerance * np.linalg.norm(normal)


def _pairs(points, triangles, a, b, exhaustive):
    if exhaustive or _flat(points, triangles[a if len(a) < len(b) else b]):
        # Blender's tree can miss coplanar overlaps. Use the full cloth
        # test for Check Garment and for flat patches.
        both = np.r_[a, b]
        groups = np.arange(len(both)) >= len(a)
        pairs = checks._crossing_pairs(points, triangles[both], groups)
        return both[pairs[:, 0]], both[pairs[:, 1]]
    first, second = _tree(points, triangles[a]), _tree(points, triangles[b])
    pairs = np.asarray(first.overlap(second), int).reshape(-1, 2)
    x, y = a[pairs[:, 0]], b[pairs[:, 1]]
    hit = checks._triangles_intersect(points, triangles, x, y)
    return x[hit], y[hit]


def crossings(points, triangles, sheet, *, check=False):
    """Yield the triangles that cross another sheet, allowing shared seams."""
    parts = {}
    for i in np.unique(sheet[sheet >= 0]):  # negative IDs are solid game details
        faces = np.flatnonzero(sheet == i)
        used = np.zeros(len(points), bool)
        used[triangles[faces]] = True
        p = points[used]
        parts[i] = faces, p.min(0), p.max(0)
    for i, j in combinations(parts, 2):
        a, low, high = parts[i]
        b, lo, hi = parts[j]
        if (high < lo).any() or (hi < low).any():
            continue
        if len(a) > 2 * len(b):
            a = _near(points, triangles, a, lo, hi)
        if len(b) > 2 * len(a):
            b = _near(points, triangles, b, low, high)
        if len(a) and len(b):
            x, y = _pairs(points, triangles, a, b, check or (high == lo).any() or (hi == low).any())
            if len(x):
                yield i, j, x, y
                continue
        if (low > lo).all() and (high < hi).all():
            inner, outer = i, j
        elif (lo > low).all() and (hi < high).all():
            inner, outer = j, i
        else:
            continue
        buried = _buried(points, triangles, parts[inner][0], parts[outer][0])
        if buried is not None:
            yield inner, outer, parts[inner][0], buried


def _outside(source, faces, normals, first, second):
    """Choose the draped side even for a numbered flap folded back on itself."""
    tree = _tree(source, faces[second])
    vertices = np.setdiff1d(faces[first], faces[second])
    if not len(vertices):
        return True
    nearest = np.array([tree.find_nearest(p)[0] for p in source[vertices]])
    gap = np.einsum('ij,ij->i', source[vertices] - nearest, normals[vertices])
    return np.median(gap) >= 0


def _body_limits(body, source, normals, thickness, limits, vertices):
    """Leave room for the shell when moving toward a nearby body."""
    for v in vertices:
        half = thickness[v] * .51
        point, _, _, gap = body.find_nearest(source[v], limits[v] + half)
        if point is not None and (source[v] - point) @ normals[v] < 0:
            limits[v] = min(limits[v], max(0, gap - half))


def _controls(position, base, surface, hit):
    """Control triangles nearest the affected part of one sheet."""
    p, t, _ = surface
    tree = _tree(position, base)
    centers = p[t[np.unique(hit)]].mean(1)
    return base[[tree.find_nearest(c)[2] for c in centers]]


def _body_hits(surface, body):
    p, t, _ = surface
    return {i for i, _ in _tree(p, t).overlap(body)}


def clear(source, faces, evaluate, thickness, layout, body=None):
    """Keep the body clearance even when a fold dips between control points."""
    if layout is None:
        return source
    initial = evaluate(source)
    if initial[2] is None:
        return source
    if len(layout.weights) == len(source):
        local = thickness * layout.weights
    else:
        local = np.full(len(source), thickness)
    fixed = np.zeros(len(source), bool)
    for _ in range(3):
        best, surface = _ease(source, faces, evaluate, initial, local, layout, body, fixed)
        if body is None or best is source:
            return best
        hits = _body_hits(surface, body)
        if not hits:
            return best
        hits -= _body_hits(initial, body)
        if not hits:
            return best
        # Keep the controls under new body contacts still, including the
        # neighboring points used for subdivision. Other folds can open.
        hit = np.array(list(hits))
        sheets = layout.group[surface[2][hit]]
        for sheet in np.unique(sheets):
            base = faces[layout.sheet == sheet]
            fixed[_controls(best, base, surface, hit[sheets == sheet])] = True
            for _ in range(2):
                fixed[base[fixed[base].any(1)]] = True
    return source


def _ease(source, faces, evaluate, initial, thickness, layout, body, fixed):
    """Ease crossing cloth locally. Never split a shared edge."""
    best, score = (source, initial), None
    position, surface = source, initial
    oriented, directions = set(), {}
    for step in range(10):
        if step:
            surface = evaluate(position)
        p, t, owner = surface
        if owner is None:
            break
        hits = list(crossings(p, t, layout.group[owner]))
        if not hits:
            return position, surface
        count = sum(len(a) for _, _, a, _ in hits)
        if score is None or count < score:
            best, score = (position, surface), count
        if step == 0:
            normals = surface_pattern.vertex_normals(source, faces)
            amount = np.zeros(len(source))
            limits, edges = finish.clearance_limits(source, faces, thickness)
            low, high = np.full(len(source), len(layout.group)), np.full(len(source), -1)
            np.minimum.at(low, faces, layout.sheet[:, None])
            np.maximum.at(high, faces, layout.sheet[:, None])
            limits[(low != high) | fixed] = 0

        required = amount.copy()
        for i, j, a, b in hits:
            # Prefer the higher layer, or the smaller patch at equal levels.
            if (layout.level[i] < layout.level[j] or
                    (layout.level[i] == layout.level[j] and (layout.sheet == i).sum() > (layout.sheet == j).sum())):
                i, j, a, b = j, i, b, a
            for sheet, other, hit in ((i, j, a), (j, i, b)):
                mine = layout.sheet == sheet
                if (sheet, other) not in directions:
                    outward = _outside(source, faces, normals, mine, layout.sheet == other)
                    if sheet not in oriented:
                        oriented.add(sheet)
                        if not outward:
                            normals[low == sheet] *= -1
                        if body is not None:
                            vertices = np.flatnonzero((low == sheet) & (limits > 0))
                            _body_limits(body, source, normals, thickness, limits, vertices)
                        outward = True
                    directions[sheet, other] = outward
                # A middle layer may already be moving away from the
                # opposite neighbor. Move this neighbor instead.
                if not directions[sheet, other]:
                    continue
                vertices = _controls(position, faces[mine], surface, hit)
                distance = thickness[vertices] * (.6 + .3 * step)
                wanted = amount[vertices] + distance
                np.maximum.at(required, vertices, wanted)
                # Open a tight turn from both sides. Do the same if the
                # patch cannot move far enough without reaching the body.
                turn = layout.turned[i] or (layout.turned[j] and step >= 2)
                limited = (wanted > limits[vertices]) & (low[vertices] == high[vertices])
                if not turn and not limited.any():
                    break
        if not (np.minimum(required, limits) > amount).any():
            break
        target = finish.smooth_clearance(required, limits, edges)
        if len(np.unique(layout.sheet)) > 2:
            # Do not step through a third sheet between evaluations. Give
            # the next pass a chance to move that sheet out of the way.
            for sheet in oriented:
                moving = np.flatnonzero((low == sheet) & (target > amount))
                if not len(moving):
                    continue
                tree = _tree(position, faces[layout.sheet != sheet])
                for v in moving:
                    _, _, _, gap = tree.ray_cast(position[v], normals[v], target[v] - amount[v])
                    if gap is not None and gap > 0:
                        target[v] = amount[v] + .8 * gap
        amount = target
        position = source + normals * amount[:, None]
    return best
