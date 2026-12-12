# SPDX-License-Identifier: Apache-2.0
"""Clearance between sheets of a finished garment."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from mathutils.bvhtree import BVHTree

from ..core import checks, finish, surface_pattern
from . import finish_edits, finished_mesh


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
    solid: bool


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
        shell = finished_mesh._modifier(obj, 'SOLIDIFY')
        return Sheets(group, level, turned, group[own], bool(shell and shell.show_viewport))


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
        tree = _tree(points, triangles[outer])
        centers = points[triangles[inner]].mean(1)
        return outer[[tree.find_nearest(p)[2] for p in centers]]


def _pairs(points, triangles, a, b, exhaustive):
    if exhaustive:
        # Blender's tree can miss coplanar overlaps. Use the full cloth
        # test for Check Garment and when the boxes meet in a plane.
        both = np.r_[a, b]
        groups = np.arange(len(both)) >= len(a)
        pairs = checks._crossing_pairs(points, triangles[both], groups)
        return both[pairs[:, 0]], both[pairs[:, 1]]
    first, second = _tree(points, triangles[a]), _tree(points, triangles[b])
    pairs = np.asarray(first.overlap(second), int).reshape(-1, 2)
    x, y = a[pairs[:, 0]], b[pairs[:, 1]]
    hit = checks._triangles_intersect(points, triangles, x, y)
    return x[hit], y[hit]


def crossings(points, triangles, sheet, solid, *, check=False):
    """Yield the triangles that cross another sheet, allowing shared seams."""
    parts = {}
    for i in np.unique(sheet):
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
        if not solid:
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
    """For unnumbered layers, keep the side they occupied in the drape."""
    tree = _tree(source, faces[second])
    vertices = np.unique(faces[first])
    nearest = np.array([tree.find_nearest(p)[0] for p in source[vertices]])
    gap = np.einsum('ij,ij->i', source[vertices] - nearest, normals[vertices])
    return np.median(gap) >= 0


def clear(source, faces, evaluate, thickness, layout, body=None):
    """Ease the outer cloth out at crossing faces. Never split a shared edge."""
    if layout is None:
        return source
    best, score = source, None
    position = source
    oriented = set()
    for step in range(10):
        p, t, owner = evaluate(position)
        if owner is None:
            break
        hits = list(crossings(p, t, layout.group[owner], layout.solid))
        if not hits:
            return position
        count = sum(len(a) for _, _, a, _ in hits)
        if score is None or count < score:
            best, score = position, count
        if step == 0:
            normals = surface_pattern.vertex_normals(source, faces)
            amount = np.zeros(len(source))
            limits, edges = finish.clearance_limits(source, faces, thickness)
            low, high = np.full(len(source), len(layout.group)), np.full(len(source), -1)
            np.minimum.at(low, faces, layout.sheet[:, None])
            np.maximum.at(high, faces, layout.sheet[:, None])
            limits[low != high] = 0
            # Let a deep fold open from both sides only well away from the body.
            if body is not None and layout.turned.any():
                for v in np.flatnonzero(layout.turned[high]):
                    if body.find_nearest(source[v], 6 * limits[v])[0] is not None:
                        limits[v] = 0

        required = amount.copy()
        for i, j, a, b in hits:
            if layout.level[i] < layout.level[j]:
                i, j, a, b = j, i, b, a
            if layout.level[i] == layout.level[j]:
                # Lift the smaller patch on its own side of the support.
                if (layout.sheet == i).sum() > (layout.sheet == j).sum():
                    i, j, a, b = j, i, b, a
                if i not in oriented:
                    oriented.add(i)
                    if not _outside(source, faces, normals, layout.sheet == i, layout.sheet == j):
                        normals[low == i] *= -1
            move = [(i, a)]
            if layout.turned[j] and step >= 2:
                move.append((j, b))
            for sheet, hit in move:
                base = faces[layout.sheet == sheet]
                tree = _tree(position, base)
                centers = p[t[np.unique(hit)]].mean(axis=1)
                vertices = base[[tree.find_nearest(point)[2] for point in centers]]
                # Subdivision absorbs some of the lift. Increase it only
                # where measured crossings remain, within the local budget.
                distance = thickness * (.6 + .3 * step)
                np.maximum.at(required, vertices, amount[vertices] + distance)
        if not (np.minimum(required, limits) > amount).any():
            break
        amount = finish.smooth_clearance(required, limits, edges)
        position = source + normals * amount[:, None]
    return best
