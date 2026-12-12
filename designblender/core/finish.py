# SPDX-License-Identifier: Apache-2.0
"""Weld sewn cloth into a surface, keeping pattern coordinates at corners."""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from . import cloth_scale, fabrics, layers, measure, sewing

MAX_WELD_GAP = 0.005  # working meters


def within_weld_gap(positions, a, b, gap, unit):
    """Check direct seam pairs against their intended separation."""
    distances = np.linalg.norm(positions[a] - positions[b], axis=1)
    return np.abs(distances - gap) <= MAX_WELD_GAP * unit


def clearance_limits(positions, faces, thickness):
    """Small world-space travel limits, including on very large or small cloth."""
    edges = np.unique(np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
    lengths = np.linalg.norm(positions[edges[:, 1]] - positions[edges[:, 0]], axis=1)
    local = np.zeros(len(positions))
    count = np.bincount(edges.ravel(), minlength=len(positions))
    np.add.at(local, edges.ravel(), np.repeat(lengths, 2))
    local /= np.maximum(count, 1)
    return 2 * np.asarray(thickness) + .15 * local, edges


def smooth_clearance(required, limits, edges):
    """Round a small displacement field without lowering its contact constraints."""
    value = np.minimum(required, limits)
    count = np.bincount(edges.ravel(), minlength=len(value))
    for _ in range(8):
        total = np.zeros(len(value))
        np.add.at(total, edges[:, 0], value[edges[:, 1]])
        np.add.at(total, edges[:, 1], value[edges[:, 0]])
        average = total / np.maximum(count, 1)
        value = np.minimum(limits, np.maximum(required, .5 * (value + average)))
    return value


def even_offset_safe(positions, faces):
    """Very tight folds cannot support an even shell without long spikes."""
    points = positions[faces]
    normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-30)
    average = np.zeros_like(positions)
    np.add.at(average, faces.ravel(), np.repeat(normals, 3, axis=0))
    average /= np.maximum(np.linalg.norm(average, axis=1)[:, None], 1e-30)
    return bool((np.einsum('fvi,fi->fv', average[faces], normals) > .1).all())


def crossing_witnesses(cloth, body):
    """Cloth points nearest body corners and edges for intersecting triangle pairs."""
    corners, _ = measure.tri_closest_features(
        body.reshape(-1, 3), *[np.repeat(cloth[:, i], 3, axis=0) for i in range(3)])
    ends = np.array([[0, 1], [1, 2], [2, 0]])
    first = np.repeat(cloth[:, ends], 3, axis=1).reshape(-1, 2, 3)
    second = np.tile(body[:, ends], (1, 3, 1, 1)).reshape(-1, 2, 3)
    a, c = first[:, 0], second[:, 0]
    u, v, w = first[:, 1] - a, second[:, 1] - c, a - c
    uu, vv, uv, uw, vw = [np.einsum('ij,ij->i', x, y)
                          for x, y in ((u, u), (v, v), (u, v), (u, w), (v, w))]
    uu, vv = np.maximum(uu, 1e-30), np.maximum(vv, 1e-30)
    den = uu * vv - uv * uv
    s = np.divide(uv * vw - vv * uw, den, out=np.zeros_like(den), where=den > 1e-30)
    t = (uv * s + vw) / vv
    valid = (den > 1e-30) & (s >= 0) & (s <= 1) & (t >= 0) & (t <= 1)
    candidates = [(s, t), (np.zeros_like(s), np.clip(vw / vv, 0, 1)),
                  (np.ones_like(s), np.clip((uv + vw) / vv, 0, 1)),
                  (np.clip(-uw / uu, 0, 1), np.zeros_like(t)),
                  (np.clip((uv - uw) / uu, 0, 1), np.ones_like(t))]
    distances = np.array([np.sum((w + x[:, None] * u - y[:, None] * v)**2, axis=1)
                          for x, y in candidates])
    distances[0, ~valid] = np.inf
    weights = np.array([x for x, _ in candidates])[distances.argmin(axis=0), np.arange(len(a))]
    return np.concatenate((corners, a + weights[:, None] * u))


@dataclass
class FinishedMesh:
    positions: np.ndarray
    faces: np.ndarray | list  # triangles, or mixed triangles and quads
    uv: np.ndarray | list  # face corners in pattern meters
    fabrics: list  # fabric IDs; face_fabric indexes into this
    face_fabric: np.ndarray
    thickness: np.ndarray
    vertex_map: np.ndarray  # source vertex -> finished vertex, or -1 if unused
    open_seams: int
    seams: np.ndarray  # (n, 2) vertices of each welded edge
    rest: np.ndarray | list  # face corners before the fabric grain rotation
    face_piece: np.ndarray  # indexes into the source shape's pieces


def build(garment, shape, chains):
    """Make a welded surface without changing the shape or garment.

    Only paired boundary edges with opposite winding qualify. Stretches with a
    gap over the weld limit stay open. All qualifying stretches join simultaneously, including
    transitive corner joins. If the quotient collapses a face, crowds an edge,
    reverses fronts, or disconnects a vertex's face fan, discard every stretch
    touching that invalid vertex group and repeat. This conservative rule is
    independent of seam order: ambiguous layers stay separate on all sides.
    A lone vertex pair never welds two otherwise disconnected fans.
    """
    chains = sewing.sewn_runs(garment, SimpleNamespace(chains=chains))
    pieces = {p.id: p for p in garment.pieces}
    active = np.array([pid in pieces and pieces[pid].state != "off" for pid in shape.pieces])
    own, tris = shape.vertex_piece, layers.oriented_triangles(garment, shape)
    tris = tris[active[own[tris]].all(axis=1)]
    n = len(shape.positions)
    edges = _edges(tris)
    enabled = {s.id for s in garment.seams if s.enabled}
    unit = cloth_scale.mesh_unit(shape)
    segments, opened = [], set()
    for chain in chains:
        if chain.seam not in enabled:
            continue
        a, b = np.asarray(chain.a, int), np.asarray(chain.b, int)
        valid = (a >= 0) & (a < n) & (b >= 0) & (b < n)
        close = np.zeros(len(a), bool)
        ids = np.flatnonzero(valid)
        ids = ids[active[own[a[ids]]] & active[own[b[ids]]]]
        close[ids] = within_weld_gap(shape.positions, a[ids], b[ids], chain.gap, unit)
        if not close[ids].all():
            opened.add(chain.seam)
        if chain.gap:
            continue
        for i in np.flatnonzero(close[:-1] & close[1:]):
            u, v, x, y = int(a[i]), int(a[i + 1]), int(b[i]), int(b[i + 1])
            ea, eb = edges.get(tuple(sorted((u, v))), ()), edges.get(tuple(sorted((x, y))), ())
            if len(ea) == len(eb) == 1 and ea[0][0] != eb[0][0]:
                if (ea[0][1] == (u, v)) != (eb[0][1] == (x, y)):
                    segments.append((u, x, v, y))
    segments = np.array(sorted(set(segments)), int).reshape(-1, 4)
    while True:
        groups = _groups(n, segments)
        bad = _invalid(groups[tris]) if len(segments) else set()
        keep = np.array([not any(groups[v] in bad for v in s) for s in segments], bool)
        if keep.all():
            break
        segments = segments[keep]

    used, inverse = np.unique(groups[tris], return_inverse=True)
    mapping = np.full(n, -1, int)
    included = np.isin(groups, used)
    mapping[included] = np.searchsorted(used, groups[included])
    source = np.unique(tris)
    counts = np.bincount(mapping[source], minlength=len(used))
    positions = np.zeros((len(used), 3))
    np.add.at(positions, mapping[source], shape.positions[source])
    positions /= counts[:, None]

    fabric_ids = [pieces[pid].fabric or garment.default_fabric if pid in pieces
                  else garment.default_fabric for pid in shape.pieces]
    present = {fabric_ids[i] for i in own[tris[:, 0]]}
    used_fabrics = [f.id for f in garment.fabrics if f.id in present]
    face_fabric = np.array([used_fabrics.index(fabric_ids[i]) for i in own[tris[:, 0]]], int)
    uv, thickness = np.zeros_like(shape.rest), np.zeros(n)
    values = {f.id: f.thickness for f in garment.fabrics}
    for i, pid in enumerate(shape.pieces):
        mask = own == i
        uv[mask] = fabrics.print_uv(shape.rest[mask], fabrics.print_frame(pieces.get(pid)))
        thickness[mask] = values[fabric_ids[i]]
    averaged = np.zeros(len(used))
    np.add.at(averaged, mapping[source], thickness[source])
    averaged /= counts
    return FinishedMesh(positions, inverse.reshape(-1, 3), uv[tris], used_fabrics,
                        face_fabric, averaged, mapping, len(opened), mapping[segments[:, [0, 2]]],
                        shape.rest[tris].copy(), own[tris[:, 0]].copy())


def _groups(n, segments):
    parent = list(range(n))

    def find(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    for u, v in segments.reshape(-1, 2):
        a, b = find(int(u)), find(int(v))
        parent[max(a, b)] = min(a, b)
    return np.array([find(i) for i in range(n)])


def _edges(triangles):
    result = {}
    for i, (a, b, c) in enumerate(triangles.tolist()):
        for u, v in ((a, b), (b, c), (c, a)):
            result.setdefault(tuple(sorted((u, v))), []).append((i, (u, v)))
    return result


def _invalid(triangles):
    bad, fans = set(), {}
    for face, tri in enumerate(triangles.tolist()):
        if len(set(tri)) != 3:
            bad.update(tri)
        for v in tri:
            fans.setdefault(v, {})[face] = set()
    for (u, v), incident in _edges(triangles).items():
        if len(incident) > 2 or (len(incident) == 2 and incident[0][1] == incident[1][1]):
            bad.update((u, v))
        if len(incident) == 2:
            a, b = incident[0][0], incident[1][0]
            for vertex in (u, v):
                fans[vertex][a].add(b)
                fans[vertex][b].add(a)
    for vertex, adjacent in fans.items():
        seen, todo = set(), [next(iter(adjacent))]
        while todo:
            face = todo.pop()
            if face not in seen:
                seen.add(face)
                todo.extend(adjacent[face] - seen)
        if len(seen) != len(adjacent):
            bad.add(vertex)
    return bad
