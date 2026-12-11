# SPDX-License-Identifier: Apache-2.0
"""Weld sewn cloth into a surface, keeping pattern coordinates at corners."""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from . import fabrics, sewing

MAX_WELD_GAP = 0.005  # meters (5 mm)


@dataclass
class FinishedMesh:
    positions: np.ndarray
    faces: np.ndarray
    uv: np.ndarray  # (faces, 3, 2), in pattern meters
    fabrics: list  # fabric IDs; face_fabric indexes into this
    face_fabric: np.ndarray
    thickness: np.ndarray
    vertex_map: np.ndarray  # source vertex -> finished vertex, or -1 if unused
    open_seams: int
    seams: np.ndarray  # (n, 2) vertices of each welded edge
    rest: np.ndarray  # (faces, 3, 2), before the fabric grain rotation
    face_piece: np.ndarray  # indexes into the source shape's pieces


def build(garment, shape, chains):
    """Make a welded surface without changing the shape or garment.

    Only paired boundary edges with opposite winding qualify. Stretches with a
    gap over 5 mm stay open. All qualifying stretches join simultaneously, including
    transitive corner joins. If the quotient collapses a face, crowds an edge,
    reverses fronts, or disconnects a vertex's face fan, discard every stretch
    touching that invalid vertex group and repeat. This conservative rule is
    independent of seam order: ambiguous layers stay separate on all sides.
    A lone vertex pair never welds two otherwise disconnected fans.
    """
    chains = sewing.sewn_runs(garment, SimpleNamespace(chains=chains))
    pieces = {p.id: p for p in garment.pieces}
    active = np.array([pid in pieces and pieces[pid].state != "off" for pid in shape.pieces])
    own, tris = shape.vertex_piece, shape.triangles
    tris = tris[active[own[tris]].all(axis=1)]
    n = len(shape.positions)
    edges = _edges(tris)
    enabled = {s.id for s in garment.seams if s.enabled}
    segments, opened = [], set()
    for chain in chains:
        if chain.seam not in enabled:
            continue
        a, b = np.asarray(chain.a, int), np.asarray(chain.b, int)
        valid = (a >= 0) & (a < n) & (b >= 0) & (b < n)
        close = np.zeros(len(a), bool)
        ids = np.flatnonzero(valid)
        ids = ids[active[own[a[ids]]] & active[own[b[ids]]]]
        gaps = np.linalg.norm(shape.positions[a[ids]] - shape.positions[b[ids]], axis=1)
        close[ids] = gaps <= MAX_WELD_GAP
        if np.any(gaps > MAX_WELD_GAP):
            opened.add(chain.seam)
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
        uv[mask] = fabrics.pattern_uv(shape.rest[mask], pieces[pid].grain if pid in pieces else 0)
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
