# SPDX-License-Identifier: Apache-2.0
"""Seam welding, topology checks and render materials for Sansar."""

from dataclasses import dataclass
import math

import numpy as np

from ..core import checks, cloth_scale
from ..core.seam_gaps import MAX_SEAM_GAP, SeamGaps
from .sansar_v2_schema import MAX_PARTICLES, MAX_TRIANGLES

MAX_MATERIALS = 256
# Matches SansarClothFit Topology::addInPlace: length(cross(p1 - p0, p2 - p0)) < 1e-10.
MIN_WELDED_CROSS = 1e-10
_UV_MARGIN = 0.01  # keep packed UVs away from 0 and 1

FACINGS = (
    ("-Y", "-Y", "Garment faces -Y (Blender default); rotate 180 degrees around Z so it faces Sansar +Y"),
    ("+Y", "+Y", "Garment already faces +Y (Sansar); export as is"),
    ("-X", "-X", "Turn the garment a quarter turn clockwise to face Sansar +Y"),
    ("+X", "+X", "Turn the garment a quarter turn counterclockwise to face Sansar +Y"),
)
DEFAULT_FACING = "-Y"


class ExportError(ValueError):
    """The garment cannot be exported to Sansar. The message is for the user."""


def facing_axes(facing):
    """Blender directions that become Sansar's right and front axes."""
    fronts = {'-Y': (0, -1), '+Y': (0, 1), '-X': (-1, 0), '+X': (1, 0)}
    if isinstance(facing, (tuple, list)) and len(facing) == 2:
        x, y = facing
        length = math.hypot(x, y)
        if not math.isfinite(length) or length < 1e-7:
            raise ExportError('Choose a horizontal facing direction.')
        x, y = x / length, y / length
    elif isinstance(facing, str) and facing in fronts:
        x, y = fronts[facing]
    else:
        raise ExportError('Choose -Y, +Y, -X or +X for facing.')
    return np.array(((y, -x), (x, y)))


@dataclass
class MaterialSection:
    name: str
    color: tuple[float, float, float]


def _weld(pieces, mesh, positions, chains):
    """Union-find all seam pairs, check seam closure, return welded positions."""
    n = len(mesh.rest)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for chain in chains:
        for a, b in zip(chain.a.tolist(), chain.b.tolist()):
            union(a, b)

    groups = {}
    for v in range(n):
        groups.setdefault(find(v), []).append(v)

    measure = SeamGaps(chains)
    limit = MAX_SEAM_GAP * cloth_scale.mesh_unit(mesh)
    gaps = measure.measure(positions, limit)
    if gaps.open.any():
        worst_gap = gaps.widest
        worst_pair = measure.pairs[int(gaps.distances.argmax())]
        worst_members = groups[find(int(worst_pair[0]))]
        involved = sorted({int(mesh.vertex_piece[v]) for v in worst_members})
        names = [pieces[i].name for i in involved]
        if len(names) == 1:
            where = f"Seam on {names[0]}"
        elif len(names) == 2:
            where = f"Seam between {names[0]} and {names[1]}"
        else:
            where = f"Seam between {', '.join(names[:-1])} and {names[-1]}"
        raise ExportError(
            f"{where} is still open ({cloth_scale.mm(worst_gap)} mm gap, maximum is {limit * 1000:g} mm). "
            "Simulate until all seams close before exporting."
        )

    roots = sorted(groups)
    vertex_to_particle = np.empty(n, dtype=int)
    welded_pos = np.empty((len(roots), 3), dtype=float)
    for pid, root in enumerate(roots):
        members = groups[root]
        vertex_to_particle[members] = pid
        welded_pos[pid] = positions[members].mean(axis=0)
    return vertex_to_particle, welded_pos


def _check_topology(pieces, mesh, welded_pos, triangles):
    n_particles = len(welded_pos)
    n_triangles = len(triangles)
    if n_particles < 3:
        raise ExportError(f"Garment has only {n_particles} particles; Sansar requires at least 3.")
    if n_particles > MAX_PARTICLES:
        raise ExportError(
            f"Garment has {n_particles:,} particles; Sansar supports at most {MAX_PARTICLES:,}. "
            "Increase particle distance before exporting."
        )
    if n_triangles > MAX_TRIANGLES:
        raise ExportError(
            f"Garment has {n_triangles:,} triangles; Sansar supports at most {MAX_TRIANGLES:,}. "
            "Increase particle distance before exporting."
        )

    collapsed = (
        (triangles[:, 0] == triangles[:, 1])
        | (triangles[:, 1] == triangles[:, 2])
        | (triangles[:, 0] == triangles[:, 2])
    )
    if collapsed.any():
        first = int(np.flatnonzero(collapsed)[0])
        piece = pieces[int(mesh.triangle_piece[first])].name
        count = int(collapsed.sum())
        raise ExportError(
            f"{piece}: {count} triangle(s) collapsed when seams were welded. "
            "Check your seams or use a smaller particle distance."
        )

    # Welding can also flatten a triangle whose three particles stay distinct.
    pos32 = welded_pos.astype(np.float32).astype(np.float64)
    a, b, c = pos32[triangles[:, 0]], pos32[triangles[:, 1]], pos32[triangles[:, 2]]
    cross_len = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    flat = (~np.isfinite(cross_len)) | (cross_len < MIN_WELDED_CROSS)
    if flat.any():
        first = int(np.flatnonzero(flat)[0])
        piece = pieces[int(mesh.triangle_piece[first])].name
        count = int(flat.sum())
        raise ExportError(
            f"{piece}: {count} triangle(s) became degenerate after welding seams. "
            "Sansar needs at least 0.00005 mm² per triangle. Check the pattern near the seam."
        )

    # Duplicate triangles (same 3 particles in any order).
    sorted_tris = np.sort(triangles, axis=1)
    order = np.lexsort((sorted_tris[:, 2], sorted_tris[:, 1], sorted_tris[:, 0]))
    ordered = sorted_tris[order]
    dup = np.all(ordered[1:] == ordered[:-1], axis=1)
    if dup.any():
        first = int(np.flatnonzero(dup)[0])
        t1, t2 = int(order[first]), int(order[first + 1])
        who = _piece_pair_name(pieces, mesh.triangle_piece[t1], mesh.triangle_piece[t2])
        raise ExportError(f"Welding seams produced duplicate overlapping triangles on {who}.")

    # Manifoldness (<= 2 faces per undirected edge) and consistent orientation (no duplicate directed edge).
    directed = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]], axis=0)
    tri_of_edge = np.tile(np.arange(n_triangles), 3)
    stride = np.int64(n_particles)

    undirected = np.sort(directed, axis=1)
    u_keys = undirected[:, 0].astype(np.int64) * stride + undirected[:, 1]
    u_order = np.argsort(u_keys, kind="mergesort")
    u_sorted = u_keys[u_order]
    crowded = u_sorted[2:] == u_sorted[:-2]
    if crowded.any():
        first = int(np.flatnonzero(crowded)[0])
        involved = sorted({int(mesh.triangle_piece[tri_of_edge[u_order[first + k]]]) for k in range(3)})
        who = _piece_list_name(pieces, involved)
        raise ExportError(
            f"More than two faces meet along a welded seam on {who}. "
            "Sansar requires each seam edge to join at most two pieces."
        )

    d_keys = directed[:, 0].astype(np.int64) * stride + directed[:, 1]
    d_order = np.argsort(d_keys, kind="mergesort")
    d_sorted = d_keys[d_order]
    flipped = d_sorted[1:] == d_sorted[:-1]
    if flipped.any():
        first = int(np.flatnonzero(flipped)[0])
        t1 = int(tri_of_edge[d_order[first]])
        t2 = int(tri_of_edge[d_order[first + 1]])
        who = _piece_pair_name(pieces, mesh.triangle_piece[t1], mesh.triangle_piece[t2])
        raise ExportError(
            f"One piece is inside out where {who} are sewn together. "
            "Mirror one of them, or sew its opposite edge instead."
        )

    if n_particles < len(mesh.rest):
        crossing = checks.check_cloth_crossings(pos32, triangles)
        if crossing.count:
            a, b = crossing.detail["face_pairs"][0]
            who = _piece_pair_name(pieces, mesh.triangle_piece[a], mesh.triangle_piece[b])
            raise ExportError(f"{who}: cloth crosses after welding seams. Check the layers and drape again.")


def _piece_pair_name(pieces, idx_a, idx_b):
    a, b = pieces[int(idx_a)].name, pieces[int(idx_b)].name
    return a if a == b else f"{a} and {b}"


def _piece_list_name(pieces, indices):
    names = [pieces[i].name for i in indices]
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return f"{', '.join(names[:-1])} and {names[-1]}"


def pattern_uvs(pieces, mesh):
    """Shelf-pack the original patterns into one UV map without rotation or overlap."""
    boxes = []
    for i in range(len(pieces)):
        own = mesh.vertex_piece == i
        if not own.any():
            continue
        pts = mesh.rest[own]
        low = pts.min(axis=0)
        high = pts.max(axis=0)
        size = high - low
        boxes.append((i, low, float(size[0]), float(size[1])))

    total_area = sum(w * h for _, _, w, h in boxes)
    max_w = max(w for _, _, w, _ in boxes)
    pad = max(0.01, 0.02 * math.sqrt(max(total_area, 1e-8)))
    target_w = max(max_w, math.sqrt(max(total_area, 1e-8)) * 1.15)

    # Place tallest pieces first into horizontal rows without rotating or mirroring.
    boxes.sort(key=lambda item: (-item[3], -item[2], item[0]))
    offsets = {}
    x = 0.0
    y = 0.0
    row_h = 0.0
    total_w = 0.0
    total_h = 0.0
    for i, low, w, h in boxes:
        if x > 0.0 and x + w > target_w:
            x = 0.0
            y += row_h + pad
            row_h = 0.0
        offsets[i] = np.array([x - low[0], y - low[1]], dtype=float)
        total_w = max(total_w, x + w)
        total_h = max(total_h, y + h)
        x += w + pad
        row_h = max(row_h, h)

    span = max(total_w, total_h)
    if span <= 0.0:
        raise ExportError("Pattern pieces have zero area.")

    packed_m = np.empty_like(mesh.rest, dtype=float)
    for i, offset in offsets.items():
        own = mesh.vertex_piece == i
        packed_m[own] = mesh.rest[own] + offset

    return (packed_m * ((1.0 - 2.0 * _UV_MARGIN) / span) + _UV_MARGIN)[mesh.triangles]


def _materials(garment, pieces, mesh, material_sections=False):
    fabric_by_id = {f.id: f for f in garment.fabrics}
    materials = []
    color_to_index = {}
    used_names = set()
    piece_mat = np.full(len(pieces), -1, dtype=int)
    active_pieces = set(mesh.triangle_piece.tolist())

    for i, piece in enumerate(pieces):
        if i not in active_pieces:
            continue
        fid = piece.fabric or garment.default_fabric
        fab = fabric_by_id[fid]
        rgb = tuple(min(1.0, max(0.0, float(c))) for c in fab.color)
        key = fid if material_sections else tuple(round(c, 6) for c in rgb)
        if key not in color_to_index:
            name = fab.name or "Fabric"
            if name in used_names:
                suffix = 2
                while f"{name} ({suffix})" in used_names:
                    suffix += 1
                name = f"{name} ({suffix})"
            used_names.add(name)
            color_to_index[key] = len(materials)
            materials.append(MaterialSection(name=name, color=rgb))
        piece_mat[i] = color_to_index[key]

    if len(materials) > MAX_MATERIALS:
        raise ExportError(f"Garment uses {len(materials)} fabric colors; Sansar supports at most {MAX_MATERIALS}.")

    return materials, piece_mat[mesh.triangle_piece]
