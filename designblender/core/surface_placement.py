# SPDX-License-Identifier: Apache-2.0
"""Fit one pattern to the cloth at the other end of its stitches."""

from dataclasses import replace

import numpy as np

from . import cloth_lines, drape, starters
from .placement import PlacementError
from .surface_pattern import vertex_normals


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-30)


def _left(v):
    return np.stack((-v[..., 1], v[..., 0]), axis=-1)


def _length(mesh, run):
    return np.linalg.norm(np.diff(mesh.rest[run.a], axis=0), axis=1).sum()


def _runs(mesh, chains, index):
    """Walk both sides from the same end, with the moving piece first."""
    for chain in chains:
        if len(chain.a) < 2:
            continue
        if mesh.vertex_piece[chain.b[0]] == index:
            chain = replace(chain, a=chain.b, b=chain.a)
        if mesh.vertex_piece[chain.a[0]] == index and mesh.vertex_piece[chain.b[0]] != index:
            yield chain


def _winding(triangles, path):
    """Which side of a directed seam holds cloth? Zero for an internal line."""
    a, b = path[:2]
    faces = triangles[(triangles == a).any(axis=1) & (triangles == b).any(axis=1)]
    if len(faces) != 1:
        return 0
    return 1 if (np.roll(faces[0], -1)[faces[0] == a] == b).item() else -1


def _match(mesh, points, runs):
    """Turn the flat pattern onto its partner. A facing folds back over the edge."""
    sign = _winding(mesh.triangles, runs[0].a) * _winding(mesh.triangles, runs[0].b)
    ours = mesh.rest[np.concatenate([r.a for r in runs])]
    base = mesh.rest[np.concatenate([r.b for r in runs])]
    center, goal = ours.mean(0), base.mean(0)
    u, values, vt = np.linalg.svd((ours - center).T @ (base - goal))
    # A bent internal line can turn a pocket over. Only a straight line
    # leaves the side ambiguous, in which case keep the pattern facing up.
    if not sign and values[1] <= values[0] * 1e-12:
        sign = 1
    if np.linalg.det(u @ vt) * sign < 0:
        u[:, -1] *= -1
    turn = u @ vt
    result = (points - center) @ turn + goal
    # Distribute ease and differences in curvature without scaling the depth
    # of a pocket sewn along a single straight line.
    error = base - ((ours - center) @ turn + goal)
    for start in range(0, len(points), 256):
        chunk = points[start:start + 256]
        weights = 1 / np.maximum(((chunk[:, None] - ours) ** 2).sum(axis=2), 1e-24)
        result[start:start + len(chunk)] += (weights @ error) / weights.sum(axis=1)[:, None]
    return result


def _cover(mesh, positions, normals, points, runs, distance):
    owner = mesh.vertex_piece[runs[0].b[0]]
    runs = [r for r in runs if mesh.vertex_piece[r.b[0]] == owner]
    query = _match(mesh, points, runs)
    triangles = mesh.triangles[mesh.triangle_piece == owner]
    # Use the same map as picking a point on 3D cloth. Carry any overhang
    # beyond the hem instead of piling its vertices onto the last edge.
    found, weights = cloth_lines.on_cloth(mesh.rest[triangles], query)
    corners = triangles[found]
    normal = _unit(np.einsum('ij,ijk->ik', weights, normals[corners]))
    feet = np.einsum('ij,ijk->ik', weights, positions[corners])
    outside = np.linalg.norm(query - np.einsum('ij,ijk->ik', weights, mesh.rest[corners]), axis=1) > 1e-7
    if outside.any():
        own = mesh.vertex_piece == owner
        feet[outside] = drape._continue(mesh.rest[own], positions[own], query[outside])
    return feet + distance * normal


def _continuous(rest, runs):
    """Follow the sewn edge across panel breaks, from either end."""
    # One seam can turn all the way around a cuff. For separately sewn
    # spans, compare the tangents at the join to exclude the band ends.
    ends = {}
    for index, run in enumerate(runs):
        if run.gap:
            continue
        for i, j in ((0, 1), (-1, -2)):
            v = run.a[i]
            tangent = _unit(rest[run.a[j]] - rest[v])
            ends.setdefault(v, []).append((index, tangent))
    pending = [0]
    seen = set()
    while pending:
        index = pending.pop()
        if index in seen:
            continue
        seen.add(index)
        run = runs[index]
        yield run
        for v in (run.a[0], run.a[-1]):
            tangent = next(t for i, t in ends[v] if i == index)
            pending.extend(i for i, t in ends[v] if runs[i].seam == run.seam or t @ tangent < -.7)


def _beside(mesh, positions, normals, points, runs, offset, scale):
    """Unroll the moving pattern from the sewn edge, following its bends in 3D."""
    if runs[0].gap:
        raise PlacementError("Beside needs two outline edges. Use Over or Under for an internal line.")
    edges = []
    for run in _continuous(mesh.rest, runs):
        ours, base = run.a, run.b
        inward = _winding(mesh.triangles, ours)
        outward = -_winding(mesh.triangles, base)
        if not inward or not outward:
            raise PlacementError("Beside needs two outline edges. Check the faces along the sewing.")
        edges.extend((i, j, k, l, inward, outward)
                     for i, j, k, l in zip(ours, ours[1:], base, base[1:]))
    i, j, k, l, inward, outward = np.array(edges).T
    segment = mesh.rest[j] - mesh.rest[i]
    length = np.linalg.norm(segment, axis=1)
    tangent = _unit(positions[l] - positions[k])
    out = _unit(np.cross(normals[k] + normals[l], tangent)) * outward[:, None]
    across = _left(_unit(segment)) * inward[:, None]
    mid = (mesh.rest[i] + mesh.rest[j]) / 2
    result = np.empty((len(points), 3))
    for start in range(0, len(points), 256):
        chunk = points[start:start + 256]
        delta = chunk[:, None] - mesh.rest[i]
        part = np.clip((delta * segment).sum(axis=2) / length**2, 0., 1.)
        away = delta - part[:, :, None] * segment
        nearest = (away**2).sum(axis=2).argmin(axis=1)
        rows = np.arange(len(chunk)), nearest
        t, step = part[rows][:, None], away[rows]
        foot = (1 - t) * positions[k[nearest]] + t * positions[l[nearest]]
        depth = (step * across[nearest]).sum(axis=1)
        extra = (step * _unit(segment[nearest])).sum(axis=1)
        # A wrinkle at a single stitch must not turn the free edge back on
        # itself. Average over a wider stretch as we go farther from the seam.
        radius = np.maximum(length[nearest], np.abs(depth))
        distance = (((chunk - step)[:, None] - mid)**2).sum(axis=2)
        weights = np.exp(-distance / (2 * radius[:, None]**2)) * length
        direction = _unit(weights @ out)
        result[start:start + len(chunk)] = (foot + scale * extra[:, None] * tangent[nearest]
                                            + (scale * depth + offset)[:, None] * direction)
    return result


def _close_band(mesh, chains, index, fitted, scale):
    """Share the two estimates at a cuff's closing seam if the sleeve is closed."""
    own = mesh.vertex_piece == index
    local = np.cumsum(own) - 1
    for chain in chains:
        if not chain.gap and own[chain.a[0]] and own[chain.b[0]]:
            a, b = local[chain.a], local[chain.b]
            step = np.linalg.norm(np.diff(mesh.rest[chain.a], axis=0), axis=1)
            if len(step) and np.linalg.norm(fitted[a] - fitted[b], axis=1).max() < scale * step.mean():
                fitted[a] = fitted[b] = (fitted[a] + fitted[b]) / 2


def clear_edge(points, skin, unit):
    """Let a band turn with a nearby limb, but never pull it through a body."""
    result = points.copy()
    for i, p in enumerate(points):
        distance, q, normal, _, _ = starters._body_nearest_point(skin, p)
        if distance < .01 * unit:
            result[i] += normal * max(0., .002 * unit - (p - q) @ normal)
    return result


def fit(mesh, positions, chains, index, side, offset, *, scale=1.):
    """World points for one piece, using its longest sewn run as the reference."""
    runs = sorted(_runs(mesh, chains, index), key=lambda run: -_length(mesh, run))
    if not runs:
        raise PlacementError("Sew this piece to another piece and place the other piece in 3D first.")
    points = mesh.rest[mesh.vertex_piece == index]
    normals = vertex_normals(positions, mesh.triangles)
    if side == 'BESIDE':
        fitted = _beside(mesh, positions, normals, points, runs, offset, scale)
        _close_band(mesh, chains, index, fitted, scale)
    else:
        fitted = _cover(mesh, positions, normals, points, runs, -offset if side == 'UNDER' else offset)
    if not np.isfinite(fitted).all():
        raise PlacementError("The seam has no clear direction. Check its edges and the other piece's shape.")
    return fitted
