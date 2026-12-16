# SPDX-License-Identifier: Apache-2.0
"""Rigid fittings on the welded cloth. Frames use column vectors."""

from dataclasses import dataclass
import math

import numpy as np

from ..core import drape, layers
from .sansar import ExportError


@dataclass(eq=False)
class Mount:
    name: str
    piece: str
    position: tuple
    rotation: float
    lift: float
    scale: tuple
    side: str = 'front'
    button: bool = False


def gradients(rest, point):
    """Differentiate the affine fit in pattern meters, eliminating the intercept."""
    rest = np.asarray(rest, float)
    if len(rest) == 3:
        inverse = np.linalg.inv(rest[1:] - rest[0])
        return np.column_stack((-inverse.sum(axis=1), inverse))
    distance2 = np.sum((rest - point)**2, axis=1)
    weights = 1 / (distance2 + distance2[:3].mean())
    delta = rest - np.average(rest, axis=0, weights=weights)
    weighted = delta.T * weights
    result = np.linalg.solve(weighted @ delta, weighted)
    # Keep translation out of the gradient even on small, far-off charts.
    result[:, 0] = -result[:, 1:].sum(axis=1)
    return result


def frame(anchor, positions, previous=None):
    """Evaluate the client frame, or return None for an unusable bind pose."""
    x = positions[anchor['particles']]
    p = anchor['posWeights'] @ x
    # Zero-sum derivatives are translation invariant. Subtract before the
    # dot products so coincident particles give exactly zero, even far away.
    u, v = np.array([anchor['uWeights'], anchor['vWeights']]) @ (x - x[0])
    lengths = np.linalg.norm([u, v], axis=1)
    if np.all(lengths > 0):
        u, v = u / lengths[0], v / lengths[1]
        normal = np.cross(u, v)
        cross, diagonal = np.linalg.norm(normal), np.linalg.norm(u + v)
        if cross >= 1e-4 and diagonal >= 1e-4:
            n, d1 = normal / cross, (u + v) / diagonal
            d2 = np.cross(n, d1)
            result = np.eye(4)
            result[:3, :3] = np.column_stack(((d1 - d2) / math.sqrt(2), (d1 + d2) / math.sqrt(2), n))
            result[:3, 3] = p
            return result
    if previous is not None:
        result = previous.copy()
        result[:3, 3] = p
        return result
    return None


def _anchor(welded, face, bary, neighbors, positions):
    ids = welded.triangles[face].tolist()
    rest = list(welded.corner_rest[face])
    bary = np.maximum(bary, 0)
    bary /= bary.sum()
    # Only edge neighbors, using the original cut, never across a welded dart.
    for other, corner in neighbors:
        particle = int(welded.triangles[other, corner])
        if particle not in ids:
            ids.append(particle)
            rest.append(welded.corner_rest[other, corner])
    # Match the chart the client decodes, including float32 rounding.
    rest = np.asarray(rest, dtype=np.float32).astype(float)
    point = bary @ rest[:3]
    for count in (len(ids), 3) if len(ids) > 3 else (3,):
        u, v = gradients(rest[:count], point)
        anchor = dict(particles=ids[:count], posWeights=bary.tolist() + [0.] * (count - 3),
                      uWeights=u.tolist(), vWeights=v.tolist())
        basis = frame(anchor, positions)
        if basis is not None:
            return anchor, basis[:3, 3]
    raise ExportError('The cloth is folded flat at a fitting. Move its mark or simulate again.')


def _rotation(mount, piece, flat, corners):
    # Use the same bind axes as the simulated hardware and button previews.
    # The cross follows the exported winding even on a turned lining.
    a, b = corners[1:] - corners[0]
    normal = np.cross(a, b)
    normal /= np.linalg.norm(normal)
    du, dv = np.linalg.solve(flat[1:] - flat[0], corners[1:] - corners[0])
    if mount.button:
        right = du / np.linalg.norm(du)
        up = np.cross(normal, right)
        angle = mount.rotation
    else:
        up = dv * math.cos(piece.grain) - du * math.sin(piece.grain)
        up /= np.linalg.norm(up)
        right = np.cross(up, normal)
        angle = mount.rotation - piece.grain
    x = right * math.cos(angle) + up * math.sin(angle)
    if mount.side == 'back':
        normal = -normal
    return np.column_stack((x, np.cross(normal, x), normal))


def bind(garment, mesh, welded, mounts):
    """Yield (mount, anchor, center, rotation) in faced Z-up space."""
    if not mounts:
        return
    faces = layers.oriented_triangles(garment, mesh)
    positions = welded.positions.astype(np.float32).astype(float)
    blocked = set()
    for line in welded.extension.get('folds', ()):
        path = welded.lists[line['particles']][0]
        blocked.update(tuple(sorted(pair)) for pair in zip(path, path[1:]))
    for i, pid in enumerate(mesh.pieces):
        row = [m for m in mounts if m.piece == pid]
        if not row:
            continue
        piece = garment.piece(pid)
        indices = np.flatnonzero(mesh.triangle_piece == i)
        triangles = faces[indices]
        found, weights = drape._locate(mesh.rest, triangles, np.array([m.position for m in row]))
        # Map a directed edge to the opposite vertex on its own cut panel.
        across = {(a, b): (face, (k + 2) % 3) for face, tri in zip(indices, triangles.tolist())
                  for k, (a, b) in enumerate(zip(tri, tri[1:] + tri[:1]))}
        for mount, hit, bary in zip(row, found, weights):
            if hit < 0:
                raise ExportError(f'{mount.name}: move the mark onto the simulated cloth of {piece.name}.')
            face = indices[hit]
            neighbors = []
            for k, j in ((0, 1), (1, 2), (2, 0)):
                edge = tuple(sorted(welded.triangles[face, [k, j]]))
                other = across.get((faces[face, j], faces[face, k]))
                if other and edge not in blocked:
                    neighbors.append(other)
            anchor, center = _anchor(welded, face, bary, neighbors, positions)
            rotation = _rotation(mount, piece, mesh.rest[faces[face]], positions[welded.triangles[face]])
            yield mount, anchor, center + mount.lift * rotation[:, 2], rotation
