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


def _anchor(welded, face, bary, positions):
    # A neighbor can fold right over a stationary fastening face. Only the
    # three corners of that face are guaranteed to follow its normal.
    rest = welded.corner_rest[face].astype(np.float32).astype(float)
    bary = np.maximum(bary, 0)
    bary /= bary.sum()
    u, v = gradients(rest, bary @ rest)
    anchor = dict(particles=welded.triangles[face].tolist(), posWeights=bary.tolist(),
                  uWeights=u.tolist(), vWeights=v.tolist())
    basis = frame(anchor, positions)
    if basis is None:
        raise ExportError('The cloth is folded flat at a fitting. Move its mark or simulate again.')
    return anchor, basis[:3, 3]


def _rotation(mount, piece, flat, corners):
    # The preview uses the front of the cut pattern. Its axes keep their
    # order even when the render mesh reverses a lining or mirrored root.
    du, dv = np.linalg.solve(flat[1:] - flat[0], corners[1:] - corners[0])
    normal = np.cross(du, dv)
    normal /= np.linalg.norm(normal)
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
    for i, pid in enumerate(mesh.pieces):
        row = [m for m in mounts if m.piece == pid]
        if not row:
            continue
        piece = garment.piece(pid)
        indices = np.flatnonzero(mesh.triangle_piece == i)
        triangles = faces[indices]
        found, weights = drape._locate(mesh.rest, triangles, np.array([m.position for m in row]))
        for mount, hit, bary in zip(row, found, weights):
            if hit < 0:
                raise ExportError(f'{mount.name}: move the mark onto the simulated cloth of {piece.name}.')
            face = indices[hit]
            anchor, center = _anchor(welded, face, bary, positions)
            rotation = _rotation(mount, piece, mesh.rest[faces[face]], positions[welded.triangles[face]])
            yield mount, anchor, center + mount.lift * rotation[:, 2], rotation
