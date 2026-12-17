# SPDX-License-Identifier: Apache-2.0
"""Rigid fittings on the welded cloth. Frames use column vectors."""

from dataclasses import dataclass
import math

import numpy as np

from ..core import drape, editing, layers
from .sansar import ExportError

MAX_ANCHOR_PARTICLES = 16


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
    bounds: np.ndarray | None = None  # min and max local XY, before scale


class Charts:
    """Shared patch rules for the exporter and the file checker."""

    def __init__(self, triangles, pieces, rest, extension, read):
        self.triangles = triangles.tolist()
        self.pieces, self.rest = pieces, rest
        self.blocked = set()
        for line in extension.get('folds', []) + extension.get('seams', []):
            if 'particles' in line:
                path = read(line['particles']).tolist()
                self.blocked.update(tuple(sorted(pair)) for pair in zip(path, path[1:]))
        self.incident, self.sides = {}, {}
        for i, tri in enumerate(self.triangles):
            for k, (a, b) in enumerate(zip(tri, tri[1:] + tri[:1])):
                self.incident.setdefault(a, []).append(i)
                self.sides[a, b] = i, (k + 2) % 3

    def stencil(self, face, ids, neighbors=None):
        """Walk fully listed faces. Optionally collect corners across their edges."""
        chart = {}
        seen, todo = {face}, [face]
        while todo:
            i = todo.pop()
            tri = self.triangles[i]
            for k, (a, b) in enumerate(zip(tri, tri[1:] + tri[:1])):
                if a in chart and not np.array_equal(chart[a], self.rest[i, k]):
                    return None
                chart[a] = self.rest[i, k]
                side = self.sides.get((b, a))
                if side is None or self.pieces[side[0]] != self.pieces[face]:
                    continue
                other, corner = side
                particle = self.triangles[other][corner]
                blocked = (min(a, b), max(a, b)) in self.blocked
                if particle not in ids:
                    if neighbors is not None and not blocked:
                        neighbors[particle] = side
                    continue
                # Adding one corner can close several faces around a fold or dart tip.
                if blocked:
                    return None
                if other not in seen:
                    seen.add(other)
                    todo.append(other)
        return chart if len(chart) == len(ids) else None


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


def _footprint(mount, flat):
    bounds = np.array([[-.5, -.5], [.5, .5]]) if mount.button else mount.bounds
    if bounds is None:
        return None
    xy = bounds * mount.scale[:2] * (1, -1 if mount.side == 'back' else 1)
    span = np.ptp(xy, axis=0)
    edge = np.linalg.norm(flat - np.roll(flat, 1, axis=0), axis=1).max()
    # Both endpoints of an edge can have rounded to float32.
    tolerance = 2 * np.finfo(np.float32).eps * max(edge, np.abs(flat).max(), np.abs(xy).max())
    if span.max() <= edge + tolerance:
        return None
    # Allow half an edge past the rim. On a narrow bar, also admit the
    # adjoining row needed to walk along it, but still favor the center.
    low, high = np.minimum(xy.min(axis=0), 0), np.maximum(xy.max(axis=0), 0)
    half = (high - low + edge) / 2
    return (low + high) / 2, half, np.maximum(half, edge) + tolerance


def _patch(charts, face, mount, footprint, rest, faces):
    center, half, reach = footprint
    axes = editing._rotation(mount.rotation)
    ids = charts.triangles[face].copy()
    neighbors = {}
    chart = charts.stencil(face, ids, neighbors)
    while neighbors and len(ids) < MAX_ANCHOR_PARTICLES:
        candidates = []
        for particle, (i, k) in neighbors.items():
            local = (rest[faces[i, k]] - mount.position) @ axes
            distance = np.abs(local - center)
            if np.all(distance <= reach):
                # Favor both center lines over the corners. A round search
                # can spend all 16 points before reaching either belt edge.
                candidates.append((np.sqrt(distance / half).sum(), particle))
        for _, particle in sorted(candidates):
            neighbors = {}
            trial = charts.stencil(face, [*ids, particle], neighbors)
            if trial is not None:
                ids.append(particle)
                chart = trial
                break
        else:
            break
    return ids, np.array([chart[p] for p in ids], float)


def _anchor(ids, rest, bary, positions):
    bary = np.maximum(bary, 0)
    bary /= bary.sum()
    u, v = gradients(rest, bary @ rest[:3])
    anchor = dict(particles=ids, posWeights=bary.tolist() + [0.] * (len(ids) - 3),
                  uWeights=u.tolist(), vWeights=v.tolist())
    basis = frame(anchor, positions)
    if basis is None:
        raise ExportError('The cloth is folded flat at a fitting. Move its mark or simulate again.')
    corners = positions[ids[:3]]
    if len(ids) > 3:
        # Use the fitted plane at bind too. Otherwise the client caches
        # the tilt of a creased fastening face as a permanent offset.
        slopes = np.array([u, v]) @ (positions[ids] - corners[0])
        corners = (rest[:3] - rest[0]) @ slopes
    return anchor, basis[:3, 3], corners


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
    charts = None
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
            flat = mesh.rest[faces[face]]
            footprint = _footprint(mount, flat)
            if footprint is None:
                ids = welded.triangles[face].tolist()
                rest = welded.corner_rest[face].astype(np.float32).astype(float)
            else:
                if charts is None:
                    charts = Charts(welded.triangles, welded.triangle_piece, welded.corner_rest.astype(np.float32),
                                    welded.extension, lambda index: welded.lists[index][0])
                ids, rest = _patch(charts, face, mount, footprint, mesh.rest, faces)
            anchor, center, corners = _anchor(ids, rest, bary, positions)
            rotation = _rotation(mount, piece, flat, corners)
            yield mount, anchor, center + mount.lift * rotation[:, 2], rotation
