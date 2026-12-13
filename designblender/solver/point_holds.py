# SPDX-License-Identifier: Apache-2.0
"""Small cloth patches held in space or joined by a button."""

from dataclasses import dataclass

import numpy as np

from ..core import buttons, cloth_scale, measure, pins
from .holds import DEFAULT_STIFFNESS, vertex_areas

STIFFNESS = 10 * DEFAULT_STIFFNESS  # a small grip must also hold Fit's 20% stretch


@dataclass
class Patch:
    vertices: np.ndarray
    stiffness: np.ndarray
    triangle: np.ndarray
    weights: np.ndarray

    def center(self, positions):
        return self.weights @ positions[self.triangle]


@dataclass
class PinHold:
    id: str
    patch: Patch
    target: np.ndarray
    offsets: np.ndarray
    body: bool
    distributed: bool = False


@dataclass
class ButtonHold:
    a: Patch
    b: Patch
    gap: float


def coverage(mesh, piece_id, position, radius):
    """Faces touched by the grip and the mark's coordinates on the nearest face."""
    faces = mesh.triangles[mesh.triangle_piece == mesh.pieces.index(piece_id)]
    flat = mesh.rest[faces]
    foot, _ = measure.tri_closest_features(np.asarray(position), *flat.transpose(1, 0, 2))
    distance = np.linalg.norm(foot - position, axis=1)
    nearest = int(np.argmin(distance))
    if distance[nearest] > 1e-7:
        return None
    tri = flat[nearest]
    uv = np.linalg.solve((tri[1:] - tri[0]).T, foot[nearest] - tri[0])
    return faces[distance <= radius], faces[nearest], np.r_[1-uv.sum(), uv]


def patch(mesh, piece_id, position, radius):
    """Cover intersected triangles, including all three corners on coarse cloth."""
    grip = coverage(mesh, piece_id, position, radius)
    if grip is None:
        return None
    covered, triangle, weights = grip
    corners = mesh.rest[covered]
    u, v = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    thirds = np.abs(u[:, 0]*v[:, 1] - u[:, 1]*v[:, 0]) / 6
    vertices, index = np.unique(covered, return_inverse=True)
    area = np.bincount(index.ravel(), weights=np.repeat(thirds, 3))
    # Keep the grip's strength independent of particle distance.
    area *= min(area.sum(), np.pi * radius**2) / area.sum()
    return Patch(vertices, area * STIFFNESS, triangle, weights)


def pin_holds(garment, mesh, positions, matrix=None, *, previous=None):
    result, warnings = [], []
    area = None
    matrix = np.eye(4) if matrix is None else np.asarray(matrix)
    for piece_id, pin in pins.pins(garment):
        if piece_id not in mesh.pieces:
            continue
        if previous and pin.id in previous:
            result.append(previous[pin.id])
            continue
        piece = garment.piece(piece_id)
        held = None
        if not list(pins.problems(piece, pin)):
            if pin.position is not None:
                held = patch(mesh, piece_id, pin.position, pin.radius)
            else:
                ids = pins.vertices(piece, pin, mesh)
                if len(ids):
                    if area is None:
                        area = vertex_areas(mesh)
                    held = Patch(ids, area[ids] * STIFFNESS, ids, area[ids] / area[ids].sum())
        if held is None:
            warnings.append(f'{garment.piece(piece_id).name}: a pin outside its cloth was ignored.')
            continue
        center = held.center(positions)
        target = center.copy() if pin.target is None else matrix[:3, :3] @ pin.target + matrix[:3, 3]
        result.append(PinHold(pin.id, held, target, positions[held.vertices] - center,
                              pin.hold == 'body', pin.position is None))
    return result, warnings


def button_holds(garment, mesh):
    result = []
    unit = cloth_scale.mesh_unit(mesh)
    for a, pa, b, pb, _ in buttons.fastened_pairs(garment):
        if a not in mesh.pieces or b not in mesh.pieces:
            continue
        left, right = patch(mesh, a, pa, .01 * unit), patch(mesh, b, pb, .01 * unit)
        if left is not None and right is not None:
            force = min(left.stiffness.sum(), right.stiffness.sum())
            for held in (left, right):
                held.stiffness *= force / held.stiffness.sum()
            fabrics = {f.id: f for f in garment.fabrics}
            gap = sum(fabrics[garment.piece(p).fabric or garment.default_fabric].thickness / 2 for p in (a, b)) + .001 * unit
            result.append(ButtonHold(left, right, gap))
    return result


def body_target(point, bodies, clearance):
    """Nearest outward surface, without choosing a body axis or gravity direction."""
    best, target = np.inf, np.array(point, copy=True)
    for body in bodies:
        corners = body.positions[body.triangles]
        foot, _ = measure.tri_closest_features(point, *corners.transpose(1, 0, 2))
        distances = np.linalg.norm(foot - point, axis=1)
        index = int(np.argmin(distances))
        if distances[index] < best:
            best = distances[index]
            a, b, c = corners[index]
            normal = np.cross(b-a, c-a)
            normal /= max(np.linalg.norm(normal), 1e-30)
            target = foot[index] + clearance * normal
    return target
