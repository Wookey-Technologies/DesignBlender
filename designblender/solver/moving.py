# SPDX-License-Identifier: Apache-2.0
"""Surface frames for animation. No rig, species or body axis is assumed."""

import numpy as np

from ..core import measure
from . import Body, SolverError


def same_topology(before, after):
    if (len(before) != len(after) or any(
            a.positions.shape != b.positions.shape or not np.array_equal(a.triangles, b.triangles)
            for a, b in zip(before, after))):
        raise SolverError("The body changed its topology. Keep the same points and faces throughout the animation.")
    if any(not np.isfinite(b.positions).all() for b in after):
        raise SolverError("The animated body has invalid coordinates.")


def surface(bodies):
    vertices, triangles, offset = [], [], 0
    for body in bodies:
        vertices.append(body.positions)
        triangles.append(body.triangles + offset)
        offset += len(body.positions)
    return (np.concatenate(vertices), np.concatenate(triangles)) if bodies else (
        np.empty((0, 3)), np.empty((0, 3), int))


def diagnostics(data, bodies, positions):
    from ..core import checks
    from . import components
    inside, deepest = set(), 0
    for body in bodies:
        labels = components(len(body.positions), body.triangles)
        for label in np.unique(labels):
            chosen = body.triangles[labels[body.triangles[:, 0]] == label]
            ids, remap = np.unique(chosen, return_inverse=True)
            if len(chosen):
                finding = checks.check_body_penetration(body.positions[ids], remap.reshape(-1, 3), positions)
                inside.update(finding.vertices.tolist())
                deepest = max(deepest, finding.detail['deepest'])
    crossing = checks.check_cloth_crossings(positions, data.triangles, data.seams)
    return dict(inside=len(inside), crossings=crossing.detail['pairs'], deepest_mm=deepest*1000)


def basis(corners):
    u = corners[:, 1] - corners[:, 0]
    n = np.cross(u, corners[:, 2] - corners[:, 0])
    u /= np.maximum(np.linalg.norm(u, axis=1)[:, None], 1e-30)
    n /= np.maximum(np.linalg.norm(n, axis=1)[:, None], 1e-30)
    return np.stack((u, np.cross(n, u), n), axis=2)


class Binding:
    def __init__(self, points, bodies, clearance=None):
        vertices, triangles = surface(bodies)
        corners = vertices[triangles]
        indices, weights, offsets = [], [], []
        for point in points:
            feet, _ = measure.tri_closest_features(point, *corners.transpose(1, 0, 2))
            face = int(np.argmin(np.linalg.norm(feet - point, axis=1)))
            tri = corners[face]
            uv = np.linalg.lstsq((tri[1:] - tri[0]).T, feet[face] - tri[0], rcond=None)[0]
            frame = basis(tri[None])[0]
            indices.append(triangles[face])
            weights.append(np.r_[1 - uv.sum(), uv])
            offsets.append(frame.T @ (point - feet[face]) if clearance is None else (0, 0, clearance))
        self.triangles = np.asarray(indices, int).reshape(-1, 3)
        self.weights = np.asarray(weights).reshape(-1, 3)
        self.offsets = np.asarray(offsets).reshape(-1, 3)

    def positions(self, bodies):
        vertices, _ = surface(bodies)
        corners = vertices[self.triangles]
        return (np.einsum('ij,ijk->ik', self.weights, corners)
                + np.einsum('ijk,ik->ij', basis(corners), self.offsets))


class Motion:
    def __init__(self, data, bodies, clearance):
        self.data, self.bodies = data, bodies
        self.holds = Binding(np.concatenate([h.reference for h in data.holds]), bodies, clearance) if bodies and data.holds else None
        self.pins = []
        from .point_holds import body_target
        for pin in data.pins:
            points = pin.target + pin.offsets
            if pin.body and bodies:
                points = body_target(pin.target, bodies, clearance) + pin.offsets
                self.pins.append(Binding(points, bodies))
            else:
                self.pins.append(points)

    def targets(self, bodies, matrix):
        ids, stiffness, positions = [], [], []
        for pin, binding in zip(self.data.pins, self.pins):
            points = (binding.positions(bodies) if isinstance(binding, Binding)
                      else binding @ matrix[:3, :3].T + matrix[:3, 3])
            ids.extend(pin.patch.vertices)
            stiffness.extend(pin.patch.stiffness)
            positions.extend(points)
        frozen = self.data.positions @ matrix[:3, :3].T + matrix[:3, 3]
        return ids, stiffness, np.asarray(positions).reshape(-1, 3), frozen
