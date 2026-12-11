# SPDX-License-Identifier: Apache-2.0
"""Topstitching on the visible cloth surface."""
import numpy as np
from . import surface_parts
from ..core import drape, stitches

MARK = 'designblender_thread'
_HAS = 'designblender_has_thread'
_MATERIALS = 'designblender_thread_materials'
_COLORS = 'designblender_thread_colors'
_SLOTS = 'designblender_thread_slots'
NAME = 'Topstitching'
ROUGHNESS = .7
SHARED = False

from .surface_parts import refresh, moved, _surface, _tick, _restore, _dirty, _active


def find(root):
    return surface_parts.find(root, MARK)


def _remove(root):
    import sys
    surface_parts.remove(root, sys.modules[__name__])


def items(garment):
    return [(s.id, s.color, s.name + ' Thread') for s in garment.stitches]


def geometry(garment, surface, cache):
    return _thread(garment, surface)


def _thread(garment, surface):
    pieces, own, flat, solid = surface
    positions, faces, material = [], [], []
    count = 0
    angle = np.arange(6) * np.pi / 3
    ring_side, ring_height = np.cos(angle), np.sin(angle)
    slots = {s.id: i for i, s in enumerate(garment.stitches)}
    for piece in garment.pieces:
        if piece.id not in pieces or piece.state == 'off':
            continue
        data = stitches.segments(garment, piece.id)
        if not len(data.positions):
            continue
        mask = own == pieces.index(piece.id)
        rest, cloth = flat[mask], solid[mask]
        if not len(rest):
            continue
        arm = data.positions[:, 1] - data.positions[:, 0]
        size = np.linalg.norm(arm, axis=1)
        radius = data.thickness / 2
        # Two tips and four rings make a small, smooth capsule with six sides.
        inset = np.minimum(radius / size, 1 / 3)
        fractions = np.column_stack((np.zeros(len(size)), .3*inset, inset,
                                      1-inset, 1-.3*inset, np.ones(len(size))))
        points = data.positions[:, :1] + fractions[..., None] * arm[:, None]
        triangles = np.arange(rest.size // 2).reshape(-1, 3)
        found, weights = drape._locate(rest.reshape(-1, 2), triangles, points.reshape(-1, 2))
        valid = (found.reshape(-1, 6) >= 0).all(axis=1)
        if not valid.any():
            continue
        found = found.reshape(-1, 6)[valid]
        weights = weights.reshape(-1, 6, 3)[valid]
        corners = cloth[found]
        centers = (corners * weights[..., None]).sum(axis=2)
        normal = np.cross(corners[:, :, 1]-corners[:, :, 0], corners[:, :, 2]-corners[:, :, 0])
        normal /= np.maximum(np.linalg.norm(normal, axis=2, keepdims=True), 1e-30)
        tangent = np.gradient(centers, axis=1)
        side = np.cross(tangent, normal)
        side /= np.maximum(np.linalg.norm(side, axis=2, keepdims=True), 1e-30)
        r = radius[valid, None, None, None] * np.array([.7, 1, 1, .7])[None, :, None, None]
        rings = centers[:, 1:5, None] + r * (side[:, 1:5, None]*ring_side[None, None, :, None]
                                           + normal[:, 1:5, None]*ring_height[None, None, :, None])
        verts = np.concatenate((centers[:, :1], rings.reshape(-1, 24, 3), centers[:, -1:]), axis=1)
        template = [[0, 1+(k+1)%6, 1+k] for k in range(6)]
        template += [[1+j*6+k, 1+j*6+(k+1)%6, 1+(j+1)*6+(k+1)%6, 1+(j+1)*6+k]
                     for j in range(3) for k in range(6)]
        template += [[25, 19+k, 19+(k+1)%6] for k in range(6)]
        template = [face[::-1] for face in template]
        for index in range(len(verts)):
            faces.extend([[count + index*26 + v for v in face] for face in template])
        positions.append(verts.reshape(-1, 3))
        material.extend(np.repeat([slots[str(sid)] for sid in data.ids[valid]], len(template)))
        count += verts.size // 3
    return (np.concatenate(positions) if positions else np.empty((0, 3))), faces, material
