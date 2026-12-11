# SPDX-License-Identifier: Apache-2.0
"""Small bodies and garments for collision regressions."""

import bmesh
import numpy as np

from designblender import solver
from designblender.blender.delaunay import cdt
from designblender.core import meshing
from designblender.core.document import Attachment, Seam, Span, new_garment
from designblender.core.editing import add_polygon


def cells(axes, occupied):
    points, faces, ids = [], [], {}
    for cell in sorted(occupied):
        for axis in range(3):
            u, v = (axis + 1) % 3, (axis + 2) % 3
            for side in (-1, 1):
                neighbor = list(cell)
                neighbor[axis] += side
                if tuple(neighbor) in occupied:
                    continue
                face = []
                for du, dv in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    corner = list(cell)
                    corner[axis] += side > 0
                    corner[u] += du
                    corner[v] += dv
                    point = tuple(a[k] for a, k in zip(axes, corner))
                    if point not in ids:
                        ids[point] = len(points)
                        points.append(point)
                    face.append(ids[point])
                faces.append(face if side > 0 else face[::-1])
    bm = bmesh.new()
    verts = [bm.verts.new(p) for p in points]
    for face in faces:
        bm.faces.new([verts[k] for k in face])
    return bm


def human(cut=False):
    axes = [np.array([-.38, -.30, -.12, -.025, .025, .12, .30, .38]),
            np.array([-.08, -.04, .04, .08]),
            np.array([0, .42, .66, .74, .82, .88, 1.])]
    occupied = set()
    for cell in np.ndindex(*(len(a) - 1 for a in axes)):
        x, y, z = [(a[k] + a[k+1]) / 2 for a, k in zip(axes, cell)]
        torso = abs(x) < .12 and .42 < z < .82
        legs = .025 < abs(x) < .12 and z < .42
        neck = abs(x) < .025 and abs(y) < .04 and .82 < z < .88
        head = abs(x) < .12 and z > .88
        arms = abs(x) > .12 and abs(y) < .04 and .66 < z < .74
        if torso or legs or neck or head or arms:
            occupied.add(cell)
    bm = cells(axes, occupied)
    if cut:
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.co.z > .83 or abs(v.co.x) > .31], context="VERTS")
    return bm


def trousers(scale):
    garment = new_garment("Trousers")
    garment.particle_distance = .055 * scale
    outline = np.array([[-.30, 0], [-.025, 0], [0, .24], [.025, 0], [.30, 0], [.32, .53], [-.32, .53]]) * scale
    for name in ("Front", "Back"):
        add_polygon(garment, name, outline)
    a, b = garment.pieces
    for side in (1, 2, 4, 6):
        garment.seams.append(Seam(garment.new_id("seam"), [Span(a.outline[side].id)],
                                 [Span(b.outline[side].id)]))
    garment.attachments.append(Attachment(garment.new_id("attachment"), "waist",
                                          [Span(p.outline[5].id) for p in garment.pieces], width=.025 * scale))
    mesh = meshing.build(garment, cdt)
    x, z = mesh.rest.T / scale
    # The flat pattern is centered by add_polygon.
    z += .53 / 2
    outer = .30 + .02 * z / .53
    inner = np.maximum(0, .025 * (1 - z / .24))
    u = np.clip((np.abs(x) - inner) / (outer - inner), 0, 1)
    leg_x = np.sign(x) * (.0725 - .063 * np.cos(np.pi * u))
    leg_y = .105 * np.sin(np.pi * u)
    angle = x / outer * np.pi / 2
    hip_x, hip_y = .17 * np.sin(angle), .115 * np.cos(angle)
    blend = np.clip((z - .24) / .22, 0, 1)
    positions = np.column_stack([leg_x * (1-blend) + hip_x * blend,
                                 np.where(mesh.vertex_piece == 0, -1, 1) * (leg_y * (1-blend) + hip_y * blend),
                                 z + .02]) * scale
    garment.fabrics[0].thickness = .0006 * min(1, scale)
    return mesh, solver.cloth_input(garment, mesh, positions)[0]


def tube(scale, center=(0, 0), radii=(.17, .13), bottom=.3, top=.56, loop=False, distance=.05):
    garment = new_garment("Neck loop" if loop else "Skirt")
    garment.particle_distance = distance * scale
    radius = max(radii)
    width, height = 2 * np.pi * radius * scale, (top - bottom) * scale
    piece = add_polygon(garment, garment.name, np.array([[0, 0], [width, 0], [width, height], [0, height]]))
    garment.seams.append(Seam(garment.new_id("seam"), [Span(piece.outline[1].id)],
                             [Span(piece.outline[3].id, 1, 0)]))
    garment.attachments.append(Attachment(garment.new_id("attachment"), "held edge",
                                          [Span(piece.outline[2].id)], width=.025 * scale))
    garment.fabrics[0].thickness = .0006 * min(1, scale)
    mesh = meshing.build(garment, cdt)
    x, z = mesh.rest.T
    angle = .025 + (x - x.min()) / width * (2 * np.pi - .05)
    positions = np.column_stack([(center[0] + radii[0] * np.cos(angle)) * scale,
                                 (center[1] + radii[1] * np.sin(angle)) * scale,
                                 (bottom + (z / scale + (top-bottom)/2)) * scale])
    return mesh, solver.cloth_input(garment, mesh, positions)[0]
