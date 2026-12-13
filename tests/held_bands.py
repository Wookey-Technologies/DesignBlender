# SPDX-License-Identifier: Apache-2.0
"""Skirts and body slices for held-band tests and measurements."""

import numpy as np

from designblender import solver
from designblender.blender.delaunay import cdt
from designblender.core import meshing
from designblender.core.document import Attachment, Seam, Span, new_garment
from designblender.core.editing import add_polygon
from designblender.core.fabrics import PRESETS

STEP = 1 / 120


def cylinder():
    angle = np.arange(64) * 2 * np.pi / 64
    ring = np.column_stack([.14 * np.cos(angle), .12 * np.sin(angle)])
    points = np.concatenate([np.column_stack([ring, np.full(64, z)]) for z in (0, 1.5)])
    faces = []
    for i in range(64):
        j = (i + 1) % 64
        faces += [(i, j, j + 64), (i, j + 64, i + 64)]
    faces += [(0, i + 1, i) for i in range(1, 63)]
    faces += [(64, i + 64, i + 65) for i in range(1, 63)]
    return solver.Body(points, np.array(faces))


def body_slice(body, height):
    triangles = body.positions[body.triangles]
    cuts = [[] for _ in triangles]
    for k in range(3):
        a, b = triangles[:, k], triangles[:, (k + 1) % 3]
        crossing = (a[:, 2] < height) != (b[:, 2] < height)
        a, b = a[crossing], b[crossing]
        points = (a + (b - a) * ((height - a[:, 2]) / (b[:, 2] - a[:, 2]))[:, None])[:, :2]
        for face, p in zip(np.flatnonzero(crossing), np.round(points, 9)):
            cuts[face].append(tuple(p))
    neighbors = {}
    for pair in cuts:
        if len(pair) == 2 and pair[0] != pair[1]:
            a, b = pair
            neighbors.setdefault(a, set()).add(b)
            neighbors.setdefault(b, set()).add(a)
    loops = []
    while neighbors:
        start = next(iter(neighbors))
        path, current = [start], start
        while current in neighbors:
            after = next(iter(neighbors[current]))
            neighbors[current].discard(after)
            if not neighbors[current]:
                del neighbors[current]
            neighbors[after].discard(current)
            if not neighbors[after]:
                del neighbors[after]
            path.append(after)
            current = after
            if after == start:
                break
        loops.append(np.array(path))
    area = lambda p: abs(np.sum(p[:-1, 0] * p[1:, 1] - p[1:, 0] * p[:-1, 1]))
    path = max(loops, key=area)
    if np.sum(path[:-1, 0] * path[1:, 1] - path[1:, 0] * path[:-1, 1]) < 0:
        path = path[::-1]
    return path


def skirt(distance=.02, ease=.03, fabric="Denim", body=None, gap=.02, offset=.012, height=.45, flare=.4):
    body = cylinder() if body is None else body
    path = body_slice(body, 1.05)
    lengths = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    circumference = lengths[-1]
    garment = new_garment("Held skirt")
    garment.particle_distance = distance
    for name, value in PRESETS[fabric].items():
        setattr(garment.fabrics[0], name, value)
    width, hem = (circumference + ease) / 2, (circumference + flare) / 2
    for name in ("Front", "Back"):
        add_polygon(garment, name, np.array([[-hem/2, 0], [hem/2, 0], [width/2, height], [-width/2, height]]))
    a, b = garment.pieces
    for first, second in ((1, 3), (3, 1)):
        garment.seams.append(Seam(garment.new_id("seam"), [Span(a.outline[first].id)],
                                 [Span(b.outline[second].id, 1, 0)]))
    garment.attachments.append(Attachment(garment.new_id("attachment"), "waist",
                                          [Span(p.outline[2].id) for p in garment.pieces]))
    mesh = meshing.build(garment, cdt)
    y = mesh.rest[:, 1] + height / 2
    widths = hem + (width - hem) * y / height
    fraction = (mesh.rest[:, 0] / widths + .5) / 2
    fraction = gap / circumference / 2 + fraction * (1 - 2 * gap / circumference)
    fraction += mesh.vertex_piece / 2
    xy = np.column_stack([np.interp(fraction * circumference, lengths, path[:, k]) for k in (0, 1)])
    center = (path.min(0) + path.max(0)) / 2
    radial = xy - center
    # Flared panels start clear of the body, with open side seams.
    scale = (2 * widths / circumference) + offset / np.linalg.norm(radial, axis=1)
    xy = center + radial * scale[:, None]
    positions = np.column_stack([xy, 1.05 - height + y])
    data, _ = solver.cloth_input(garment, mesh, positions)
    return garment, mesh, data, body


def comparison_skirt(distance, body=None):
    """The old solver used Denim's mean bend, with no buckling."""
    garment, mesh, data, body = skirt(distance=distance, body=body)
    denim = garment.fabrics[0]
    denim.bend_warp = denim.bend_weft = 37.5e-6
    denim.buckling = 0.
    data, _ = solver.cloth_input(garment, mesh, data.positions)
    return garment, mesh, data, body


def advance(sim, steps):
    for _ in range(steps):
        sim.step(STEP)


def rotation(angle):
    c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def turn(data, body, matrix):
    data.positions = data.positions @ matrix.T
    for hold in data.holds:
        hold.reference = hold.reference @ matrix.T
        hold.across = hold.across @ matrix.T
    return solver.Body(body.positions @ matrix.T, body.triangles)


def cuff():
    garment = new_garment("Held cuff")
    garment.particle_distance = .02
    radius, height = .07, .12
    width = 2 * np.pi * (radius + .004)
    add_polygon(garment, "Cuff", np.array([[0, 0], [width, 0], [width, height], [0, height]]))
    piece, = garment.pieces
    garment.seams.append(Seam(garment.new_id("seam"), [Span(piece.outline[1].id)],
                             [Span(piece.outline[3].id, 1, 0)]))
    garment.attachments.append(Attachment(garment.new_id("attachment"), "cuff", [Span(piece.outline[2].id)]))
    mesh = meshing.build(garment, cdt)
    x, y = mesh.rest.T
    angle = .025 + (x - x.min()) / width * (2 * np.pi - .05)
    positions = np.column_stack([.6 + y, (radius + .008) * np.cos(angle), .9 + (radius + .008) * np.sin(angle)])
    data, _ = solver.cloth_input(garment, mesh, positions)
    body = cylinder()
    body.positions = np.column_stack([body.positions[:, 2], body.positions[:, 0] / .14 * radius,
                                      .9 + body.positions[:, 1] / .12 * radius])
    return garment, mesh, data, body


def four_legged_body():
    axes = [np.array([-.6, -.4, .4, .6, 1.1, 1.3]), np.array([-.24, -.12, .12, .24]),
            np.array([0, .55, .7, 1., 1.16])]
    cells = set()
    for i in np.ndindex(*(len(a) - 1 for a in axes)):
        x, y, z = [(a[k] + a[k + 1]) / 2 for a, k in zip(axes, i)]
        trunk = x < .6 and z > .55
        legs = abs(x) > .4 and x < .6 and abs(y) > .12 and z < .55
        neck = .6 < x < 1.1 and abs(y) < .12 and .7 < z < 1.
        head = x > 1.1 and z > .7
        if trunk or legs or neck or head:
            cells.add(i)
    points, faces, ids = [], [], {}
    for cell in sorted(cells):
        for axis in range(3):
            u, v = (axis + 1) % 3, (axis + 2) % 3
            for side in (-1, 1):
                neighbor = list(cell)
                neighbor[axis] += side
                if tuple(neighbor) in cells:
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
                if side < 0:
                    face.reverse()
                faces.extend([(face[0], face[1], face[2]), (face[0], face[2], face[3])])
    return solver.Body(np.array(points), np.array(faces))
