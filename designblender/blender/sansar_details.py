# SPDX-License-Identifier: Apache-2.0
"""Lay the visible fittings on each flat pattern for the Sansar texture bake."""

from dataclasses import replace

import numpy as np

from ..core import buttons, trims
from . import hardware_mesh


def _material(mat):
    """Linear RGB, roughness and metallic. Read constants without evaluating shaders."""
    if mat is None:
        return (.8, .8, .8, .5, 0.)
    if mat.use_nodes:
        for node in mat.node_tree.nodes:
            if node.type == 'BSDF_PRINCIPLED':
                color, rough, metal = (node.inputs[key] for key in ('Base Color', 'Roughness', 'Metallic'))
                return (*color.default_value[:3], rough.default_value, metal.default_value)
    return (*mat.diffuse_color[:3], mat.roughness, mat.metallic)


def _source(mesh):
    points = np.empty((len(mesh.vertices), 3), np.float32)
    mesh.vertices.foreach_get('co', points.ravel())
    indices = np.empty((len(mesh.loop_triangles), 3), np.int32)
    mesh.loop_triangles.foreach_get('vertices', indices.ravel())
    slots = np.empty(len(indices), np.int32)
    mesh.loop_triangles.foreach_get('material_index', slots)
    colors = np.array([_material(m) for m in mesh.materials] + [_material(None)])
    return points, indices, colors[np.minimum(slots, len(colors) - 1)]


def _part(item, source):
    vertices, faces, colors = source
    c, s = np.cos(item.rotation), np.sin(item.rotation)
    points = vertices * item.scale
    if item.side == 'back':
        points[:, 1] *= -1
    points[:, :2] = points[:, :2] @ ((c, s), (-s, c)) + item.position
    points[:, 2] += item.lift
    return points[faces], colors


def _polygons(points, faces, colors):
    # The generated button and trim meshes use quads and convex caps.
    corners, slots = [], []
    for i, face in enumerate(faces):
        for j in range(2, len(face)):
            corners.append((face[0], face[j-1], face[j]))
            slots.append(i)
    return points[np.asarray(corners, int).reshape(-1, 3)], colors[slots]


def _buttons(garment, piece, mounted):
    # Give the existing button builder a flat surface. The atlas clips
    # stitches and rims at the actual outline and holes.
    p = replace(piece, buttons=mounted)
    g = replace(garment, pieces=[p])
    low, high = np.min(list(p.points.values()), axis=0), np.max(list(p.points.values()), axis=0)
    x, y = low - np.linalg.norm(high - low)
    w, h = high + np.linalg.norm(high - low)
    rest = np.array([[(x, y), (w, y), (w, h)], [(x, y), (w, h), (x, h)]])
    surface = [p.id], np.zeros(2, int), rest, np.dstack((rest, np.zeros((2, 3))))
    points, faces, slots = buttons.hardware(g, surface)
    colors = np.array([(*color, .45, 0.) for _, color, _ in buttons.material_items(g)])
    return _polygons(points, faces, colors[slots])


def collect(root, garment, looks, warnings):
    """Add triangles in local pattern meters to each exported piece's look."""
    mounted = {pid: [] for pid in looks}
    meshes = {}
    for pid, look in looks.items():
        piece = garment.piece(pid)
        for item in piece.hardware:
            mesh = hardware_mesh.mesh_for(root, item)
            if mesh is None or not mesh.polygons:
                warnings.append(f'{item.name}: no mesh to bake into the Sansar textures.')
                continue
            if mesh not in meshes:
                meshes[mesh] = _source(mesh)
            look.details.append(_part(item, meshes[mesh]))
        for button in piece.buttons:
            if button.fastened:
                target, hole = buttons.find(garment, button.hole)
                if target.id in mounted:
                    mounted[target.id].append(replace(button, position=hole.position, fastened=False))
                    continue
            mounted[pid].append(button)
    for pid, row in mounted.items():
        p = garment.piece(pid)
        if row or p.buttonholes:
            looks[pid].details.append(_buttons(garment, p, row))
    for trim in garment.trims:
        for path in trims.paths(garment, trim):
            if path.piece not in looks:
                continue
            zeros = np.zeros(len(path.points))
            mesh = trims.sweep(np.column_stack((path.points, zeros)),
                               np.tile((0., 0., 1.), (len(zeros), 1)),
                               np.column_stack((path.inward, zeros)), trim.width, trim.kind,
                               closed=bool(np.linalg.norm(path.points[0]-path.points[-1]) < 1e-9))
            fabric = trim.fabric or garment.piece(path.fabric_piece).fabric or garment.default_fabric
            rough = next((v.roughness for key, v in looks.items()
                          if (garment.piece(key).fabric or garment.default_fabric) == fabric), .8)
            colors = np.tile((*trim.color, rough, 0.), (len(mesh.faces), 1))
            looks[path.piece].details.append(_polygons(mesh.positions, mesh.faces, colors))
