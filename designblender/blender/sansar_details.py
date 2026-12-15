# SPDX-License-Identifier: Apache-2.0
"""Lay the visible fittings on each flat pattern for the Sansar texture bake."""

from dataclasses import replace

import numpy as np

from ..core import buttons, sewing, trims
from ..export import texture_bake
from . import button_mesh, colorway_look, fabric_look, game_bake, hardware_mesh


def _material(mat):
    """Linear RGB, roughness and metallic. Read constants without evaluating shaders."""
    if mat is None:
        return (.8, .8, .8, .5, 0.)
    node = game_bake.principled(mat.node_tree) if mat.use_nodes else None
    if node:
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
    low, high = points.min(axis=0), points.max(axis=0)
    bounds = np.array([[x, y] for x in (low[0], high[0]) for y in (low[1], high[1])])
    return points, indices, colors[np.minimum(slots, len(colors) - 1)], bounds


def _part(item, source):
    vertices, faces, colors, bounds = source
    matrix = np.zeros((3, 3))
    matrix[:2, :2] = hardware_mesh.pattern_matrix(item)
    matrix[2, 2] = item.scale[2]
    return texture_bake.Instance(vertices, faces, colors, matrix, (*item.position, item.lift),
                                 bounds @ matrix[:2, :2] + item.position)


def _polygons(points, faces, colors):
    # The generated button and trim meshes use quads and convex caps.
    corners, slots = [], []
    for i, face in enumerate(faces):
        for j in range(2, len(face)):
            corners.append((face[0], face[j-1], face[j]))
            slots.append(i)
    return points[np.asarray(corners, int).reshape(-1, 3)], colors[slots]


def _button_finishes(root, garment):
    # The slots belong to the first button or hole of each color, even
    # when a fastened button is drawn on a different piece.
    materials = dict(root.get(button_mesh._MATERIALS, {}))
    obj = button_mesh.find(root)
    if obj:
        for key, slot in zip(obj.data.get(button_mesh._SLOTS, ()), obj.material_slots):
            if slot.material:
                materials[key] = slot.material
    saved = root.get(button_mesh._COLORS, {})
    colors = {}
    for key, color, _ in buttons.material_items(garment):
        mat = materials.get(key)
        finish = _material(mat) if mat else (*color, button_mesh.ROUGHNESS, 0.)
        # Switching colorways updates only the base color in the slot.
        colors[key] = finish if tuple(saved.get(key, ())) == tuple(color) else (*color, *finish[3:])
    return colors


def _buttons(garment, piece, mounted, keys, finishes):
    # Give the existing button builder a flat surface. The atlas clips
    # stitches and rims at the actual outline and holes.
    p = replace(piece, buttons=mounted)
    # Keep all panels for the thread scale, but draw only this panel's parts.
    g = replace(garment, pieces=[p if q is piece else replace(q, buttons=[], buttonholes=[])
                                 for q in garment.pieces])
    low, high = np.min(list(p.points.values()), axis=0), np.max(list(p.points.values()), axis=0)
    x, y = low - np.linalg.norm(high - low)
    w, h = high + np.linalg.norm(high - low)
    rest = np.array([[(x, y), (w, y), (w, h)], [(x, y), (w, h), (x, h)]])
    surface = [p.id], np.zeros(2, int), rest, np.dstack((rest, np.zeros((2, 3))))
    points, faces, slots = buttons.hardware(g, surface)
    colors = []
    for sid, _, _ in buttons.material_items(g):
        item, dot, part = sid.partition('.')
        colors.append(finishes[keys[item] + dot + part])
    return _polygons(points, faces, np.asarray(colors)[slots])


def collect(root, garment, looks, warnings, mesh=None):
    """Add triangles in local pattern meters to each exported piece's look."""
    mounted = {pid: [] for pid in looks}
    meshes = {}
    for pid, look in looks.items():
        piece = garment.piece(pid)
        for item in piece.hardware:
            source = hardware_mesh.mesh_for(root, item)
            if source is None or not source.polygons:
                warnings.append(f'{item.name}: no mesh to bake into the Sansar textures.')
                continue
            if source not in meshes:
                meshes[source] = _source(source)
            look.details.append(_part(item, meshes[source]))
        for button in piece.buttons:
            if button.fastened:
                target, hole = buttons.find(garment, button.hole)
                if target.id in mounted:
                    mounted[target.id].append(replace(button, position=hole.position))
                    continue
            mounted[pid].append(button)
    keys = buttons.material_keys(garment)
    finishes = _button_finishes(root, garment) if keys else {}
    for pid, row in mounted.items():
        p = garment.piece(pid)
        if row or p.buttonholes:
            looks[pid].details.append(_buttons(garment, p, row, keys, finishes))
    if mesh is not None and garment.trims and any(s.zipper for s in garment.seams):
        # The slider snaps to a stitch. Use the last actual joined pair.
        ends = {}
        for run in sewing.sewn_runs(garment, mesh):
            if run.fractions is not None:
                ends[run.seam] = max(ends.get(run.seam, 0.), run.fractions[-1])
        seams = [replace(s, zipper=replace(s.zipper, closed=ends.get(s.id, 0.))) if s.zipper else s
                 for s in garment.seams]
        garment = replace(garment, seams=seams)
    for trim in garment.trims:
        for path in trims.paths(garment, trim, both_sides=True):
            if path.piece not in looks:
                continue
            zeros = np.zeros(len(path.points))
            mesh = trims.sweep(np.column_stack((path.points, zeros)),
                               np.tile((0., 0., 1.), (len(zeros), 1)),
                               np.column_stack((path.inward, zeros)), trim.width, trim.kind,
                               closed=bool(np.linalg.norm(path.points[0]-path.points[-1]) < 1e-9))
            fabric = trim.fabric or garment.piece(path.fabric_piece).fabric or garment.default_fabric
            mat = colorway_look.material(root, fabric, garment.current_colorway)
            node = fabric_look.node(mat, fabric_look.SURFACE)
            rough = node.inputs['Roughness'].default_value if node else .8
            colors = np.tile((*trim.color, rough, 0.), (len(mesh.faces), 1))
            looks[path.piece].details.append(_polygons(mesh.positions, mesh.faces, colors))
