# SPDX-License-Identifier: Apache-2.0
"""Read the fittings' finishes and lay baked details on each flat pattern."""

from dataclasses import replace

import numpy as np

from ..core import buttons, sewing, trims
from ..export import texture_bake
from . import button_mesh, colorway_look, fabric_look, game_bake, hardware_mesh, sansar_choices, sansar_light, trim_mesh


def _material(mat):
    """Linear RGB, roughness and metallic. Read constants without evaluating shaders."""
    if mat is None:
        return (.8, .8, .8, .5, 0.)
    node = game_bake.principled(mat.node_tree) if mat.use_nodes else None
    if node:
        color, rough, metal = (node.inputs[key] for key in ('Base Color', 'Roughness', 'Metallic'))
        return (*color.default_value[:3], rough.default_value, metal.default_value)
    return (*mat.diffuse_color[:3], mat.roughness, mat.metallic)


def _source(mesh, bounds=None):
    points = np.empty((len(mesh.vertices), 3), np.float32)
    mesh.vertices.foreach_get('co', points.ravel())
    indices = np.empty((len(mesh.loop_triangles), 3), np.int32)
    mesh.loop_triangles.foreach_get('vertices', indices.ravel())
    slots = np.empty(len(indices), np.int32)
    mesh.loop_triangles.foreach_get('material_index', slots)
    colors = np.array([_material(m) for m in mesh.materials] + [_material(None)])
    limits = sansar_light.face_bounds(points, indices)
    if bounds is not None:
        bounds[mesh.session_uid] = limits
    low, high = limits
    corners = np.array([[x, y] for x in (low[0], high[0]) for y in (low[1], high[1])])
    return points, indices, colors[np.minimum(slots, len(colors) - 1)], corners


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


def _image_node(socket, uv):
    """Follow the image outputs the glTF writer can represent exactly."""
    link = socket.links[0]
    node = link.from_node
    channel = 'Color'
    if socket.name == 'Alpha':
        # Blender recognizes a threshold on image alpha as glTF MASK.
        if node.type != 'MATH' or node.operation not in ('ROUND', 'GREATER_THAN'):
            return None
        if node.operation == 'GREATER_THAN':
            cutoff = node.inputs[1]
            if cutoff.is_linked or not 0 <= cutoff.default_value <= 1:
                return None
        socket = node.inputs[0]
        channel = 'Alpha'
    elif socket.name == 'Normal':
        if (node.type != 'NORMAL_MAP' or node.space != 'TANGENT' or node.uv_map not in ('', uv)
                or node.inputs['Strength'].is_linked or node.inputs['Strength'].default_value != 1):
            return None
        socket = node.inputs['Color']
    elif socket.name not in ('Base Color', 'Roughness', 'Metallic', 'Emission Color'):
        return None
    if not socket.is_linked:
        return None
    link = socket.links[0]
    node = link.from_node
    if (node.type != 'TEX_IMAGE' or link.from_socket.identifier != channel
            or node.extension != 'REPEAT' or node.projection != 'FLAT'):
        return None
    if node.inputs['Vector'].is_linked:
        coords = node.inputs['Vector'].links[0].from_node
        if coords.type != 'UVMAP' or coords.uv_map not in ('', uv):
            return None
    return node


def supported(mat, uv, *, button=False, warnings=None):
    """Can the part keep this shader with a single UV map, or constants only?"""
    if not mat.use_nodes:
        return True
    shader = game_bake.principled(mat.node_tree)
    output = mat.node_tree.get_output_node('CYCLES')
    if not shader or output.inputs['Volume'].is_linked or output.inputs['Displacement'].is_linked:
        return False
    if tuple(shader.inputs['Specular Tint'].default_value[:3]) != (1., 1., 1.):
        return False
    for key, default in (('Alpha', 1.), ('IOR', 1.5), ('Specular IOR Level', .5), ('Transmission Weight', 0.),
                         ('Coat Weight', 0.), ('Sheen Weight', 0.), ('Anisotropic', 0.),
                         ('Subsurface Weight', 0.), ('Thin Film Thickness', 0.)):
        if key in shader.inputs and not shader.inputs[key].is_linked and shader.inputs[key].default_value != default:
            return False
    strength = shader.inputs['Emission Strength'].default_value
    emission = max(shader.inputs['Emission Color'].default_value[:3]) * strength
    if strength > 1 or emission > 1 or (button and emission):
        return False
    for socket in shader.inputs:
        if not socket.is_linked:
            continue
        node = _image_node(socket, uv) if uv else None
        if node is None:
            return False
        image = node.image
        if not image or not all(image.size) or not len(image.pixels):
            if warnings is not None:
                name = image.name if image else node.name
                warnings.append(f'{mat.name}: the image {name} could not be read.')
            return False
    return True


def button_finishes(root, garment, rigid=(), warnings=None):
    # The slots belong to the first button or hole of each color, even
    # when a fastened button is drawn on a different piece.
    materials = dict(root.get(button_mesh._MATERIALS, {}))
    obj = button_mesh.find(root)
    groups = buttons.material_keys(garment)
    if obj:
        # The preview records one group per item in document order.
        # A named look can split or merge colors independently of these slots.
        preview = obj.data.get(button_mesh.GROUPS, ())
        if len(preview) == len(groups):
            groups = dict(zip(groups, preview))
        for key, slot in zip(obj.data.get(button_mesh._SLOTS, ()), obj.material_slots):
            if slot.material:
                materials[key] = slot.material
    saved = root.get(button_mesh._COLORS, {})
    colors, warned = {}, set()
    for key, color, _ in buttons.material_items(garment, shared=False):
        item, dot, suffix = key.partition('.')
        slot = groups[item] + dot + suffix
        mat = materials.get(slot)
        if mat and mat not in warned and key.removesuffix('.holes') in rigid and not supported(mat, None, button=True):
            warnings.append(f'Button: simplified material {mat.name} for Sansar.')
            warned.add(mat)
        finish = _material(mat) if mat else (*color, button_mesh.ROUGHNESS, 0.)
        # Switching colorways updates only the base color in the slot.
        colors[key] = finish if tuple(saved.get(slot, ())) == tuple(color) else (*color, *finish[3:])
    return colors


def _buttons(garment, piece, mounted, finishes, thread_only):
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
    points, faces, slots = buttons.hardware(g, surface, thread_only=thread_only, shared=False)
    colors = [finishes[sid] for sid, _, _ in buttons.material_items(g, shared=False)]
    return _polygons(points, faces, np.asarray(colors)[slots])


def _trim_finish(root, trim, fabric, colorway):
    """Roughness and metallic of the fabric, or of a trim given another metallic by hand."""
    mat = colorway_look.material(root, fabric, colorway)
    node = fabric_look.node(mat, fabric_look.SURFACE)
    finish = node.inputs['Roughness'].default_value if node else .8, fabric_look.metallic(mat)
    own = trim_mesh.edited(root, trim.id + '.' + fabric)
    if own:
        *_, rough, metallic = _material(own)
        if metallic != finish[1]:
            return rough, metallic
    return finish


def collect(root, garment, looks, warnings, mesh=None, *, bounds=None):
    """Add triangles in local pattern meters to each exported piece's look."""
    mounted = {pid: [] for pid in looks}
    thread_only = set()
    meshes = {}
    for pid, look in looks.items():
        piece = garment.piece(pid)
        for item in piece.hardware:
            if not sansar_choices.baked(root, item):
                continue
            source = hardware_mesh.mesh_for(root, item)
            if source is None or not source.polygons:
                warnings.append(f'{item.name}: no mesh to bake into the Sansar textures.')
                continue
            if source not in meshes:
                meshes[source] = _source(source, bounds)
            look.details.append(_part(item, meshes[source]))
        for button in piece.buttons:
            if not sansar_choices.baked(root, button):
                thread_only.add(button.id)
            if button.fastened:
                target, hole = buttons.find(garment, button.hole)
                if target.id not in mounted:
                    warnings.append(f'{button.id}: button left out because its buttonhole is missing from the export.')
                    continue
                mounted[target.id].append(replace(button, position=hole.position))
                continue
            mounted[pid].append(button)
    finishes = button_finishes(root, garment) if any(buttons.items(p) for p in garment.pieces) else {}
    for pid, row in mounted.items():
        p = garment.piece(pid)
        if row or p.buttonholes:
            looks[pid].details.append(_buttons(garment, p, row, finishes, thread_only))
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
            finish = _trim_finish(root, trim, fabric, garment.current_colorway)
            colors = np.tile((*trim.color, *finish), (len(mesh.faces), 1))
            looks[path.piece].details.append(_polygons(mesh.positions, mesh.faces, colors))
