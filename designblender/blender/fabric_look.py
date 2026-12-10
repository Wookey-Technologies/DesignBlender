# SPDX-License-Identifier: Apache-2.0
"""Fabric materials and pattern UVs kept with the garment."""

import bpy
import numpy as np
from bpy.app.handlers import persistent

from ..core import document, fabrics
from . import graphic_look, shape_object, store

image_for_graphic = graphic_look.image_for_graphic

MATERIALS = "designblender_fabric_materials"
_OWNER = "designblender_material_owner"
_COLORS = "designblender_fabric_colors"
SLOTS = "designblender_fabric_slots"
SURFACE = "Fabric Surface"
TINT = "Fabric Color"
TEXTURE = "Fabric Texture"
MAPPING = "Fabric Size"
UV = "Fabric Pattern"
_cache = {}
_waiting = set()  # names of garments to refresh once their mesh leaves Edit Mode


def node(material, name):
    return material.node_tree.nodes.get(name) if material and material.use_nodes else None


def material(root, fabric_id):
    """The linked material, including a replacement in the garment's slot."""
    obj = shape_object.find(root)
    if obj is not None:
        ids = list(obj.data.get(SLOTS, ()))
        if fabric_id in ids:
            index = ids.index(fabric_id)
            if index < len(obj.material_slots) and obj.material_slots[index].material:
                return obj.material_slots[index].material
    return root.get(MATERIALS, {}).get(fabric_id)


def _new(fabric):
    mat = bpy.data.materials.new(fabric.name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    uv = nodes.new("ShaderNodeUVMap")
    uv.name, uv.uv_map, uv.location = UV, "Pattern", (-800, 0)
    mapping = nodes.new("ShaderNodeMapping")
    mapping.name, mapping.location = MAPPING, (-600, 0)
    mapping.inputs["Scale"].default_value = (10, 10, 1)
    image = nodes.new("ShaderNodeTexImage")
    image.name, image.extension, image.location = TEXTURE, "REPEAT", (-350, 0)
    tint = nodes.new("ShaderNodeMixRGB")
    tint.name, tint.blend_type, tint.location = TINT, "MULTIPLY", (-50, 0)
    tint.inputs[0].default_value = 0
    tint.inputs[1].default_value = (*fabric.color, 1)
    surface = nodes.new("ShaderNodeBsdfPrincipled")
    surface.name, surface.location = SURFACE, (180, 0)
    surface.inputs["Base Color"].default_value = (*fabric.color, 1)
    surface.inputs["Roughness"].default_value = 0.8
    output = nodes.new("ShaderNodeOutputMaterial")
    output.location = (500, 0)
    links.new(uv.outputs["UV"], mapping.inputs["Vector"])
    links.new(mapping.outputs["Vector"], image.inputs["Vector"])
    links.new(image.outputs["Color"], tint.inputs[2])
    links.new(tint.outputs[0], surface.inputs["Base Color"])
    links.new(surface.outputs[0], output.inputs["Surface"])
    mat.diffuse_color = (*fabric.color, 1)
    return mat


def make_local(root):
    """Give a duplicated root its own materials on its first edit."""
    if MATERIALS not in root:
        return
    old = dict(root[MATERIALS].items())
    shared = any(other != root and MATERIALS in other
                 and any(mat in other[MATERIALS].values() for mat in old.values())
                 for other in bpy.data.objects if store.is_root(other))
    if root.get(_OWNER) == root and not shared:
        return
    copies = {fid: mat.copy() for fid, mat in old.items()}
    for mat in copies.values():
        graphic_look.make_local(mat)
    root[MATERIALS] = copies
    root[_OWNER] = root
    from . import finished_mesh
    for obj in (shape_object.find(root), finished_mesh.find(root)):
        if obj is None:
            continue
        if obj.data.users > 1:
            obj.data = obj.data.copy()
        for index, fid in enumerate(obj.data.get(SLOTS, ())):
            if index < len(obj.material_slots) and obj.material_slots[index].material == old.get(fid):
                obj.material_slots[index].material = copies[fid]


def ensure(root, fabric):
    """Create a fabric's material when its first field is edited."""
    make_local(root)
    if MATERIALS not in root:
        root[MATERIALS] = {}
        root[_OWNER] = root
    if _COLORS not in root:
        root[_COLORS] = {}
    if fabric.id not in root[_COLORS]:
        root[_COLORS][fabric.id] = fabric.color
    current = material(root, fabric.id)
    if current is None:
        current = _new(fabric)
    if root[MATERIALS].get(fabric.id) != current:
        root[MATERIALS][fabric.id] = current
    return current


def duplicate(root, source, target):
    mat = ensure(root, source).copy()
    graphic_look.make_local(mat)
    mat.name = target.name
    root[MATERIALS][target.id] = mat
    root[_COLORS][target.id] = target.color


def width(mat):
    mapping = node(mat, MAPPING)
    scale = mapping.inputs["Scale"].default_value.x if mapping else 10
    return 1 / scale if scale else 0.1


def set_width(mat, meters):
    scale = node(mat, MAPPING).inputs["Scale"].default_value
    image = node(mat, TEXTURE)
    image = image.image if image else None
    aspect = image.size[0] / image.size[1] if image and image.size[1] else 1
    wanted = (1 / meters, aspect / meters, scale.z)
    if tuple(scale) != tuple(np.float32(wanted)):
        scale[:] = wanted


def set_image(mat, image):
    tex, tint = node(mat, TEXTURE), node(mat, TINT)
    if tex.image != image:
        tex.image = image
    factor = float(image is not None)
    if tint.inputs[0].default_value != factor:
        tint.inputs[0].default_value = factor
    if node(mat, MAPPING):
        set_width(mat, width(mat))


def _color(mat, fabric):
    rgba = tuple(np.float32((*fabric.color, 1)))
    surface, tint = node(mat, SURFACE), node(mat, TINT)
    if surface and tuple(surface.inputs["Base Color"].default_value) != rgba:
        surface.inputs["Base Color"].default_value = rgba
    if tint and tuple(tint.inputs[1].default_value) != rgba:
        tint.inputs[1].default_value = rgba
    artwork = node(mat, graphic_look.GROUP)
    if artwork and artwork.get(graphic_look._MANAGED) and not artwork.inputs[0].is_linked:
        if tuple(artwork.inputs[0].default_value) != rgba:
            artwork.inputs[0].default_value = rgba
    if tuple(mat.diffuse_color) != rgba:
        mat.diffuse_color = rgba


def refresh(root, garment):
    """Update appearance in place. An unchanged garment writes nothing."""
    graphic_look.prune(root, garment)
    obj = shape_object.find(root)
    if obj is None and MATERIALS not in root:
        return
    links = root.get(MATERIALS, {})
    removed = []
    if _COLORS not in root:
        root[_COLORS] = {}
    colors = root[_COLORS]
    ids = {f.id for f in garment.fabrics}
    for fid in list(links):
        if fid not in ids:
            removed.append(links[fid])
            del links[fid]
            if fid in colors:
                del colors[fid]
    for fabric in garment.fabrics:
        mat = material(root, fabric.id)
        if mat is None and obj is not None:
            mat = ensure(root, fabric)
        if mat is not None:
            if links.get(fabric.id) != mat:
                removed.append(links.get(fabric.id))
                root[MATERIALS][fabric.id] = mat
            # Track document colors per fabric, even when a user shares a material.
            if tuple(colors.get(fabric.id, fabric.color)) != tuple(fabric.color):
                _color(mat, fabric)
            if fabric.id not in colors or tuple(colors[fabric.id]) != tuple(fabric.color):
                colors[fabric.id] = fabric.color
    mesh_pieces = list(obj.data[shape_object._MARK]) if obj is not None else [p.id for p in garment.pieces]
    from . import finished_mesh
    finished_mesh.refresh_graphics(root, mesh_pieces)
    material_fabrics = {}
    for fabric in garment.fabrics:
        mat = material(root, fabric.id)
        if mat is not None:
            material_fabrics.setdefault(mat, set()).add(fabric.id)
    for mat, fabric_ids in material_fabrics.items():
        graphic_look.refresh(root, garment, mat, fabric_ids, mesh_pieces)
    if obj is not None and obj.mode == "EDIT":
        # Its attributes read as empty now, and its faces belong to the editor.
        _waiting.add(root.name)
    elif obj is not None:
        _mesh(obj, garment, root)
    for mat in set(removed) - {None}:
        if mat.users == 0:
            bpy.data.materials.remove(mat)


def _mesh(obj, garment, root):
    mesh = obj.data
    if graphic_look.READY not in mesh.attributes:
        mesh.attributes.new(graphic_look.READY, 'FLOAT', 'FACE').data.foreach_set(
            'value', np.ones(len(mesh.polygons), np.float32))
    pieces = {p.id: p for p in garment.pieces}
    mesh_pieces = list(mesh[shape_object._MARK])
    fabric_ids = [pieces[pid].fabric or garment.default_fabric if pid in pieces
                  else garment.default_fabric for pid in mesh_pieces]
    used = [f.id for f in garment.fabrics if f.id in fabric_ids]
    old_slots = list(mesh.get(SLOTS, ()))
    wanted = [root[MATERIALS][fid] for fid in used]
    wanted += [slot.material for slot in obj.material_slots[len(old_slots):]]
    current = [slot.material for slot in obj.material_slots]
    if current != wanted:
        mesh.materials.clear()
        for mat in wanted:
            mesh.materials.append(mat)
    if old_slots != used:
        mesh[SLOTS] = used
    grains = tuple(pieces[pid].grain if pid in pieces else 0 for pid in mesh_pieces)
    key = (mesh.session_uid, len(mesh.vertices), len(mesh.loops), len(mesh.polygons),
           grains, tuple(fabric_ids), tuple(used))
    saved = _cache.get(obj.session_uid)
    if saved and saved[0] == key and mesh.uv_layers.get("Pattern"):
        _assign_faces(mesh, saved[1])
        return
    count = len(mesh.vertices)
    own = np.empty(count, np.int32)
    rest = np.empty(count * 2, np.float32)
    mesh.attributes[shape_object._PIECE].data.foreach_get("value", own)
    mesh.attributes[shape_object._REST].data.foreach_get("vector", rest)
    vertices = np.empty(len(mesh.loops), np.int32)
    starts = np.empty(len(mesh.polygons), np.int32)
    mesh.loops.foreach_get("vertex_index", vertices)
    mesh.polygons.foreach_get("loop_start", starts)
    assigned = np.array([used.index(fid) for fid in fabric_ids], np.int32)[own[vertices[starts]]]
    _assign_faces(mesh, assigned)
    uv = np.empty((count, 2), np.float32)
    rest = rest.reshape(-1, 2)
    for index, grain in enumerate(grains):
        mask = own == index
        uv[mask] = fabrics.pattern_uv(rest[mask], grain)
    wanted_uv = uv[vertices].ravel()
    layer = mesh.uv_layers.get("Pattern")
    if layer is None:
        layer = mesh.uv_layers.new(name="Pattern")
    current_uv = np.empty(len(vertices) * 2, np.float32)
    layer.uv.foreach_get("vector", current_uv)
    if not np.array_equal(wanted_uv, current_uv):
        layer.uv.foreach_set("vector", wanted_uv)
    _cache[obj.session_uid] = key, assigned


def _assign_faces(mesh, assigned):
    current = np.empty(len(mesh.polygons), np.int32)
    mesh.polygons.foreach_get("material_index", current)
    if not np.array_equal(assigned, current):
        mesh.polygons.foreach_set("material_index", assigned)


@persistent
def _restore(*_):
    _cache.clear()
    _waiting.clear()
    for obj in bpy.data.objects:
        if store.is_root(obj):
            _reload(obj)


def _reload(root):
    if not root.is_editable:  # linked from another file
        return
    try:
        garment = store.load(root)
    except document.DocumentError:
        return  # the panels report it
    refresh(root, garment)


@persistent
def _after_edit_mode(*_):
    if not _waiting:
        return
    for name in list(_waiting):
        root = bpy.data.objects.get(name)
        obj = shape_object.find(root) if root is not None and store.is_root(root) else None
        if obj is not None and obj.mode == "EDIT":
            continue
        _waiting.discard(name)
        if obj is not None:
            _reload(root)


def register():
    bpy.app.handlers.depsgraph_update_post.append(_after_edit_mode)
    for handlers in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post, bpy.app.handlers.load_post):
        handlers.append(_restore)


def unregister():
    bpy.app.handlers.depsgraph_update_post.remove(_after_edit_mode)
    _cache.clear()
    _waiting.clear()
    for handlers in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post, bpy.app.handlers.load_post):
        handlers.remove(_restore)
