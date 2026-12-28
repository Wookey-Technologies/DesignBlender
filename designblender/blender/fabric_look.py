# SPDX-License-Identifier: Apache-2.0
"""Fabric materials and pattern UVs kept with the garment."""

import bpy
import numpy as np
from bpy.app.handlers import persistent
from mathutils import Euler

from ..core import document, fabrics
from ..core.fabric_presets import DEFAULT_ROUGHNESS, METALLIC, ROUGHNESS
from . import graphic_look, shape_object, store

image_for_graphic = graphic_look.image_for_graphic

MATERIALS = "designblender_fabric_materials"
_OWNER = "designblender_material_owner"
_COLORS = "designblender_fabric_colors"
SLOTS = "designblender_fabric_slots"
_FRAMES = "designblender_print_frames"
SURFACE = "Fabric Surface"
TINT = "Fabric Color"
TEXTURE = "Fabric Texture"
MAPPING = "Fabric Size"
UV = "Fabric Pattern"
_cache = {}
_waiting = set()  # garment session IDs, so a rename during Edit Mode is harmless


def node(material, name):
    return material.node_tree.nodes.get(name) if material and material.use_nodes else None


def editable(mat):
    return mat is None or all(node(mat, name) for name in (SURFACE, TINT, MAPPING, TEXTURE))


def open_image(path, data=False):
    """Reuse a file only when it has the right color interpretation."""
    known = set(bpy.data.images)
    image = bpy.data.images.load(path, check_existing=True)
    if image in known and image.colorspace_settings.is_data != data:
        image = next((im for im in known if im.source == 'FILE' and not im.library
                      and im.colorspace_settings.is_data == data
                      and bpy.path.abspath(im.filepath) == bpy.path.abspath(path)), None)
        if image is None:
            image = bpy.data.images.load(path)
    if image not in known and data:
        image.colorspace_settings.name = 'Non-Color'
    if image in known and not all(image.size):
        image.reload()
    if not all(image.size):
        if image not in known:
            bpy.data.images.remove(image)
        raise ValueError("Blender could not read this image")
    return image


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
    uv.name, uv.uv_map, uv.location = UV, "Pattern", (-1150, 0)
    mapping = nodes.new("ShaderNodeMapping")
    mapping.name, mapping.location = MAPPING, (-950, 0)
    mapping.inputs["Scale"].default_value = (10, 10, 1)
    image = nodes.new("ShaderNodeTexImage")
    image.name, image.extension, image.location = TEXTURE, "REPEAT", (-570, 0)
    tint = nodes.new("ShaderNodeMixRGB")
    tint.name, tint.blend_type, tint.location = TINT, "MULTIPLY", (-50, 0)
    tint.inputs[0].default_value = 0
    tint.inputs[1].default_value = (*fabric.color, 1)
    surface = nodes.new("ShaderNodeBsdfPrincipled")
    surface.name, surface.location = SURFACE, (790, 0)
    surface.inputs["Base Color"].default_value = (*fabric.color, 1)
    surface.inputs["Roughness"].default_value = DEFAULT_ROUGHNESS
    output = nodes.new("ShaderNodeOutputMaterial")
    output.location = (1150, 0)
    links.new(uv.outputs["UV"], mapping.inputs["Vector"])
    links.new(mapping.outputs["Vector"], image.inputs["Vector"])
    links.new(image.outputs["Color"], tint.inputs[2])
    links.new(tint.outputs[0], surface.inputs["Base Color"])
    links.new(surface.outputs[0], output.inputs["Surface"])
    mat.diffuse_color = (*fabric.color, 1)
    return mat


def make_local(root):
    """Give a duplicated root its own materials on its first edit."""
    from . import colorway_look
    colorway_look.make_local(root)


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
    from . import colorway_look
    current = colorway_look.isolate(root, fabric.id)
    if current is None:
        current = _new(fabric)
    if root[MATERIALS].get(fabric.id) != current:
        root[MATERIALS][fabric.id] = current
    colorway_look.track(root)
    return current


def duplicate(root, source, target):
    mat = ensure(root, source).copy()
    graphic_look.make_local(mat)
    mat.name = target.name
    root[MATERIALS][target.id] = mat
    root[_COLORS][target.id] = target.color


def set_roughness(mat, value):
    surface = node(mat, SURFACE)
    if surface:
        from . import fabric_maps
        surface.inputs["Roughness"].default_value = value
        fabric_maps.sync_roughness(mat)


def roughness(mat):
    """The plain Roughness value, which a roughness image blends with."""
    surface = node(mat, SURFACE)
    return surface.inputs["Roughness"].default_value if surface else DEFAULT_ROUGHNESS


def metallic_input(mat):
    surface = node(mat, SURFACE)
    return surface.inputs.get("Metallic") if surface else None


def metallic(mat):
    """The plain Metallic value. Nodes linked in the Shader Editor replace it."""
    socket = metallic_input(mat)
    return socket.default_value if socket and not socket.is_linked else 0.


def set_metallic(mat, value):
    socket = metallic_input(mat)
    if socket:
        socket.default_value = value


def set_preset(mat, name):
    """Give the surface the shine of a built-in fabric."""
    set_roughness(mat, ROUGHNESS[name])
    set_metallic(mat, METALLIC.get(name, 0.))


def mapping(mat):
    """Transform Pattern meters into image repeats in the Fabric Size node."""
    size = node(mat, MAPPING)
    if size is None:
        return np.diag([10, 10, 1])
    scale = np.array(size.inputs['Scale'].default_value)
    rotation = Euler(size.inputs['Rotation'].default_value).to_matrix()
    matrix = np.eye(3)
    matrix[:2, :2] = (np.array(rotation) @ np.diag(scale))[:2, :2]
    matrix[:2, 2] = size.inputs['Location'].default_value[:2]
    if not np.isfinite(matrix).all():
        raise ValueError("fabric size is invalid")
    return matrix


def width(mat):
    mapping = node(mat, MAPPING)
    scale = mapping.inputs["Scale"].default_value.x if mapping else 10
    return 1 / scale if scale else 0.1


def set_width(mat, meters):
    scale = node(mat, MAPPING).inputs["Scale"].default_value
    from . import fabric_maps
    image = fabric_maps.first_image(mat)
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
    from . import colorway_look
    old_materials = colorway_look.prepare(root, garment)
    graphic_look.prune(root, garment)
    obj = shape_object.find(root)
    if obj is None and MATERIALS not in root:
        return
    links = root.get(MATERIALS, {})
    removed = list(old_materials)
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
                mat = colorway_look.isolate(root, fabric.id)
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
        _waiting.add(root.session_uid)
    elif obj is not None:
        _mesh(obj, garment, root)
    colorway_look.track(root)
    colorway_look.refresh_graphics(root, garment, mesh_pieces)
    from . import pucker_look
    pucker_look.refresh(root, garment, mesh_pieces)
    finished_mesh.refresh_looks(root, garment)
    from . import fabric_solid
    fabric_solid.refresh(root)
    for mat in set(removed) - {None}:
        if mat.users == 0:
            pucker_look.remove(mat)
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
    frames = tuple(fabrics.print_frame(pieces.get(pid)) for pid in mesh_pieces)
    topology = mesh.get(shape_object._TOPOLOGY, "")
    key = (mesh.session_uid, topology, len(mesh.vertices), len(mesh.loops), len(mesh.polygons),
           frames, tuple(fabric_ids), tuple(used))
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
    _pattern(mesh, mesh_pieces, frames, topology, own[vertices], rest.reshape(-1, 2)[vertices])
    _cache[obj.session_uid] = key, assigned


def _pattern(mesh, pieces, frames, topology, own, rest):
    # Keep the last frame with the UVs. Both travel together through Undo and file loads.
    layer = mesh.uv_layers.get("Pattern")
    saved = mesh.get(_FRAMES, {})
    previous = saved.get("frames", {})
    rebuild = layer is None or saved.get("topology", topology) != topology
    if layer is None:
        layer = mesh.uv_layers.new(name="Pattern")
    uv = np.empty((len(own), 2), np.float32)
    layer.uv.foreach_get("vector", uv.ravel())
    changed = False
    for index, (pid, frame) in enumerate(zip(pieces, frames)):
        old = tuple(previous.get(pid, frame))
        if not rebuild and old == frame:
            continue
        mask = own == index
        local = rest[mask]
        wanted = fabrics.print_uv(local, frame)
        if not rebuild:
            # Rotate any hand adjustment with its piece, including split UV corners.
            delta = uv[mask] - fabrics.print_uv(local, old).astype(np.float32)
            wanted += fabrics.pattern_uv(delta, frame[2] - old[2])
        uv[mask] = wanted
        changed = True
    if changed:
        layer.uv.foreach_set("vector", uv.ravel())
    if changed or _FRAMES not in mesh:
        mesh[_FRAMES] = {"topology": topology, "frames": dict(zip(pieces, frames))}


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
    roots = {o.session_uid: o for o in bpy.data.objects if o.session_uid in _waiting and store.is_root(o)}
    for uid in list(_waiting):
        root = roots.get(uid)
        obj = shape_object.find(root) if root is not None else None
        from . import finished_mesh
        finished = finished_mesh.find(root) if root is not None else None
        if any(o is not None and o.mode == "EDIT" for o in (obj, finished)):
            continue
        _waiting.discard(uid)
        if root is not None:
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
