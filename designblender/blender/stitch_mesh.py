# SPDX-License-Identifier: Apache-2.0
"""One thread mesh per garment, located through the visible cloth's rest frame.

Thread hides while the solver runs. Only stitched garments have a refresh timer;
geometry updates are coalesced and run outside the dependency graph handler.
"""
import bpy
import numpy as np
from bpy.app.handlers import persistent

from ..core import document, drape, polylines, stitches
from . import finished_mesh, shape_object, simulate, store

MARK = 'designblender_thread'
_HAS = 'designblender_has_thread'
_MATERIALS = 'designblender_thread_materials'
_COLORS = 'designblender_thread_colors'
_SLOTS = 'designblender_thread_slots'
_dirty = set()
_busy = set()
_active = set()
_refreshing = False


def find(root):
    return next((obj for obj in root.children if obj.type == 'MESH' and obj.get(MARK)), None)


def _remove(root):
    obj = find(root)
    if obj:
        mesh = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)
    if _HAS in root:
        del root[_HAS]
    _dirty.discard(root.name)
    _busy.discard(root.name)
    _active.discard(root.name)


def _materials(root, garment, obj):
    if _MATERIALS not in root:
        root[_MATERIALS], root[_COLORS] = {}, {}
    links = root[_MATERIALS]
    # A user can replace a slot or edit a shader. Keep both until its color changes.
    if obj:
        for sid, slot in zip(obj.data.get(_SLOTS, ()), obj.material_slots):
            if slot.material and links.get(sid) != slot.material:
                links[sid] = slot.material
    shared = any(other != root and _MATERIALS in other
                 and any(mat in other[_MATERIALS].values() for mat in links.values())
                 for other in bpy.data.objects if store.is_root(other))
    if shared:
        root[_MATERIALS] = {key: mat.copy() for key, mat in links.items()}
        links = root[_MATERIALS]
    colors = root[_COLORS]
    result = []
    for stitch in garment.stitches:
        mat = links.get(stitch.id)
        if mat is None:
            mat = bpy.data.materials.new(stitch.name + ' Thread')
            mat.use_nodes = True
            mat.node_tree.nodes.get('Principled BSDF').inputs['Roughness'].default_value = .7
            links[stitch.id] = mat
        if stitch.id not in colors or tuple(colors[stitch.id]) != stitch.color:
            mat.diffuse_color = (*stitch.color, 1)
            surface = mat.node_tree.nodes.get('Principled BSDF') if mat.use_nodes else None
            if surface:
                surface.inputs['Base Color'].default_value = (*stitch.color, 1)
            colors[stitch.id] = stitch.color
        result.append(mat)
    return result


def _surface(source, depsgraph):
    """Evaluated front triangles, after subdivision and thickness.

    Fronts have positive rest area, backs negative, and rims no rest area.
    This works for mirrored outlines too: the cloth mesh always winds toward
    its front. Corner rest coordinates keep the two sides of a weld separate.
    """
    evaluated = source.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    try:
        rest_attr = mesh.attributes.get(shape_object._REST)
        own_attr = mesh.attributes.get(shape_object._PIECE)
        if rest_attr is None or own_attr is None:
            return None
        mesh.calc_loop_triangles()
        count = len(mesh.loop_triangles)
        vertices, loops = np.empty(count * 3, np.int32), np.empty(count * 3, np.int32)
        faces = np.empty(count, np.int32)
        mesh.loop_triangles.foreach_get('vertices', vertices)
        mesh.loop_triangles.foreach_get('loops', loops)
        mesh.loop_triangles.foreach_get('polygon_index', faces)
        rest = np.empty(len(rest_attr.data) * 2, np.float32)
        rest_attr.data.foreach_get('vector', rest)
        flat = rest.reshape(-1, 2)[loops if rest_attr.domain == 'CORNER' else vertices].reshape(-1, 3, 2)
        own = np.empty(len(own_attr.data), np.int32)
        own_attr.data.foreach_get('value', own)
        owner = own[faces] if own_attr.domain == 'FACE' else own[vertices.reshape(-1, 3)[:, 0]]
        area = polylines._cross(flat[:, 1]-flat[:, 0], flat[:, 2]-flat[:, 0])
        front = area > 1e-20
        local = np.empty(len(mesh.vertices) * 3, np.float32)
        mesh.vertices.foreach_get('co', local)
        world = np.array(shape_object.world_matrix(source))
        positions = local.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]
        corners = positions[vertices.reshape(-1, 3)]
        pieces = list(source.data.get(shape_object._MARK, source.data.get(finished_mesh._PIECES, ())))
        return pieces, owner[front], flat[front].astype(float), corners[front]
    finally:
        evaluated.to_mesh_clear()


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


def refresh(root, garment=None):
    """Rebuild thread without touching the cloth or the user's thread materials."""
    global _refreshing
    if _refreshing:
        return
    if garment is not None and not garment.stitches and not root.get(_HAS):
        return
    garment = garment if garment is not None else store.load(root)
    if not garment.stitches:
        _remove(root)
        return
    if not root.get(_HAS):
        root[_HAS] = True
    _active.add(root.name)
    _watch()
    obj = find(root)
    if simulate.running():
        if obj:
            obj.hide_viewport = obj.hide_render = True
        _busy.add(root.name)
        return
    source = finished_mesh.find(root) if root.get(finished_mesh._SHOW) else shape_object.find(root)
    if source is None or source.mode == 'EDIT':
        if obj:
            obj.hide_viewport = obj.hide_render = True
        _dirty.discard(root.name)
        _busy.discard(root.name)
        return
    _refreshing = True
    try:
        surface = _surface(source, bpy.context.evaluated_depsgraph_get())
        if surface is None:
            return
        positions, faces, indices = _thread(garment, surface)
        materials = _materials(root, garment, obj)
        if obj is None:
            data = bpy.data.meshes.new(root.name + ' Topstitching')
            obj = bpy.data.objects.new(data.name, data)
            obj[MARK] = True
            obj.parent = root
            obj.hide_select = True
            for collection in root.users_collection:
                collection.objects.link(obj)
        elif obj.data.users > 1:
            obj.data = obj.data.copy()
        data = obj.data
        world = np.array(shape_object.world_matrix(obj).inverted())
        local = positions @ world[:3, :3].T + world[:3, 3]
        # Keep the mesh ID stable across timer updates and undo snapshots.
        data.clear_geometry()
        data.from_pydata(local.tolist(), [], faces)
        if list(data.materials) != materials:
            data.materials.clear()
            for mat in materials:
                data.materials.append(mat)
        data[_SLOTS] = [s.id for s in garment.stitches]
        data.polygons.foreach_set('material_index', np.array(indices, np.int32))
        data.polygons.foreach_set('use_smooth', np.ones(len(faces), bool))
        _visibility(obj, source)
        data.update()
        _dirty.discard(root.name)
        _busy.discard(root.name)
    finally:
        _refreshing = False


def moved(root):
    """Called when cloth positions change; unstitched garments do no extra work."""
    if root is not None and root.get(_HAS):
        if simulate.running():
            obj = find(root)
            if obj and not obj.hide_viewport:
                obj.hide_viewport = obj.hide_render = True
            _busy.add(root.name)
        else:
            _dirty.add(root.name)
        _watch()


def _watch():
    if not bpy.app.timers.is_registered(_tick):
        bpy.app.timers.register(_tick, first_interval=.05)


def _visibility(obj, source):
    for field in ('hide_viewport', 'hide_render'):
        value = getattr(source, field) if source else True
        if getattr(obj, field) != value:
            setattr(obj, field, value)
    if source and obj.name in bpy.context.view_layer.objects and source.name in bpy.context.view_layer.objects:
        if obj.hide_get() != source.hide_get():
            obj.hide_set(source.hide_get())


def _tick():
    roots = [bpy.context.scene.objects.get(name) for name in _active]
    roots = [root for root in roots if store.is_root(root)]
    _active.intersection_update(root.name for root in roots)
    if not roots:
        _dirty.clear(); _busy.clear(); _active.clear()
        return None
    for root in roots:
        if simulate.running():
            moved(root)
        elif root.name in _dirty or root.name in _busy:
            refresh(root)
        else:
            obj = find(root)
            source = finished_mesh.find(root) if root.get(finished_mesh._SHOW) else shape_object.find(root)
            if obj:
                _visibility(obj, source if source and source.mode != 'EDIT' else None)
    return .05


@persistent
def _changed(scene, depsgraph):
    if _refreshing or not _active:
        return
    updated = {u.id.original.session_uid for u in depsgraph.updates
               if u.is_updated_geometry or u.is_updated_transform}
    if not updated:
        return
    for root in store.roots(scene):
        if not root.get(_HAS):
            continue
        _active.add(root.name)
        source = finished_mesh.find(root) if root.get(finished_mesh._SHOW) else shape_object.find(root)
        if (root.session_uid in updated or (source and
                (source.session_uid in updated or source.data.session_uid in updated))):
            moved(root)


@persistent
def _restore(*_):
    _dirty.clear(); _busy.clear(); _active.clear()
    for root in store.roots(bpy.context.scene):
        if root.is_editable:
            try:
                garment = store.load(root)
            except document.DocumentError:
                continue  # the panels report damaged documents
            if garment.stitches or root.get(_HAS) or find(root):
                _active.add(root.name)
                _dirty.add(root.name)
    # Undo is still restoring object links here. Evaluate only after it finishes.
    if _active:
        _watch()


_HANDLERS = (bpy.app.handlers.load_post, bpy.app.handlers.undo_post, bpy.app.handlers.redo_post)


def register():
    bpy.app.handlers.depsgraph_update_post.append(_changed)
    for handlers in _HANDLERS:
        handlers.append(_restore)


def unregister():
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    bpy.app.handlers.depsgraph_update_post.remove(_changed)
    for handlers in _HANDLERS:
        handlers.remove(_restore)
    _dirty.clear(); _busy.clear(); _active.clear()
