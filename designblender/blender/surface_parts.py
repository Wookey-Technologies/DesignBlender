# SPDX-License-Identifier: Apache-2.0
"""Surface parts share one evaluated cloth read, timer and restoration handler."""
import bpy
import numpy as np
from bpy.app.handlers import persistent

from ..core import document, polylines
from . import field_edit, finished_mesh, hidden_pieces, shape_object, simulate, store

_PIECE = 'designblender_hardware_piece'
_dirty = set()
_busy = set()
_active = set()
_refreshing = False
_cache = {}
_rendering = False


def kinds():
    from . import stitch_mesh, zipper_mesh, button_mesh, trim_mesh, hardware_mesh
    return stitch_mesh, zipper_mesh, button_mesh, trim_mesh, hardware_mesh


def find(root, mark):
    return next((obj for obj in root.children if obj.type == 'MESH' and obj.get(mark)), None)


def remove(root, kind):
    if hasattr(kind, 'remove'):
        kind.remove(root)
    obj = find(root, kind.MARK)
    if obj:
        mesh = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)
    if kind._HAS in root:
        del root[kind._HAS]
    _cache.pop((root.name, kind.MARK), None)
    if not any(root.get(k._HAS) for k in kinds()):
        _cache.pop((root.name, 'live-surface'), None)
        _dirty.discard(root.name)
        _busy.discard(root.name)
        _active.discard(root.name)
    if not _active and bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)


def clear(root):
    for kind in kinds():
        remove(root, kind)


def _materials(root, items, obj, kind):
    from .game_bake import principled
    if kind._MATERIALS not in root:
        root[kind._MATERIALS], root[kind._COLORS] = {}, {}
    links = root[kind._MATERIALS]
    # Keep replaced materials and edited shaders until the document color changes.
    if obj:
        for sid, slot in zip(obj.data.get(kind._SLOTS, ()), obj.material_slots):
            if slot.material and links.get(sid) != slot.material:
                links[sid] = slot.material
    shared = any(other != root and kind._MATERIALS in other
                 and any(mat in other[kind._MATERIALS].values() for mat in links.values())
                 for other in bpy.data.objects if store.is_root(other))
    if shared:
        root[kind._MATERIALS] = {key: mat.copy() for key, mat in links.items()}
        links = root[kind._MATERIALS]
    colors = root[kind._COLORS]
    result = []
    present = {sid for sid, _, _ in items}
    for sid, color, name in items:
        if sid not in links and kind.SHARED:
            # The part this material was kept under is gone, but others like it remain.
            part = sid.partition('.')[2]
            old = next((key for key in links.keys() if key not in present and key.partition('.')[2] == part
                        and tuple(colors.get(key, ())) == tuple(color)), None)
            if old is not None:
                links[sid], colors[sid] = links[old], color
                del links[old], colors[old]
        mat = links.get(sid)
        if mat is None:
            mat = kind.new_material(root, sid, name) if hasattr(kind, 'new_material') else bpy.data.materials.new(name)
            mat.use_nodes = True
            surface = principled(mat.node_tree)
            if surface:
                surface.inputs['Roughness'].default_value = kind.ROUGHNESS
            links[sid] = mat
        if hasattr(kind, 'update_material'):
            kind.update_material(root, sid, mat)
        if sid not in colors or tuple(colors[sid]) != tuple(color):
            mat.diffuse_color = (*color, 1)
            surface = principled(mat.node_tree) if mat.use_nodes else None
            if surface:
                surface.inputs['Base Color'].default_value = (*color, 1)
            if hasattr(kind, 'color_material'):
                kind.color_material(mat, color)
            colors[sid] = color
        result.append(mat)
    return result


class Surface(tuple):
    """Front triangles, with the back available to folded edge treatments."""


def _surface(source, depsgraph, both=False, cache=None, world=None, hit_face=None):
    """Evaluated front triangles, after subdivision and thickness.

    A front has the piece's original winding, a back the opposite, and a
    rim no rest area. Corner rest coordinates separate the sides of a weld.
    """
    evaluated = source.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    hidden = (hidden_pieces.hidden(source.parent) if source.parent is not None and shape_object._MARK in source.data
              else frozenset())
    try:
        signature = (source.session_uid, source.data.session_uid, len(mesh.vertices), len(mesh.loops), len(mesh.polygons), both, hidden, hit_face)
        if cache is not None and cache.get('signature') == signature:
            local = np.empty(len(mesh.vertices)*3, np.float32)
            mesh.vertices.foreach_get('co', local)
            if world is None:
                world = np.array(shape_object.world_matrix(source))
            positions = local.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]
            result = Surface((*cache['front'], positions[cache['front_vertices']]))
            result.spacing_scale = shape_object.mesh_spacing(source)
            result.vertices = cache['front_vertices']
            result.back_vertices = cache['back_vertices'] if both else None
            result.back = (*cache['back'], positions[cache['back_vertices']]) if both else None
            result.mid_surface = cache['mid_surface']
            result.face_piece = cache['face_piece']
            return result
        from . import finish_edits
        rest_attr = mesh.attributes.get(shape_object._REST)
        own_attr, pieces = finish_edits.piece_map(mesh, source.data)
        if rest_attr is None or own_attr is None or not pieces:
            return None
        pieces = list(pieces)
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
        valid = (owner >= 0) & (owner < len(pieces))
        if finished_mesh._PIECES in source.data:
            turned = finished_mesh.turned(source.get(finished_mesh._DOCUMENT), tuple(pieces))
            area[valid] *= np.where(turned[owner[valid]], -1, 1)
        if hidden:
            # Details treat a hidden piece like one that is not placed.
            pieces = [None if piece in hidden else piece for piece in pieces]
            valid &= ~np.isin(owner, [i for i, piece in enumerate(pieces) if piece is None])
        area[~valid] = 0
        front = area > 1e-20
        if hit_face is not None:
            # Pick on the actual side hit. A rim maps to its own piece's nearest edge.
            hit = faces == hit_face
            if not (hit & valid).any():
                return None
            target = hit & (np.abs(area) > 1e-20)
            front = target if target.any() else front & (owner == owner[hit][0])
        local = np.empty(len(mesh.vertices) * 3, np.float32)
        mesh.vertices.foreach_get('co', local)
        if world is None:
            world = np.array(shape_object.world_matrix(source))
        positions = local.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]
        corners = positions[vertices.reshape(-1, 3)]
        result = Surface((pieces, owner[front], flat[front].astype(float), corners[front]))
        result.spacing_scale = shape_object.mesh_spacing(source)
        result.vertices = vertices.reshape(-1, 3)[front]
        result.back_vertices = vertices.reshape(-1, 3)[area < -1e-20] if both else None
        result.back = (owner[area < -1e-20], flat[area < -1e-20].astype(float), corners[area < -1e-20]) if both else None
        result.mid_surface = shape_object._MARK in source.data
        result.face_piece = np.full(len(mesh.polygons), -1, np.int32)
        result.face_piece[faces] = owner
        if cache is not None:
            cache.update(signature=signature, front=result[:3], front_vertices=vertices.reshape(-1, 3)[front],
                         back=result.back[:2] if both else None, back_vertices=vertices.reshape(-1, 3)[area < -1e-20],
                         mid_surface=result.mid_surface, face_piece=result.face_piece)
        return result
    finally:
        evaluated.to_mesh_clear()


def _source(root):
    return finished_mesh.find(root) if root.get(finished_mesh._SHOW) else shape_object.find(root)


def refresh_looks(root, garment):
    """Change detail materials without rebuilding their posed geometry."""
    if not root.get(finished_mesh._SHOW):
        return
    for kind in kinds():
        if not hasattr(kind, '_MATERIALS'):
            continue
        obj = find(root, kind.MARK)
        if obj is None:
            continue
        items = list(kind.items(garment))
        materials = _materials(root, items, obj, kind)
        regroup = kind.SHARED and list(obj.data.get(kind.GROUPS, ())) != kind.groups(garment)
        if not regroup and list(obj.data.materials) == materials:
            continue
        if obj.data.users > 1:
            obj.data = obj.data.copy()
        data = obj.data
        if regroup:
            # Buttons can split or join a color group. Read the new face slots
            # without replacing any of the recorded vertices.
            surface = _surface(finished_mesh.find(root), bpy.context.evaluated_depsgraph_get())
            _, _, indices = kind.geometry(garment, surface, {})
            if len(indices) != len(data.polygons):
                raise ValueError(f'{kind.NAME} changed shape. Update the finished mesh first.')
            data[kind.GROUPS] = kind.groups(garment)
        else:
            indices = np.empty(len(data.polygons), np.int32)
            data.polygons.foreach_get('material_index', indices)
        if list(data.materials) != materials:
            data.materials.clear()
            for mat in materials:
                data.materials.append(mat)
        data[kind._SLOTS] = [sid for sid, _, _ in items]
        data.polygons.foreach_set('material_index', np.asarray(indices, np.int32))
        data.update()


def refresh(root, garment=None, live=False, depsgraph=None):
    global _refreshing
    if _refreshing:
        return
    edit = field_edit.pending.get(root)
    if edit and edit.last is not None and edit.last != root[store.PROPERTY]:
        edit.commit()  # A different command saved the garment.
        edit = None
    live_cache = _cache.setdefault((root.name, 'live-surface'), {}) if live else None
    if garment is None:
        saved = live_cache.get('document') if live_cache is not None else None
        garment = saved[1] if saved and saved[0] == root[store.PROPERTY] else store.load(root)
    finished = finished_mesh.find(root)
    if root.get(finished_mesh._SHOW) and finished and finished.get(finished_mesh._COLORWAY):
        from ..core import colorways
        chosen = finished[finished_mesh._COLORWAY]
        if any(c.id == chosen for c in garment.colorways):
            garment = colorways.at_colorway(garment, chosen)
        else:
            garment = document.loads(finished[finished_mesh._DOCUMENT])
    from . import finish_animation
    if finish_animation.showing(root):
        if not live:
            refresh_looks(root, garment)
            finish_animation.visibility(root)
        _dirty.discard(root.name)
        _busy.discard(root.name)
        return
    if live_cache is not None:
        live_cache['document'] = root[store.PROPERTY], garment
    else:
        _cache.pop((root.name, 'live-surface'), None)
    present = []
    for kind in kinds():
        items = list(kind.items(garment))
        if items:
            present.append((kind, items))
            if not root.get(kind._HAS):
                root[kind._HAS] = True
        elif root.get(kind._HAS) or find(root, kind.MARK):
            objects = kind.instances(root) if hasattr(kind, 'instances') else [find(root, kind.MARK)]
            deferred = [field_edit.defer_remove(root, obj) for obj in objects if obj]
            if not any(deferred):
                remove(root, kind)
    if not present:
        return
    _active.add(root.name)
    _watch()
    if simulate.participates(root) and not live:
        moved(root)
        return
    if live:
        present = [(kind, items) for kind, items in present if getattr(kind, 'LIVE', False)]
        if not present:
            return
    source = _source(root)
    if source is None or source.mode == 'EDIT':
        for kind, _ in present:
            objects = kind.instances(root) if hasattr(kind, 'instances') else [find(root, kind.MARK)]
            for obj in objects:
                if obj:
                    obj.hide_viewport = obj.hide_render = True
        _dirty.discard(root.name)
        _busy.discard(root.name)
        return
    _refreshing = True
    try:
        surface = _surface(source, depsgraph if depsgraph is not None else bpy.context.evaluated_depsgraph_get(),
                           both=any(getattr(k, 'BOTH', False) for k, _ in present), cache=live_cache)
        if surface is None:
            return
        for kind, items in present:
            obj = find(root, kind.MARK)
            cache = _cache.setdefault((root.name, kind.MARK), {})
            if hasattr(kind, 'refresh') and hasattr(kind, 'instances'):
                kind.refresh(root, garment, surface, source, cache, live=live)
                continue
            positions, faces, indices = kind.geometry(garment, surface, cache)
            if hasattr(kind, 'clearance'):
                positions = kind.clearance(root, source, positions, cache)
            materials = _materials(root, items, obj, kind)
            if obj is None:
                data = bpy.data.meshes.new(root.name + ' ' + kind.NAME)
                obj = bpy.data.objects.new(data.name, data)
                obj[kind.MARK] = True
                obj.parent = root
                obj.hide_select = not getattr(kind, 'SELECTABLE', False)
                for collection in root.users_collection:
                    collection.objects.link(obj)
            elif edit and not live and finish_animation._MESH not in obj:
                edit.protect(obj)
            elif obj.data.users > 1:
                obj.data = obj.data.copy()
            data = obj.data
            world = np.array(shape_object.world_matrix(obj).inverted())
            local = positions @ world[:3, :3].T + world[:3, 3]
            # Stable mesh IDs keep undo snapshots and user material slots intact.
            topology = (data.session_uid, cache.get('plan_stamp'), cache.get('topology'), len(positions), len(faces))
            same = getattr(kind, 'LIVE', False) and cache.get('uploaded') == topology
            if same:
                data.vertices.foreach_set('co', local.ravel().astype(np.float32))
            else:
                data.clear_geometry()
                data.from_pydata(local.tolist(), [], faces)
                cache['uploaded'] = topology
            if list(data.materials) != materials:
                data.materials.clear()
                for mat in materials:
                    data.materials.append(mat)
            if not same:
                data[kind._SLOTS] = [sid for sid, _, _ in items]
                if kind.SHARED:
                    data[kind.GROUPS] = kind.groups(garment)
                data.polygons.foreach_set('material_index', np.array(indices, np.int32))
                data.polygons.foreach_set('use_smooth', np.ones(len(faces), bool))
                if 'uv' in cache:
                    data.uv_layers.new(name='Pattern').uv.foreach_set('vector', cache['uv'].ravel().astype(np.float32))
            _visibility(obj, source)
            data.update()
            if hasattr(kind, 'deform'):
                kind.deform(obj, source)
        _dirty.discard(root.name)
        if not live:
            _busy.discard(root.name)
    finally:
        _refreshing = False


def moved(root):
    if root is None or not any(root.get(k._HAS) for k in kinds()):
        return
    if simulate.participates(root):
        for kind in kinds():
            obj = find(root, kind.MARK)
            if obj and not getattr(kind, 'LIVE', False) and not obj.hide_viewport:
                obj.hide_viewport = obj.hide_render = True
        _busy.add(root.name)
    else:
        _dirty.add(root.name)
    _watch()


def _watch():
    if not bpy.app.timers.is_registered(_tick):
        bpy.app.timers.register(_tick, first_interval=.05)


def _visibility(obj, source):
    if (_PIECE in obj and source and shape_object._MARK in source.data
            and obj[_PIECE] in hidden_pieces.hidden(source.parent)):
        source = None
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
        _dirty.clear(); _busy.clear(); _active.clear(); _cache.clear()
        return None
    for root in roots:
        if simulate.participates(root):
            moved(root)
            if any(getattr(kind, 'LIVE', False) and root.get(kind._HAS) for kind in kinds()):
                refresh(root, live=True)
        elif playing() and root.name in _busy:
            continue
        elif root.name in _dirty or root.name in _busy:
            refresh(root)
        else:
            source = _source(root)
            edit = field_edit.pending.get(root)
            for kind in kinds():
                objects = kind.instances(root) if hasattr(kind, 'instances') else [find(root, kind.MARK)]
                for obj in objects:
                    if obj and not (edit and obj in edit.hidden):
                        _visibility(obj, source if source and source.mode != 'EDIT' else None)
    return .05


def playing():
    return not _rendering and bpy.context.screen is not None and bpy.context.screen.is_animation_playing


@persistent
def _frame_changed(scene, depsgraph=None):
    from . import animation_cache, finish_animation, finish_armature
    for root in store.roots(scene):
        if finish_animation.showing(root) or finish_animation.baking(root):
            continue
        source = _source(root)
        if source is None or not any(root.get(k._HAS) for k in kinds()):
            continue
        if not (animation_cache.enabled(source) or source.get(finish_armature._RIG)):
            continue
        live = playing() and (depsgraph is None or depsgraph.mode != 'RENDER')
        if live:
            for kind in kinds():
                obj = find(root, kind.MARK)
                if obj and not getattr(kind, 'LIVE', False):
                    obj.hide_viewport = obj.hide_render = True
            _busy.add(root.name)
        # Render supplies its own evaluated graph, after this frame's cache read.
        refresh(root, live=live, depsgraph=depsgraph)


@persistent
def _render_start(*_):
    global _rendering
    _rendering = True


@persistent
def _render_end(*_):
    global _rendering
    _rendering = False
    _dirty.update(_active)
    if _active:
        _watch()


@persistent
def _changed(scene, depsgraph):
    if _refreshing or not _active:
        return
    updated = {u.id.original.session_uid for u in depsgraph.updates
               if u.is_updated_geometry or u.is_updated_transform}
    if not updated:
        return
    from . import finish_animation
    for root in store.roots(scene):
        if finish_animation.showing(root):
            continue  # native playback already updates every detail
        if not any(root.get(k._HAS) for k in kinds()):
            continue
        _active.add(root.name)
        source = finished_mesh.find(root) if root.get(finished_mesh._SHOW) else shape_object.find(root)
        from . import finish_armature
        rig = source.get(finish_armature._RIG) if source else None
        if (root.session_uid in updated or (rig and rig.session_uid in updated) or (source and
                (source.session_uid in updated or source.data.session_uid in updated))):
            moved(root)


@persistent
def _restore(*_):
    _dirty.clear(); _busy.clear(); _active.clear(); _cache.clear()
    for root in store.roots(bpy.context.scene):
        if root.is_editable:
            try:
                garment = store.load(root)
            except document.DocumentError:
                continue  # the panels report damaged documents
            if any(list(k.items(garment)) or root.get(k._HAS) or find(root, k.MARK) for k in kinds()):
                _active.add(root.name)
                _dirty.add(root.name)
    # Undo is still restoring object links here. Evaluate only after it finishes.
    if _active:
        _watch()


_HANDLERS = (bpy.app.handlers.load_post, bpy.app.handlers.undo_post, bpy.app.handlers.redo_post)


def register():
    bpy.app.handlers.depsgraph_update_post.append(_changed)
    bpy.app.handlers.frame_change_post.append(_frame_changed)
    bpy.app.handlers.render_init.append(_render_start)
    bpy.app.handlers.render_complete.append(_render_end)
    bpy.app.handlers.render_cancel.append(_render_end)
    for handlers in _HANDLERS:
        handlers.append(_restore)


def unregister():
    _render_end()
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    bpy.app.handlers.depsgraph_update_post.remove(_changed)
    bpy.app.handlers.frame_change_post.remove(_frame_changed)
    bpy.app.handlers.render_init.remove(_render_start)
    bpy.app.handlers.render_complete.remove(_render_end)
    bpy.app.handlers.render_cancel.remove(_render_end)
    for handlers in _HANDLERS:
        handlers.remove(_restore)
    _dirty.clear(); _busy.clear(); _active.clear(); _cache.clear()
