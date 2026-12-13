# SPDX-License-Identifier: Apache-2.0
"""A separate, welded garment surface with editable density and thickness."""

import hashlib
import textwrap
from functools import lru_cache

import bpy
import numpy as np
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty
from bpy.types import Operator, Panel, PropertyGroup

from ..core import cloth_scale, colorways, document, drape, fabrics, finish, layers, meshing, placement, quads, sewing
from . import colorway_look, colorway_tools, fabric_look, graphic_look, shape_object, simulate, state, store

MARK = "designblender_finished"
_COLORWAY = "designblender_finish_colorway"
_MATERIALS = "designblender_finish_materials"
_SOURCE = "designblender_finish_source"
_DOCUMENT = "designblender_finish_document"
_SHOW = "designblender_show_finished"
_GROUP = "Fabric Thickness"
_ASSIGNED = "designblender_finish_material"
_THICKNESS = "designblender_finish_thickness"  # as last set from the fabrics
_UNIT = "designblender_finish_unit"  # scene meters per working meter at the last rebuild
_WEIGHTS = "designblender_finish_weights"
_EVEN_OFFSET = "designblender_finish_even_offset"
_PIECES = "designblender_finish_pieces"
_TOPOLOGY = 'designblender_finish_topology'
_QUAD_SIZE = 'designblender_finish_quad_size'
_BODY = 'designblender_finish_body'
_OPEN_SEAMS = 'designblender_finish_open_seams'
_stamps = {}  # current cloth fingerprints, None while it changes; never calculated in a panel draw


def find(root):
    return next((o for o in root.children if o.type == "MESH" and o.get(MARK)), None)


def refresh_looks(root, garment):
    """Follow the chosen look's links while keeping hand replacements."""
    obj = find(root)
    if obj is None:
        return
    if obj.mode == 'EDIT':
        fabric_look._waiting.add(root.session_uid)
    else:
        from . import finish_edits
        finish_edits.refresh_prints(obj, garment)
    chosen = obj.get(_COLORWAY)
    if not any(c.id == chosen for c in garment.colorways):
        return
    previous = obj.get(_MATERIALS, {})
    wanted = {}
    for index, fid in enumerate(obj.data.get(fabric_look.SLOTS, ())):
        mat = colorway_look.material(root, fid, chosen)
        if not mat or index >= len(obj.material_slots):
            continue
        slot = obj.material_slots[index]
        if fid in previous and slot.material == previous[fid] and slot.material != mat:
            slot.material = mat
        wanted[fid] = mat
    if dict(previous.items()) != wanted:
        obj[_MATERIALS] = wanted


def _modifier(obj, kind):
    return next((m for m in obj.modifiers if m.type == kind), None) if obj else None


@lru_cache(maxsize=32)
def layer_info(text, pieces):
    """Layer numbers and fronts at the last finish, even after pattern edits."""
    garment = document.loads(text)
    ids = layers.turned_pieces(garment, pieces)
    levels = {p.id: p.layer for p in garment.pieces}
    return np.array([levels.get(pid, 0) for pid in pieces]), np.array([pid in ids for pid in pieces], bool)


def turned(text, pieces):
    return layer_info(text, pieces)[1] if text else np.zeros(len(pieces), bool)


def refresh_graphics(root, piece_ids):
    from . import finish_edits
    obj = find(root)
    if obj is None or _PIECES not in obj.data:
        return
    previous = list(obj.data[_PIECES])
    if previous == piece_ids:
        return
    # A piece removed from 3D can come back. Always map from the original
    # face IDs, since the last display index may already be -1.
    owners = finish_edits._pieces(obj.data)
    if owners is None:
        return
    attribute = obj.data.attributes[shape_object._PIECE]
    indices = {pid: i for i, pid in enumerate(piece_ids)}
    values = np.fromiter((indices.get(pid, -1) for pid in owners), np.int32)
    attribute.data.foreach_set('value', values)
    obj.data[_PIECES] = piece_ids


def enable_in_viewport(obj):
    """Catch up with animation Blender skipped while the mesh was disabled."""
    obj.hide_viewport = False
    for block in (obj, obj.data, obj.data.shape_keys):
        if block and block.animation_data:
            block.update_tag(refresh={'TIME'})


def show(root, finished):
    """Show one surface in both the viewport and renders."""
    from . import game_asset
    game_asset.hide(root)
    cloth, result = shape_object.find(root), find(root)
    finished = bool(finished and result is not None)
    changed = root.get(_SHOW, False) != finished
    if changed:
        root[_SHOW] = finished
    for obj, hidden in ((cloth, finished), (result, not finished)):
        if obj is not None:
            if obj.hide_viewport != hidden:
                changed = True
                if hidden:
                    obj.hide_viewport = True
                else:
                    enable_in_viewport(obj)
            if obj.hide_render != hidden:
                obj.hide_render = hidden
            # Also clear a hide performed with H when this surface is selected.
            if not hidden and obj.name in bpy.context.view_layer.objects and obj.hide_get():
                obj.hide_set(False)

    if changed:
        from . import finish_animation, surface_parts
        finish_animation.switch(root, finished)
        surface_parts.moved(root)


def simulated(root):
    if root is not None and store.is_root(root):
        show(root, False)


def _stamp(obj):
    """The cloth's shape within the garment, so moving the garment keeps it."""
    mesh = obj.data
    positions = np.empty(len(mesh.vertices) * 3, np.float32)
    corners = np.empty(len(mesh.loops), np.int32)
    mesh.vertices.foreach_get("co", positions)
    mesh.loops.foreach_get("vertex_index", corners)
    digest = hashlib.sha256(positions.tobytes())
    digest.update(corners.tobytes())
    digest.update(np.array(obj.matrix_parent_inverse @ obj.matrix_basis, np.float32).tobytes())
    return digest.hexdigest()


@lru_cache(maxsize=32)
def _physical(text):
    return colorways.physical_key(document.loads(text), finished=True)


def stale(root):
    obj, cloth = find(root), shape_object.find(root)
    return obj is not None and (cloth is None or not obj.get(_DOCUMENT)
                               or _physical(obj[_DOCUMENT]) != _physical(root[store.PROPERTY])
                               or obj.get(_SOURCE) != _stamps.get(cloth.session_uid))


def _get_thickness(self):
    modifier = _modifier(find(self.id_data), "SOLIDIFY")
    return modifier.show_viewport if modifier else self.get("thickness", True)


def _set_thickness(self, value):
    self["thickness"] = value
    modifier = _modifier(find(self.id_data), "SOLIDIFY")
    if modifier:
        modifier.show_viewport = modifier.show_render = value
        _clearance(find(self.id_data))


def _get_density(self):
    modifier = _modifier(find(self.id_data), "SUBSURF")
    return modifier.levels if modifier else self.get("density", 1)


def _set_density(self, value):
    from . import animation_cache, finish_animation
    self["density"] = value
    root = self.id_data
    modifier = _modifier(find(root), "SUBSURF")
    if modifier:
        region = bpy.context.region
        preview = region and region.type == 'UI' and finish_animation.active(root)
        if preview and root not in animation_cache._staging:
            bpy.ops.designblender._watch_fabric_field("INVOKE_DEFAULT", density_root=root.name)
        modifier.levels = modifier.render_levels = value
        if not preview:
            _clearance(find(root))


def watch_density(root):
    """Only redo clearance and detach the bake if the slider change sticks."""
    from . import animation_cache
    modifier = _modifier(find(root), "SUBSURF")
    levels, render = modifier.levels, modifier.render_levels
    animation_cache._staging.add(root)

    def done():
        animation_cache._staging.discard(root)
        if modifier.levels == levels:
            modifier.render_levels = render
        else:
            _clearance(find(root))

    return done


def _clearance(obj):
    from . import check_tools, finish_animation, finish_armature, finish_clearance, finish_edits, surface_parts
    check_tools.invalidate()
    finish_animation.stop(obj.parent, 'Finish settings changed. Use Follow Animation again.')
    attached = obj.get(finish_armature._RIG)
    if obj.mode == 'OBJECT' and finish_edits.tracked_layout(obj.data):
        with finish_edits.automatic(obj), finish_edits.before_sculpt(obj.data):
            if attached:
                finish_armature.clearance(obj)
            else:
                finish_clearance.correct(obj)
    surface_parts.moved(obj.parent)


def _get_show(self):
    return int(bool(self.id_data.get(_SHOW) and find(self.id_data) is not None))


def _set_show(self, value):
    show(self.id_data, value == 1)


def _quad_size(self):
    return self.get("quad_size", store.load(self.id_data).particle_distance)


def _set_quad_size(self, value):
    obj = find(self.id_data)
    # Older files keep this choice only in the panel settings.
    if obj and _QUAD_SIZE not in obj and obj.get('designblender_quad_share'):
        obj[_QUAD_SIZE] = _quad_size(self)
    self["quad_size"] = value


def _topology_changed(self, context):
    if self.topology == 'QUADS' and 'density' not in self:
        self.density = 0


class FinishSettings(PropertyGroup):
    colorway: EnumProperty(name="Colorway", items=colorway_tools.items)
    topology: EnumProperty(name="Faces", items=(("TRIANGLES", "Triangles", "Use the simulated triangles"),
                                               ("QUADS", "Quads", "Follow the grain and outline")),
                           update=_topology_changed)
    quad_size: FloatProperty(name="Quad Size", min=.0001, soft_max=.1, subtype='DISTANCE', unit='LENGTH',
                             get=_quad_size, set=_set_quad_size)
    thickness: BoolProperty(name="Thickness", get=_get_thickness, set=_set_thickness)
    density: IntProperty(name="Density", min=0, max=3, get=_get_density, set=_set_density)
    show: EnumProperty(name="Show", get=_get_show, set=_set_show,
                       items=(("SIMULATED", "Simulated", "Show the simulated cloth", 0),
                              ("FINISHED", "Finished", "Show the finished mesh", 1)))


def create(root, garment, colorway=None, *, recording=None):
    """Make or update the finished mesh, keeping hand changes. A failure changes nothing."""
    from . import fabric_solid, finish_edits, finish_rebuild
    obj = find(root)
    if obj and obj.mode in {'EDIT', 'SCULPT'}:
        raise placement.PlacementError('Return to Object Mode before updating the finished mesh.')
    try:
        chosen = colorway or root.designblender_finish.colorway
        if chosen != 'CURRENT':
            garment = colorways.at_colorway(garment, chosen)
        looks = recording is None and _look_only(root, garment)
        with finish_rebuild.restoring(root, looks=looks) as saved:
            current = store.load(root)
            if any(colorway_look.material(root, f.id, c.id) is None
                   for c in current.colorways for f in current.fabrics):
                fabric_look.refresh(root, current)
            if looks:
                finish_edits.refresh_prints(obj, garment)
                with finish_edits.automatic(obj):
                    _update_look(root, garment)
                    fabric_solid.refresh(root)
                    return obj, obj.get(_OPEN_SEAMS, 0)
            if recording:
                recording.prepare(obj)
            edits = finish_edits.read(obj) if obj else None
            obj, opened = _create(root, garment, edits=edits, recording=recording)
            if saved:
                for group in saved.vertex_groups:
                    if group.name in obj.vertex_groups:
                        obj.vertex_groups[group.name].lock_weight = group.lock_weight
                active = saved.vertex_groups.active
                if active and active.name in obj.vertex_groups:
                    obj.vertex_groups.active_index = obj.vertex_groups[active.name].index
                if obj.data.shape_keys:
                    obj.active_shape_key_index = min(saved.active_shape_key_index, len(obj.data.shape_keys.key_blocks) - 1)
            if recording:
                recording.publish(obj, saved)
            finish_edits.publish(root, obj, saved, edits)
            fabric_solid.refresh(root)
            return obj, opened
    except Exception as error:
        raise placement.PlacementError(str(error)) from error


def _look_only(root, garment):
    obj, cloth = find(root), shape_object.find(root)
    if obj is None or cloth is None or not obj.get(_DOCUMENT):
        return False
    from . import animation_cache, finish_rebuild
    saved = animation_cache.record(cloth)
    settings = root.designblender_finish
    topology = obj.get(_TOPOLOGY, 'QUADS' if obj.get('designblender_quad_share') else 'TRIANGLES')
    return (not finish_rebuild.needed(root, bpy.context.scene.designblender.body)
            and _physical(obj[_DOCUMENT]) == colorways.physical_key(garment, finished=True)
            and obj.get(_SOURCE) == _stamp(cloth)
            and settings.topology == topology
            and (topology != 'QUADS' or obj.get(_QUAD_SIZE, settings.quad_size) == settings.quad_size)
            and (obj.get(_COLORWAY) != garment.current_colorway or (saved is not None and not saved['stale'])))


def _update_look(root, garment):
    """Change material links without rebuilding the drape or its attachment."""
    from . import surface_parts
    obj = find(root)
    previous = obj.get(_MATERIALS, {})
    wanted = {}
    for index, fid in enumerate(obj.data.get(fabric_look.SLOTS, ())):
        mat = colorway_look.material(root, fid, garment.current_colorway)
        if mat is None or index >= len(obj.material_slots):
            continue
        slot = obj.material_slots[index]
        if slot.material == previous.get(fid):
            slot.material = mat
        wanted[fid] = mat
    obj[_COLORWAY], obj[_MATERIALS] = garment.current_colorway, wanted
    # Keep the source document: a look update must never mark a changed shape as rebuilt.
    surface_parts.refresh_looks(root, garment)
    return obj


def _create(root, garment, *, refresh_parts=True, edits=None, recording=None):
    """Replace only the finished object's geometry. Return it and the open seam count."""
    from . import animation_cache, finish_edits, finish_rebuild
    if finish_rebuild.needed(root, bpy.context.scene.designblender.body):
        raise placement.PlacementError('Use Rebuild for Chosen Body to replace this finish and keep a copy of its hand edits.')
    saved = animation_cache.record(shape_object.find(root))
    if recording is None and saved is not None and not saved['stale']:
        raise placement.PlacementError('This changes the shape. Use Frame as Drape, then update the finished mesh. Colorway changes can keep the recording.')
    mesh, positions, _ = shape_object.starting_shape(root, garment)
    if not mesh.pieces:
        raise placement.PlacementError("Place at least one piece in 3D first")
    shape, chains = _source(root, garment, mesh, positions, recording=recording)
    if recording:
        shape.positions = recording.positions(recording.start)
    original = shape
    settings = root.designblender_finish
    target = None
    if settings.topology == 'QUADS':
        from .delaunay import cdt
        target = quads.mesh(garment, cdt, settings.quad_size, pieces=shape.pieces)
        shape = quads.carry(shape, target, chains, cache=recording.quads if recording else None)
        result = quads.build(garment, shape, target)
    else:
        result = finish.build(garment, shape, chains)
    if not len(result.faces):
        raise placement.PlacementError("The current cloth has no faces")
    faces = [list(face) for face in result.faces]
    corners = np.concatenate(faces)
    uv = np.concatenate(result.uv)
    rest = np.concatenate(result.rest)
    triangles = np.array([[face[0], face[i], face[i+1]] for face in faces for i in range(1, len(face)-1)])
    from . import finish_armature, finish_clearance
    collision = recording.initial if recording else finish_clearance.read(shape_object.find(root))
    obj = find(root)
    attached = obj.get(finish_armature._RIG) if obj else None
    if attached:
        rig, _ = finish_armature._body(bpy.context.scene.designblender.body)
        if rig != attached:
            raise placement.PlacementError("Choose the body this finished mesh follows before updating it.")
    if obj is not None:
        shape_object.check_transform(obj)
    thickness, density = settings.thickness, settings.density
    data = bpy.data.meshes.new(root.name + " Finished")
    same_colorway = obj is None or obj.get(_COLORWAY, garment.current_colorway) == garment.current_colorway
    if obj is None:
        obj = bpy.data.objects.new(data.name, data)
        obj[MARK] = True
        for collection in root.users_collection:
            collection.objects.link(obj)
        obj.parent = root
        obj.matrix_parent_inverse = root.matrix_world.inverted()
        obj.vertex_groups.new(name=_GROUP)
        bpy.context.view_layer.update()
        subdivision = obj.modifiers.new("Density", "SUBSURF")
        subdivision.levels = subdivision.render_levels = density
        subdivision.uv_smooth = "PRESERVE_BOUNDARIES"
        solid = obj.modifiers.new("Thickness", "SOLIDIFY")
        solid.solidify_mode = "EXTRUDE"
        solid.offset = 0
        solid.use_even_offset = finish.even_offset_safe(result.positions, triangles)
        obj[_EVEN_OFFSET] = solid.use_even_offset
        solid.use_rim = True
        solid.vertex_group = _GROUP
        solid.thickness_vertex_group = 0
        solid.show_viewport = solid.show_render = thickness
        materials = [colorway_look.material(root, fid, garment.current_colorway) or fabric_look.ensure(root, fabrics.find_fabric(garment, fid))
                     for fid in result.fabrics]
    else:
        materials = [slot.material for slot in obj.material_slots]
        if not same_colorway:
            previous = obj.get(_MATERIALS, {})
            for index, fid in enumerate(obj.data.get(fabric_look.SLOTS, ())):
                if index < len(materials) and fid and materials[index] == previous.get(fid):
                    materials[index] = colorway_look.material(root, fid, garment.current_colorway) or materials[index]
        old_ids = list(obj.data.get(fabric_look.SLOTS, ()))[:len(materials)]
        old_ids += [""] * (len(materials) - len(old_ids))
        # Keep hand replacements in their slots, and append newly used fabrics.
        new_ids = [fid for fid in result.fabrics if fid not in old_ids]
        slots = old_ids + new_ids
        indices = np.array([slots.index(fid) for fid in result.fabrics], np.int32)
        result.face_fabric = indices[result.face_fabric]
        materials += [colorway_look.material(root, fid, garment.current_colorway) or fabric_look.ensure(root, fabrics.find_fabric(garment, fid))
                      for fid in new_ids]
        # Slot IDs include user-added slots so future fabrics cannot claim them.
        result.fabrics = slots
    assigned = result.face_fabric.copy()
    if _ASSIGNED in obj.data.attributes and len(obj.data.polygons) == len(result.faces):
        previous = np.empty(len(result.faces), np.int32)
        actual = np.empty(len(result.faces), np.int32)
        obj.data.attributes[_ASSIGNED].data.foreach_get("value", previous)
        obj.data.polygons.foreach_get("material_index", actual)
        old_uv = np.empty(uv.size, np.float32)
        if len(obj.data.loops) == len(corners) and obj.data.uv_layers.get("Pattern"):
            obj.data.uv_layers["Pattern"].uv.foreach_get("vector", old_uv)
            vertices = np.empty(len(corners), np.int32)
            obj.data.loops.foreach_get("vertex_index", vertices)
            offsets = np.r_[0, np.cumsum([len(face) for face in faces])]
            same = np.array([np.array_equal(old_uv.reshape(-1, 2)[a:b], uv[a:b].astype(np.float32))
                             or np.array_equal(vertices[a:b], corners[a:b])
                             for a, b in zip(offsets[:-1], offsets[1:])])
            result.face_fabric[same & (actual != previous)] = actual[same & (actual != previous)]
    world = np.array(shape_object.world_matrix(obj).inverted())
    local = result.positions @ world[:3, :3].T + world[:3, 3]
    data.from_pydata(local.tolist(), [], faces)
    data.polygons.foreach_set("use_smooth", np.ones(len(result.faces), bool))
    # Creases keep subdivision from pulling seams toward the triangles beside them.
    edges = np.empty(len(data.edges) * 2, np.int32)
    data.edges.foreach_get("vertices", edges)
    sewn = {tuple(sorted(edge)) for edge in result.seams.tolist()}
    crease = [float(tuple(sorted(edge)) in sewn) for edge in edges.reshape(-1, 2).tolist()]
    data.attributes.new("crease_edge", "FLOAT", "EDGE").data.foreach_set("value", crease)
    # Sharp open edges keep the rim out of the cloth's smooth shading.
    borders = np.sort(np.array([(a, b) for face in faces for a, b in zip(face, face[1:]+face[:1])]), axis=1)
    ends, uses = np.unique(borders, axis=0, return_counts=True)
    hems = set(map(tuple, ends[uses == 1].tolist()))
    sharp = [tuple(sorted(edge)) in hems for edge in edges.reshape(-1, 2).tolist()]
    data.attributes.new("sharp_edge", "BOOLEAN", "EDGE").data.foreach_set("value", sharp)
    if garment.trims:
        from ..core import trims
        # Hold actual binding corners during subdivision. Otherwise even a
        # square cloth corner becomes a bevel under its mitred strip.
        held = np.zeros(len(local), np.float32)
        border_count = np.bincount(np.array(list(hems), int).ravel(), minlength=len(local))
        face_piece = np.repeat(result.face_piece, [len(face) for face in faces])
        covered = {}
        owners = garment.edge_owners()
        for trim in garment.trims:
            if trim.kind != 'binding':
                continue
            for span in trim.spans:
                edge = owners[span.edge][1]
                for fraction in (span.start, span.end):
                    point = edge.start if fraction == 0 else edge.end if fraction == 1 else None
                    if point:
                        covered.setdefault(point, set()).add(edge.id)
        for pi, pid in enumerate(shape.pieces):
            piece = garment.piece(pid)
            targets = [p for p in trims._pattern_corners(piece)
                       if any(len(covered.get(point_id, ())) > 1 and np.linalg.norm(np.array(pos)-p) < 1e-13
                              for point_id, pos in piece.points.items())]
            mask = face_piece == pi
            if not mask.any():
                continue
            for point in targets:
                hit = np.linalg.norm(rest[mask]-point, axis=1) < max(np.ptp(rest[mask], axis=0).max()*1e-7, 1e-13)
                vertices = corners[mask][hit]
                held[vertices[border_count[vertices] == 2]] = 1
        data.attributes.new('crease_vert', 'FLOAT', 'POINT').data.foreach_set('value', held)
    for mat in materials:
        data.materials.append(mat)
    data[fabric_look.SLOTS] = result.fabrics
    data.polygons.foreach_set("material_index", result.face_fabric.astype(np.int32))
    data.attributes.new(_ASSIGNED, "INT", "FACE").data.foreach_set("value", assigned.astype(np.int32))
    data.uv_layers.new(name="Pattern").uv.foreach_set("vector", uv.ravel().astype(np.float32))
    data.attributes.new(shape_object._REST, 'FLOAT2', 'CORNER').data.foreach_set(
        'vector', rest.ravel().astype(np.float32))
    cloth = shape_object.find(root)
    piece_ids = list(cloth.data[shape_object._MARK]) if cloth else shape.pieces
    indices = np.array([piece_ids.index(pid) if pid in piece_ids else -1 for pid in shape.pieces], np.int32)
    data.attributes.new(shape_object._PIECE, 'INT', 'FACE').data.foreach_set(
        'value', indices[result.face_piece])
    data.attributes.new(graphic_look.READY, 'FLOAT', 'FACE').data.foreach_set(
        'value', np.ones(len(result.faces), np.float32))
    data[_PIECES] = piece_ids
    if shape_object.mesh_spacing(cloth) != 1.:
        data[shape_object._SPACING] = shape_object.mesh_spacing(cloth)
    finish_edits.remember_prints(data, garment)
    painted = np.zeros(len(local), bool)
    if obj.data != data:
        groups = {}
        group_names = [group.name for group in obj.vertex_groups]
        if len(obj.data.vertices) == len(local) and len(obj.data.loops) == len(corners):
            previous_corners = np.empty(len(corners), np.int32)
            obj.data.loops.foreach_get('vertex_index', previous_corners)
            if np.array_equal(previous_corners, corners):
                for vertex in obj.data.vertices:
                    for member in vertex.groups:
                        groups.setdefault((member.group, member.weight), []).append(vertex.index)
                solid = _modifier(obj, "SOLIDIFY")
                group = obj.vertex_groups.get(_GROUP) or (obj.vertex_groups.get(solid.vertex_group) if solid else None)
                if group:
                    actual = np.zeros(len(local), np.float32)
                    for vertex in obj.data.vertices:
                        for member in vertex.groups:
                            if member.group == group.index:
                                actual[vertex.index] = member.weight
                    previous = obj.data.get(_WEIGHTS)
                    painted = actual != np.asarray(previous, np.float32) if previous is not None else np.ones(len(local), bool)
        previous_collision = obj.data.get(finish_clearance._BODY)
        shape_object._replace_mesh(obj, data)
        if previous_collision and previous_collision.users == 0:
            bpy.data.meshes.remove(previous_collision)
        restored = [obj.vertex_groups.get(name) or obj.vertex_groups.new(name=name)
                    for name in group_names]
        for (index, weight), vertices in groups.items():
            restored[index].add(vertices, weight, 'REPLACE')
    group = obj.vertex_groups.get(_GROUP)
    solid = _modifier(obj, "SOLIDIFY")
    if solid is not None:
        if _EVEN_OFFSET in obj and solid.use_even_offset == obj[_EVEN_OFFSET]:
            solid.use_even_offset = finish.even_offset_safe(result.positions, triangles)
            obj[_EVEN_OFFSET] = solid.use_even_offset
        if graphic_look.SHELL not in obj.vertex_groups:
            obj.vertex_groups.new(name=graphic_look.SHELL)
        solid.shell_vertex_group = graphic_look.SHELL
    if group is None and solid is not None:
        group = obj.vertex_groups.get(solid.vertex_group)
    if group is None:
        group = obj.vertex_groups.new(name=_GROUP)
    thickest = float(result.thickness.max())
    # Solidify measures thickness in the object's coordinates.
    size = float(np.cbrt(abs(np.linalg.det(np.array(shape_object.world_matrix(obj))[:3, :3]))))
    local_thickness = thickest / size
    if solid is not None and (_THICKNESS not in obj or solid.thickness == np.float32(obj[_THICKNESS])):
        solid.thickness = local_thickness  # unless the user set their own
    obj[_THICKNESS] = local_thickness
    data[_UNIT] = cloth_scale.mesh_unit(shape)
    weights = result.thickness / thickest
    # The two sides of a turned seam meet in one fold. Taper the shell
    # there so Solidify does not push either inside face through the other.
    text = document.dumps(garment)
    reverse = turned(text, tuple(shape.pieces))[result.face_piece]
    if reverse.any():
        flipped = np.repeat(reverse, [len(f) for f in faces])
        weights[np.intersect1d(corners[flipped], corners[~flipped])] = 0
    data[_WEIGHTS] = weights.astype(np.float32).tolist()
    for weight in np.unique(weights):
        vertices = np.flatnonzero((weights == weight) & ~painted)
        if len(vertices):
            group.add(vertices.tolist(), float(weight), "REPLACE")
    obj['designblender_quad_share'] = sum(len(face) == 4 for face in faces) / len(faces)
    cloth = shape_object.find(root)
    stamp = _stamp(cloth) if cloth else ""
    if cloth:
        _stamps[cloth.session_uid] = stamp
    obj[_SOURCE], obj[_DOCUMENT] = stamp, text
    obj[_COLORWAY] = garment.current_colorway
    obj[_TOPOLOGY], obj[_QUAD_SIZE] = settings.topology, settings.quad_size
    obj[_MATERIALS] = {fid: colorway_look.material(root, fid, garment.current_colorway)
                       for fid in result.fabrics if colorway_look.material(root, fid, garment.current_colorway)}
    if recording:
        recording.bind(obj, original, chains, target, result.vertex_map, triangles)
    show(root, True)
    data.update()
    armatures = [(m, m.show_viewport, m.show_render) for m in obj.modifiers if attached and m.type == 'ARMATURE']
    for modifier, _, _ in armatures:
        modifier.show_viewport = modifier.show_render = False
    finish_clearance.capture(obj, collision, shape, result.vertex_map,
                             original=original if settings.topology == 'QUADS' else None)
    finish_clearance.correct(obj)
    if attached:
        painted = edits.painted_bones(data, garment) if edits else None
        finish_armature.apply(obj, finish_armature.prepare(obj, bpy.context.scene.designblender.body, painted))
        obj[_BODY] = bpy.context.scene.designblender.body
        for modifier, viewport, render in armatures:
            modifier.show_viewport, modifier.show_render = viewport, render
    finish_edits.remember(obj, painted if attached else None)
    if edits:
        finish_edits.carry(obj, garment, edits)
    from . import surface_parts
    if refresh_parts:
        surface_parts.refresh(root, garment)
    if recording:
        recording.bake(obj, garment)
    obj[_OPEN_SEAMS] = result.open_seams
    return obj, result.open_seams


def _source(root, garment, mesh, positions, *, recording=None):
    """Keep hand-edited topology when the pattern still matches; remap its seams."""
    obj = shape_object.find(root)
    current = shape_object.read(obj) if obj else None
    if obj:
        mesh = shape_object.saved_layout(garment, mesh, obj.data.get(shape_object._TOPOLOGY))
    chains = sewing.sewn_runs(garment, mesh)
    if current is not None:
        same = (current.pieces == mesh.pieces
                and np.array_equal(current.vertex_piece, mesh.vertex_piece)
                and np.array_equal(current.rest, mesh.rest.astype(np.float32)))
        if (obj.data.get(shape_object._TOPOLOGY) == shape_object.topology_stamp(mesh)
                or (shape_object._TOPOLOGY not in obj.data and same)):
            lookup = {}
            for i, (piece, point) in enumerate(zip(current.vertex_piece, current.rest)):
                key = (int(piece), *point)
                lookup[key] = -1 if key in lookup else i
            mapping = np.array([lookup.get((int(piece), *point), -1)
                                for piece, point in zip(mesh.vertex_piece, mesh.rest.astype(np.float32))])
            chains = [meshing.SeamChain(c.seam, mapping[c.a], mapping[c.b], c.fractions, c.gap) for c in chains]
            current.pattern = mesh.pattern
            return current, chains
    if recording:
        raise placement.PlacementError("The cloth no longer matches the recording. Record the animation again.")
    return drape.Shape(mesh.pieces, mesh.vertex_piece, mesh.rest, mesh.triangles, positions, mesh.pattern), chains


class DESIGNBLENDER_OT_create_finished_mesh(Operator):
    """Create a welded surface from the current cloth, with editable thickness"""

    bl_idname = "designblender.create_finished_mesh"
    bl_label = "Create Finished Mesh"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        root = state.root(context)
        return (root is not None and shape_object.find(root) is not None
                and not simulate.running() and (find(root) is None or find(root).mode != "EDIT"))

    def execute(self, context):
        previous = find(state.root(context))
        previous_data = previous.data if previous else None
        try:
            obj, opened = create(state.root(context), store.load(state.root(context)))
        except (meshing.MeshError, placement.PlacementError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        if obj.data == previous_data:
            self.report({'INFO'}, 'Finished mesh look updated; geometry and recording kept')
            state.redraw(context)
            return {'FINISHED'}
        from ..core import trims
        garment = store.load(state.root(context))
        for trim in garment.trims:
            problem = trims.geometry_problem(garment, trim)
            if problem:
                self.report({'WARNING'}, f'{trim.name} was left out: {problem}')
        obj = find(state.root(context))
        share = f"; {obj['designblender_quad_share']:.0%} quads" if state.root(context).designblender_finish.topology == 'QUADS' else ""
        self.report({"INFO"}, f"Finished mesh created{share}; {opened} open seam{'s' if opened != 1 else ''} left unwelded")
        from . import finish_edits
        kept, lost, copy = obj.get(finish_edits.KEPT), obj.get(finish_edits.NOTES), finish_edits.copy(state.root(context))
        if kept:
            self.report({'INFO'}, f'Your changes were fitted to the update: {kept}. {copy.name} keeps the mesh as you last edited it')
        if lost:
            self.report({'WARNING'}, f"Not carried over, only in the hidden {copy.name}: {'; '.join(lost)}")
        state.redraw(context)
        return {"FINISHED"}


class DESIGNBLENDER_PT_finished_mesh(Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "DesignBlender"
    bl_label = "Finished Mesh"
    bl_order = 60
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        root = state.root(context)
        if root is None:
            self.layout.label(text="Choose a garment first")
            return
        settings, obj = root.designblender_finish, find(root)
        from . import finish_animation, finish_rebuild
        rebuild = finish_rebuild.needed(root, context.scene.designblender.body)
        from . import seam_view
        seam_view.labels_prop(self.layout, context, settings, "colorway")
        seam_view.labels(self.layout, context, "Keeps this choice when the current look changes")
        self.layout.prop(settings, "topology", expand=not seam_view.narrow(context))
        if settings.topology == 'QUADS':
            self.layout.prop(settings, "quad_size")
        if not rebuild:
            row = self.layout.row()
            row.enabled = obj is not None and not simulate.running() and not finish_animation.active(root)
            row.operator(DESIGNBLENDER_OT_attach_finished_mesh.bl_idname)
        if obj and obj.get('designblender_finish_rig') and not finish_animation.active(root):
            self.layout.label(text="Follows the previous body" if rebuild else "Follows the avatar", icon='ARMATURE_DATA')
        if obj and settings.topology == 'QUADS':
            self.layout.label(text=f"{obj.get('designblender_quad_share', 0):.0%} quads")
        self.layout.prop(settings, "thickness")
        self.layout.prop(settings, "density")
        from . import check_tools
        outdated = check_tools.outdated_notice(self.layout, context)
        if rebuild:
            self.layout.operator(finish_rebuild.DESIGNBLENDER_OT_rebuild_for_body.bl_idname)
        else:
            self.layout.operator(DESIGNBLENDER_OT_create_finished_mesh.bl_idname,
                                 text="Update Finished Mesh" if obj else "Create Finished Mesh")
            finish_animation.panel(self.layout, context, root)
        row = self.layout.row()
        row.enabled = obj is not None and not simulate.running()
        row.prop(settings, "show", expand=not seam_view.narrow(context))
        if obj and obj.get(_OPEN_SEAMS, 0):
            box = self.layout.box()
            warning = box.column(align=True)
            warning.alert = True
            warning.label(text="Partial finish", icon="ERROR")
            opened = obj[_OPEN_SEAMS]
            warning.label(text=f"{opened} open seam{'s' if opened != 1 else ''} left unwelded")
            if not outdated:
                box.operator('designblender.check_garment', icon='VIEWZOOM')
        from . import finish_edits
        copy = finish_edits.copy(root)
        if copy:
            box = self.layout.box()
            if obj and obj.get(finish_edits.NOTES):
                box.label(text='Not carried over by the update:', icon='ERROR')
                width = max(20, int(context.region.width / (7.5 * context.preferences.system.ui_scale)) - 5)
                for note in obj[finish_edits.NOTES]:
                    for line in textwrap.wrap(note, width):
                        box.label(text=line)
            box.prop(copy, 'hide_viewport', text='Show Before Update Copy', invert_checkbox=True)
            box.label(text='New hand edits replace this copy')
            box.label(text='Rename or edit it to keep it')
        if stale(root):
            self.layout.label(text="Older than the simulated shape", icon="FILE_REFRESH")


@persistent
def _changed(scene, depsgraph):
    updated = {update.id.original.session_uid for update in depsgraph.updates
               if update.is_updated_geometry or update.is_updated_transform}
    for root in store.roots(scene):
        obj = shape_object.find(root)
        if obj is not None and find(root) is not None:
            if obj.session_uid in updated or obj.data.session_uid in updated or root.session_uid in updated:
                busy = obj.mode == "EDIT" or simulate.running()
                _stamps[obj.session_uid] = None if busy else _stamp(obj)
        elif root.get(_SHOW):  # the finished object was deleted by hand
            simulated(root)


@persistent
def _restore(*_):
    from . import finish_clearance, game_asset
    finish_clearance.clear()
    _stamps.clear()
    for root in store.roots(bpy.context.scene):
        obj = shape_object.find(root)
        if obj is not None and find(root) is not None:
            _stamps[obj.session_uid] = _stamp(obj)
        if not game_asset.shown(root):
            show(root, bool(root.get(_SHOW)))


class DESIGNBLENDER_OT_attach_finished_mesh(Operator):
    """Copy the body’s weights and follow its armature from this drape"""

    bl_idname = 'designblender.attach_finished_mesh'
    bl_label = 'Attach to Avatar'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        from . import finish_animation
        root = state.root(context)
        obj = find(root) if root else None
        return obj is not None and obj.mode == 'OBJECT' and not simulate.running() and not finish_animation.active(root)

    def execute(self, context):
        from . import finish_armature, surface_parts
        root = state.root(context)
        try:
            finish_armature.attach(find(root), context.scene.designblender.body)
            surface_parts.refresh(root)
        except ValueError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        surface_parts.moved(root)
        self.report({'INFO'}, 'Finished mesh follows the avatar; the current drape is kept')
        state.redraw(context)
        return {'FINISHED'}


_CLASSES = (FinishSettings, DESIGNBLENDER_OT_create_finished_mesh, DESIGNBLENDER_OT_attach_finished_mesh,
            DESIGNBLENDER_PT_finished_mesh)
_HANDLERS = (bpy.app.handlers.load_post, bpy.app.handlers.undo_post, bpy.app.handlers.redo_post)


def register():
    from . import finish_rebuild
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Object.designblender_finish = PointerProperty(type=FinishSettings)
    finish_rebuild.register()
    bpy.app.handlers.depsgraph_update_post.append(_changed)
    for handlers in _HANDLERS:
        handlers.append(_restore)


def unregister():
    from . import finish_clearance, finish_rebuild
    finish_rebuild.unregister()
    finish_clearance.clear()
    for handlers in _HANDLERS:
        handlers.remove(_restore)
    bpy.app.handlers.depsgraph_update_post.remove(_changed)
    _stamps.clear()
    del bpy.types.Object.designblender_finish
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
