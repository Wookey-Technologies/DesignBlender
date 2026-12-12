# SPDX-License-Identifier: Apache-2.0
"""One place to take a finished garment to a game: detail levels, baking and export."""

import hashlib
import math
import os
import time
import zlib

import bpy
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, EnumProperty, IntProperty, IntVectorProperty, PointerProperty, StringProperty
from bpy.types import Operator, Panel, PropertyGroup
from bpy_extras.io_utils import ExportHelper
import numpy as np

from ..core import placement, simplify
from ..export import texture_bake
from . import fabric_maps, finish_armature, finished_mesh, game_bake, game_job, game_mesh, simulate, state, store, surface_parts, trim_mesh

_COLLECTION = 'designblender_game_collection'
_ROOT = 'designblender_game_root'
_SHOWN = 'designblender_game_shown'  # 0 for the garment, 1 for the first level
_STAMP = 'designblender_game_stamp'
_DENSITY = 'designblender_game_density'  # texture pixels per centimeter
_SIZE = 'designblender_game_size'
_MAX = 4
_run = None  # the running operator
_message = ''
_CHECK_DELAY = .4
_pending = {}  # last panel draw by garment name
_older = {}  # whether image pixels changed, by game collection session ID


def running():
    return _run is not None


def collection(root):
    found = root.get(_COLLECTION)
    # A copied garment still points to the result of the first one.
    return found if found is not None and found.get(_ROOT) == root else None


def levels(root):
    """The finished levels, most detailed first."""
    found = collection(root)
    return sorted((o for o in found.objects if game_mesh.MARK in o), key=lambda o: o[game_mesh.MARK]) if found else []


def shown(root):
    """Which level is in view, counted from 1, or 0 while the garment is."""
    return min(root.get(_SHOWN, 0), len(levels(root)))


def _hide(obj, hidden):
    if obj.hide_viewport != hidden:
        if hidden:
            obj.hide_viewport = True
        else:
            finished_mesh.enable_in_viewport(obj)
    if obj.hide_render != hidden:
        obj.hide_render = hidden
    if not hidden and obj.name in bpy.context.view_layer.objects and obj.hide_get():
        obj.hide_set(False)


def hide(root):
    """Leave the view to the garment itself."""
    if _SHOWN in root:
        del root[_SHOWN]
        for obj in levels(root):
            _hide(obj, True)


def show(root, number):
    """Show one level in place of the garment, or the finished mesh for 0."""
    finished_mesh.show(root, True)  # also hides every level
    number = max(0, min(number, len(levels(root))))
    if not number:
        return
    for obj in levels(root):
        _hide(obj, obj[game_mesh.MARK] != number - 1)
    _hide(finished_mesh.find(root), True)
    surface_parts.moved(root)
    root[_SHOWN] = number
    surface_parts.refresh(root)


def _used(mesh, materials):
    """Only slots assigned to faces. The finish keeps old slots for hand edits."""
    if not materials or not mesh.polygons:
        return
    indices = np.empty(len(mesh.polygons), np.int32)
    mesh.polygons.foreach_get('material_index', indices)
    for index in np.flatnonzero(np.bincount(indices)).tolist():
        if index < len(materials) and materials[index]:
            yield materials[index]


def _materials(obj):
    return _used(obj.data, [slot.material for slot in obj.material_slots])


def _pixels(image):
    """Read one image at a time, never during panel drawing or progress updates."""
    if not all(image.size):
        return None
    values = np.empty(len(image.pixels), np.float32)
    image.pixels.foreach_get(values)
    return tuple(image.size), zlib.crc32(values)


def _stamp(root, pixels=True):
    obj, settings = finished_mesh.find(root), root.designblender_finish
    rig = obj.get(finish_armature._RIG)
    quad_size = settings.get('quad_size', obj.get(finished_mesh._QUAD_SIZE, 0))
    materials = [mat for source in (obj, trim_mesh.find(root)) if source for mat in _materials(source)]
    looks = [fabric_maps.signature(mat) for mat in materials]
    stamp = [root[store.PROPERTY], *(str(obj.get(key, '')) for key in (finished_mesh._SOURCE, finished_mesh._COLORWAY)),
             f'{settings.thickness} {settings.density} {settings.topology} {quad_size}', rig.name if rig else '',
             hashlib.sha256(str(looks).encode()).hexdigest()]
    if pixels:
        images = dict.fromkeys(im for mat in materials for slot in fabric_maps.slots(mat)
                               if (im := fabric_maps.image(mat, slot)))
        stamp.append(str([_pixels(im) for im in images]) if images else '')
    return stamp


def stale(root, pixels=True):
    found = collection(root)
    if not found or finished_mesh.find(root) is None:
        return False
    saved = list(found.get(_STAMP, ()))
    return (saved if pixels else saved[:-1]) != _stamp(root, pixels)


def _panel_stale(root):
    if stale(root, pixels=False):
        return True
    found = collection(root)
    if not found[_STAMP][-1]:
        return False
    # Reloading the same path and painting an already dirty image leave
    # the quick checks unchanged. Compare pixels after editing pauses.
    _pending[root.name] = time.monotonic()
    if not bpy.app.timers.is_registered(_check_pixels):
        bpy.app.timers.register(_check_pixels, first_interval=_CHECK_DELAY)
    return _older.get(found.session_uid, False)


def _check_pixels():
    for name, last in list(_pending.items()):
        if time.monotonic() - last < _CHECK_DELAY:
            continue
        del _pending[name]
        root = bpy.data.objects.get(name)
        found = collection(root) if root else None
        if not found or running() or stale(root, pixels=False):
            continue
        uid, changed = found.session_uid, stale(root)
        if changed != _older.get(uid, False):
            _older[uid] = changed
            state.redraw(bpy.context)
    return _CHECK_DELAY if _pending else None


def _scene_tools(studio):
    """Blender's own unwrapping and packing, run on throwaway meshes."""
    def edit(mesh, operate):
        studio.own(mesh)
        obj = bpy.data.objects.new(mesh.name, mesh)
        studio.scene.collection.objects.link(obj)
        layer = studio.scene.view_layers[0]
        layer.update()
        for other in studio.scene.objects:
            other.select_set(other == obj, view_layer=layer)
        layer.objects.active = obj
        with bpy.context.temp_override(scene=studio.scene, view_layer=layer, active_object=obj, object=obj,
                                       selected_objects=[obj], selected_editable_objects=[obj]):
            bpy.ops.object.mode_set(mode='EDIT')
            with bpy.context.temp_override(edit_object=obj, mode='EDIT_MESH'):
                bpy.ops.mesh.select_all(action='SELECT')
                operate()
            bpy.ops.object.mode_set(mode='OBJECT')
        uv = np.empty(len(mesh.loops) * 2, np.float32)
        mesh.uv_layers[0].uv.foreach_get('vector', uv)
        bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.meshes.remove(mesh)
        return uv.reshape(-1, 3, 2).astype(float)

    def unwrap(points, triangles):
        mesh = game_mesh.build(game_bake.SCENE, points, triangles, (('UVMap', np.zeros((triangles.size, 2))),))
        return edit(mesh, lambda: bpy.ops.uv.smart_project(angle_limit=math.radians(70)))

    def pack(islands, gap, turn):
        flat = np.concatenate(islands)
        shift = np.repeat(np.arange(len(islands)), [len(i) * 3 for i in islands])
        points = np.column_stack((flat.reshape(-1, 2), shift))
        # Triangles of one island must share vertices to be one island to Blender.
        key = np.column_stack((shift, np.rint(flat.reshape(-1, 2) / np.ptp(flat) * 1e7))).astype(np.int64)
        _, first, index = np.unique(key, axis=0, return_index=True, return_inverse=True)
        mesh = game_mesh.build(game_bake.SCENE, points[first], index.reshape(-1, 3), (('UVMap', flat),))
        uv = edit(mesh, lambda: bpy.ops.uv.pack_islands(
            rotate=turn, rotate_method='CARDINAL', scale=True, margin_method='FRACTION', margin=gap,
            shape_method='CONCAVE')).reshape(-1, 2)
        result, start = [], 0
        for island in islands:
            own = island.reshape(-1, 2)
            solved, *_ = np.linalg.lstsq(np.column_stack((own, np.ones(len(own)))), uv[start:start + len(own)], rcond=None)
            result.append(solved.T)
            start += len(own)
        return result
    return unwrap, pack


def make(root, size, targets, occlusion):
    """Build and bake everything, as a generator of (progress, text) and Bake runs.

    Nothing in the scene changes until all levels and textures are ready.
    """
    yield 0, 'Reading the garment'
    finished_mesh.show(root, True)
    surface_parts.refresh(root)
    bpy.context.view_layer.update()
    studio = game_bake.Studio()
    try:
        unwrap, pack = _scene_tools(studio)
        if not targets or any(t <= 0 for t in targets) or any(a < b for a, b in zip(targets, targets[1:])):
            raise ValueError('Use fewer triangles at each detail level')
        if finished_mesh.stale(root):
            raise placement.PlacementError('Update the finished mesh before making the game asset')
        model = game_mesh.read(root, unwrap, studio.own)
        # The snapshots include modifier assignments and object overrides.
        for mesh in (model.cloth, *model.solid_parts, *model.flat_parts):
            for mat in _used(mesh, mesh.materials):
                for slot in fabric_maps.slots(mat):
                    if fabric_maps.missing(mat, slot):
                        label = slot.replace('_', ' ')
                        raise ValueError(f'{mat.name}: open the missing {label} image or clear it before baking')
        steps = simplify.levels(model.surface, targets)
        while True:
            try:
                yield .05 + .3 * next(steps), 'Making lighter versions'
            except StopIteration as done:
                surfaces = done.value
                break
        yield .35, 'Checking the fit'
        collision = game_mesh.collision(root)
        points, kept = [], []
        for number, surface in enumerate(surfaces):
            locked = np.zeros(len(model.surface.points), bool)
            while True:
                yield .37, f'Fitting LOD{number} to the cloth'
                fitted = game_mesh.fit(model, surface, locked)
                contacts = np.union1d(game_mesh.body_intersections(model, surface, fitted, collision),
                                      game_mesh.layer_intersections(model, surface, fitted))
                if not len(contacts) or surface.count() >= model.surface.count():
                    break
                # Keep contact areas detailed; simplify the rest of the cloth.
                more = game_mesh.protect(model, surface, contacts, locked)
                target = targets[number] if more else min(model.surface.count(), math.ceil(surface.count() * 1.5))
                reducing = simplify.levels(model.surface, [target], locked=locked)
                while True:
                    try:
                        next(reducing)
                        yield .37, f'Keeping LOD{number} clear of the body and layers'
                    except StopIteration as done:
                        surface = done.value[0]
                        break
            if kept and surface.count() >= kept[-1].count():
                continue
            kept.append(surface)
            points.append(fitted)
        surfaces = kept
        yield .39, 'Placing pieces on the texture'
        game_mesh.layout(model, surfaces[0], size, pack)
        game_mesh.unfold(model)
        lowest, _ = game_mesh.level_mesh(model, surfaces[0], points[0], game_bake.SCENE)
        studio.own(lowest)
        baking = game_bake.maps(studio, model, lowest, size, occlusion)
        while True:
            try:
                step = next(baking)
            except StopIteration as done:
                maps = done.value
                break
            yield step if isinstance(step, game_bake.Bake) else (.4 + .55 * step[0], step[1])
        yield .95, 'Finishing'
        _publish(root, model, surfaces, points, maps, size)
    finally:
        studio.close()


def _publish(root, model, surfaces, points, maps, size):
    """Replace the previous result."""
    name = bpy.path.clean_name(root.name)
    new = bpy.data.collections.new(root.name + ' Game Asset')
    objects = []
    try:
        for number, (surface, position) in enumerate(zip(surfaces, points)):
            objects.append(game_mesh.publish(root, model, number, surface, position, f'{name}_LOD{number}', new))
        material = _material(name, maps, size)
        for obj in objects:
            obj.data.materials.append(material)
        (root.users_collection[0] if root.users_collection else bpy.context.scene.collection).children.link(new)
        new[_ROOT], new[_STAMP], new[_DENSITY] = root, _stamp(root), game_mesh.density(model) * size / 100
        new[_SIZE] = size
    except Exception:
        _discard(new)
        raise
    old = collection(root)
    if old:
        _discard(old)
    for number, obj in enumerate(objects):
        obj.name = obj.data.name = f'{name}_LOD{number}'
    material.name = name + '_Game'
    for node in material.node_tree.nodes:
        if node.type == 'TEX_IMAGE' and node.image:
            node.image.name = name + '_' + node.label
    new.name = root.name + ' Game Asset'
    root[_COLLECTION] = new
    show(root, 1)


def _discard(old):
    """Remove a result with everything only it used."""
    for obj in list(old.objects):
        if game_mesh.MARK not in obj:
            bpy.context.scene.collection.objects.link(obj)  # the user's own
            continue
        mesh = obj.data
        materials = [m for m in mesh.materials if m]
        bpy.data.objects.remove(obj, do_unlink=True)
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)
        for material in materials:
            _discard_material(material)
    bpy.data.collections.remove(old)


def _discard_material(material):
    if material.users:
        return
    images = {n.image for n in material.node_tree.nodes if n.type == 'TEX_IMAGE' and n.image}
    bpy.data.materials.remove(material)
    for image in images:
        if image.users == 0:
            bpy.data.images.remove(image)


def _image(name, values, size, color=False):
    image = bpy.data.images.new(name, size, size, alpha=values.ndim == 3 and values.shape[2] == 4)
    image.colorspace_settings.name = 'sRGB' if color else 'Non-Color'
    image.filepath_raw = '//' + bpy.path.clean_name(name) + '.png'
    pixels = np.ones((size, size, 4), np.float32)
    if values.ndim == 2:
        pixels[..., :3] = values[..., None]
    else:
        pixels[..., :values.shape[2]] = values
    image.pixels.foreach_set(pixels.ravel())
    image.update()
    image.pack()
    return image


def _material(name, maps, size):
    """One Principled material that both exporters understand."""
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    try:
        _fill_material(material, name, maps, size)
    except Exception:
        _discard_material(material)
        raise
    return material


def _fill_material(material, name, maps, size):
    nodes, links = material.node_tree.nodes, material.node_tree.links
    nodes.clear()
    output, surface = nodes.new('ShaderNodeOutputMaterial'), nodes.new('ShaderNodeBsdfPrincipled')
    output.location = 300, 0
    links.new(surface.outputs[0], output.inputs['Surface'])
    row = iter(range(300, -2000, -300))

    def texture(label, values, color=False):
        node = nodes.new('ShaderNodeTexImage')
        node.image, node.label, node.location = _image(f'{name}_{label}', values, size, color), label, (-700, next(row))
        return node

    color = texture_bake.to_srgb(maps['color'])
    clear = maps['alpha'].min() < .995
    base = texture('BaseColor', np.dstack((color, maps['alpha'])) if clear else color, True)
    links.new(base.outputs['Color'], surface.inputs['Base Color'])
    if clear:
        links.new(base.outputs['Alpha'], surface.inputs['Alpha'])
    for key, label in (('roughness', 'Roughness'), ('metallic', 'Metallic')):
        values = maps[key]
        if np.ptp(values) < .004:  # one value needs no texture
            surface.inputs[label].default_value = float(values.mean())
        else:
            links.new(texture(label, values).outputs['Color'], surface.inputs[label])
    relief = nodes.new('ShaderNodeNormalMap')
    normal = texture('Normal', maps['normal'])
    relief.location = -300, normal.location.y
    links.new(normal.outputs['Color'], relief.inputs['Color'])
    links.new(relief.outputs[0], surface.inputs['Normal'])
    if 'occlusion' in maps:
        # glTF export looks for this group. Blender itself computes its own shadows.
        from io_scene_gltf2.blender.com.material_helpers import create_settings_group, get_gltf_node_name
        group = bpy.data.node_groups.get(get_gltf_node_name()) or create_settings_group(get_gltf_node_name())
        node = nodes.new('ShaderNodeGroup')
        node.node_tree, node.location = group, (0, -500)
        links.new(texture('Occlusion', maps['occlusion']).outputs['Color'], node.inputs['Occlusion'])
    nodes.active = base


def build(root):
    """Make the game asset at once, for scripts."""
    settings = root.designblender_game
    for step in make(root, int(settings.size), list(settings.triangles)[:settings.levels], settings.occlusion):
        if isinstance(step, game_bake.Bake):
            with bpy.context.temp_override(**step.context):
                bpy.ops.object.bake(**step.options)
    return levels(root)


def _get_show(self):
    return shown(self.id_data)


def _set_show(self, value):
    show(self.id_data, value)


_SHOW_ITEMS = [('GARMENT', 'Finished', 'Show the finished mesh', 0)]
_SHOW_ITEMS += [(f'LOD{i}', f'LOD{i}', f'Show detail level {i}', i + 1) for i in range(_MAX)]


def _show_items(self, context):
    return _SHOW_ITEMS[:1 + len(levels(self.id_data))]


class GameSettings(PropertyGroup):
    size: EnumProperty(name='Texture Size', default='2048', items=[(str(s), str(s), f'{s} x {s} pixels') for s in texture_bake.SIZES])
    occlusion: BoolProperty(name='Ambient Occlusion', default=True,
                            description='Also bake soft shadows in folds, for engines that use them. Takes longer')
    levels: IntProperty(name='Detail Levels', default=3, min=1, max=_MAX,
                        description='How many versions to make, each with fewer triangles')
    triangles: IntVectorProperty(name='Triangles', size=_MAX, default=(16000, 6000, 2000, 700), min=20, soft_max=100000,
                                 description='Most triangles of this level, with both sides of the cloth and its details')
    show: EnumProperty(name='Show', items=_show_items, get=_get_show, set=_set_show)


class DESIGNBLENDER_OT_make_game_asset(Operator):
    """Make separate meshes with one baked material. The garment and finished mesh stay as they are"""

    bl_idname = 'designblender.make_game_asset'
    bl_label = 'Make Game Asset'
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        root = state.root(context)
        if root is None or finished_mesh.find(root) is None:
            cls.poll_message_set('Create the finished mesh first')
            return False
        if running() or simulate.running():
            return False
        if context.mode != 'OBJECT':
            cls.poll_message_set('Switch to Object Mode first')
            return False
        return True

    def execute(self, context):
        root = state.root(context)
        before = shown(root), bool(root.get(finished_mesh._SHOW))
        try:
            build(root)
        except (placement.PlacementError, ValueError, RuntimeError) as error:
            _show_again(root, before)
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        self._report(root)
        return {'FINISHED'}

    def invoke(self, context, event):
        global _run, _message
        root = state.root(context)
        self.root, self.before = root.name, (shown(root), bool(root.get(finished_mesh._SHOW)))
        self.saved, self.frame = root[store.PROPERTY], context.scene.frame_current
        self.scene = context.scene.name
        self.job = None
        self.source = _stamp(root)
        self.mesh = finished_mesh.find(root).data.session_uid
        self.progress, self.text, self.stopping = 0, 'Copying the scene for baking', False
        _run, _message = self, ''
        self.timer = context.window_manager.event_timer_add(.02, window=context.window)
        context.window_manager.modal_handler_add(self)
        state.redraw(context)
        return {'RUNNING_MODAL'}

    def _changed(self, context):
        root = state.root(context)
        return (context.scene.name != self.scene or root is None or root.name != self.root or finished_mesh.find(root) is None
                or root[store.PROPERTY] != self.saved or context.scene.frame_current != self.frame or context.mode != 'OBJECT'
                or self.mesh != finished_mesh.find(root).data.session_uid
                or self.source[:-1] != _stamp(root, pixels=False))

    def modal(self, context, event):
        if _run is not self:  # ended by undo or loading a file
            return {'CANCELLED'}
        if event.value == 'PRESS' and (event.type == 'ESC' or event.type == 'Z' and (event.ctrl or event.oskey)):
            self.stopping, self.text = True, 'Stopping'
            state.redraw(context)
            return {'RUNNING_MODAL'} if event.type == 'Z' else {'PASS_THROUGH'}
        if event.type != 'TIMER':
            return {'PASS_THROUGH'}
        if self.stopping:
            root = bpy.data.objects.get(self.root)
            message = 'Stopped. The previous game asset was kept' if root and levels(root) else 'Stopped'
            return self._finish(context, message)
        if self._changed(context):
            return self._finish(context, 'Stopped because the garment changed')
        root = bpy.data.objects[self.root]
        try:
            if self.job is None:
                self.job = game_job.Job(root)
                return {'PASS_THROUGH'}
            status = self.job.progress()
            self.progress, self.text = status['progress'], status['text']
            context.workspace.status_text_set(f'Game asset: {self.text}. Esc stops')
            if self.job.process.poll() is None:
                state.redraw(context)
                return {'PASS_THROUGH'}
            if self.job.process.returncode:
                raise RuntimeError(self.job.error())
            if self.source != _stamp(root):
                return self._finish(context, 'Stopped because a fabric image changed')
            self.job.adopt(root)
        except (placement.PlacementError, ValueError, RuntimeError, OSError) as error:
            self.report({'ERROR'}, str(error))
            return self._finish(context, str(error))
        return self._finish(context, '', True)

    def _finish(self, context, message, done=False):
        global _message
        _end()
        _message = message
        root = bpy.data.objects.get(self.root)
        if not done and root is not None and store.is_root(root):
            _show_again(root, self.before)
        if done:
            self._report(root)
        state.redraw(context)
        return {'FINISHED'} if done else {'CANCELLED'}

    def _report(self, root):
        from . import pucker_look
        counts = ', '.join(f'{len(obj.data.polygons):,}' for obj in levels(root))
        self.report({'INFO'}, f'Game asset made: {counts} triangles')
        for mat in finished_mesh.find(root).data.materials:
            if mat and mat.get(pucker_look.WARNING):
                self.report({'WARNING'}, f'{mat.name}: {mat[pucker_look.WARNING]}')
        if len(levels(root)) < root.designblender_game.levels:
            self.report({'WARNING'}, 'Some budgets need the same geometry. Only distinct detail levels were kept')
        wanted = list(root.designblender_game.triangles)
        for obj, target in zip(levels(root), wanted):
            if len(obj.data.polygons) > target * 1.05:
                self.report({'WARNING'}, f'{obj.name} needs more than {target:,} triangles to keep its borders, fit and details')

    def cancel(self, context):  # Blender closed the window or is quitting
        if _run is self:
            self._finish(context, 'Stopped')


def _show_again(root, before):
    number, finished = before
    if number:
        show(root, number)
    else:
        finished_mesh.show(root, finished)


def _end():
    """Stop and remove everything temporary."""
    global _run
    if _run is None:
        return
    run, _run = _run, None
    if run.job is not None:
        run.job.close()
    window = bpy.context.window_manager
    window.event_timer_remove(run.timer)
    for workspace in bpy.data.workspaces:
        workspace.status_text_set(None)


class DESIGNBLENDER_OT_stop_game_asset(Operator):
    """Stop and keep the previous game asset"""

    bl_idname = 'designblender.stop_game_asset'
    bl_label = 'Stop'
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        return running()

    def execute(self, context):
        _run.stopping, _run.text = True, 'Stopping'
        return {'FINISHED'}


def _export_warnings(context, root, objects, kind):
    """Check glTF levels with skinning but without unapplied modifiers."""
    from . import finish_checks
    skipped = [m for obj in objects for m in obj.modifiers
               if kind == 'GLTF' and m.show_viewport and m.type != 'ARMATURE']
    warnings = [f'glTF leaves out {m.name} on {m.id_data.name}. Apply it before export to keep its effect.'
                for m in skipped]
    if stale(root):
        warnings.append('The game asset is older than the garment. Update it to include the latest changes.')
    try:
        for modifier in skipped:
            modifier.show_viewport = False
        return warnings + finish_checks.export_warnings(context, root, objects)
    finally:
        for modifier in skipped:
            modifier.show_viewport = True


def export(context, root, path, kind, separate, report=None):
    """Write the levels and their armature. Returns the files written."""
    objects = levels(root)
    if not objects:
        raise placement.PlacementError('Make the game asset first')
    stem, extension = os.path.splitext(path)
    groups = [[obj] for obj in objects] if separate else [objects]
    targets = [f'{stem}_LOD{group[0][game_mesh.MARK]}{extension}' if separate else path for group in groups]
    existing = [target for target in targets if os.path.exists(target)]
    if existing:
        raise FileExistsError('Choose a new name or move the existing exports first: ' +
                              ', '.join(os.path.basename(target) for target in existing))
    layer = context.view_layer
    selected, active = [o for o in layer.objects if o.select_get()], layer.objects.active
    before = shown(root), bool(root.get(finished_mesh._SHOW))
    rig = objects[0].find_armature()
    rig_hidden = rig and (rig.hide_viewport, rig.hide_get())
    written = []
    try:
        for obj in objects:
            _hide(obj, False)
        if rig:
            rig.hide_viewport = False
            rig.hide_set(False)
        for warning in _export_warnings(context, root, objects, kind):
            if report:
                report({'WARNING'}, warning)
            else:
                print(warning)
        for group, target in zip(groups, targets):
            for other in layer.objects:
                other.select_set(other in group or other == rig)
            layer.objects.active = group[0]
            if kind == 'GLTF':
                bpy.ops.export_scene.gltf(filepath=target, export_format='GLB', use_selection=True, export_animations=False,
                                          export_yup=True, export_skins=rig is not None, export_extras=False,
                                          export_apply=False, export_current_frame=True)
            else:
                bpy.ops.export_scene.fbx(filepath=target, use_selection=True, object_types={'ARMATURE', 'MESH'},
                                         bake_anim=False, add_leaf_bones=False, mesh_smooth_type='FACE',
                                         path_mode='COPY', embed_textures=True)
            written.append(target)
    finally:
        if rig:
            rig.hide_viewport = rig_hidden[0]
            rig.hide_set(rig_hidden[1])
        for other in layer.objects:
            other.select_set(other in selected)
        layer.objects.active = active
        _show_again(root, before)
    return written


class _Export(ExportHelper):
    bl_options = {'PRESET'}

    @classmethod
    def poll(cls, context):
        root = state.root(context)
        return root is not None and bool(levels(root)) and not running() and context.mode == 'OBJECT'

    def invoke(self, context, event):
        name = bpy.path.clean_name(state.root(context).name)
        self.filepath = os.path.join(os.path.dirname(bpy.data.filepath), name + self.filename_ext)
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        try:
            files = export(context, state.root(context), self.filepath, self.kind, self.separate, self.report)
        except (placement.PlacementError, RuntimeError, OSError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        self.report({'INFO'}, 'Exported ' + ', '.join(os.path.basename(f) for f in files))
        return {'FINISHED'}


class DESIGNBLENDER_OT_export_game_gltf(_Export, Operator):
    """Save the game asset as glTF, with its textures and armature"""

    bl_idname = 'designblender.export_game_gltf'
    bl_label = 'Export glTF'
    filename_ext = '.glb'
    kind = 'GLTF'
    filter_glob: StringProperty(default='*.glb', options={'HIDDEN'})
    separate: BoolProperty(name='One File per Level', default=True,
                           description='glTF has no detail levels of its own. Together they would overlap')


class DESIGNBLENDER_OT_export_game_fbx(_Export, Operator):
    """Save the game asset as FBX, with its textures and armature"""

    bl_idname = 'designblender.export_game_fbx'
    bl_label = 'Export FBX'
    filename_ext = '.fbx'
    kind = 'FBX'
    filter_glob: StringProperty(default='*.fbx', options={'HIDDEN'})
    separate: BoolProperty(name='One File per Level', default=True,
                           description='Export each detail level separately, so imported levels do not overlap')


class DESIGNBLENDER_PT_game_asset(Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'DesignBlender'
    bl_label = 'Game Asset'
    bl_order = 75
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        root = state.root(context)
        return root is not None and finished_mesh.find(root) is not None

    def draw(self, context):
        layout, root = self.layout, state.root(context)
        settings, objects = root.designblender_game, levels(root)
        if running():
            layout.progress(factor=_run.progress, text=_run.text)
            layout.operator(DESIGNBLENDER_OT_stop_game_asset.bl_idname, icon='CANCEL')
            return
        if not root.designblender_finish.thickness and any(
                fabric_maps.different_back(mat) for mat in _materials(finished_mesh.find(root))):
            from . import seam_view
            seam_view.labels(layout, context, 'Turn on Thickness to bake a different back')
        layout.prop(settings, 'size')
        layout.prop(settings, 'occlusion')
        layout.prop(settings, 'levels')
        column = layout.column(align=True)
        for index in range(settings.levels):
            column.prop(settings, 'triangles', index=index, text=f'LOD{index} Triangles')
        layout.operator(DESIGNBLENDER_OT_make_game_asset.bl_idname, text='Update Game Asset' if objects else 'Make Game Asset')
        if _message:
            layout.label(text=_message)
        if not objects:
            return
        if _panel_stale(root):
            layout.label(text='Older than the garment', icon='FILE_REFRESH')
        layout.row(align=True).prop(settings, 'show', expand=True)
        for obj in objects:
            layout.label(text=f'{obj.name}: {len(obj.data.polygons):,} triangles')
        layout.label(text=f'Detail: {collection(root)[_DENSITY]:.1f} pixels per cm')
        layout.label(text=f'Between pieces: {game_mesh.margin(collection(root).get(_SIZE, int(settings.size)))} pixels')
        row = layout.row(align=True)
        row.operator(DESIGNBLENDER_OT_export_game_gltf.bl_idname)
        row.operator(DESIGNBLENDER_OT_export_game_fbx.bl_idname)
        if any(n.type == 'TEX_IMAGE' and n.label == 'BaseColor' and n.outputs['Alpha'].is_linked
               for m in objects[0].data.materials if m and m.use_nodes for n in m.node_tree.nodes):
            from . import seam_view
            seam_view.labels(layout, context, 'Some FBX viewers ignore opacity')


@persistent
def _before_replacing_data(*_):
    _pending.clear()
    _older.clear()
    if bpy.app.timers.is_registered(_check_pixels):
        bpy.app.timers.unregister(_check_pixels)
    if running():
        _end()


@persistent
def _restore(*_):
    if not running():
        game_bake.sweep()


_CLASSES = (GameSettings, DESIGNBLENDER_OT_make_game_asset, DESIGNBLENDER_OT_stop_game_asset,
            DESIGNBLENDER_OT_export_game_gltf, DESIGNBLENDER_OT_export_game_fbx, DESIGNBLENDER_PT_game_asset)


def _handlers():
    handlers = bpy.app.handlers
    return ((handlers.load_pre, _before_replacing_data), (handlers.undo_pre, _before_replacing_data),
            (handlers.redo_pre, _before_replacing_data), (handlers.load_post, _restore),
            (handlers.undo_post, _restore), (handlers.redo_post, _restore))


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Object.designblender_game = PointerProperty(type=GameSettings)
    for handlers, function in _handlers():
        handlers.append(function)


def unregister():
    _before_replacing_data()
    for handlers, function in _handlers():
        handlers.remove(function)
    del bpy.types.Object.designblender_game
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
