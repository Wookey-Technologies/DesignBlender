# SPDX-License-Identifier: Apache-2.0
"""Prepare a replacement on private objects before changing a finished garment."""

import bpy
from bpy.types import Operator

from ..core import colorways, placement
from . import finish_armature, finished_mesh, shape_object, simulate, state, store, surface_parts, tack_body

BACKUP = 'designblender_before_body_change'


def needed(root, target):
    obj = finished_mesh.find(root)
    if obj is None or target is None:
        return False
    if finished_mesh._BODY in obj:
        return obj.get(finished_mesh._BODY) != target
    if finish_armature._RIG not in obj:
        return False
    # Older files stored only the rig. A deleted rig leaves an empty ID link.
    try:
        rig, _ = finish_armature._body(target)
    except ValueError:
        return True
    return rig != obj.get(finish_armature._RIG)


def _visibility(obj):
    return obj.hide_viewport, obj.hide_render, obj.hide_get()


def _set_visibility(obj, values):
    obj.hide_viewport, obj.hide_render = values[:2]
    obj.hide_set(values[2])


def rebuild(root, target):
    """Keep the old finish and details hidden, including all hand-made edits."""
    if target is None or not needed(root, target):
        raise placement.PlacementError('Choose a different body before rebuilding.')
    old = finished_mesh.find(root)
    if old.mode != 'OBJECT':
        raise placement.PlacementError('Leave Edit Mode before rebuilding.')
    # No public object is changed until geometry, clearance, weights and details succeed.
    before = {kind: set(getattr(bpy.data, kind)) for kind in ('objects', 'meshes', 'materials', 'node_groups')}
    stage = None
    stage_name = None
    installed = False
    snapshots = []
    root_values = {}
    name = old.name
    visible = _visibility(old)
    marks = [finished_mesh.MARK, *(kind.MARK for kind in surface_parts.kinds())]
    from . import hardware_mesh
    marks.append(hardware_mesh._PROBE)
    try:
        stage = root.copy()
        stage_name = stage.name
        for collection in root.users_collection:
            collection.objects.link(stage)
        # Isolate detail materials too: refresh may change their colors or shader nodes.
        for kind in surface_parts.kinds():
            key = getattr(kind, '_MATERIALS', None)
            if key and key in stage:
                stage[key] = {sid: mat.copy() for sid, mat in stage[key].items() if mat}
        sources = [shape_object.find(root), old]
        sources += [obj for obj in root.children if obj not in sources and any(obj.get(mark) for mark in marks)]
        copies = {}
        for source in sources:
            obj = source.copy()
            # The drape is read only, including its recording and modifiers.
            if source != sources[0]:
                obj.data = source.data.copy()
            obj.parent = stage
            for collection in source.users_collection:
                collection.objects.link(obj)
            copies[source] = obj
        replacement = copies[old]
        old_rig = replacement.get(finish_armature._RIG)
        for modifier in list(replacement.modifiers):
            if modifier.type == 'ARMATURE':
                replacement.modifiers.remove(modifier)
        if old_rig:
            for bone in old_rig.data.bones:
                group = replacement.vertex_groups.get(bone.name)
                if group:
                    replacement.vertex_groups.remove(group)
        for key in (finish_armature._RIG, finish_armature._VOLUME, finished_mesh._BODY):
            if key in replacement:
                del replacement[key]
        garment = store.load(root)
        places, moved, tack_warnings = tack_body.resolve(bpy.context, stage, garment, target)
        tack_body.keep(stage, places, moved)
        garment = store.load(stage)
        chosen = old.get(finished_mesh._COLORWAY, garment.current_colorway)
        if any(look.id == chosen for look in garment.colorways):
            garment = colorways.at_colorway(garment, chosen)
        # Keep the finish's look, even if another look is being edited in the pattern.
        replacement, opened = finished_mesh._create(stage, garment, refresh_parts=False)
        armatures = [m for m in target.modifiers if m.type == 'ARMATURE' and m.show_viewport]
        if armatures:
            finish_armature.attach(replacement, target)
        replacement[finished_mesh._BODY] = target
        surface_parts.refresh(stage, garment)
        staged = [obj for obj in stage.children if obj != copies[sources[0]]]
        originals = [obj for obj in root.children if any(obj.get(mark) for mark in marks)]
        keys = [key for kind in surface_parts.kinds()
                for key in (kind._HAS, getattr(kind, '_MATERIALS', ''), getattr(kind, '_COLORS', '')) if key]
        if moved:
            keys.append(store.PROPERTY)
        root_values = {key: root[key].to_dict() if hasattr(root[key], 'to_dict') else root[key]
                       for key in keys if key in root}
        for obj in originals:
            values = {mark: obj[mark] for mark in marks if mark in obj}
            snapshots.append((obj, obj.name, _visibility(obj), values))
            obj.name = 'Before Body Change ' + obj.name
            for mark in values:
                del obj[mark]
            obj[BACKUP] = True
            obj.hide_viewport = obj.hide_render = True
        for obj in staged:
            obj.parent = root
        replacement.name = name
        for source, obj in copies.items():
            if source != old and obj in staged:
                obj.name = next(saved_name for original, saved_name, _, _ in snapshots if original == source)
        for key in keys:
            if key in stage:
                root[key] = stage[key]
            elif key in root:
                del root[key]
        _set_visibility(replacement, visible)
        for obj in staged:
            if obj != replacement:
                surface_parts._visibility(obj, replacement if root.get(finished_mesh._SHOW) else sources[0])
        surface_parts.moved(root)
        installed = True
        for message in tack_warnings:
            bpy.ops.designblender._fabric_report('EXEC_DEFAULT', message=message)
        return replacement, opened
    except Exception as error:
        # Restore even a failure during publication; all original geometry still exists.
        for obj in set(bpy.data.objects) - before['objects']:
            obj.name = 'Cancelled Body Change ' + obj.name
        for obj, saved_name, visibility, values in snapshots:
            obj.name = saved_name
            for mark, value in values.items():
                obj[mark] = value
            if BACKUP in obj:
                del obj[BACKUP]
            _set_visibility(obj, visibility)
        if snapshots:
            for key in keys:
                if key in root_values:
                    root[key] = root_values[key]
                elif key in root:
                    del root[key]
        raise placement.PlacementError(str(error)) from error
    finally:
        # Remove only IDs made here. Installed objects and their data retain users.
        temporary = set(bpy.data.objects) - before['objects']
        discard = [obj for obj in temporary if obj != stage and (not installed or obj.parent == stage)]
        for obj in discard:
            bpy.data.objects.remove(obj, do_unlink=True)
        if stage is not None:
            bpy.data.objects.remove(stage, do_unlink=True)
        for kind in ('meshes', 'materials', 'node_groups'):
            data = getattr(bpy.data, kind)
            while True:
                unused = [item for item in set(data) - before[kind] if item.users == 0]
                if not unused:
                    break
                for item in unused:
                    data.remove(item)
        if stage_name is not None:
            for pending in (surface_parts._dirty, surface_parts._busy, surface_parts._active):
                pending.discard(stage_name)
            for key in list(surface_parts._cache):
                if key[0] == stage_name:
                    del surface_parts._cache[key]


class DESIGNBLENDER_OT_rebuild_for_body(Operator):
    """Rebuild from the current drape and follow the chosen body's rig, if present"""

    bl_idname = 'designblender.rebuild_for_body'
    bl_label = 'Rebuild for Chosen Body'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        root = state.root(context)
        obj = finished_mesh.find(root) if root else None
        return (obj is not None and obj.mode == 'OBJECT' and shape_object.find(root) is not None
                and not simulate.running() and needed(root, context.scene.designblender.body))

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=540, confirm_text='Rebuild')

    def draw(self, context):
        layout = self.layout
        target = context.scene.designblender.body
        layout.label(text=f'Rebuild the finished mesh for {target.name}.')
        layout.label(text='Replaces its geometry and bone weights with the current drape.')
        layout.label(text='Keeps materials and their edits, name, collections and visibility.')
        layout.label(text='Keeps thickness, density, faces and the finished colorway.')
        layout.label(text='Keeps the old finish and details hidden as Before Body Change copies.')
        layout.label(text='Hand mesh edits, face assignments and weights stay in those copies.')
        if not any(m.type == 'ARMATURE' and m.show_viewport for m in target.modifiers):
            layout.label(text='This body has no rig. The new finish will stay unattached.')
        else:
            layout.label(text='The new finish will follow this body’s rig.')

    def execute(self, context):
        try:
            rebuild(state.root(context), context.scene.designblender.body)
        except placement.PlacementError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        self.report({'INFO'}, 'Finished mesh rebuilt; the old finish is hidden as Before Body Change')
        state.redraw(context)
        return {'FINISHED'}


def register():
    bpy.utils.register_class(DESIGNBLENDER_OT_rebuild_for_body)


def unregister():
    bpy.utils.unregister_class(DESIGNBLENDER_OT_rebuild_for_body)
