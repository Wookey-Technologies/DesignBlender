# SPDX-License-Identifier: Apache-2.0
"""Other garments and their inside-to-outside order, saved on the Empties."""

import bpy
import numpy as np
from bpy.props import CollectionProperty, EnumProperty, IntProperty, PointerProperty, StringProperty
from bpy.types import Operator, PropertyGroup

from . import hidden_pieces, shape_object, state, store

MODES = (('IGNORE', 'Ignore', 'Leave this garment out of the run'),
         ('STILL', 'Keep Still', 'Keep its drape, or follow its saved animation'),
         ('SIMULATE', 'Simulate Too', 'Drape both garments in the same run'))


class OtherGarment(PropertyGroup):
    garment: PointerProperty(type=bpy.types.Object, update=state.checks_changed)
    mode: EnumProperty(items=MODES, default='STILL', update=state.checks_changed)


def visible(root, obj):
    from . import finish_animation, finished_mesh
    if finish_animation.showing(root):
        obj = finished_mesh.find(root)
    return root.visible_get() and obj is not None and obj.visible_get()


def nearby(a, b):
    def bounds(obj):
        from mathutils import Vector
        if hidden_pieces.hidden(obj.parent):  # the box leaves them out
            points = shape_object.read(obj).positions
        else:
            points = np.array([shape_object.world_matrix(obj) @ Vector(p) for p in obj.bound_box])
        return points.min(0), points.max(0)
    low, high = bounds(a)
    other_low, other_high = bounds(b)
    return bool(np.all(low <= other_high + .025) and np.all(other_low <= high + .025))


def choices(scene, root, *, displayed=False):
    """Return (Empty, mode), inside first. Drawing never writes scene data."""
    others = [(other, shape_object.find(other)) for other in store.roots(scene) if other != root]
    others = [(other, obj) for other, obj in others if obj is not None]
    if not others:
        return [(root, 'SIMULATE')]
    bpy.context.view_layer.update()
    own = shape_object.find(root)
    saved = {row.garment: row.mode for row in root.designblender_other_garments if row.garment}
    result = []
    for other, obj in others:
        mode = saved.get(other, 'STILL' if own is not None and nearby(own, obj) else 'IGNORE')
        if displayed:
            # An outfit budget follows the surface on view, even outside animation.
            from . import surface_parts
            obj = surface_parts._source(other)
        result.append((other, mode if visible(other, obj) else 'IGNORE'))
    result.append((root, 'SIMULATE'))
    outside = max(r.designblender_wear_order for r, _ in result) + 1
    return sorted(result, key=lambda row: (
        outside if row[0] == root and not root.designblender_wear_order else row[0].designblender_wear_order,
        row[0].name))


def choose(root, other, mode):
    row = next((r for r in root.designblender_other_garments if r.garment == other), None)
    if row is None:
        row = root.designblender_other_garments.add()
        row.garment = other
    row.mode = mode


def remember(root, rows):
    known = {row.garment for row in root.designblender_other_garments}
    for other, mode in rows:
        if other != root and other not in known:
            choose(root, other, mode)


def order(roots):
    for index, root in enumerate(roots, 1):
        root.designblender_wear_order = index


def crossings(scene, root, mesh, positions, *, frame=None, recovery=None):
    """Check contacts with chosen garments, selecting points on this garment."""
    from ..core import checks, sewing
    from . import animation_cache, drape_report, drape_run
    garment = store.load(root)
    moving = np.array([garment.piece(pid).state != 'frozen' for pid in mesh.pieces])
    moving = moving[mesh.vertex_piece[mesh.triangles[:, 0]]]
    affected, names, pairs, locations = set(), [], 0, []
    for other, mode in recovery or choices(scene, root):
        if other == root or mode == 'IGNORE':
            continue
        obj = shape_object.find(other)
        other_garment = store.load(other)
        cached = frame is not None and animation_cache.enabled(obj)
        if recovery or cached:
            other_mesh = shape_object.read(obj)
            other_positions = other_mesh.positions if recovery else animation_cache.positions(obj, frame, clamp=True)
            moves = np.array([mode == 'SIMULATE' and other_garment.piece(pid).state != 'frozen'
                              for pid in other_mesh.pieces])
            other_moving = moves[other_mesh.vertex_piece[other_mesh.triangles[:, 0]]]
        elif mode == 'SIMULATE':
            from .. import solver
            other_mesh, other_positions, _ = shape_object.starting_shape(other, other_garment)
            data, _ = solver.cloth_input(other_garment, other_mesh, other_positions, shape_object.world_matrix(other))
            other_positions = data.positions
            other_moving = ~np.all(data.locked[data.triangles], axis=1)
        else:
            other_mesh = shape_object.read(obj)
            other_positions = other_mesh.positions
            other_moving = np.zeros(len(other_mesh.triangles), bool)
        finding = checks.check_surface_crossings(positions, mesh.triangles, other_positions, other_mesh.triangles,
                                                moving=moving, other_moving=other_moving)
        if finding.count:
            affected.update(finding.triangles.tolist())
            pairs += finding.detail['pairs']
            names.append(other.name)
            faces = finding.detail['face_pairs'][:, 1]
            vertices = np.unique(other_mesh.triangles[faces])
            runs = (sewing.sewn_runs(other_garment, other_mesh) if hasattr(other_mesh, 'chains')
                    else drape_run.saved_runs(other_garment, other_mesh))
            location, _ = drape_report.crossing_location(other.name, other_garment, other_mesh, vertices, runs)
            locations.append(location)
    faces = np.array(sorted(affected), int)
    vertices = np.unique(mesh.triangles[faces])
    detail = dict(pairs=pairs, garments=names)
    if names:
        own, _ = drape_report.crossing_location(root.name, garment, mesh, vertices, sewing.sewn_runs(garment, mesh))
        detail.update(garment=root.name, seams=own['seams'], edges=own['edges'], locations=[own, *locations])
    message = (f'{root.name} crosses ' + ', '.join(names) + '. Move the garments apart or check their Under / Over order.'
               if names else 'No crossings with the other garments')
    return checks.Finding('garment_crossing', 'Other garments', message, len(faces),
        vertices, faces, detail)


class DESIGNBLENDER_OT_other_garment(Operator):
    """Choose how to wear another garment with this one"""
    bl_idname = 'designblender.other_garment'
    bl_label = 'Other Garment'
    bl_options = {'UNDO'}
    garment: StringProperty()
    mode: EnumProperty(items=MODES)
    action: EnumProperty(items=(('MODE', 'Participation', ''), ('UNDER', 'Under', ''),
                               ('OVER', 'Over', ''), ('IN', 'Move Inward', ''), ('OUT', 'Move Outward', '')))

    @classmethod
    def poll(cls, context):
        from . import animation, simulate
        return state.root(context) is not None and not simulate.running() and not animation.running()

    def execute(self, context):
        root, other = state.root(context), bpy.data.objects.get(self.garment)
        rows = choices(context.scene, root)
        roots = [r for r, _ in rows]
        if other not in roots or other == root:
            return {'CANCELLED'}
        if self.action == 'MODE':
            choose(root, other, self.mode)
        else:
            index = roots.index(other)
            if self.action in {'UNDER', 'OVER'}:
                roots.remove(other)
                roots.insert(roots.index(root) + (self.action == 'OVER'), other)
            else:
                destination = max(0, min(len(roots)-1, index + (-1 if self.action == 'IN' else 1)))
                roots[index], roots[destination] = roots[destination], roots[index]
        order(roots)
        state.redraw(context)
        return {'FINISHED'}


def panel(layout, context):
    root = state.root(context)
    if root is None:
        return
    rows = choices(context.scene, root)
    if len(rows) == 1:
        return
    box = layout.box()
    box.label(text='Other Garments · inside to outside')
    from . import animation, simulate
    box.enabled = not simulate.running() and not animation.running()
    active = next(i for i, (r, _) in enumerate(rows) if r == root)
    for index, (other, mode) in enumerate(rows):
        if other == root:
            box.label(text=other.name + ' (active)', icon='OUTLINER_OB_EMPTY')
            continue
        row = box.row(align=True)
        row.label(text=other.name)
        for action, icon in (('IN', 'TRIA_UP'), ('OUT', 'TRIA_DOWN')):
            button = row.operator('designblender.other_garment', text='', icon=icon)
            button.garment, button.action = other.name, action
        row = box.row(align=True)
        for value, label, _ in MODES:
            if value == 'SIMULATE':
                row = box.row(align=True)
            button = row.operator('designblender.other_garment', text=label, depress=mode == value)
            button.garment, button.mode, button.action = other.name, value, 'MODE'
        row = box.row(align=True)
        for action in ('UNDER', 'OVER'):
            button = row.operator('designblender.other_garment', text=action.title(),
                                  depress=(index < active) == (action == 'UNDER'))
            button.garment, button.action = other.name, action


_CLASSES = (OtherGarment, DESIGNBLENDER_OT_other_garment)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Object.designblender_other_garments = CollectionProperty(type=OtherGarment)
    bpy.types.Object.designblender_wear_order = IntProperty(default=0)


def unregister():
    del bpy.types.Object.designblender_other_garments
    del bpy.types.Object.designblender_wear_order
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
