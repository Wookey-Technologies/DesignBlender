# SPDX-License-Identifier: Apache-2.0
"""Blender's Wind objects, read for Simulate and Simulate Animation."""

import math

import bpy
from bpy.types import Operator

from . import seam_view, shape_object, state


def sources(context):
    """Every visible Wind force field in the scene."""
    return [obj for obj in context.scene.objects
            if obj.field is not None and obj.field.type == 'WIND' and obj.visible_get(view_layer=context.view_layer)]


def read(context):
    """(velocity in m/s, gusts, seed) of each wind at the current frame, or none."""
    if not context.scene.designblender_simulation.wind:
        return []
    depsgraph = context.evaluated_depsgraph_get()
    result = []
    for obj in sources(context):
        now = obj.evaluated_get(depsgraph)
        arrow = now.matrix_world.to_quaternion().to_matrix().col[2]  # it blows along its own Z
        strength = now.field.strength
        if strength:
            result.append((tuple(v * strength for v in arrow), now.field.noise, now.field.seed))
    return result


class DESIGNBLENDER_OT_add_wind(Operator):
    """Add a Blender Wind object that blows across the garment. Rotate it to aim"""

    bl_idname = 'designblender.add_wind'
    bl_label = 'Add Wind'
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT'

    def execute(self, context):
        root = state.root(context)
        obj = shape_object.find(root) if root else None
        place = (0, 0, 1)
        if obj is not None and len(obj.data.vertices):
            corners = [obj.matrix_world @ v.co for v in obj.data.vertices]
            low, high = ([f(c[i] for c in corners) for i in range(3)] for f in (min, max))
            place = (low[0] - .5, (low[1] + high[1]) / 2, (low[2] + high[2]) / 2)
        # Like Blender's own Add menu, this selects it, ready to rotate.
        bpy.ops.object.effector_add(type='WIND', radius=.3, location=place, rotation=(0, math.pi / 2, 0))
        field = context.object.field
        field.strength, field.noise = 3.0, 1.0
        context.scene.designblender_simulation.wind = True
        return {'FINISHED'}


def panel(layout, context):
    settings = context.scene.designblender_simulation
    layout.prop(settings, 'wind')
    if not settings.wind:
        return
    found = sources(context)
    column = layout.column()
    for obj in found:
        box = column.box()
        box.label(text=obj.name, icon='FORCE_WIND')
        box.prop(obj.field, 'strength', text='Speed (m/s)')
        row = box.row(align=True)
        row.prop(obj.field, 'noise', text='Gusts')
        row.prop(obj.field, 'seed')
        if obj.field.use_max_distance or obj.field.use_min_distance or obj.field.falloff_power:
            seam_view.labels(box, context, 'It blows the same everywhere: its Falloff is not used.')
    if any(obj.field.noise for obj in found):
        seam_view.labels(column, context, 'Gusts keep the cloth moving. Press Stop when you like the shape.')
    column.operator(DESIGNBLENDER_OT_add_wind.bl_idname, icon='ADD')


def register():
    bpy.utils.register_class(DESIGNBLENDER_OT_add_wind)


def unregister():
    bpy.utils.unregister_class(DESIGNBLENDER_OT_add_wind)
