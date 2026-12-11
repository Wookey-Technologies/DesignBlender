# SPDX-License-Identifier: Apache-2.0
"""Zipper controls use the same field edit and undo handling as fabric controls."""

import bpy
from bpy.app.handlers import persistent
from bpy.props import FloatProperty, FloatVectorProperty, PointerProperty
from bpy.types import Operator, PropertyGroup

from ..core import mirror_sewing as core_mirror, sewing
from . import fabric_panels, mirror_sewing, sew_tools, state
from .field_edit import normalized

_color_values = {}


@persistent
def _forget_colors(*_):
    _color_values.clear()


def selected(garment):
    return [s for s in garment.seams if s.id in state.selection and s.zipper is not None] if garment else []


def _property(field, kind, scale=1, **options):
    def display(seam):
        value = getattr(seam.zipper, field)
        return value * scale if kind == FloatProperty else value

    def getter(self):
        seams = selected(state.garment(bpy.context))
        return display(seams[0]) if seams else options['default']

    def setter(self, value):
        context = bpy.context
        seams = selected(state.garment(context))
        if not seams:
            return
        ids = tuple(s.id for s in seams)
        zippers = {s.id for s in state.garment(context).seams if s.zipper is not None}
        ids = tuple(i for i in mirror_sewing.images(state.garment(context), ids) if i in zippers)
        if kind == FloatVectorProperty:
            value = tuple(value)
            key = (state.root(context).session_uid, ids, field)
            original = tuple(seams[0].zipper.color)
            if normalized(original) != original:
                _color_values[(*key, normalized(original))] = original
            value = _color_values.get((*key, normalized(value)), value)
        stored = float(value) / scale if kind == FloatProperty else value
        fabric_panels._edit_field(context, ('zipper', ids, field), display(seams[0]), value,
            lambda g: [display(s) for s in g.seams if s.id in ids],
            lambda g: sewing.set_zipper(g, ids, **{field: stored}))
    return kind(get=getter, set=setter, **options)


class ZipperSettings(PropertyGroup):
    closed: _property('closed', FloatProperty, name='Closed', default=1, min=0, max=1, precision=3)
    width: _property('width', FloatProperty, 1000, name='Width (mm)', default=5, min=.001, precision=2)
    color: _property('color', FloatVectorProperty, name='Color', size=3, subtype='COLOR',
                     default=(.35, .35, .35), min=0, max=1)


class DESIGNBLENDER_OT_toggle_zipper(sew_tools._SeamCommand, Operator):
    """Turn selected seams into zippers, or back into plain seams"""
    bl_idname = 'designblender.toggle_zipper'
    bl_label = 'Zipper'

    def change_seams(self, garment, seams):
        # The selected seam decides where its image starts to close.
        seams.sort(key=lambda s: s.id not in state.selection)
        new = [s.id for s in seams if s.zipper is None]
        enabled = not all(s.zipper for s in seams if s.id in state.selection)
        sewing.set_zipper(garment, [s.id for s in seams], enabled=enabled)
        if enabled and mirror_sewing.on():
            core_mirror.align_zippers(garment, new)


class DESIGNBLENDER_OT_flip_zipper(sew_tools._SeamCommand, Operator):
    """Start the closed part at the other end, keeping the same point pairings"""
    bl_idname = 'designblender.flip_zipper'
    bl_label = 'Flip'

    def change_seams(self, garment, seams):
        sewing.flip_zipper(garment, [s.id for s in seams if s.zipper or s.id in state.selection])


def draw(layout, context, seams):
    layout.separator()
    layout.operator('designblender.toggle_zipper',
                    text='Remove Zipper' if all(s.zipper for s in seams) else 'Add Zipper')
    if any(s.zipper for s in seams):
        settings = context.scene.designblender_zipper
        layout.prop(settings, 'closed', slider=True)
        layout.prop(settings, 'width')
        layout.prop(settings, 'color')
        row = layout.row()
        row.enabled = all(s.zipper for s in seams)
        row.operator('designblender.flip_zipper', icon='ARROW_LEFTRIGHT')


_CLASSES = (ZipperSettings, DESIGNBLENDER_OT_toggle_zipper, DESIGNBLENDER_OT_flip_zipper)
_HANDLERS = (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.designblender_zipper = PointerProperty(type=ZipperSettings)
    for handlers in _HANDLERS:
        handlers.append(_forget_colors)


def unregister():
    for handlers in _HANDLERS:
        handlers.remove(_forget_colors)
    _forget_colors()
    del bpy.types.Scene.designblender_zipper
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
