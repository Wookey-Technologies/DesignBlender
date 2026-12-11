# SPDX-License-Identifier: Apache-2.0
"""Crease controls for selected seams and their mirror images."""

import math

import bpy
from bpy.props import EnumProperty, FloatProperty, PointerProperty
from bpy.types import PropertyGroup

from ..core import sewing
from . import fabric_panels, mirror_sewing, state

_DIRECTIONS = (("mountain", "Mountain", "Crease toward the front of the cloth"),
               ("valley", "Valley", "Crease away from the front of the cloth"))


def _property(field, kind, **options):
    def display(seam):
        value = getattr(seam.fold, field)
        return int(value == "valley") if kind == EnumProperty else value

    def selected(g):
        return [s for s in g.seams if s.id in state.selection] if g else []

    def getter(self):
        seams = selected(state.garment(bpy.context))
        return display(seams[0]) if seams else 0

    def setter(self, value):
        context = bpy.context
        garment = state.garment(context)
        seams = selected(garment)
        if not seams:
            return
        ids = tuple(mirror_sewing.images(garment, [s.id for s in seams]))
        stored = _DIRECTIONS[value][0] if kind == EnumProperty else float(value)
        fabric_panels._edit_field(context, ("seam_fold", ids, field), display(seams[0]), value,
            lambda g: [display(s) for s in g.seams if s.id in ids],
            lambda g: sewing.set_fold(g, ids, **{field: stored}), reversible=kind == FloatProperty)
    return kind(get=getter, set=setter, **options)


class SeamSettings(PropertyGroup):
    angle: _property("angle", FloatProperty, name="Fold Angle", subtype="ANGLE", unit="ROTATION",
                     min=0, max=math.pi, step=100, precision=5,
                     description="Crease angle along the selected seams")
    direction: _property("direction", EnumProperty, name="Fold Direction", items=_DIRECTIONS)


def draw(layout, context):
    settings = context.scene.designblender_seam
    layout.prop(settings, "angle")
    layout.row().prop(settings, "direction", expand=True)


def register():
    bpy.utils.register_class(SeamSettings)
    bpy.types.Scene.designblender_seam = PointerProperty(type=SeamSettings)


def unregister():
    del bpy.types.Scene.designblender_seam
    bpy.utils.unregister_class(SeamSettings)
