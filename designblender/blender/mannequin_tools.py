# SPDX-License-Identifier: Apache-2.0
"""Add a poseable Sansar AV2 body at the 3D cursor."""

from pathlib import Path

import bpy
from bpy.props import EnumProperty
from bpy.types import Operator

from . import animation, seam_view, simulate, state

_KINDS = (("MALE", "Male", ""), ("FEMALE", "Female", ""))


class DESIGNBLENDER_OT_add_mannequin(Operator):
    """Place a mannequin at the 3D cursor and use it as the collision Body"""

    bl_idname = "designblender.add_mannequin"
    bl_label = "Add Mannequin"
    bl_options = {"REGISTER", "UNDO"}
    bl_property = "kind"

    kind: EnumProperty(name="Mannequin", items=_KINDS)

    @classmethod
    def poll(cls, context):
        if context.mode != "OBJECT":
            cls.poll_message_set("Switch to Object Mode first")
            return False
        if simulate.running() or animation.running():
            cls.poll_message_set("Stop simulation first")
            return False
        return context.collection is not None and context.collection.is_editable

    def execute(self, context):
        path = Path(__file__).with_name("mannequins.blend")
        try:
            with bpy.data.libraries.load(str(path), link=False) as (_, target):
                target.objects = [self.kind.title()]
        except OSError as error:
            self.report({"ERROR"}, f"Could not load the mannequin: {error}")
            return {"CANCELLED"}

        # Appending the mesh brings along its own rig, even on a second add.
        body = target.objects[0]
        if body is None or body.parent is None:
            self.report({"ERROR"}, "The mannequin or its rig is missing. Reinstall DesignBlender.")
            return {"CANCELLED"}
        rig = body.parent
        rig.location = context.scene.cursor.location
        for obj in context.selected_objects:
            obj.select_set(False)
        for obj in (rig, body):
            context.collection.objects.link(obj)
            obj.select_set(True)
        context.view_layer.objects.active = body
        context.scene.designblender.body = body
        state.redraw(context)
        return {"FINISHED"}


def buttons(layout, context):
    row = layout if seam_view.narrow(context) else layout.split(factor=.45)
    row.label(text="Add Mannequin")
    choices = row.row(align=True)
    for kind, label, _ in _KINDS:
        choices.operator(DESIGNBLENDER_OT_add_mannequin.bl_idname, text=label).kind = kind


def _simulation_buttons(self, context):
    if state.root(context) is not None:
        buttons(self.layout, context)


def register():
    bpy.utils.register_class(DESIGNBLENDER_OT_add_mannequin)
    simulate.DESIGNBLENDER_PT_simulate.prepend(_simulation_buttons)


def unregister():
    simulate.DESIGNBLENDER_PT_simulate.remove(_simulation_buttons)
    bpy.utils.unregister_class(DESIGNBLENDER_OT_add_mannequin)
