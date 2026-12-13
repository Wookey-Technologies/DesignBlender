# SPDX-License-Identifier: Apache-2.0
"""Add a poseable Sansar AV2 body at the 3D cursor."""

from pathlib import Path

import bpy
from bpy.props import EnumProperty
from bpy.types import Operator

from . import animation, seam_view, simulate, state
from .retarget_tools import DESIGNBLENDER_OT_move_to_body

_KINDS = (("MALE", "Male", ""), ("FEMALE", "Female", ""))
NAMES = tuple(kind.lower() for kind, _, _ in _KINDS)
LIBRARY = Path(__file__).with_name("mannequins.blend")
_LOCAL_COLLECTION = "Select a local collection such as Scene Collection in the Outliner first"


def source_name(source):
    if isinstance(source, str) and source.startswith("mannequin:"):
        return source.removeprefix("mannequin:")


def collection_error(collection):
    if collection is None or not collection.is_editable or collection.override_library:
        return _LOCAL_COLLECTION


def discard(body):
    """Remove just the appended mannequin, even if only its rig was linked."""
    rig = body.parent
    made = [body, body.data]
    if rig is not None:
        made.extend((rig, rig.data))
    made.extend(mat for mat in body.data.materials if mat and mat.users == 1)
    bpy.data.batch_remove(made)


def append(context, kind):
    """Link a fresh body and rig at the cursor without changing selection."""
    try:
        with bpy.data.libraries.load(str(LIBRARY), link=False) as (_, target):
            target.objects = [kind.title()]
    except (OSError, RuntimeError) as error:
        raise ValueError(f"Could not load the mannequin: {error}") from error

    # Appending the mesh brings along its own rig, even on a second add.
    body = target.objects[0]
    if body is None or body.parent is None:
        if body is not None:
            discard(body)
        raise ValueError("The mannequin or its rig is missing. Reinstall DesignBlender.")
    rig = body.parent
    rig.location = context.scene.cursor.location
    try:
        context.collection.objects.link(rig)
        context.collection.objects.link(body)
    except RuntimeError as error:
        discard(body)
        raise ValueError(f"Could not add the mannequin: {error}. {_LOCAL_COLLECTION}") from error
    return body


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
        if message := collection_error(context.collection):
            cls.poll_message_set(message)
            return False
        return True

    def execute(self, context):
        try:
            body = append(context, self.kind)
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        rig = body.parent
        for obj in context.selected_objects:
            obj.select_set(False)
        for obj in (rig, body):
            obj.select_set(True)
        context.view_layer.objects.active = body
        context.scene.designblender.body = body
        if not rig.select_get() or not body.select_get():
            self.report({"WARNING"}, f"To select {rig.name}, allow selection on {context.collection.name} "
                                     "and its parents in the Outliner")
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
        self.layout.operator(DESIGNBLENDER_OT_move_to_body.bl_idname, icon="ARROW_LEFTRIGHT")


def register():
    bpy.utils.register_class(DESIGNBLENDER_OT_add_mannequin)
    bpy.utils.register_class(DESIGNBLENDER_OT_move_to_body)
    simulate.DESIGNBLENDER_PT_simulate.prepend(_simulation_buttons)


def unregister():
    simulate.DESIGNBLENDER_PT_simulate.remove(_simulation_buttons)
    bpy.utils.unregister_class(DESIGNBLENDER_OT_move_to_body)
    bpy.utils.unregister_class(DESIGNBLENDER_OT_add_mannequin)
