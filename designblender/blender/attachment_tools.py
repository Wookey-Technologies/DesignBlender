# SPDX-License-Identifier: Apache-2.0
"""Held bands and attachment controls in the Pattern Editor."""

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, PointerProperty
from bpy.types import Operator, Panel, PropertyGroup, WorkSpaceTool

from ..core import attachments
from ..core.document import ATTACHMENT_REGIONS
from . import edit_tools, fabric_panels, mirror_sewing, pattern_editor, state

_REGIONS = tuple((name, name.title(), "") for name in ATTACHMENT_REGIONS)


def selected_attachment(garment):
    selected = [a for a in garment.attachments if a.id in state.selection] if garment else []
    return selected[0] if len(selected) == 1 else None


def _property(field, kind, *, scale=1.0, **options):
    def display(attachment):
        value = getattr(attachment, "stiffness" if field == "automatic" else field)
        if field == "automatic":
            return value is None
        if field == "stiffness":
            value = 10000.0 if value is None else value
        return value * scale if kind == FloatProperty else value

    def getter(self):
        attachment = selected_attachment(state.garment(bpy.context))
        value = display(attachment) if attachment else options.get("default", 0)
        if field == "region":
            return ATTACHMENT_REGIONS.index(value) if value in ATTACHMENT_REGIONS else 0
        return value

    def setter(self, value):
        context = bpy.context
        attachment = selected_attachment(state.garment(context))
        if attachment is None:
            return
        if field == "region":
            value = ATTACHMENT_REGIONS[value]
        stored = float(value) / scale if kind == FloatProperty else value
        change_field = field
        if field == "automatic":
            change_field = "stiffness"
            stored = None if value else 10000.0
        attachment_id = attachment.id

        def change(g):
            for item in mirror_sewing.images(g, [attachment_id]):
                attachments.set_attachment(g, item, **{change_field: stored})

        fabric_panels._edit_field(
            context, ("attachment", attachment_id, field), display(attachment), value,
            lambda g: [display(a) for a in g.attachments if a.id == attachment_id],
            change,
            reversible=kind == FloatProperty)

    return kind(get=getter, set=setter, **options)


class AttachmentSettings(PropertyGroup):
    new_region: EnumProperty(name="Region", items=_REGIONS, default="waist")
    region: _property("region", EnumProperty, name="Region", items=_REGIONS)
    width: _property("width", FloatProperty, name="Width (mm)", scale=1000, default=30,
                     min=0.001, soft_min=1, soft_max=100, step=10, precision=2)
    automatic: _property("automatic", BoolProperty, name="Automatic Stiffness", default=True)
    stiffness: _property("stiffness", FloatProperty, name="Stiffness (N/m³)", default=10000,
                         min=0.001, soft_min=1, soft_max=100000, step=100, precision=1)
    enabled: _property("enabled", BoolProperty, name="Enabled", default=True)


class DESIGNBLENDER_OT_add_attachment(edit_tools.Command, Operator):
    bl_idname = "designblender.add_attachment"
    bl_label = "Attach to Body"
    bl_description = "Hold the selected edges on a body region"

    region: EnumProperty(name="Region", items=_REGIONS, default="waist")

    def change(self, garment):
        edges = [eid for eid in garment.edge_owners() if eid in state.selection]
        attachment = mirror_sewing.add_attachment(garment, edges, self.region)
        state.selection.clear()
        state.selection.add(attachment.id)


class DESIGNBLENDER_OT_delete_attachments(edit_tools.Command, Operator):
    bl_idname = "designblender.delete_attachments"
    bl_label = "Delete Attachment"
    bl_description = "Remove the selected held bands"

    @classmethod
    def poll(cls, context):
        g = state.garment(context)
        return g is not None and any(a.id in state.selection for a in g.attachments)

    def change(self, garment):
        chosen = [a.id for a in garment.attachments if a.id in state.selection]
        attachments.delete_attachments(garment, mirror_sewing.images(garment, chosen))


class AttachmentTool(edit_tools.PatternWorkSpaceTool, WorkSpaceTool):
    bl_idname = "designblender.attachment_tool"
    bl_label = "Select Attachment"
    bl_description = "Click a held band to edit its body region, width and stiffness"
    bl_icon = "ops.generic.select"
    bl_keymap = (
        ("designblender.edit", {"type": "LEFTMOUSE", "value": "PRESS", "any": True},
         {"properties": [("level", "ATTACHMENT")]}),
        edit_tools.hover_keymap("ATTACHMENT"),
    )


class DESIGNBLENDER_PT_attachment(Panel):
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = "Pattern"
    bl_label = "Attachment"
    bl_options = {"DEFAULT_CLOSED"}
    bl_order = 1000

    @classmethod
    def poll(cls, context):
        return pattern_editor.is_pattern_editor(context) and state.garment(context) is not None

    def draw(self, context):
        layout = self.layout
        settings = context.scene.designblender_attachment
        garment = state.garment(context)
        attachment = selected_attachment(garment)
        if attachment:
            layout.prop(settings, "region")
            layout.prop(settings, "width")
            layout.prop(settings, "automatic")
            if attachment.stiffness is not None:
                layout.prop(settings, "stiffness")
            layout.prop(settings, "enabled")
            layout.operator("designblender.delete_attachments", icon="TRASH")
        else:
            layout.prop(settings, "new_region")
            row = layout.row()
            row.enabled = bool(state.selection & garment.edge_owners().keys())
            row.operator("designblender.add_attachment").region = settings.new_region
            layout.label(text="Click a band with Select Attachment")


_CLASSES = (AttachmentSettings, DESIGNBLENDER_OT_add_attachment,
            DESIGNBLENDER_OT_delete_attachments, DESIGNBLENDER_PT_attachment)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.designblender_attachment = PointerProperty(type=AttachmentSettings)
    bpy.utils.register_tool(AttachmentTool, separator=True)


def unregister():
    bpy.utils.unregister_tool(AttachmentTool)
    del bpy.types.Scene.designblender_attachment
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
