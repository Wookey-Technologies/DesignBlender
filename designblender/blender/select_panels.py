# SPDX-License-Identifier: Apache-2.0
"""The Selection tab: the Pattern Editor's panels for what is selected, in the 3D view."""

import bpy
from bpy.types import Panel

from . import (
    attachment_tools, elastic_tools, fabric_panels, line_tools, mirror_tools, pin_tools, seam_allowance_tools,
    select_tools, sew_tools, state, stitch_tools, trim_tools,
)

_MAX_NAMES = 6


def _pieces(garment):
    return fabric_panels._selected_pieces(garment)


def _edges(garment):
    """Edges, internal lines and seams, which the finishing panels work on."""
    return elastic_tools.selected_edges(garment)


def _chosen(items):
    return any(item.id in state.selection for item in items)


# Panel, and when it has something to act on. Their order here is their order in the tab.
_PANELS = (
    (fabric_panels.DESIGNBLENDER_PT_piece, _pieces),
    (line_tools.DESIGNBLENDER_PT_line, line_tools._selected_lines),
    (sew_tools.DESIGNBLENDER_PT_seam, sew_tools._selected_seams),
    (fabric_panels.DESIGNBLENDER_PT_edge, fabric_panels._selected_edge),
    (elastic_tools.DESIGNBLENDER_PT_treatments, lambda g: _pieces(g) or _edges(g)),
    (fabric_panels.DESIGNBLENDER_PT_fabric, _pieces),
    (fabric_panels.DESIGNBLENDER_PT_fabric_behavior, _pieces),
    (fabric_panels.DESIGNBLENDER_PT_fabric_maps, _pieces),
    (stitch_tools.DESIGNBLENDER_PT_stitches, lambda g: _edges(g) or _chosen(g.stitches)),
    (trim_tools.DESIGNBLENDER_PT_trims, lambda g: _edges(g) or _chosen(g.trims)),
    (attachment_tools.DESIGNBLENDER_PT_attachment,
     lambda g: state.selection & g.edge_owners().keys() or _chosen(g.attachments)),
    (seam_allowance_tools.DESIGNBLENDER_PT_seam_allowance,
     lambda g: _pieces(g) or seam_allowance_tools.selected_edges(g)),
    (mirror_tools.DESIGNBLENDER_PT_mirror, lambda g: _pieces(g) or mirror_tools._selected_edge(g)),
    (pin_tools.DESIGNBLENDER_PT_pattern_pins, pin_tools.has_paths),
)


def _in_view(panel, shown, order):
    def poll(cls, context):
        garment = state.garment(context)
        return garment is not None and context.mode == "OBJECT" and bool(shown(garment))

    attrs = {
        "__module__": __name__, "__doc__": panel.__doc__, "bl_space_type": "VIEW_3D", "bl_region_type": "UI",
        "bl_category": "Selection", "bl_label": panel.bl_label, "bl_order": order,
        "bl_options": getattr(panel, "bl_options", set()), "poll": classmethod(poll), "draw": panel.draw}
    if hasattr(panel, "bl_parent_id"):
        attrs["bl_parent_id"] = panel.bl_parent_id + "_3d"
    return type(panel.__name__ + "_3d", (Panel,), attrs)


class DESIGNBLENDER_PT_selection(Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Selection"
    bl_label = "Selection"
    bl_order = 0

    @classmethod
    def poll(cls, context):
        return state.garment(context) is not None

    def draw(self, context):
        layout, garment = self.layout, state.garment(context)
        layout.operator("wm.tool_set_by_id", text="Select on Cloth", icon="RESTRICT_SELECT_OFF",
                        depress=select_tools._tool_active(context)).name = select_tools.SelectTool.bl_idname
        layout.operator("wm.tool_set_by_id", text="Draw on Cloth", icon="GREASEPENCIL").name = 'designblender.draw_cloth_tool'
        row = layout.row(align=True)
        row.operator("wm.tool_set_by_id", text="Sew Edges").name = "designblender.sew_cloth_tool"
        row.operator("wm.tool_set_by_id", text="Sew Part").name = "designblender.sew_part_cloth_tool"
        names = select_tools.selection_names(garment)
        for name in names[:_MAX_NAMES]:
            layout.label(text=name)
        if len(names) > _MAX_NAMES:
            layout.label(text=f"and {len(names) - _MAX_NAMES} more")
        if not names:
            layout.label(text="Nothing selected")
        row = layout.row(align=True)
        pair = row.row(align=True)
        pair.enabled = bool(_pieces(garment))
        for action, label, icon in (("HIDE", "Hide", "HIDE_ON"), ("ISOLATE", "Isolate", "ZOOM_SELECTED")):
            pair.operator("designblender.hide_pieces", text=label, icon=icon).action = action
        hidden = select_tools.hidden_text(context)
        show = row.row(align=True)
        show.alert = bool(hidden)
        show.operator("designblender.hide_pieces", text="Show All", icon="HIDE_OFF").action = "SHOW"
        if hidden:
            layout.label(text=hidden, icon="INFO")
        if line_tools._selected_lines(garment):
            row = layout.row(align=True)
            row.operator("designblender.cut", text="Cut")
            row.prop(context.scene.designblender_shape, "sew_cut")


_CLASSES = (DESIGNBLENDER_PT_selection, *(_in_view(panel, shown, i) for i, (panel, shown) in enumerate(_PANELS, 1)))


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
