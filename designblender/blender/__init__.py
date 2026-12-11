# SPDX-License-Identifier: Apache-2.0
"""Blender integration: operators, tools, panels and drawing.

Each module listed in MODULES provides register() and unregister().
"""

from . import (
    animation, animation_cache,
    attachment_tools, button_tools, check_tools, draw_tools, edit_tools, elastic_tools, fabric_look, fabric_panels, finished_mesh, graphic_tools,
    line_tools, mirror_tools, pattern_editor, pattern_files, pin_tools, placement_tools, sansar_export, sew_tools, shape_tools,
    seam_allowance_tools, simulate, state, stitch_mesh, stitch_tools, surface_parts, zipper_mesh, zipper_tools,
)

MODULES = (
    state, fabric_look, pattern_editor, edit_tools, draw_tools, line_tools, shape_tools, sew_tools,
    fabric_panels, placement_tools, mirror_tools, simulate, check_tools, sansar_export, attachment_tools, finished_mesh,
    pattern_files, graphic_tools, stitch_tools, surface_parts, zipper_tools, button_tools, seam_allowance_tools, pin_tools, elastic_tools,
    animation_cache, animation,
)


def register():
    for module in MODULES:
        module.register()


def unregister():
    for module in reversed(MODULES):
        module.unregister()
