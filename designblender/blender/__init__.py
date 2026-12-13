# SPDX-License-Identifier: Apache-2.0
"""Blender integration: operators, tools, panels and drawing.

Each module listed in MODULES provides register() and unregister().
"""

from . import (
    animation, animation_cache, attachment_tools, body_draw, body_lines, button_tools, check_tools, colorway_tools, draw_cloth, draw_tools, edit_tools, elastic_tools, fabric_library_tools, fabric_look, fabric_panels, finish_animation, finished_mesh, fit_map, fold_tools, game_asset, graphic_tools,
    hardware_mesh, hardware_tools, hidden_pieces, cloth_view, layer_tools, line_tools, mannequin_tools, mirror_sewing, mirror_tools, outfit, pattern_editor, pattern_files, picture_tools, pictures, pin_tools, placement_tools, print_tools, print_placement, sansar_export, select_panels, select_tools, sew_cloth, sew_tools, shape_tools, draft_tools,
    seam_allowance_tools, seam_options, simulate, steam, size_tools, starter_tools, state, stitch_mesh, stitch_tools, pucker_tools, trim_mesh, trim_tools, surface_parts, surface_pattern, tack_tools, wind, workspace_tools, zipper_mesh, zipper_tools,
)

MODULES = (
    state, surface_pattern, body_lines, body_draw, fit_map, fabric_look, pictures, pattern_editor, mirror_sewing, edit_tools, draw_tools, picture_tools, line_tools, shape_tools, draft_tools, sew_tools,
    fabric_library_tools, fabric_panels, colorway_tools, placement_tools, fold_tools, workspace_tools, starter_tools, mirror_tools, outfit, wind, simulate, mannequin_tools, check_tools, sansar_export, attachment_tools, finished_mesh, game_asset,
    pattern_files, print_tools, print_placement, graphic_tools, hardware_mesh, hardware_tools, stitch_tools, pucker_tools, trim_tools, surface_parts, zipper_tools, button_tools, seam_allowance_tools, pin_tools, tack_tools, elastic_tools, size_tools, steam, seam_options,
    layer_tools, animation_cache, animation, finish_animation, hidden_pieces, cloth_view, select_tools, select_panels, draw_cloth, sew_cloth,
)


def register():
    for module in MODULES:
        module.register()


def unregister():
    for module in reversed(MODULES):
        module.unregister()
