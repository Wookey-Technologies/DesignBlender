# SPDX-License-Identifier: Apache-2.0
"""Blender integration: operators, tools, panels and drawing.

Each module listed in MODULES provides register() and unregister().
"""

from . import (
    attachment_tools, check_tools, draw_tools, edit_tools, fabric_look, fabric_panels, line_tools, mirror_tools,
    finished_mesh, pattern_editor, placement_tools, sansar_export, sew_tools, shape_tools, simulate, state,
)

MODULES = (
    state, fabric_look, pattern_editor, edit_tools, draw_tools, line_tools, shape_tools, sew_tools,
    fabric_panels, placement_tools, mirror_tools, simulate, check_tools, sansar_export, attachment_tools, finished_mesh,
)


def register():
    for module in MODULES:
        module.register()


def unregister():
    for module in reversed(MODULES):
        module.unregister()
