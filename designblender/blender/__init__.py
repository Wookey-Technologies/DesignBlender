# SPDX-License-Identifier: Apache-2.0
"""Blender integration: operators, tools, panels and drawing.

Each module listed in MODULES provides register() and unregister().
"""

from . import pattern_editor, state

MODULES = (state, pattern_editor)


def register():
    for module in MODULES:
        module.register()


def unregister():
    for module in reversed(MODULES):
        module.unregister()
