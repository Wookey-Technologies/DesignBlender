# SPDX-License-Identifier: Apache-2.0
"""Blender integration: operators, tools, panels and drawing.

Each module listed in MODULES provides register() and unregister().
"""

MODULES = ()


def register():
    for module in MODULES:
        module.register()


def unregister():
    for module in reversed(MODULES):
        module.unregister()
