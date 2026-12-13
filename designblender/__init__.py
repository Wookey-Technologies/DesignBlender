# SPDX-License-Identifier: Apache-2.0
"""DesignBlender: garment design for Blender.

Importing this package must not import bpy, so that core, solver and export
code can be tested outside Blender.
"""


def __getattr__(name):
    if name == "api":
        from importlib import import_module
        return import_module(".api", __name__)
    raise AttributeError(name)


def register():
    from . import blender

    blender.register()


def unregister():
    from . import blender

    blender.unregister()
