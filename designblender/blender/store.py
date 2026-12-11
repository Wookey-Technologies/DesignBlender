# SPDX-License-Identifier: Apache-2.0
"""Keeps each garment document in the .blend file.

The JSON lives in a custom property on one Empty per garment, the garment's
root object. Blender then handles saving, undo and redo like any other object
data. Always call `load` again after an undo; do not keep documents around.
"""

import bpy

from ..core import document

PROPERTY = "designblender_garment"


def create(context, garment):
    """Add a root object holding `garment` to the current collection."""
    text = document.dumps(garment)  # before touching the scene, in case it fails
    root = bpy.data.objects.new(garment.name, None)
    root[PROPERTY] = text
    context.collection.objects.link(root)
    from . import surface_parts
    surface_parts.refresh(root, garment)
    return root


def is_root(obj):
    return obj is not None and PROPERTY in obj


def load(root):
    """Return a fresh copy of the document. Call `save` to keep changes."""
    return document.loads(root[PROPERTY])


def save(root, garment, undo_message=None):
    """Replace the document. An invalid one raises and changes nothing.

    `undo_message` adds a named undo step. Leave it out in operators that use
    the UNDO option, because Blender adds their step when they finish.
    """
    from . import fabric_look, surface_parts

    text = document.dumps(garment)
    before = document.loads(root[PROPERTY]) if '"fastened": true' in root[PROPERTY] else None
    if before:
        current = {b.id: b for p in garment.pieces for b in p.buttons}
        released = [b.id for p in before.pieces for b in p.buttons if b.fastened
                    and b.id in current and not current[b.id].fastened]
        if released:
            bpy.ops.designblender._fabric_report('EXEC_DEFAULT', message='Unfastened buttons: ' + ', '.join(released))
    if root[PROPERTY] != text:
        fabric_look.make_local(root)
        root[PROPERTY] = text
    fabric_look.refresh(root, garment)
    surface_parts.refresh(root, garment)
    if undo_message is not None:
        bpy.ops.ed.undo_push(message=undo_message)


def roots(scene):
    return [obj for obj in scene.objects if is_root(obj)]
