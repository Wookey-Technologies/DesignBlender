# SPDX-License-Identifier: Apache-2.0
"""Keeps each garment document in the .blend file.

The JSON lives in a custom property on one Empty per garment, the garment's
root object. Blender then handles saving, undo and redo like any other object
data. Always call `load` again after an undo; do not keep documents around.
"""

import re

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


def _report_changes(previous, garment):
    if re.search(r'"(button|buttonhole|pin|trim|hardware|tack)-\d', previous):
        from ..core import buttons
        before = document.loads(previous)
        for label, collection in (('buttons and buttonholes', buttons.items), ('pins', lambda p: p.pins), ('hardware', lambda p: p.hardware)):
            current_ids = {item.id for p in garment.pieces for item in collection(p)}
            removed = [item.id for p in before.pieces for item in collection(p) if item.id not in current_ids]
            if removed:
                bpy.ops.designblender._fabric_report('EXEC_DEFAULT',
                    message=f'Removed {label}: ' + ', '.join(removed))
        kept = {tack.id for tack in garment.tacks}
        lost = [tack.id for tack in before.tacks if tack.id not in kept]
        if lost:
            bpy.ops.designblender._fabric_report('EXEC_DEFAULT', message='Removed tacks: ' + ', '.join(lost))
        from ..core import trims
        for trim in garment.trims:
            problem = trims.geometry_problem(garment, trim)
            if problem:
                bpy.ops.designblender._fabric_report('EXEC_DEFAULT',
                    message=f'{trim.name}: {problem}. Trim is hidden until it fits')
        present_trims = {t.id for t in garment.trims}
        removed_trims = [t.name for t in before.trims if t.id not in present_trims]
        if removed_trims:
            bpy.ops.designblender._fabric_report('EXEC_DEFAULT',
                message='Removed piping or binding: ' + ', '.join(removed_trims))
        current = {b.id: b for p in garment.pieces for b in p.buttons}
        released = [b.id for p in before.pieces for b in p.buttons if b.fastened
                    and b.id in current and not current[b.id].fastened]
        if released:
            bpy.ops.designblender._fabric_report('EXEC_DEFAULT', message='Unfastened buttons: ' + ', '.join(released))


def save(root, garment, undo_message=None, *, prepared=None):
    """Replace the document. An invalid one raises and changes nothing.

    `undo_message` adds a named undo step. Leave it out in operators that use
    the UNDO option, because Blender adds their step when they finish.
    A prepared mesh and positions replace the cloth in the same object,
    even if a join absorbed its only panel.
    """
    from . import fabric_look, field_edit, shape_object, surface_parts

    text = document.dumps(garment)
    accepted = []
    if root[PROPERTY] != text:
        from ..core import colorways
        from . import animation, animation_cache, finish_animation, finished_mesh, simulate
        edit = field_edit.pending.get(root)
        if edit and edit.last is not None:
            edit.commit()
            edit = None
        if not edit:
            _report_changes(root[PROPERTY], garment)
        before = document.loads(root[PROPERTY])
        same_cloth = colorways.physical_key(before) == colorways.physical_key(garment)
        if same_cloth:
            animation_cache.accept(root, root[PROPERTY], text)
            accepted.append(animation.accept(root, root[PROPERTY], text))
            if (finish_animation.active(root)
                    and colorways.physical_key(before, finished=True) != colorways.physical_key(garment, finished=True)):
                # The cloth cache still fits. Only the baked details need rebuilding.
                if edit:
                    finished_mesh.simulated(root)
                    edit.details_changed = True
                else:
                    finish_animation.stop(root, 'Details changed. Use Follow Animation again.')
        else:
            from . import seam_view
            seam_view.invalidate_run(root)
            animation_cache.invalidate(root)
            removed = {p.id for p in before.pieces} - {p.id for p in garment.pieces}
            if removed and prepared is None and not edit and not simulate.participates(root):
                shape_object.remove_deleted(root, removed)
        fabric_look.make_local(root)
        # The running solver watches document text. Accept look-only saves at
        # this boundary without changing its inputs, runner or result.
        running = simulate._operator
        if same_cloth and running is not None:
            for member in [*getattr(running, 'members', [running]), *getattr(running, 'obstacles', [])]:
                if member.root == root.name and member.saved == root[PROPERTY]:
                    for display in (getattr(member, 'sewing', None), getattr(member, 'fit_display', None)):
                        if display is not None and display.document == member.saved:
                            display.document = text
                    member.saved = text
                    if hasattr(member, 'garment'):
                        colorways.copy_looks(member.garment, garment)
                    accepted.append(member)
        root[PROPERTY] = text
    if prepared is not None:
        shape_object.show(root, *prepared)
    else:
        fabric_look.refresh(root, garment)
        surface_parts.refresh(root, garment)
    for job in accepted:
        if job is not None:
            job.mesh = shape_object.find(root).data.session_uid
    if undo_message is not None:
        bpy.ops.ed.undo_push(message=undo_message)


def restore(root, text):
    """Put back an earlier document without reporting or recording a change."""
    from . import fabric_look, surface_parts

    root[PROPERTY] = text
    garment = load(root)
    fabric_look.refresh(root, garment)
    surface_parts.refresh(root, garment)


def roots(scene):
    return [obj for obj in scene.objects if is_root(obj)]


def same_cloth(before, after):
    from ..core import colorways
    if not before or not after:
        return before == after
    return before == after or colorways.physical_key(document.loads(before)) == colorways.physical_key(document.loads(after))
