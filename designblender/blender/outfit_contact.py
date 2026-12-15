# SPDX-License-Identifier: Apache-2.0
"""Continue a drape without prying apart folds that already fit together."""

import hashlib

import bpy
import numpy as np

from . import drape_record, shape_object

_PROPERTY = "designblender_worn_over"


def _surface(name, data, start=None):
    root = bpy.data.objects.get(name)
    obj = shape_object.find(root) if root else None
    if obj is None or len(obj.data.vertices) != len(data.positions):
        return None
    local = shape_object.local_positions(obj)
    world = np.array(shape_object.world_matrix(obj))
    if start is not None:
        shown = local @ world[:3, :3].T + world[:3, 3]
        if not np.allclose(shown, start, rtol=0, atol=2e-6 * data.working_unit()):
            return None
    digest = hashlib.sha256(data.triangles.tobytes())
    digest.update(local.tobytes())
    if len(set(data.layers)) > 1:
        digest.update(np.asarray(data.layers, dtype=int).tobytes())
    return digest.hexdigest(), world


def _contact(own, other):
    # Hash the cloth in its own space so moving the whole outfit still works.
    # Only the relative transform needs a tolerance for Blender's float matrices.
    key, world = other
    relative = np.linalg.solve(own[1], world)
    return dict(key=key, frame=relative.ravel().tolist())


def keep(member, obj, settled):
    if _PROPERTY in obj.data:
        del obj.data[_PROPERTY]
    if not getattr(member, 'below', ()) and not getattr(member, 'above', ()):
        return
    own = _surface(member.root, member.data)
    if own is None:
        return
    record = dict(key=own[0])
    for side, neighbors in (("contacts", member.below), ("above", member.above)):
        contacts = []
        for name, data in neighbors:
            if side == "contacts" and not settled and name not in member.contacts:
                continue
            other = _surface(name, data)
            if other is not None:
                contacts.append(_contact(own, other))
        if contacts:
            record[side] = contacts
    if len(record) > 1:
        obj.data[_PROPERTY] = record


def _matches(saved, side, own, other):
    if not saved or side not in saved or other is None:
        return False
    current = _contact(own, other)
    return any(c["key"] == current["key"] and
               np.allclose(c["frame"], current["frame"], rtol=1e-6, atol=2e-6)
               for c in saved[side])


def resume(entries, combined, moving):
    """Keep settled surfaces together without skipping any unverified pair."""
    for member in moving.values():
        member.below = []
        member.above = []
        member.contacts = set()
    if len(entries) < 2:
        return

    surfaces = {}
    below = []
    groups = []
    first = 0
    levels = combined.layers
    for name, data, still in entries:
        end = first + len(data.triangles)
        start = data.positions if still else moving[name].positions
        surface = _surface(name, data, start)
        saved = None
        if surface:
            obj = shape_object.find(bpy.data.objects[name])
            record = obj.data.get(_PROPERTY) if drape_record.was_draped(obj.data) else None
            if hasattr(record, "get") and record.get("key") == surface[0]:
                saved = record
        contacts = {n for n, (inner, prior) in surfaces.items()
                    if _matches(saved, "contacts", surface, inner) or _matches(prior, "above", inner, surface)}
        if still:
            # Keep Still must not change the other mesh. If the inner cloth
            # moves, carry forward only pairs which already fitted at startup.
            for n in contacts:
                if n in moving:
                    moving[n].above.append((name, data))
        else:
            moving[name].below = below.copy()
            moving[name].contacts = contacts
        levels_here = levels[first:end]
        groups.append((name, min(levels_here), max(levels_here), contacts))
        surfaces[name] = surface, saved
        below.append((name, data))
        first = end

    # Work inward. A shared level can grow only if every garment on it
    # settled over the next one. A sewn-on layer stays above its own base.
    common = set()
    target = None
    shared = {}
    for name, base, top, contacts in reversed(groups):
        if name in common:
            shared[top] = target
            if top == base:
                common = common & contacts
                continue
        target = base
        common = contacts if name in moving else set()
    if shared:
        levels[:] = [shared.get(level, level) for level in levels]
