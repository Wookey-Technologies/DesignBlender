# SPDX-License-Identifier: Apache-2.0
"""Continue a drape without prying apart folds that already fit together."""

import hashlib

import bpy
import numpy as np

from ..export import body_record
from . import body, drape_record, shape_object, store

_PROPERTY = "designblender_worn_over"
_BODY = "designblender_contact_body"


def _surface(obj, data, start):
    if obj is None or len(obj.data.vertices) != len(data.positions):
        return None
    local = shape_object.local_positions(obj)
    world = np.array(shape_object.world_matrix(obj))
    if not np.isfinite(world).all() or np.linalg.slogdet(world[:3, :3])[0] == 0:
        return None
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
    relative = np.linalg.solve(own, world)
    return dict(key=key, frame=relative.ravel().tolist())


def _shown(member):
    # Stop also runs after a transform change. Only remember the actual
    # pose shown by the solver, including its Keep Still neighbors.
    root = bpy.data.objects.get(member.root)
    obj = shape_object.find(root) if root else None
    if (obj is None or root.session_uid != member.root_uid or obj.data.session_uid != member.mesh
            or obj.mode != 'OBJECT' or shape_object.world_matrix(obj) != member.shape_matrix):
        return None
    points = member.drag.positions if hasattr(member, 'drag') else member.data.positions
    return _surface(obj, member.data, points)


def clear(mesh):
    for key in (_PROPERTY, _BODY):
        if key in mesh:
            del mesh[key]


def keep(member, obj, settled):
    clear(obj.data)
    if not getattr(member, 'below', ()) and not getattr(member, 'above', ()):
        return
    own = _shown(member)
    if own is None:
        return
    key, world = own
    record = dict(key=key)
    # A frozen outer panel may still be underneath. Wait for the whole
    # garment to take part in layer recovery before recording its fit.
    below = [] if member.data.locked.any() else member.below
    for side, neighbors in (("contacts", below), ("above", member.above)):
        contacts = []
        for neighbor in neighbors:
            if side == "contacts" and not settled and neighbor.root not in member.contacts:
                continue
            other = _shown(neighbor)
            if other is not None:
                contacts.append(_contact(world, other))
        if contacts:
            record[side] = contacts
    if len(record) > 1:
        obj.data[_PROPERTY] = record
        if member.simulated_body is not None:
            obj.data[_BODY] = _contact(world, member.simulated_body.contact_frame)


def _same(saved, current):
    return saved["key"] == current["key"] and np.allclose(
        saved["frame"], current["frame"], rtol=1e-6, atol=2e-6)


def _same_body(obj, own, skin):
    mesh = obj.data
    if _BODY in mesh:
        return skin is not None and _same(mesh[_BODY], _contact(own, skin.contact_frame))
    drape = drape_record.read(mesh)
    if skin is None or drape is None:
        return skin is None and drape is None
    if drape["meshSha256"] == body_record.mesh_sha256(skin.positions, skin.triangles):
        return True
    # Older outfits have only world-space fingerprints. If both started
    # at the origin and moved together, both still match in local space.
    if not np.allclose(own, skin.contact_frame[1], rtol=0, atol=2e-6):
        return False
    shape = shape_object.read(obj)
    shape.positions = shape_object.local_positions(obj).astype(float)
    if mesh.get(drape_record.CLOTH_KEY) != drape_record.cloth_key(obj.parent[store.PROPERTY], shape):
        return False
    local = body.read(bpy.context, bpy.context.scene.designblender.body, local=True)
    return drape["meshSha256"] == body_record.mesh_sha256(local.positions, local.triangles)


def moved(obj, previous, source, target):
    """Carry a verified contact along with a rigid Move to Body."""
    if _PROPERTY not in obj.data:
        return
    if not _same_body(obj, previous, source):
        clear(obj.data)
        return
    world = np.array(shape_object.world_matrix(obj))
    obj.data[_BODY] = _contact(world, target.contact_frame)


def _matches(saved, side, own, other):
    if not saved or side not in saved or other is None:
        return False
    current = _contact(own[1], other)
    return any(_same(c, current) for c in saved[side])


def resume(entries, combined, moving, *, drape=None):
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
    obstacles = {m.root: m for m in drape.obstacles} if drape else {}
    skin = drape.simulated_body if drape else None
    for name, data, still in entries:
        end = first + len(data.triangles)
        start = data.positions if still else moving[name].positions
        obj = shape_object.find(bpy.data.objects[name])
        surface = _surface(obj, data, start)
        saved = None
        if surface:
            record = obj.data.get(_PROPERTY) if drape_record.was_draped(obj.data) else None
            if hasattr(record, "get") and record.get("key") == surface[0]:
                target = bpy.context.scene.designblender.body
                if not drape and target is not None and skin is None:
                    # Animation builds a different vertex order from the same
                    # evaluated mesh. Compare at its starting frame.
                    skin = body.read(bpy.context, target)
                if _same_body(obj, surface[1], skin):
                    saved = record
        contacts = {n for n, (inner, prior) in surfaces.items()
                    if _matches(saved, "contacts", surface, inner) or _matches(prior, "above", inner, surface)}
        if still and drape:
            # Keep Still must not change the other mesh. If the inner cloth
            # moves, carry forward only pairs which already fitted at startup.
            for n in contacts:
                if n in moving:
                    moving[n].above.append(obstacles[name])
        elif not still:
            moving[name].below = below.copy()
            moving[name].contacts = contacts
        levels_here = levels[first:end]
        groups.append((name, min(levels_here), max(levels_here), contacts))
        surfaces[name] = surface, saved
        if drape:
            below.append(obstacles[name] if still else moving[name])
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
