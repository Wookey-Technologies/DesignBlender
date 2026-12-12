# SPDX-License-Identifier: Apache-2.0
"""Real material ID users for every named look, including inactive looks."""
import bpy
from dataclasses import replace

from ..core import colorways
from . import graphic_look, shape_object, store

MATERIALS = 'designblender_colorway_materials'
CURRENT = 'designblender_material_colorway'


def track(root):
    from . import fabric_look
    if fabric_look.MATERIALS not in root:
        return
    if MATERIALS not in root:
        root[MATERIALS] = {}
    cid = (root.get(CURRENT) or store.load(root).current_colorway)
    if root.get(CURRENT) != cid:
        root[CURRENT] = cid
    linked = dict(root[fabric_look.MATERIALS].items())
    if dict(root[MATERIALS].get(cid, {}).items()) != linked:
        root[MATERIALS][cid] = linked


def prepare(root, garment):
    """Adopt slot replacements before changing the active material links."""
    from . import fabric_look
    if fabric_look.MATERIALS not in root and shape_object.find(root) is None:
        return set()
    if fabric_look.MATERIALS not in root:
        root[fabric_look.MATERIALS] = {}
    previous = root.get(CURRENT, garment.current_colorway)
    if root.get(CURRENT) != previous:
        root[CURRENT] = previous
    if fabric_look._OWNER not in root:
        root[fabric_look._OWNER] = root
    removed = set(root[fabric_look.MATERIALS].values()) - {None}
    for fid in list(root[fabric_look.MATERIALS]):
        mat = fabric_look.material(root, fid)
        if mat and root[fabric_look.MATERIALS].get(fid) != mat:
            root[fabric_look.MATERIALS][fid] = mat
    track(root)
    banks = root[MATERIALS]
    source = dict(root[fabric_look.MATERIALS].items())
    source_colors = dict(root.get(fabric_look._COLORS, {}).items())
    live = {c.id for c in garment.colorways}
    fabric_ids = {f.id for f in garment.fabrics}
    for cid in list(banks):
        if cid not in live:
            removed.update(banks[cid].values())
            del banks[cid]
    for look in garment.colorways:
        if look.id not in banks:
            banks[look.id] = {fid: mat.copy() for fid, mat in source.items() if mat and fid in fabric_ids}
            for fid, mat in banks[look.id].items():
                graphic_look.make_local(mat)
                if fid in look.colors and tuple(look.colors[fid]) != tuple(source_colors.get(fid, look.colors[fid])):
                    fabric_look._color(mat, replace(next(f for f in garment.fabrics if f.id == fid), color=look.colors[fid]))
        links = banks[look.id]
        for fid in list(links):
            if fid not in fabric_ids:
                removed.add(links[fid])
                del links[fid]
        for fabric in garment.fabrics:
            if not links.get(fabric.id):
                mat = source.get(fabric.id)
                links[fabric.id] = mat.copy() if mat else fabric_look._new(replace(fabric, color=look.colors.get(fabric.id, fabric.color)))
                graphic_look.make_local(links[fabric.id])
    changed = previous != garment.current_colorway
    wanted = dict(banks[garment.current_colorway].items())
    if dict(root[fabric_look.MATERIALS].items()) != wanted:
        root[fabric_look.MATERIALS] = wanted
    if root.get(CURRENT) != garment.current_colorway:
        root[CURRENT] = garment.current_colorway
    if changed:
        root[fabric_look._COLORS] = {f.id: f.color for f in garment.fabrics}
        obj = shape_object.find(root)
        if obj:
            if obj.data.users > 1:
                obj.data = obj.data.copy()
            for index, fid in enumerate(obj.data.get(fabric_look.SLOTS, ())):
                if index < len(obj.material_slots) and fid in root[fabric_look.MATERIALS]:
                    obj.material_slots[index].material = root[fabric_look.MATERIALS][fid]
    return removed


def material(root, fabric_id, colorway_id=None):
    from . import fabric_look
    if colorway_id is None or colorway_id == (root.get(CURRENT) or store.load(root).current_colorway):
        return fabric_look.material(root, fabric_id)
    return root.get(MATERIALS, {}).get(colorway_id, {}).get(fabric_id)


def isolate(root, fabric_id):
    """A material shared with another look stays there when this look is edited."""
    from . import fabric_look
    current = fabric_look.material(root, fabric_id)
    cid = (root.get(CURRENT) or store.load(root).current_colorway)
    if current and any(current in links.values() for key, links in root.get(MATERIALS, {}).items() if key != cid):
        current = current.copy()
        graphic_look.make_local(current)
        root[fabric_look.MATERIALS][fabric_id] = current
        _fill_slot(root, fabric_id, current)
        track(root)
    return current


def _fill_slot(root, fabric_id, mat):
    from . import fabric_look
    obj = shape_object.find(root)
    if obj:
        for index, fid in enumerate(obj.data.get(fabric_look.SLOTS, ())):
            if fid == fabric_id and index < len(obj.material_slots):
                obj.material_slots[index].material = mat


def replace_material(root, fabric, mat):
    """Give a fabric another material in the current look only."""
    from . import fabric_look, pucker_look
    old = fabric_look.ensure(root, fabric)
    root[fabric_look.MATERIALS][fabric.id] = mat
    root[fabric_look._COLORS][fabric.id] = fabric.color
    _fill_slot(root, fabric.id, mat)
    track(root)
    if old != mat and old.users == 0:
        pucker_look.remove(old)
        bpy.data.materials.remove(old)


def make_local(root):
    """Copy every look on the first edit of either copy of a garment."""
    from . import fabric_look, finished_mesh, pucker_look
    if fabric_look.MATERIALS not in root:
        return
    for fid in list(root[fabric_look.MATERIALS]):
        mat = fabric_look.material(root, fid)
        if mat and root[fabric_look.MATERIALS].get(fid) != mat:
            root[fabric_look.MATERIALS][fid] = mat
    track(root)
    banks = root[MATERIALS]
    old = {mat for links in banks.values() for mat in links.values() if mat}
    def shares(other):
        if old.intersection(other.get(fabric_look.MATERIALS, {}).values()):
            return True
        if any(old.intersection(links.values()) for links in other.get(MATERIALS, {}).values()):
            return True
        obj = shape_object.find(other)
        return obj is not None and any(slot.material in old for slot in obj.material_slots)
    shared = any(shares(other) for other in bpy.data.objects if other != root and store.is_root(other))
    if root.get(fabric_look._OWNER) == root and not shared:
        return
    copies = {mat: mat.copy() for mat in old}
    had_puckering = False
    for mat in copies.values():
        graphic_look.make_local(mat)
        if fabric_look.node(mat, pucker_look.GROUP):
            pucker_look.remove(mat)
            had_puckering = True
    root[MATERIALS] = {cid: {fid: copies[mat] for fid, mat in links.items() if mat in copies}
                       for cid, links in banks.items()}
    root[fabric_look.MATERIALS] = {fid: copies[mat] for fid, mat in root[fabric_look.MATERIALS].items() if mat in copies}
    root[fabric_look._OWNER] = root
    for obj in (shape_object.find(root), finished_mesh.find(root)):
        if obj:
            if obj.data.users > 1:
                obj.data = obj.data.copy()
            for slot in obj.material_slots:
                if slot.material in copies:
                    slot.material = copies[slot.material]
            if finished_mesh._MATERIALS in obj:
                obj[finished_mesh._MATERIALS] = {fid: copies.get(mat, mat)
                    for fid, mat in obj[finished_mesh._MATERIALS].items() if mat}
    if had_puckering:
        # A material-only edit may finish here without saving a new document.
        garment = store.load(root)
        obj = shape_object.find(root)
        pieces = list(obj.data[shape_object._MARK]) if obj else [p.id for p in garment.pieces]
        pucker_look.refresh(root, garment, pieces)


def refresh_graphics(root, garment, piece_ids):
    from . import fabric_look
    for look in garment.colorways:
        if look.id == garment.current_colorway:
            continue
        view = colorways.at_colorway(garment, look.id)
        linked = root.get(MATERIALS, {}).get(look.id, {})
        by_material = {}
        for fid, mat in linked.items():
            if mat:
                by_material.setdefault(mat, set()).add(fid)
        for mat, ids in by_material.items():
            graphic_look.refresh(root, view, mat, ids, piece_ids)


def use_fabric_in_all(root, garment, fabric_id):
    from . import fabric_look
    fabric_look.make_local(root)
    prepare(root, garment)
    current = material(root, fabric_id)
    for look in garment.colorways:
        if look.id != garment.current_colorway:
            mat = current.copy()
            graphic_look.make_local(mat)
            root[MATERIALS][look.id][fabric_id] = mat
    colorways.use_fabric_in_all(garment, fabric_id)
