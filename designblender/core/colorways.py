# SPDX-License-Identifier: Apache-2.0
"""Named looks. Ordinary fields always contain the current look.

Materials are Blender IDs, stored by the adapter under these same colorway IDs.
Switching never writes geometry, physical fabrics, size records or placement.
"""
import copy
from dataclasses import asdict
import re

from .document import Colorway, DocumentError, GraphicLook


def color_items(garment):
    """The single list of colorable parts; extend here for new part types."""
    yield from ((f.id, f) for f in garment.fabrics)
    for piece in garment.pieces:
        yield from ((b.id, b) for b in piece.buttons)
        yield from ((h.id, h) for h in piece.buttonholes)
    yield from ((s.id, s.zipper) for s in garment.seams if s.zipper is not None)
    yield from ((s.id, s) for s in garment.stitches)
    yield from ((t.id, t) for t in garment.trims)


def _graphics(garment):
    return {g.id: g for p in garment.pieces for g in p.graphics}


def find(garment, colorway_id):
    for look in garment.colorways:
        if look.id == colorway_id:
            return look
    raise DocumentError(f'Colorway {colorway_id!r} does not exist')


def sync(garment):
    """Record edits, seed new parts in every look, and forget deleted parts."""
    current = find(garment, garment.current_colorway)
    colors = {key: tuple(item.color) for key, item in color_items(garment)}
    graphics = {key: GraphicLook(g.image, g.visible) for key, g in _graphics(garment).items()}
    for look in garment.colorways:
        look.colors = {key: copy.deepcopy(look.colors.get(key, value)) for key, value in colors.items()}
        look.graphics = {key: copy.deepcopy(look.graphics.get(key, value)) for key, value in graphics.items()}
    current.colors, current.graphics = colors, graphics


def _put(garment, look):
    for key, item in color_items(garment):
        item.color = tuple(look.colors[key])
    for key, graphic in _graphics(garment).items():
        graphic.image = look.graphics[key].image
        graphic.visible = look.graphics[key].visible
    garment.current_colorway = look.id


def switch(garment, colorway_id):
    look = find(garment, colorway_id)
    sync(garment)
    _put(garment, look)


def at_colorway(garment, colorway_id):
    """An independent garment in a chosen look, with every size preserved."""
    find(garment, colorway_id)
    result = copy.deepcopy(garment)
    switch(result, colorway_id)
    return result


def copy_looks(target, source):
    """Bring live cloth up to date without replacing its unsaved pin edits."""
    view = copy.deepcopy(source)
    sync(view)
    target.colorways = view.colorways
    relief = {item.id: item.pucker for item in _pucker_targets(view)}
    for item in _pucker_targets(target):
        item.pucker = relief.get(item.id)
    target.next_id = max(target.next_id, view.next_id)
    for piece in target.pieces:
        other = view.piece(piece.id)
        piece.print_x, piece.print_y, piece.print_angle = other.print_x, other.print_y, other.print_angle
    _put(target, find(view, view.current_colorway))


def _name(garment, name, ignore=None):
    if not isinstance(name, str) or not name.strip() or len(name) > 80:
        raise DocumentError('Use a colorway name of 1 to 80 characters')
    if any(c.id != ignore and c.name.strip().casefold() == name.strip().casefold() for c in garment.colorways):
        raise DocumentError(f'Colorway {name!r} already exists')


def add(garment, name, source=None):
    """A new colorway starts as a copy of the current or chosen look."""
    _name(garment, name)
    sync(garment)
    look = copy.deepcopy(find(garment, source or garment.current_colorway))
    look.id, look.name = garment.new_id('colorway'), name.strip()
    garment.colorways.append(look)
    return look


def duplicate(garment, colorway_id, name):
    return add(garment, name, source=colorway_id)


def rename(garment, colorway_id, name):
    look = find(garment, colorway_id)
    _name(garment, name, ignore=colorway_id)
    look.name = name.strip()


def reorder(garment, colorway_id, index):
    look = find(garment, colorway_id)
    if type(index) is not int or not 0 <= index < len(garment.colorways):
        raise DocumentError('Choose a place in the colorway list')
    garment.colorways.remove(look)
    garment.colorways.insert(index, look)


def remove(garment, colorway_id):
    look = find(garment, colorway_id)
    if len(garment.colorways) == 1:
        raise DocumentError('Keep at least one colorway')
    if colorway_id == garment.current_colorway:
        switch(garment, next(c.id for c in garment.colorways if c.id != colorway_id))
    garment.colorways.remove(look)


def use_fabric_in_all(garment, fabric_id):
    sync(garment)
    if fabric_id not in {f.id for f in garment.fabrics}:
        raise DocumentError('Choose a fabric in this garment')
    color = find(garment, garment.current_colorway).colors[fabric_id]
    for look in garment.colorways:
        look.colors[fabric_id] = tuple(color)


def image_keys(garment):
    """Include hidden graphics and inactive colorways when retaining images."""
    keys = {g.image for g in _graphics(garment).values()}
    keys.update(g.image for look in garment.colorways for g in look.graphics.values())
    return keys - {None}


def validate(garment):
    if not garment.colorways:
        raise DocumentError('Keep at least one colorway')
    ids, names = set(), set()
    colors, graphics = dict(color_items(garment)), _graphics(garment)
    for look in garment.colorways:
        if (not re.fullmatch(r'colorway-(base|[1-9][0-9]*)', look.id) or look.id in ids
                or (look.id != 'colorway-base' and int(look.id.split('-')[1]) >= garment.next_id)):
            raise DocumentError('Colorways need unique stable IDs below next_id')
        ids.add(look.id)
        if not isinstance(look.name, str) or not look.name.strip() or len(look.name) > 80:
            raise DocumentError('Use a colorway name of 1 to 80 characters')
        key = look.name.strip().casefold()
        if key in names:
            raise DocumentError('Colorway names must differ by more than spaces or case')
        names.add(key)
        if look.colors.keys() - colors.keys() or look.graphics.keys() - graphics.keys():
            raise DocumentError(f'Colorway {look.name!r} refers to a deleted part')
        for color in [*look.colors.values(), *(item.color for item in colors.values())]:
            if (not isinstance(color, (tuple, list)) or len(color) != 3
                    or any(type(c) not in (int, float) or not 0 <= c <= 1 for c in color)):
                raise DocumentError(f'Colorway {look.name!r}: colors must be linear RGB from 0 to 1')
        for graphic in look.graphics.values():
            if graphic.image is not None and not re.fullmatch(r'image-[1-9][0-9]*', graphic.image):
                raise DocumentError(f'Colorway {look.name!r}: graphic image must be an image key')
            if type(graphic.visible) is not bool:
                raise DocumentError(f'Colorway {look.name!r}: graphic visibility must be true or false')
    find(garment, garment.current_colorway)


def _pucker_targets(garment):
    from .document import piece_edges
    yield from garment.seams
    for piece in garment.pieces:
        yield from piece_edges(piece)


def physical_key(garment):
    """Compare cloth settings without look records or ID allocation."""
    work = copy.deepcopy(garment)
    for item in _pucker_targets(work):
        item.pucker = None
    for _, item in color_items(work):
        item.color = (0, 0, 0)
    for graphic in _graphics(work).values():
        graphic.image, graphic.visible = None, True
    for piece in work.pieces:
        piece.print_x = piece.print_y = piece.print_angle = 0.
    data = asdict(work)
    for key in ('colorways', 'current_colorway', 'next_id'):
        data.pop(key)
    return data


def merge(target, source, replace_default_fabric, merge_one):
    """Union names; unmatched looks use each garment's current look."""
    empty = not target.pieces
    left = copy.deepcopy(target)
    right = copy.deepcopy(source)
    sync(left)
    sync(right)
    names = [c.name for c in (right.colorways if empty else left.colorways)]
    names += [c.name for c in right.colorways if c.name not in names]
    if len({n.strip().casefold() for n in names}) != len(names):
        raise DocumentError('Colorway names in the two garments differ only in spaces or case; rename them before merging')
    chosen = find(right if empty else left, right.current_colorway if empty else left.current_colorway).name
    # Merge structure and sizes once. Look IDs never enter the geometry merge.
    left.colorways = [copy.deepcopy(find(left, left.current_colorway))]
    right.colorways = [copy.deepcopy(find(right, right.current_colorway))]
    ids, mapping = merge_one(left, right, replace_default_fabric)
    for image in sorted(image_keys(source)):
        if image not in mapping:
            mapping[image] = left.new_id("image")
    snapshots = []
    for name in names:
        a = next((c for c in target.colorways if c.name == name), find(target, target.current_colorway))
        b = next((c for c in source.colorways if c.name == name), find(source, source.current_colorway))
        av, bv = at_colorway(target, a.id), at_colorway(source, b.id)
        colors = {key: tuple(item.color) for key, item in color_items(av)}
        colors.update({mapping[key]: tuple(item.color) for key, item in color_items(bv) if key in mapping})
        graphics = {key: GraphicLook(g.image, g.visible) for key, g in _graphics(av).items()}
        graphics.update({mapping[key]: GraphicLook(mapping.get(g.image, g.image), g.visible) for key, g in _graphics(bv).items()})
        existing = next((c for c in target.colorways if c.name == name), None) if not empty else None
        cid = existing.id if existing else left.new_id('colorway')
        snapshots.append(Colorway(cid, name, colors, graphics))
        if b.name == name:
            mapping[b.id] = cid
    left.colorways = snapshots
    _put(left, next(c for c in snapshots if c.name == chosen))
    for key, value in vars(left).items():
        setattr(target, key, value)
    return ids, mapping
