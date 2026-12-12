# SPDX-License-Identifier: Apache-2.0
"""Named looks. Ordinary fields always contain the current look.

Materials are Blender IDs, stored by the adapter under these same colorway IDs.
Switching never writes geometry, physical fabrics, size records or placement.
"""
import copy
from dataclasses import replace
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
    """Take the whole new look, including artwork added or removed in each size."""
    view = copy.deepcopy(source)
    sync(view)
    # Only pins can differ between the live cloth and the saved pattern.
    # Keep their positions in every size, including newly added pins.
    view.next_id = max(target.next_id, view.next_id)
    for piece in target.pieces:
        view.piece(piece.id).pins = piece.pins
    if target.size_base is not None:
        live = [target.size_base, *(s.changes for s in target.sizes)]
        saved = [view.size_base, *(s.changes for s in view.sizes)]
        for old, new in zip(live, saved):
            new.positions = {k: v for k, v in new.positions.items() if not k.startswith('pin-')}
            new.positions.update((k, v) for k, v in old.positions.items() if k.startswith('pin-'))
    vars(target).update(vars(view))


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


def physical_key(garment, *, finished=False):
    """Compare the current cloth. Finished meshes also bake 3D details."""
    # The active geometry is already in the pieces and seams. Adding artwork
    # can repack every size. Only Steam also reads points from the base size.
    work = copy.deepcopy(replace(garment, colorways=[], current_colorway='', next_id=0,
                                 sizes=[], size_base=None))
    for item in _pucker_targets(work):
        item.pucker = None
    for _, item in color_items(work):
        item.color = (0, 0, 0)
    for piece in work.pieces:
        piece.graphics.clear()
        piece.print_x = piece.print_y = piece.print_angle = 0.
    holds = []
    if not finished:
        from . import buttons
        # Only fastened buttons and hardware with weight pull on the cloth.
        holds = buttons.fastened_pairs(work)
        work.stitches.clear()
        work.trims.clear()
        for seam in work.seams:
            if seam.zipper:
                seam.zipper.width = 0.
        decorations = set()
        for piece in work.pieces:
            decorations.update(item.id for item in buttons.items(piece))
            decorations.update(item.id for item in piece.hardware if not item.weight)
            piece.buttons.clear()
            piece.buttonholes.clear()
            piece.hardware = [item for item in piece.hardware if item.weight]
            for item in piece.hardware:
                item.lift = 0.
        # Mirrored details also have entries in the shape links.
        for mapping in [p.symmetry for p in work.pieces if p.symmetry] + [p.match for p in work.pairs]:
            for key in decorations.intersection(mapping):
                del mapping[key]
    base = garment.size_base
    return work, holds, [s.name for s in garment.sizes], base and base.points.copy()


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
