# SPDX-License-Identifier: Apache-2.0
"""Buttons and stitched buttonholes in each piece's flat frame."""
import copy
import functools
import math
from dataclasses import replace

import numpy as np

from . import cloth_scale, editing, graphics
from .document import Button, Buttonhole, Hardware
from .editing import EditError, _rotation, _vec


def on_cloth(piece, position):
    from . import picking, polylines
    if not graphics.on_cloth(piece, position):
        return False
    table = editing.to_table(piece, position)
    for edges in [piece.outline] + [line.edges for line in piece.lines if line.hole]:
        path = picking.path_polyline(piece, edges)
        if polylines.point_segment_distance(table, path[:-1], path[1:]).min() <= 1e-9:
            return False
    return True


def items(piece):
    return [*piece.buttons, *piece.buttonholes]


def anchors(piece):
    """Parts whose positions follow pattern edits, including independent pins and tacks."""
    return [*items(piece), *(p for p in piece.pins if p.position is not None), *piece.hardware, *piece.tack_points]


def find(garment, item_id):
    for piece in garment.pieces:
        for item in items(piece):
            if item.id == item_id:
                return piece, item
    raise EditError(f'Unknown button or buttonhole {item_id}')


def image_ids(garment):
    ids = {}
    for piece in garment.pieces:
        if piece.symmetry:
            ids.update(piece.symmetry)
    for pair in garment.pairs:
        if pair.shape:
            ids.update(pair.match)
            ids.update({b: a for a, b in pair.match.items()})
    return ids


def _checked(piece, item, changes):
    allowed = {'position', 'diameter', 'color', 'hole', 'fastened'} if isinstance(item, Button) else {
        'position', 'rotation', 'length', 'color'}
    if changes.keys() - allowed:
        raise EditError('Unknown button or buttonhole field')
    value = replace(item, **changes)
    for name in ('diameter',) if isinstance(item, Button) else ('length', 'rotation'):
        number = getattr(value, name)
        if type(number) not in (float, int) or not math.isfinite(number) or (name != 'rotation' and number <= 0):
            raise EditError(f'{name.title()} must be {"finite" if name == "rotation" else "positive and finite"}')
    try:
        pos, color = tuple(value.position), tuple(value.color)
    except TypeError:
        raise EditError('Use a finite 2D position and linear RGB color') from None
    if len(pos) != 2 or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)) or not math.isfinite(v) for v in pos):
        raise EditError('Position must be a finite 2D point')
    if not on_cloth(piece, pos):
        raise EditError('Place buttons and buttonholes inside the piece and outside its holes')
    if len(color) != 3 or any(type(c) not in (float, int) or not math.isfinite(c) or not 0 <= c <= 1 for c in color):
        raise EditError('Color must be linear RGB from 0 to 1')
    value.position, value.color = _vec(pos), color
    if isinstance(value, Button):
        if type(value.fastened) is not bool:
            raise EditError('Fastened must be on or off')
        if value.hole is not None and not isinstance(value.hole, str):
            raise EditError('Buttonhole must be an ID or none')
    return value


def _reflect(source, target, ids, connections=('hole', 'fastened')):
    target.position = (-source.position[0], source.position[1])
    target.color = source.color
    if isinstance(source, Button):
        target.diameter = source.diameter
        if 'hole' in connections:
            target.hole = ids.get(source.hole)
        if 'fastened' in connections:
            target.fastened = source.fastened and target.hole is not None
    else:
        target.length, target.rotation = source.length, math.remainder(-source.rotation, math.pi)


def mirror(garment, piece):
    """Repeat part edits from this piece onto its linked partner."""
    link = editing.linked_partner(garment, piece)
    if not link:
        return
    ids = image_ids(garment)
    targets = {item.id: item for item in items(link[1])}
    for item in items(piece):
        if ids.get(item.id) in targets:
            _reflect(item, targets[ids[item.id]], ids, connections=())


def _add(garment, piece_id, position, *, buttonhole=False, **values):
    piece = garment.piece(piece_id)
    kind, collection = (Buttonhole, 'buttonholes') if buttonhole else (Button, 'buttons')
    candidate = _checked(piece, kind('', position), values)
    candidate.id = garment.new_id('buttonhole' if buttonhole else 'button')
    getattr(piece, collection).append(candidate)
    if piece.symmetry is not None:
        if abs(candidate.position[0]) <= 1e-9:
            candidate.position = (0.0, candidate.position[1])
            if buttonhole:
                candidate.rotation = round(candidate.rotation / (math.pi/2)) * (math.pi/2)
            other = candidate
        else:
            other = copy.deepcopy(candidate)
            other.id = garment.new_id('buttonhole' if buttonhole else 'button')
            _reflect(candidate, other, image_ids(garment))
            getattr(piece, collection).append(other)
        piece.symmetry[candidate.id], piece.symmetry[other.id] = other.id, candidate.id
    link = editing.linked_partner(garment, piece)
    if link:
        other = copy.deepcopy(candidate)
        other.id = garment.new_id('buttonhole' if buttonhole else 'button')
        _reflect(candidate, other, image_ids(garment))
        getattr(link[1], collection).append(other)
        editing._match(link[0], piece, candidate.id, other.id)
    return candidate


def add(garment, piece_id, position, *, buttonhole=False, **values):
    from .document import DocumentError, validate
    work = copy.deepcopy(garment)
    _add(work, piece_id, position, buttonhole=buttonhole, **values)
    from . import colorways
    colorways.sync(work)
    try:
        validate(work)
    except DocumentError as error:
        raise EditError(str(error)) from error
    return _add(garment, piece_id, position, buttonhole=buttonhole, **values)


def _set(garment, item_ids, values):
    ids, done = image_ids(garment), set()
    for item_id in item_ids:
        if item_id in done:
            continue
        piece, item = find(garment, item_id)
        checked = _checked(piece, item, values)
        if ids.get(item.id) == item.id:
            checked.position = (0.0, checked.position[1])
            if isinstance(item, Buttonhole):
                checked.rotation = round(checked.rotation / (math.pi/2)) * (math.pi/2)
        item.__dict__.update(checked.__dict__)
        other_id = ids.get(item.id)
        if other_id and other_id != item.id:
            _, other = find(garment, other_id)
            _reflect(item, other, ids, connections=values)
            done.add(other_id)
        done.add(item_id)


def set_parts(garment, item_ids, **values):
    """Edit a selection atomically; first selected image decides each mirror pair."""
    from .document import DocumentError, validate
    item_ids = list(dict.fromkeys(item_ids))
    work = copy.deepcopy(garment)
    _set(work, item_ids, values)
    from . import colorways
    colorways.sync(work)
    try:
        validate(work)
    except DocumentError as error:
        raise EditError(str(error)) from error
    _set(garment, item_ids, values)


def reconcile(garment):
    """Drop parts outside cloth and release references to missing or off pieces."""
    from . import pins
    removed = set()
    for piece in garment.pieces:
        removed.update(item.id for item in anchors(piece) if not on_cloth(piece, item.position))
        removed.update(p.id for p in piece.pins if p.path is not None and not pins.path_edges(piece, p.path))
        if any(p.area for p in piece.pins):
            landmarks = pins.frame(piece)
            if any(p.area and not p.area.frame.keys() <= landmarks.keys() for p in piece.pins):
                pins.reframe(piece)
    images = image_ids(garment)
    removed |= {images[i] for i in list(removed) if i in images}
    for piece in garment.pieces:
        piece.buttons[:] = [b for b in piece.buttons if b.id not in removed]
        piece.buttonholes[:] = [h for h in piece.buttonholes if h.id not in removed]
        piece.pins[:] = [p for p in piece.pins if p.id not in removed]
        piece.hardware[:] = [p for p in piece.hardware if p.id not in removed]
        piece.tack_points[:] = [p for p in piece.tack_points if p.id not in removed]
        if piece.symmetry is not None:
            piece.symmetry = {a: b for a, b in piece.symmetry.items() if a not in removed and b not in removed}
    for pair in garment.pairs:
        if pair.shape:
            editing._forget_missing_matches(garment, pair)
    from . import tacks
    tacks.reconcile(garment)
    holes = {h.id: p for p in garment.pieces for h in p.buttonholes}
    released = []
    for piece in garment.pieces:
        for button in piece.buttons:
            missing = button.hole is not None and button.hole not in holes
            off = piece.state == 'off' or (button.hole in holes and holes[button.hole].state == 'off')
            if button.fastened and (missing or off):
                released.append(button.id)
                button.fastened = False
            if missing:
                button.hole = None
    return removed, released


def delete(garment, item_ids):
    wanted = set(item_ids)
    images = image_ids(garment)
    wanted |= {images[i] for i in list(wanted) if i in images}
    for piece in garment.pieces:
        piece.buttons[:] = [b for b in piece.buttons if b.id not in wanted]
        piece.buttonholes[:] = [h for h in piece.buttonholes if h.id not in wanted]
        if piece.symmetry is not None:
            piece.symmetry = {a: b for a, b in piece.symmetry.items() if a not in wanted and b not in wanted}
    return reconcile(garment)


def remap_copies(copies, ids):
    for piece in copies:
        for button in piece.buttons:
            button.hole = ids.get(button.hole)
            button.fastened = button.fastened and button.hole is not None


def duplicate(garment, item_ids):
    """Copy a selection and its images, reconnecting only copied fastenings."""
    wanted = set(item_ids)
    images = image_ids(garment)
    wanted |= {images[i] for i in list(wanted) if i in images}
    ids, originals, copies = {}, [], []
    for piece in garment.pieces:
        for item in items(piece):
            if item.id in wanted:
                originals.append((piece, item))
                ids[item.id] = garment.new_id('button' if isinstance(item, Button) else 'buttonhole')
    for piece, item in originals:
        other = copy.deepcopy(item)
        other.id = ids[item.id]
        if isinstance(other, Button):
            other.hole = ids.get(other.hole)
            other.fastened = other.fastened and other.hole is not None
        getattr(piece, 'buttons' if isinstance(other, Button) else 'buttonholes').append(other)
        copies.append(other.id)
        if piece.symmetry is not None:
            piece.symmetry[other.id] = ids[images[item.id]]
    for pair in garment.pairs:
        if pair.shape:
            pair.match.update({ids[a]: ids[b] for a, b in list(pair.match.items()) if a in ids and b in ids})
    return copies


def fasten(garment, button_ids, hole_ids):
    """Pair in piece order, then local Y and X order; return paired and omitted IDs."""
    buttons = [(i, b) for i, p in enumerate(garment.pieces) for b in p.buttons if b.id in button_ids]
    holes = [(i, h) for i, p in enumerate(garment.pieces) for h in p.buttonholes if h.id in hole_ids]
    if not buttons or not holes:
        raise EditError('Select buttons and buttonholes to fasten')
    order = lambda pair: (pair[0], pair[1].position[1], pair[1].position[0], pair[1].id)
    buttons.sort(key=order); holes.sort(key=order)
    work = copy.deepcopy(garment)
    paired, omitted, done = [], [], set()
    for (_, b), (_, h) in zip(buttons, holes):
        if b.id in done:
            if find(work, b.id)[1].hole != h.id:
                omitted.extend((b.id, h.id))
            continue
        hp = find(work, h.id)[0]
        if hp.state == 'off' or find(work, b.id)[0].state == 'off':
            omitted.extend((b.id, h.id))
            continue
        images = image_ids(work)
        affected = {b.id, images.get(b.id)}
        occupied = {x.hole for p in work.pieces for x in p.buttons if x.fastened and x.id not in affected}
        targets = {h.id, images.get(h.id)} - {None}
        if occupied & targets:
            omitted.extend((b.id, h.id))
            continue
        try:
            set_parts(work, [b.id], hole=h.id, fastened=True)
        except EditError:
            omitted.extend((b.id, h.id))
            continue
        done |= affected
        paired.append((b.id, h.id))
    omitted += [b.id for _, b in buttons[len(holes):]] + [h.id for _, h in holes[len(buttons):]]
    for piece in garment.pieces:
        for button in piece.buttons:
            other = find(work, button.id)[1]
            button.hole, button.fastened = other.hole, other.fastened
    return paired, list(dict.fromkeys(omitted))


def unfasten(garment, item_ids):
    wanted = set(item_ids)
    chosen = [b.id for p in garment.pieces for b in p.buttons if b.id in wanted or b.hole in wanted]
    set_parts(garment, chosen, fastened=False)


def fastened_pairs(garment):
    """(button piece, position, hole piece, position, button ID), excluding off cloth."""
    holes = {h.id: (p, h) for p in garment.pieces if p.state != 'off' for h in p.buttonholes}
    return [(p.id, b.position, holes[b.hole][0].id, holes[b.hole][1].position, b.id)
            for p in garment.pieces if p.state != 'off' for b in p.buttons if b.fastened and b.hole in holes]


def reframe(piece, origin, angle):
    from .document import PinArea
    for pin in piece.pins:
        if pin.area:
            rotation = _rotation(angle)
            loops = [list(map(_vec, (np.array(path) - origin) @ rotation)) for path in pin.area.loops]
            frame = {key: _vec((np.array(pt) - origin) @ rotation) for key, pt in pin.area.frame.items()}
            pin.area = PinArea(loops, frame)
    for item in anchors(piece):
        item.position = _vec((np.array(item.position) - origin) @ _rotation(angle))
        if isinstance(item, (Buttonhole, Hardware)):
            period = math.tau if isinstance(item, Hardware) else math.pi
            item.rotation = math.remainder(item.rotation - angle, period)


def transform(piece, matrix, pivot=(0, 0), offset=(0, 0), *, side=None):
    for item in anchors(piece):
        own, center, shift = matrix, pivot, offset
        if side is not None and item.position[0] * side < 0:
            flip = np.diag([-1.0, 1.0])
            own, center, shift = flip @ matrix @ flip, flip @ pivot, flip @ offset
        pos = own @ (np.array(item.position) - center) + center + shift
        if side is not None and abs(item.position[0]) < 1e-12:
            pos[0] = 0
        item.position = _vec(pos)
        if isinstance(item, (Buttonhole, Hardware)):
            axis = own @ np.array([math.cos(item.rotation), math.sin(item.rotation)])
            item.rotation = math.atan2(axis[1], axis[0])


def split(garment, source, target):
    """An anchor goes to one cut half; a point on the cut is removed."""
    from . import pins
    original, source.pins, target.pins = source.pins, [], []
    for pin in original:
        if pin.area:
            left, right = pins._clip(source, pin.area), pins._clip(target, pin.area)
            if left:
                source.pins.append(replace(pin, area=left))
            if right:
                pin_id = garment.new_id('pin') if left else pin.id
                target.pins.append(replace(pin, id=pin_id, area=right))
        else:
            for piece in (source, target):
                if (pins.path_edges(piece, pin.path) if pin.path else on_cloth(piece, pin.position)):
                    piece.pins.append(pin)
                    break
    for name in ('buttons', 'buttonholes', 'hardware', 'tack_points'):
        originals = getattr(source, name)
        setattr(target, name, [x for x in originals if on_cloth(target, x.position)
                               and not on_cloth(source, x.position)])
        setattr(source, name, [x for x in originals if on_cloth(source, x.position)])


def symmetrize(garment, piece, ids):
    """Match existing parts across the axis, making missing images when needed."""
    from . import steam
    steam.symmetrize(piece)
    from . import hardware
    hardware.symmetrize(garment, piece, ids)
    for name in ('buttons', 'buttonholes'):
        collection = getattr(piece, name)
        remaining = list(collection)
        while remaining:
            item = remaining.pop(0)
            image = np.array(item.position) * (-1, 1)
            other = next((x for x in remaining if np.linalg.norm(np.array(x.position)-image) < 1e-6), None)
            if abs(item.position[0]) < 1e-9:
                other = item
                if isinstance(item, Buttonhole):
                    item.rotation = round(item.rotation / (math.pi/2)) * (math.pi/2)
            elif other:
                remaining.remove(other)
            else:
                other = copy.deepcopy(item)
                other.id = garment.new_id('button' if isinstance(item, Button) else 'buttonhole')
                collection.append(other)
            ids[item.id], ids[other.id] = other.id, item.id
    done = set()
    for item in items(piece):
        if item.id in done:
            continue
        other = next(x for x in items(piece) if x.id == ids[item.id])
        if other is not item:
            _reflect(item, other, {**image_ids(garment), **ids})
        done.update((item.id, other.id))


def pick(garment, pointer, reach):
    from .picking import Hit
    from . import polylines
    for piece in reversed(garment.pieces):
        local = editing.to_local(piece, pointer)
        for item in reversed(items(piece)):
            if isinstance(item, Button):
                distance = np.linalg.norm(local-item.position) - item.diameter/2
            else:
                ends = slit(item)
                distance = polylines.point_segment_distance(local, ends[0], ends[1]) - .0015
            if distance <= reach:
                return Hit('buttonhole' if isinstance(item, Buttonhole) else 'button', item.id, piece.id, tuple(pointer))
    return None


def slit(hole):
    return np.array([[-hole.length/2, 0], [hole.length/2, 0]]) @ _rotation(hole.rotation).T + hole.position


def space_evenly(garment, item_ids):
    chosen = [find(garment, i) for i in dict.fromkeys(item_ids)]
    if len(chosen) < 3 or len({p.id for p, _ in chosen}) != 1:
        raise EditError('Select at least three buttons or buttonholes on one piece')
    chosen.sort(key=lambda pair: (pair[1].position[1], pair[1].position[0], pair[1].id))
    start, end = np.array(chosen[0][1].position), np.array(chosen[-1][1].position)
    work = copy.deepcopy(garment)
    for index, (_, item) in enumerate(chosen):
        set_parts(work, [item.id], position=_vec(start+(end-start)*index/(len(chosen)-1)))
    for _, item in chosen:
        set_parts(garment, [item.id], position=find(work, item.id)[1].position)


def material_keys(garment):
    """The first part of each kind and color stands for all that look the same."""
    first, keys = {}, {}
    for piece in garment.pieces:
        for item in items(piece):
            keys[item.id] = first.setdefault((type(item), tuple(item.color)), item.id)
    return keys


def material_items(garment, *, shared=True):
    """Materials by color for preview, or by item for independent finishes."""
    keys, result = material_keys(garment) if shared else {}, []
    for piece in garment.pieces:
        for item in items(piece):
            if shared and keys[item.id] != item.id:
                continue
            if isinstance(item, Button):
                result += [(item.id, item.color, 'Button'),
                           (item.id + '.holes', tuple(c * .06 for c in item.color), 'Button dimples'),
                           (item.id + '.thread', (.32, .24, .16), 'Button thread')]
            else:
                result += [(item.id, item.color, 'Buttonhole thread'),
                           (item.id + '.slit', (.015, .012, .01), 'Buttonhole slit')]
    return result


def _frames(surface, piece_id, points, angle=0):
    """Center, right, up and front at each flat point, and which points are on the cloth."""
    from . import drape
    pieces, own, rest, cloth = surface
    if piece_id not in pieces:
        return None
    mask = own == pieces.index(piece_id)
    flat, solid = rest[mask], cloth[mask]
    if not len(flat):
        return None
    triangles = np.arange(flat.size//2).reshape(-1, 3)
    found, weights = drape._locate(flat.reshape(-1, 2), triangles, np.asarray(points).reshape(-1, 2))
    corners = solid[found]
    centers = (corners * weights[..., None]).sum(axis=1)
    normal = np.cross(corners[:, 1]-corners[:, 0], corners[:, 2]-corners[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
    delta = flat[found, 1:]-flat[found, :1]
    axis = np.tile([math.cos(angle), math.sin(angle)], (len(found), 1))
    coefficients = np.linalg.solve(delta.transpose(0, 2, 1), axis[..., None])[..., 0]
    along = (coefficients[..., None] * (corners[:, 1:]-corners[:, :1])).sum(axis=1)
    along /= np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-30)
    return np.stack((centers, along, np.cross(normal, along), normal), axis=1), found >= 0


def _tubes(points, normals, radius):
    """Six-sided tubes through points shaped (tubes, points, 3): vertices and faces."""
    count, steps = points.shape[:2]
    tangent = np.gradient(points, axis=1)
    side = np.cross(normals, tangent)
    side /= np.maximum(np.linalg.norm(side, axis=2, keepdims=True), 1e-30)
    angles = np.arange(6)*math.tau/6
    vertices = points[:, :, None] + radius*(side[:, :, None]*np.cos(angles)[:, None]
                                           + normals[:, :, None]*np.sin(angles)[:, None])
    faces = [[6*i+k, 6*i+(k+1) % 6, 6*(i+1)+(k+1) % 6, 6*(i+1)+k] for i in range(steps-1) for k in range(6)]
    faces += [[*reversed(range(6))], [6*(steps-1)+k for k in range(6)]]
    return vertices.reshape(-1, 3), [[6*steps*t+v for v in face] for t in range(count) for face in faces]


@functools.cache
def _button_shape():
    """A button one unit across: vertices (right, up, front), faces and their parts."""
    count, rings = 64, 16
    angles = np.arange(count)*math.tau/count
    unit = np.column_stack((np.cos(angles), np.sin(angles)))
    wells = np.array([(-1, -1), (1, -1), (-1, 1), (1, 1)])*.135
    radius = .065
    xy = np.concatenate([unit*(.5*r/rings) for r in range(1, rings+1)])
    height = .115 - .055*np.maximum(0, 1-(np.linalg.norm(xy[:, None]-wells, axis=2).min(axis=1)/radius)**2)**2
    height += .045*np.maximum(0, 1-((np.linalg.norm(xy, axis=1)/.5-.91)/.09)**2)
    vertices = np.concatenate(([[0, 0, .115]], np.column_stack((xy, height)), np.column_stack((unit*.5, np.zeros(count)))))
    following = [*range(1, count), 0]
    faces = [[0, 1+k, 1+n] for k, n in enumerate(following)]
    parts = [''] * count
    for ring in range(rings-1):
        for k, n in enumerate(following):
            indices = [ring*count+k, (ring+1)*count+k, (ring+1)*count+n, ring*count+n]
            dark = np.linalg.norm(xy[indices].mean(axis=0)-wells, axis=1).min() < radius*.75
            faces.append([1+i for i in indices])
            parts.append('.holes' if dark else '')
    top, bottom = 1+(rings-1)*count, 1+rings*count
    faces += [[top+k, bottom+k, bottom+n, top+n] for k, n in enumerate(following)]
    faces.append([bottom+k for k in reversed(range(count))])
    parts += [''] * (count+1)
    ends = np.array([[[*wells[a], .135], [*wells[b], .135]] for a, b in ((0, 3), (1, 2))])
    thread, thread_faces = _tubes(ends, np.broadcast_to([0., 0, 1], ends.shape), .0147)
    faces += [[len(vertices)+v for v in face] for face in thread_faces]
    parts += ['.thread'] * len(thread_faces)
    return np.concatenate((vertices, thread)), faces, parts


def _buttonhole(hole, unit):
    """Flat paths of a buttonhole: its rounded border, short stitches and slit."""
    length = hole.length / unit
    width = min(.0012, length/4)
    half = length/2-width
    angle = np.linspace(-math.pi/2, math.pi/2, 9)
    ends = np.column_stack((half+width*np.cos(angle), width*np.sin(angle)))
    border = np.concatenate((ends, -ends, ends[:1]))
    # Follow curved cloth along the straight sides.
    border = np.concatenate([np.linspace(a, b, max(1, math.ceil(np.linalg.norm(b-a)/.001)), endpoint=False)
                             for a, b in zip(border[:-1], border[1:])] + [border[-1:]])
    x = np.arange(-half, half+.00001, .0012)
    stitches = np.array([[[v, side*width*.65], [v, side*(width+.0007)]] for side in (-1, 1) for v in x])
    cut = np.linspace([-length/2, 0], [length/2, 0], max(2, int(length/.001)+1))
    return border[None] * unit, stitches * unit, cut[None] * unit


def hardware(garment, surface, *, fastened=None, thread_only=(), shared=True):
    """Vertices in world meters, faces and material indices of every button and buttonhole."""
    unit = cloth_scale.pattern_unit(garment.pieces)
    vertices, faces, materials = [], [], []
    slots = {sid: i for i, (sid, _, _) in enumerate(material_items(garment, shared=shared))}
    keys = material_keys(garment) if shared else {sid: sid for sid in slots}
    used = 0

    def put(points, polygons, slot_list):
        nonlocal used
        vertices.append(points)
        faces.extend([[used+v for v in face] for face in polygons])
        materials.extend(slot_list)
        used += len(points)

    cloth = {}  # piece ID to its parts' frames, by part ID
    for piece in garment.pieces:
        if piece.state == 'off' or not items(piece):
            continue
        found = _frames(surface, piece.id, [item.position for item in items(piece)])
        if found is not None:
            for item, frame, valid in zip(items(piece), *found):
                if valid:
                    cloth[item.id] = frame
    turned = {}
    for piece in garment.pieces:
        for hole in piece.buttonholes:
            if hole.id in cloth:
                center, x, y, normal = cloth[hole.id]
                c, s = math.cos(hole.rotation), math.sin(hole.rotation)
                turned[hole.id] = np.stack((center, c*x+s*y, c*y-s*x, normal))

    shape, polygons, parts = _button_shape()
    for piece in garment.pieces:
        if piece.state == 'off':
            continue
        for button in piece.buttons:
            frame = cloth.get(button.id)
            if frame is None:
                continue
            if button.fastened and button.hole in turned:
                target = turned[button.hole]
                # A button must not jump between layers as the gap varies during playback.
                near = np.linalg.norm(frame[0]-target[0]) <= .03 * unit
                if fastened is not None:
                    near = fastened.setdefault(button.id, near)
                if near:
                    frame = target
            faces_to_draw, finishes = polygons, parts
            if button.id in thread_only:
                faces_to_draw = [face for face, part in zip(polygons, parts) if part == '.thread']
                finishes = ['.thread'] * len(faces_to_draw)
            put(frame[0] + frame[3]*(.0005 * unit) + button.diameter * shape @ frame[1:], faces_to_draw,
                [slots[keys[button.id]+part] for part in finishes])
        for hole in piece.buttonholes:
            paths = _buttonhole(hole, unit)
            flat = np.concatenate([p.reshape(-1, 2) for p in paths]) @ _rotation(hole.rotation).T + hole.position
            found = _frames(surface, piece.id, flat)
            if found is None:
                continue
            frames, valid = found
            start = 0
            for path, lift, radius, part in zip(paths, (.00025, .00025, .00008), (.00022, .00022, .0001), ('', '', '.slit')):
                rows = slice(start, start + path.shape[0]*path.shape[1])
                start = rows.stop
                own, on = frames[rows].reshape(*path.shape[:2], 4, 3), valid[rows].reshape(path.shape[:2]).all(axis=1)
                if on.any():
                    points, polygon = _tubes(own[on, :, 0]+own[on, :, 3]*(lift * unit), own[on, :, 3], radius * unit)
                    put(points, polygon, [slots[keys[hole.id]+part]] * len(polygon))
    return (np.concatenate(vertices) if vertices else np.empty((0, 3))), faces, materials


def transform_selected(garment, item_ids, matrix, pivot, offset, angle=0):
    """Move anchors in table space; parts that would leave cloth stay put."""
    done, images, omitted = set(), image_ids(garment), []
    for item_id in item_ids:
        if item_id in done:
            continue
        piece, item = find(garment, item_id)
        table = editing.to_table(piece, item.position)
        local = editing.to_local(piece, matrix @ (table-pivot) + pivot + offset)
        values = {'position': _vec(local)}
        if isinstance(item, Buttonhole):
            values['rotation'] = math.remainder(item.rotation+angle, math.pi)
        if on_cloth(piece, local):
            set_parts(garment, [item_id], **values)
        else:
            omitted.append(item_id)
        done.update((item_id, images.get(item_id)))
    return omitted


from .sizes import bind as _bind_sizes
_bind_sizes(globals(), geometry=('transform_selected', 'space_evenly', 'set_parts'),
            shared=('add', 'delete', 'duplicate', 'fasten', 'unfasten'))
