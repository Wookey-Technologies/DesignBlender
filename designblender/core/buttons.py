# SPDX-License-Identifier: Apache-2.0
"""Buttons and stitched buttonholes in each piece's flat frame."""
import copy
import math
from dataclasses import replace

import numpy as np

from . import editing, graphics
from .document import Button, Buttonhole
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
    try:
        validate(work)
    except DocumentError as error:
        raise EditError(str(error)) from error
    _set(garment, item_ids, values)


def reconcile(garment):
    """Drop parts outside cloth and release references to missing or off pieces."""
    removed = set()
    for piece in garment.pieces:
        for name in ('buttons', 'buttonholes'):
            collection = getattr(piece, name)
            removed.update(item.id for item in collection if not on_cloth(piece, item.position))
    images = image_ids(garment)
    removed |= {images[i] for i in list(removed) if i in images}
    for piece in garment.pieces:
        piece.buttons[:] = [b for b in piece.buttons if b.id not in removed]
        piece.buttonholes[:] = [h for h in piece.buttonholes if h.id not in removed]
        if piece.symmetry is not None:
            piece.symmetry = {a: b for a, b in piece.symmetry.items() if a not in removed and b not in removed}
    for pair in garment.pairs:
        if pair.shape:
            editing._forget_missing_matches(garment, pair)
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
    for item in items(piece):
        item.position = _vec((np.array(item.position) - origin) @ _rotation(angle))
        if isinstance(item, Buttonhole):
            item.rotation = math.remainder(item.rotation - angle, math.pi)


def transform(piece, matrix, pivot=(0, 0), offset=(0, 0), *, side=None):
    for item in items(piece):
        own, center, shift = matrix, pivot, offset
        if side is not None and item.position[0] * side < 0:
            flip = np.diag([-1.0, 1.0])
            own, center, shift = flip @ matrix @ flip, flip @ pivot, flip @ offset
        pos = own @ (np.array(item.position) - center) + center + shift
        if side is not None and abs(item.position[0]) < 1e-12:
            pos[0] = 0
        item.position = _vec(pos)
        if isinstance(item, Buttonhole):
            axis = own @ np.array([math.cos(item.rotation), math.sin(item.rotation)])
            item.rotation = math.atan2(axis[1], axis[0])


def split(source, target):
    """An anchor goes to one cut half; a point on the cut is removed."""
    for name in ('buttons', 'buttonholes'):
        originals = getattr(source, name)
        setattr(target, name, [x for x in originals if on_cloth(target, x.position)
                               and not on_cloth(source, x.position)])
        setattr(source, name, [x for x in originals if on_cloth(source, x.position)])


def symmetrize(garment, piece, ids):
    """Match existing parts across the axis, making missing images when needed."""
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


def material_items(garment):
    """(key, color, name) of each material; parts of one color share theirs."""
    keys, result = material_keys(garment), []
    for piece in garment.pieces:
        for item in items(piece):
            if keys[item.id] != item.id:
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
    if (found < 0).any():
        return None
    corners = solid[found]
    centers = (corners * weights[..., None]).sum(axis=1)
    normal = np.cross(corners[:, 1]-corners[:, 0], corners[:, 2]-corners[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
    delta = flat[found, 1:]-flat[found, :1]
    axis = np.tile([math.cos(angle), math.sin(angle)], (len(found), 1))
    coefficients = np.linalg.solve(delta.transpose(0, 2, 1), axis[..., None])[..., 0]
    along = (coefficients[..., None] * (corners[:, 1:]-corners[:, :1])).sum(axis=1)
    along /= np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-30)
    return centers, along, np.cross(normal, along), normal


def hardware(garment, surface):
    """Disks, dimples, thread and surface slits, in world meters."""
    vertices, faces, materials = [], [], []
    slots = {sid: i for i, (sid, _, _) in enumerate(material_items(garment))}
    keys = material_keys(garment)
    holes = {h.id: (p, h) for p in garment.pieces if p.state != 'off' for h in p.buttonholes}

    def face(indices, material):
        faces.append(indices)
        materials.append(material)

    def tube(points, normals, radius, material):
        tangent = np.gradient(points, axis=0)
        side = np.cross(tangent, normals)
        side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-30)
        angles = np.arange(6)*math.tau/6
        ring = points[:, None] + radius*(side[:, None]*np.cos(angles)[None, :, None]
                                        + normals[:, None]*np.sin(angles)[None, :, None])
        base = len(vertices)
        vertices.extend(ring.reshape(-1, 3))
        for i in range(len(points)-1):
            for k in range(6):
                face([base+6*i+k, base+6*i+(k+1)%6, base+6*(i+1)+(k+1)%6, base+6*(i+1)+k], material)
        face([base+k for k in reversed(range(6))], material)
        face([base+6*(len(points)-1)+k for k in range(6)], material)

    for piece in garment.pieces:
        if piece.state == 'off':
            continue
        for button in piece.buttons:
            frame = _frames(surface, piece.id, [button.position])
            if frame is None:
                continue
            if button.fastened and button.hole in holes:
                hp, hole = holes[button.hole]
                target = _frames(surface, hp.id, [hole.position], hole.rotation)
                if target is not None and np.linalg.norm(frame[0]-target[0]) <= .03:
                    frame = target
            center, x, y, normal = (a[0] for a in frame)
            center = center + normal*.0005
            diameter, count, rings = button.diameter, 96, 20
            angles = np.arange(count)*math.tau/count
            unit = np.column_stack((np.cos(angles), np.sin(angles)))
            wells = np.array([(-1, -1), (1, -1), (-1, 1), (1, 1)])*diameter*.135
            radius = diameter*.065
            xy = np.concatenate([unit*(diameter*.5*r/rings) for r in range(1, rings+1)])
            distance = np.linalg.norm(xy[:, None]-wells, axis=2).min(axis=1)
            height = np.full(len(xy), diameter*.115)
            height -= diameter*.055*np.maximum(0, 1-(distance/radius)**2)**2
            r = np.linalg.norm(xy, axis=1)/(diameter*.5)
            height += diameter*.045*np.maximum(0, 1-((r-.91)/.09)**2)
            base = len(vertices)
            vertices.append(center+normal*diameter*.115)
            vertices.extend(center+xy[:, :1]*x+xy[:, 1:]*y+height[:, None]*normal)
            for k in range(count):
                face([base, base+1+k, base+1+(k+1)%count], slots[keys[button.id]])
            for ring in range(rings-1):
                for k in range(count):
                    indices = [ring*count+k, ring*count+(k+1)%count,
                               (ring+1)*count+(k+1)%count, (ring+1)*count+k]
                    mid = xy[indices].mean(axis=0)
                    dark = np.linalg.norm(mid-wells, axis=1).min() < radius*.75
                    face([base+1+i for i in indices], slots[keys[button.id]+('.holes' if dark else '')])
            bottom = len(vertices)
            vertices.extend(center+(unit*diameter*.5) @ np.stack((x, y)))
            for k in range(count):
                top = base+1+(rings-1)*count
                face([top+k, bottom+k, bottom+(k+1)%count, top+(k+1)%count], slots[keys[button.id]])
            face([bottom+k for k in reversed(range(count))], slots[keys[button.id]])
            for a, b in ((0, 3), (1, 2)):
                xy_thread = np.linspace(wells[a], wells[b], 8)
                points = center+xy_thread[:, :1]*x+xy_thread[:, 1:]*y+normal*diameter*.135
                tube(points, np.tile(normal, (len(points), 1)), min(.00022, diameter*.018), slots[keys[button.id]+'.thread'])
        for hole in piece.buttonholes:
            # A rounded stitched border and short bars sit just above the cloth.
            width = min(.0012, hole.length/4)
            half = hole.length/2-width
            angle = np.linspace(-math.pi/2, math.pi/2, 17)
            loop = np.concatenate((np.column_stack((half+width*np.cos(angle), width*np.sin(angle))),
                                   np.column_stack((-half-width*np.cos(angle), -width*np.sin(angle)))))
            loop = np.concatenate((loop, loop[:1]))
            paths = [loop]
            for x0 in np.arange(-half, half+.00001, .0012):
                paths += [np.array([[x0, side*width*.65], [x0, side*(width+.0007)]]) for side in (-1, 1)]
            for path in paths:
                path = np.concatenate([np.linspace(a, b, max(2, int(np.ceil(np.linalg.norm(b-a)/.001))+1))[:-1]
                                       for a, b in zip(path[:-1], path[1:])] + [path[-1:]])
                flat = path @ _rotation(hole.rotation).T + hole.position
                frame = _frames(surface, piece.id, flat, hole.rotation)
                if frame is not None:
                    tube(frame[0]+frame[3]*.00025, frame[3], .00022, slots[keys[hole.id]])
            frame = _frames(surface, piece.id, np.linspace(*slit(hole), max(2, int(hole.length/.001)+1)), hole.rotation)
            if frame is not None:
                tube(frame[0]+frame[3]*.00008, frame[3], .0001, slots[keys[hole.id]+'.slit'])
    return np.array(vertices).reshape(-1, 3), faces, materials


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
