# SPDX-License-Identifier: Apache-2.0
"""Rigid mesh hardware anchored in each piece's flat frame."""
import copy
import math
import re
from dataclasses import replace

import numpy as np

from . import buttons, curves, document, drape, editing
from .editing import EditError, _vec


def find(garment, item_id):
    for piece in garment.pieces:
        for item in piece.hardware:
            if item.id == item_id:
                return piece, item
    raise EditError(f'Unknown hardware {item_id}')


def problems(piece, item):
    if not isinstance(item.mesh, str) or not re.fullmatch(r'mesh-[1-9][0-9]*', item.mesh):
        yield 'Choose a hardware mesh'
    if not isinstance(item.name, str):
        yield 'Hardware needs a name'
    position = item.position
    if (not isinstance(position, (tuple, list)) or len(position) != 2
            or any(not document._finite(v) for v in position)):
        yield 'Position must be a finite 2D point'
    elif not buttons.on_cloth(piece, position):
        yield 'Place hardware inside the piece and outside its holes'
    if not document._finite(item.rotation):
        yield 'Rotation must be finite'
    if (not isinstance(item.scale, (tuple, list)) or len(item.scale) != 3
            or any(not document._finite(v) or v == 0 for v in item.scale)):
        yield 'Scale must have three finite, nonzero values'
    if item.side not in ('front', 'back'):
        yield 'Choose the front or back of the cloth'
    if not document._finite(item.lift) or item.lift < 0:
        yield 'Lift must be finite and at least zero'
    if not document._finite(item.weight) or item.weight < 0:
        yield 'Weight must be finite and at least zero grams'


def _checked(piece, item, values):
    if values.keys() - {'name', 'mesh', 'position', 'rotation', 'scale', 'side', 'lift', 'weight'}:
        raise EditError('Unknown hardware field')
    value = replace(item, **values)
    errors = list(problems(piece, value))
    if errors:
        raise EditError('; '.join(errors))
    value.position, value.scale = _vec(value.position), tuple(value.scale)
    return value


def reflect(source, target):
    target.__dict__.update(replace(source, id=target.id, position=(-source.position[0], source.position[1]),
                                   rotation=math.remainder(-source.rotation, math.tau),
                                   scale=(-source.scale[0], *source.scale[1:])).__dict__)


def is_image(source, target):
    expected = copy.copy(target)
    reflect(source, expected)
    return (np.allclose(expected.position, target.position, atol=document.SYMMETRY_TOLERANCE, rtol=0)
            and abs(math.remainder(expected.rotation-target.rotation, math.tau)) < 1e-6
            and (expected.mesh, expected.scale, expected.side, expected.lift, expected.weight) ==
                (target.mesh, target.scale, target.side, target.lift, target.weight))


def mirror(garment, piece):
    link = editing.linked_partner(garment, piece)
    if link:
        ids = editing._partner_ids(link[0], piece)
        targets = {x.id: x for x in link[1].hardware}
        for item in piece.hardware:
            if ids.get(item.id) in targets:
                reflect(item, targets[ids[item.id]])


def symmetrize(garment, piece, ids):
    remaining = list(piece.hardware)
    while remaining:
        item = remaining.pop(0)
        if abs(item.position[0]) < 1e-9:
            item.position = (0.0, item.position[1])
            other = item
        else:
            image = np.array(item.position)*(-1, 1)
            other = next((x for x in remaining if np.linalg.norm(np.array(x.position)-image) < 1e-6), None)
            if other:
                remaining.remove(other)
            else:
                other = replace(item, id=garment.new_id('hardware'))
                piece.hardware.append(other)
            reflect(item, other)
        ids[item.id], ids[other.id] = other.id, item.id


def add(garment, piece_id, mesh, position, name='Hardware', **values):
    piece = garment.piece(piece_id)
    item = _checked(piece, document.Hardware('', name, mesh, position), values)
    item.id = garment.new_id('hardware')
    piece.hardware.append(item)
    if piece.symmetry is not None:
        if abs(item.position[0]) < 1e-9:
            item.position = (0.0, item.position[1])
            other = item
        else:
            other = replace(item, id=garment.new_id('hardware'))
            reflect(item, other)
            piece.hardware.append(other)
        piece.symmetry[item.id], piece.symmetry[other.id] = other.id, item.id
    link = editing.linked_partner(garment, piece)
    if link:
        other = replace(item, id=garment.new_id('hardware'))
        reflect(item, other)
        link[1].hardware.append(other)
        editing._match(link[0], piece, item.id, other.id)
    return item


def set_part(garment, item_id, **values):
    piece, item = find(garment, item_id)
    checked = _checked(piece, item, values)
    image_id = buttons.image_ids(garment).get(item_id)
    if image_id == item_id:
        checked.position = (0.0, checked.position[1])
    if image_id and image_id != item_id:
        other_piece, other = find(garment, image_id)
        image = copy.copy(other)
        reflect(checked, image)
        _checked(other_piece, image, {})
        other.__dict__.update(image.__dict__)
    item.__dict__.update(checked.__dict__)


def delete(garment, item_ids):
    wanted = set(item_ids)
    images = buttons.image_ids(garment)
    wanted |= {images[i] for i in list(wanted) if i in images}
    for piece in garment.pieces:
        piece.hardware[:] = [x for x in piece.hardware if x.id not in wanted]
        if piece.symmetry is not None:
            piece.symmetry = {a: b for a, b in piece.symmetry.items() if a not in wanted and b not in wanted}
    for pair in garment.pairs:
        if pair.shape:
            editing._forget_missing_matches(garment, pair)


def duplicate(garment, item_id, width=.01):
    piece, item = find(garment, item_id)
    if not document._finite(width) or width <= 0:
        raise EditError('Hardware width must be greater than zero')
    direction = np.array([math.cos(item.rotation), math.sin(item.rotation)])*np.sign(item.scale[0])
    origin = np.array(item.position)
    target = origin + direction*width
    extent = np.linalg.norm(np.ptp(list(piece.points.values()), axis=0))
    radii = np.unique(np.r_[width*np.array([.125, .25, .5, .75, 1, 1.25, 1.5, 2]),
                            np.geomspace(min(width, extent)/8, extent, 16)])
    angles = np.arange(64)*math.tau/64 + math.atan2(direction[1], direction[0])
    candidates = origin + (radii[:, None, None]*np.column_stack((np.cos(angles), np.sin(angles)))).reshape(-1, 2)
    candidates = candidates[np.argsort(np.linalg.norm(candidates-target, axis=1), kind='stable')]
    image_id = buttons.image_ids(garment).get(item_id)
    image_piece = find(garment, image_id)[0] if image_id else None
    for spacing in (width*.9, min(width*.1, extent*.025)):
        for position in candidates:
            if any(np.linalg.norm(position-x.position) < spacing for x in piece.hardware):
                continue
            if not buttons.on_cloth(piece, position):
                continue
            if image_piece is not None:
                image = position*(-1, 1)
                if not buttons.on_cloth(image_piece, image):
                    continue
                if image_piece is piece and np.linalg.norm(image-position) < spacing and abs(position[0]) > 1e-9:
                    continue
                if any(np.linalg.norm(image-x.position) < spacing for x in image_piece.hardware):
                    continue
            return add(garment, piece.id, item.mesh, _vec(position), item.name, rotation=item.rotation,
                       scale=item.scale, side=item.side, lift=item.lift, weight=item.weight)
    raise EditError('There is no room for another hardware part on this piece')


def copy_along(garment, item_id, count, start=None, end=None, path_id=None, offset=0.0):
    """Add count copies along a picked line or an edge/line's arc length."""
    piece, item = find(garment, item_id)
    if type(count) is not int or count < 1:
        raise EditError('Choose at least one hardware copy')
    if not document._finite(offset):
        raise EditError('Offset must be finite')
    if path_id:
        line = next((x for x in piece.lines if x.id == path_id), None)
        edges = line.edges if line else [e for e in piece.outline if e.id == path_id]
        if not edges:
            raise EditError('Choose an outline edge or internal line on the hardware’s piece')
        paths = [curves.evaluate(editing.edge_curve(piece, e), np.linspace(0, 1, 129)) for e in edges]
        path = np.concatenate([p[:-1] for p in paths]+[paths[-1][-1:]])
        closed = line is not None and line.closed
    else:
        try:
            path = np.asarray([start, end], float)
            if path.shape != (2, 2) or not np.isfinite(path).all():
                raise ValueError
        except (ValueError, TypeError):
            raise EditError('Pick two positions on the hardware’s piece') from None
        closed = False
    delta = np.diff(path, axis=0)
    length = np.linalg.norm(delta, axis=1)
    keep = length > 1e-20
    delta, length, points = delta[keep], length[keep], path[:-1][keep]
    if not len(length):
        raise EditError('Choose two different positions')
    distance = np.r_[0, np.cumsum(length)]
    if path_id and not closed:
        steps = (np.arange(count)+.5)*distance[-1]/count
    else:
        steps = np.linspace(0, distance[-1], count, endpoint=not closed)
    indices = np.minimum(np.searchsorted(distance, steps, side='right')-1, len(length)-1)
    tangent = delta[indices]/length[indices, None]
    positions = points[indices]+tangent*(steps-distance[indices])[:, None]
    positions += offset*np.column_stack((-tangent[:, 1], tangent[:, 0]))
    candidates = [_checked(piece, item, {'position': _vec(p)}) for p in positions]
    return [add(garment, piece.id, x.mesh, x.position, x.name, rotation=x.rotation,
                scale=x.scale, side=x.side, lift=x.lift, weight=x.weight) for x in candidates]


def frames(garment, surface, cache):
    """Rigid frames and triangle bindings; topology and anchor searches are cached."""
    pieces, own, rest, cloth = surface
    front_count = len(rest)
    back = getattr(surface, 'back', None)
    if back is not None and len(back[0]):
        own = np.concatenate((own, back[0]))
        rest = np.concatenate((rest, back[1]))
        cloth = np.concatenate((cloth, back[2]))
    else:
        back = None
    items = [(p, x) for p in garment.pieces if p.state != 'off' for x in p.hardware]
    stamp = (tuple(pieces), hash(own.tobytes()), hash(rest.tobytes()),
             tuple((p.id, x.id, x.position, x.side) for p, x in items))
    if cache.get('stamp') != stamp:
        found, bary = [], []
        for piece, item in items:
            indices = np.flatnonzero(own == pieces.index(piece.id)) if piece.id in pieces else np.array([], int)
            if not len(indices):
                found.append(-1); bary.append((0, 0, 0))
                continue
            if item.side == 'back' and back is not None:
                indices = indices[indices >= front_count]
            else:
                indices = indices[indices < front_count]
            if not len(indices):
                found.append(-1); bary.append((0, 0, 0))
                continue
            flat = rest[indices]
            hit, weights = drape._locate(flat.reshape(-1, 2), np.arange(flat.size//2).reshape(-1, 3), np.array([item.position]))
            found.append(indices[hit[0]] if hit[0] >= 0 else -1)
            bary.append(weights[0])
        cache.update(stamp=stamp, found=np.array(found, int), bary=np.array(bary).reshape(-1, 3))
    found, bary = cache['found'], cache['bary']
    if not len(items) or not len(cloth):
        return [], np.empty((0, 4, 3)), found, bary
    corners = cloth[found]
    centers = np.einsum('ni,nij->nj', bary, corners)
    normal = np.cross(corners[:, 1]-corners[:, 0], corners[:, 2]-corners[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
    delta = rest[found, 1:]-rest[found, :1]
    area = delta[:, 0, 0]*delta[:, 1, 1]-delta[:, 0, 1]*delta[:, 1, 0]
    normal *= np.where(area < 0, -1, 1)[:, None]
    grain = np.array([p.grain for p, _ in items])
    direction = np.column_stack((-np.sin(grain), np.cos(grain)))
    coefficients = np.linalg.solve(delta.transpose(0, 2, 1), direction[..., None])[..., 0]
    along = np.einsum('ni,nij->nj', coefficients, corners[:, 1:]-corners[:, :1])
    along /= np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-30)
    across = np.cross(along, normal)
    angles = np.array([x.rotation for _, x in items])-grain
    along = across*np.cos(angles)[:, None]+along*np.sin(angles)[:, None]
    up = np.cross(normal, along)
    side = np.array([-1 if x.side == 'back' else 1 for _, x in items])
    up *= side[:, None]; normal *= side[:, None]
    centers += normal*np.array([x.lift for _, x in items])[:, None]
    return items, np.stack((centers, along, up, normal), axis=1), found, bary


from .sizes import bind as _bind_sizes
_bind_sizes(globals(), geometry=('set_part',), shared=('add', 'delete', 'duplicate', 'copy_along'))
