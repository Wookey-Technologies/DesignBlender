# SPDX-License-Identifier: Apache-2.0
"""Named sizes with the selected geometry in the ordinary document fields.

Unchosen outline points interpolate changes by base arc length between chosen
points around the closed outline. One chosen point translates the whole edge
loop. Interior points and marks use an affine fit plus inverse-square weighted
residuals from the outline. This reproduces translation and scaling exactly.
Handles use the same local affine map at both sides of each corner, preserving
smooth tangents. Structural edits freeze the resulting changes at every point,
so splitting, cutting and joining cannot change an existing size's shape.
"""

import copy
from dataclasses import fields
from functools import wraps
import inspect

import numpy as np

from .document import DocumentError, Size, SizeGeometry, piece_edges


def _vec(value):
    return tuple(float(v) for v in value)


def _size(garment, name):
    for size in garment.sizes:
        if size.name == name:
            return size
    raise DocumentError(f'Size {name!r} does not exist')


def _anchors(piece):
    return [*piece.graphics, *piece.buttons, *piece.buttonholes, *piece.pins]


def _paths(garment):
    for seam in garment.seams:
        yield seam.id + ':a', seam, 'a'
        yield seam.id + ':b', seam, 'b'
    for collection in (garment.attachments, garment.stitches, garment.elastics, garment.trims):
        for item in collection:
            yield item.id, item, 'spans'


def capture(garment):
    """The geometry that must follow the current size, using global IDs."""
    return SizeGeometry(
        {i: tuple(p) for piece in garment.pieces for i, p in piece.points.items()},
        {e.id: (tuple(e.start_handle), tuple(e.end_handle)) for p in garment.pieces
         for e in piece_edges(p) if e.start_handle is not None},
        {a.id: tuple(a.position) for p in garment.pieces for a in _anchors(p)},
        {n.id: n.position for p in garment.pieces for n in p.notches},
        {key: copy.deepcopy(getattr(item, attr)) for key, item, attr in _paths(garment)})


def _put(garment, geometry):
    for piece in garment.pieces:
        piece.points = {i: geometry.points[i] for i in piece.points}
        for edge in piece_edges(piece):
            edge.start_handle, edge.end_handle = geometry.handles.get(edge.id, (None, None))
        for anchor in _anchors(piece):
            anchor.position = geometry.positions[anchor.id]
        for notch in piece.notches:
            notch.position = geometry.notches[notch.id]
    for key, item, attr in _paths(garment):
        setattr(item, attr, copy.deepcopy(geometry.spans[key]))


def _field(source, target, points):
    """Affine movement plus a local residual, exact at the source points."""
    source, target, points = (np.asarray(v, float) for v in (source, target, points))
    basis = np.column_stack((source, np.ones(len(source))))
    fit = np.linalg.lstsq(basis, target - source, rcond=None)[0]
    residual = target - source - basis @ fit
    result = np.empty_like(points)
    for start in range(0, len(points), 256):
        chunk = points[start:start + 256]
        d2 = ((chunk[:, None] - source[None]) ** 2).sum(axis=2)
        weights = 1 / np.maximum(d2, 1e-24)
        weights /= weights.sum(axis=1)[:, None]
        result[start:start + len(chunk)] = (chunk + np.column_stack((chunk, np.ones(len(chunk)))) @ fit
                                           + weights @ residual)
    return result


def _outline_changes(piece, changes):
    from . import curves, editing
    ids = [e.start for e in piece.outline]
    lengths = np.array([curves.length(editing.edge_curve(piece, e)) for e in piece.outline])
    at = np.r_[0., np.cumsum(lengths)]
    keys = [i for i, pid in enumerate(ids) if pid in changes]
    result = np.zeros((len(ids), 2))
    if len(keys) == 1:
        result[:] = changes[ids[keys[0]]]
    elif keys:
        for a, b in zip(keys, keys[1:] + [keys[0] + len(ids)]):
            indexes = np.arange(a, b + 1)
            distance = at[indexes % len(ids)] + (indexes // len(ids)) * at[-1]
            u = (distance - at[a]) / max(distance[-1] - at[a], 1e-30)
            start, end = np.array(changes[ids[a]]), np.array(changes[ids[b % len(ids)]])
            result[indexes % len(ids)] = start + u[:, None] * (end - start)
    return ids, result


def _geometry(garment, name):
    from . import editing
    base = garment.size_base
    if base is None:
        return capture(garment)
    if name == garment.base_size:
        return copy.deepcopy(base)
    change = _size(garment, name).changes
    geometry = copy.deepcopy(base)
    for current in garment.pieces:
        piece = copy.deepcopy(current)
        piece.points = {i: base.points[i] for i in piece.points}
        for e in piece_edges(piece):
            e.start_handle, e.end_handle = base.handles.get(e.id, (None, None))
        ids, delta = _outline_changes(piece, change.points)
        original = np.array([piece.points[i] for i in ids])
        moved = original + delta
        point_ids = list(piece.points)
        all_points = _field(original, moved, [piece.points[i] for i in point_ids])
        for i, pos in zip(point_ids, all_points):
            geometry.points[i] = _vec(np.add(base.points[i], change.points[i])) if i in change.points else _vec(pos)
        # The same map at a shared point keeps the two tangents collinear.
        matrices = {}
        for k, pid in enumerate(ids):
            near = [(k - 1) % len(ids), (k + 1) % len(ids)]
            a, b = original[near] - original[k], moved[near] - moved[k]
            matrices[pid] = np.eye(2) + np.linalg.lstsq(a, b - a, rcond=None)[0]
        for edge in piece_edges(piece):
            if edge.id not in base.handles:
                continue
            if edge.id in change.handles:
                geometry.handles[edge.id] = tuple(_vec(np.add(h, d)) for h, d in zip(base.handles[edge.id], change.handles[edge.id]))
            else:
                handles = []
                for pid, h in zip((edge.start, edge.end), base.handles[edge.id]):
                    if pid in matrices:
                        handles.append(_vec(np.array(h) @ matrices[pid]))
                    else:
                        origin = np.array(base.points[pid])
                        pair = _field(original, moved, [origin, origin + h])
                        handles.append(_vec(pair[1] - pair[0]))
                geometry.handles[edge.id] = tuple(handles)
        anchors = _anchors(piece)
        if anchors:
            positions = _field(original, moved, [base.positions[a.id] for a in anchors])
            for a, pos in zip(anchors, positions):
                geometry.positions[a.id] = (_vec(np.add(base.positions[a.id], change.positions[a.id]))
                                             if a.id in change.positions else _vec(pos))
    geometry.notches.update(change.notches)
    geometry.spans.update(copy.deepcopy(change.spans))
    return geometry


def at_size(garment, name):
    """Return an independent, ordinary garment for printing or any other tool.

    The source, selected size and drape are never changed. The returned garment
    has one size, so existing meshers and exporters need no size logic.
    """
    _size(garment, name)
    result = copy.deepcopy(garment)
    geometry = _geometry(garment, name)
    result.sizes = [Size(name)]
    result.base_size = result.current_size = name
    result.size_base = None
    _put(result, geometry)
    return result


def _commit(target, source):
    for f in fields(target):
        setattr(target, f.name, getattr(source, f.name))


def switch(garment, name):
    """Materialize another size. One document change is one undo step."""
    _size(garment, name)
    if name != garment.current_size:
        _put(garment, _geometry(garment, name))
        garment.current_size = name


def _name(garment, name, ignore=None):
    if not isinstance(name, str) or not name.strip() or len(name) > 80:
        raise DocumentError('Use a size name of 1 to 80 characters')
    if any(s.name == name and s.name != ignore for s in garment.sizes):
        raise DocumentError(f'Size {name!r} already exists')


def add(garment, name, source=None):
    """Add a base-sized size, or duplicate the named source size."""
    _name(garment, name)
    if source is not None:
        _size(garment, source)
    if garment.size_base is None:
        garment.size_base = capture(garment)
    changes = copy.deepcopy(_size(garment, source).changes) if source else SizeGeometry()
    garment.sizes.append(Size(name, changes))


def rename(garment, old, name):
    _name(garment, name, ignore=old)
    _size(garment, old).name = name
    if garment.base_size == old:
        garment.base_size = name
    if garment.current_size == old:
        garment.current_size = name


def reorder(garment, name, index):
    size = _size(garment, name)
    if not 0 <= index < len(garment.sizes):
        raise DocumentError('Choose a place in the size list')
    garment.sizes.remove(size)
    garment.sizes.insert(index, size)


def _difference(base, geometry):
    return SizeGeometry(
        {i: _vec(np.subtract(p, base.points[i])) for i, p in geometry.points.items()},
        {i: tuple(_vec(np.subtract(h, b)) for h, b in zip(pair, base.handles[i])) for i, pair in geometry.handles.items()},
        {i: _vec(np.subtract(p, base.positions[i])) for i, p in geometry.positions.items()},
        copy.deepcopy(geometry.notches), copy.deepcopy(geometry.spans))


def _pack(garment, views, base_name, current):
    # A merge can make a straight base edge curved in another size. Store both
    # as cubics, with exact straight handles where needed.
    curved = {e.id for view in views.values() for p in view.pieces
              for e in piece_edges(p) if e.start_handle is not None}
    for view in views.values():
        for piece in view.pieces:
            for edge in piece_edges(piece):
                if edge.id in curved and edge.start_handle is None:
                    handle = np.subtract(piece.points[edge.end], piece.points[edge.start]) / 3
                    edge.start_handle, edge.end_handle = _vec(handle), _vec(-handle)
    base = capture(views[base_name])
    result = views[current]
    result.sizes = [Size(name, SizeGeometry() if name == base_name else _difference(base, capture(view)))
                    for name, view in views.items()]
    result.base_size, result.current_size, result.size_base = base_name, current, base
    _commit(garment, result)


def set_base(garment, name):
    _size(garment, name)
    views = {s.name: at_size(garment, s.name) for s in garment.sizes}
    _pack(garment, views, name, garment.current_size)


def remove(garment, name):
    _size(garment, name)
    if len(garment.sizes) == 1:
        raise DocumentError('Keep at least one size')
    views = {s.name: at_size(garment, s.name) for s in garment.sizes if s.name != name}
    base = garment.base_size if garment.base_size != name else next(iter(views))
    current = garment.current_size if garment.current_size != name else base
    _pack(garment, views, base, current)
    if len(garment.sizes) == 1:
        garment.size_base = None
        garment.sizes[0].changes = SizeGeometry()


def _check_view(view, name):
    from . import document, shaping
    try:
        document.validate(view)
        for piece in view.pieces:
            shaping._check_piece_geometry(view, piece)
    except (ValueError, KeyError, np.linalg.LinAlgError) as error:
        raise DocumentError(f'Size {name!r}: {error}') from error


def validate(garment):
    names = [s.name for s in garment.sizes]
    if not names or len(set(names)) != len(names):
        raise DocumentError('Keep a nonempty list of unique size names')
    for name in names:
        if not name.strip() or len(name) > 80:
            raise DocumentError('Use a size name of 1 to 80 characters')
    if garment.base_size not in names or garment.current_size not in names:
        raise DocumentError('The base and current sizes must be in the size list')
    if garment.size_base is None:
        if len(names) != 1 or any(vars(s.changes)[f.name] for s in garment.sizes for f in fields(SizeGeometry)):
            raise DocumentError('Sizes need saved base geometry')
        return
    actual = capture(garment)
    base = garment.size_base
    for attr in ('points', 'handles', 'positions', 'notches', 'spans'):
        if set(getattr(base, attr)) != set(getattr(actual, attr)):
            raise DocumentError(f'Size base {attr} do not match the pattern structure')
    for size in garment.sizes:
        for attr in ('points', 'handles', 'positions', 'notches', 'spans'):
            if not set(getattr(size.changes, attr)) <= set(getattr(base, attr)):
                raise DocumentError(f'Size {size.name!r}: unknown {attr}')
        if size.name == garment.base_size and any(vars(size.changes).values()):
            raise DocumentError('The base size cannot have changes')
        _check_view(at_size(garment, size.name), size.name)
    expected = _geometry(garment, garment.current_size)
    for attr in ('points', 'handles', 'positions', 'notches', 'spans'):
        a, b = getattr(actual, attr), getattr(expected, attr)
        if attr == 'spans':
            equal = a == b
        else:
            equal = a.keys() == b.keys() and all(np.allclose(a[i], b[i], rtol=0, atol=1e-10) for i in a)
        if not equal:
            raise DocumentError(f'Size {garment.current_size!r}: {attr} are out of date')


def _record(garment, before, edited):
    """Record explicit geometry edits, retaining sparse keys elsewhere."""
    base = garment.size_base
    after = capture(edited)
    if any(set(getattr(before, a)) != set(getattr(after, a)) for a in ('points', 'handles', 'positions', 'notches', 'spans')):
        raise DocumentError('This edit changes structure; use a shared size edit')
    if garment.current_size == garment.base_size:
        for attr in ('points', 'handles', 'positions'):
            old, new, dest = getattr(before, attr), getattr(after, attr), getattr(base, attr)
            for key in old:
                if not np.allclose(old[key], new[key], rtol=0, atol=1e-12):
                    dest[key] = new[key]
    else:
        change = _size(garment, garment.current_size).changes
        for attr in ('points', 'handles', 'positions'):
            old, new = getattr(before, attr), getattr(after, attr)
            for key in old:
                if not np.allclose(old[key], new[key], rtol=0, atol=1e-12):
                    difference = np.subtract(new[key], getattr(base, attr)[key])
                    getattr(change, attr)[key] = tuple(_vec(v) for v in difference) if attr == 'handles' else _vec(difference)
    _put(garment, _geometry(garment, garment.current_size))


def _mapped_arguments(function, args, kwargs, source, target):
    """Free marks drawn inside a piece follow that piece in the other sizes."""
    from . import editing
    bound = inspect.signature(function).bind(target, *args, **kwargs)
    values = bound.arguments
    pid = values.get('piece_id')
    if pid is None:
        return bound.args[1:], bound.kwargs
    a, b = source.piece(pid), target.piece(pid)
    ids = list(a.points)
    def local(points):
        return _field([a.points[i] for i in ids], [b.points[i] for i in ids], np.atleast_2d(points))
    def table(points):
        return editing.to_table(b, local(editing.to_local(a, points)))
    if 'places' in values:
        values['places'] = [p if isinstance(p, str) or isinstance(p[0], str) else _vec(table([p])[0]) for p in values['places']]
    if 'table_curves' in values:
        values['table_curves'] = [table(c) for c in values['table_curves']]
    for key in ('corner', 'opposite'):
        if key in values:
            values[key] = _vec(table([values[key]])[0])
    for key in ('center', 'position'):
        if key in values and np.asarray(values[key]).shape == (2,):
            values[key] = _vec(local([values[key]])[0])
    return bound.args[1:], bound.kwargs


def _structure(garment):
    return ([
        (p.id, set(p.points), [(e.id, e.start, e.end) for e in piece_edges(p)],
         [(line.id, line.closed, line.hole) for line in p.lines],
         [(n.id, n.edge) for n in p.notches], [a.id for a in _anchors(p)], p.symmetry)
        for p in garment.pieces],
        [(pair.id, pair.a, pair.b, pair.match) for pair in garment.pairs],
        [key for key, _, _ in _paths(garment)])


def edit(function=None, *, shared=False):
    """Make an existing core edit atomic across sizes, with normal return values."""
    if function is None:
        return lambda fn: edit(fn, shared=shared)
    @wraps(function)
    def wrapped(garment, *args, **kwargs):
        if garment.size_base is None:
            return function(garment, *args, **kwargs)
        from .editing import EditError
        try:
            if shared:
                source = at_size(garment, garment.current_size)
                views, result = {}, None
                for size in garment.sizes:
                    view = at_size(garment, size.name)
                    own_args, own_kwargs = _mapped_arguments(function, args, kwargs, source, view)
                    try:
                        value = function(view, *own_args, **own_kwargs)
                        _check_view(view, size.name)
                    except (ValueError, KeyError, np.linalg.LinAlgError) as error:
                        raise DocumentError(f'Size {size.name!r}: {error}') from error
                    if size.name == garment.current_size:
                        result = value
                    views[size.name] = view
                structure = _structure(views[garment.current_size])
                for name, view in views.items():
                    if _structure(view) != structure:
                        raise DocumentError(f'Size {name!r}: the edit would give sizes different structure')
                _pack(garment, views, garment.base_size, garment.current_size)
                return result
            work = copy.deepcopy(garment)
            view = at_size(garment, garment.current_size)
            before = capture(view)
            result = function(view, *args, **kwargs)
            view.sizes, view.size_base = work.sizes, work.size_base
            view.base_size, view.current_size = work.base_size, work.current_size
            _commit(work, view)
            _record(work, before, view)
            validate(work)
            _commit(garment, work)
            return result
        except (DocumentError, np.linalg.LinAlgError) as error:
            raise EditError(str(error)) from error
    return wrapped


def bind(namespace, *, geometry=(), shared=()):
    """Register the public edit boundaries in a core module."""
    for name in geometry:
        namespace[name] = edit(namespace[name])
    for name in shared:
        namespace[name] = edit(namespace[name], shared=True)


def set_changes(garment, point_ids, x, y, *, each_step=False, name=None):
    """Set absolute changes from base, or a change per ordered size step."""
    from . import editing
    delta = np.array([x, y], float)
    if not np.isfinite(delta).all():
        raise DocumentError('Use finite X and Y changes')
    point_ids = list(point_ids)
    if not point_ids:
        raise DocumentError('Select points to change')
    work = copy.deepcopy(garment)
    names = [s.name for s in work.sizes]
    target = name or work.current_size
    _size(work, target)
    if not each_step and target == work.base_size:
        raise DocumentError('Choose another size to set changes from the base')
    for i, size in enumerate(work.sizes):
        if size.name == work.base_size or (not each_step and size.name != target):
            continue
        view = at_size(work, size.name)
        before = capture(view)
        base = at_size(work, work.base_size)
        step = i - names.index(work.base_size) if each_step else 1
        for pid in point_ids:
            piece = editing._find_point(base, pid)
            editing.set_point_position(view, pid, np.add(piece.points[pid], delta * step))
        actual = capture(view)
        chosen = set(point_ids)
        for piece in view.pieces:
            own = chosen & piece.points.keys()
            if piece.symmetry:
                chosen.update(piece.symmetry[p] for p in own)
            link = editing.linked_partner(view, piece)
            if link:
                ids = editing._partner_ids(link[0], piece)
                chosen.update(ids[p] for p in own)
        for pid in actual.points:
            if pid in chosen or not np.allclose(actual.points[pid], before.points[pid], atol=1e-12, rtol=0):
                size.changes.points[pid] = _vec(np.subtract(actual.points[pid], work.size_base.points[pid]))
    _put(work, _geometry(work, work.current_size))
    validate(work)
    _commit(garment, work)


def copy_changes(garment, source, targets, *, mirror_x=False, mirror_y=False):
    _size(garment, garment.current_size)
    if garment.current_size == garment.base_size:
        raise DocumentError('Choose another size to copy changes')
    base = garment.size_base.points[source]
    point = capture(garment).points[source]
    delta = np.subtract(point, base) * (-1 if mirror_x else 1, -1 if mirror_y else 1)
    set_changes(garment, targets, *delta)


def from_percent(garment, percentages):
    """Fill named sizes with uniform scaling about each piece's own origin."""
    work = copy.deepcopy(garment)
    if work.size_base is None:
        work.size_base = capture(work)
    base = work.size_base
    for name, percent in percentages.items():
        factor = float(percent) / 100
        if not np.isfinite(factor) or factor <= 0:
            raise DocumentError('Use a positive percent')
        if name == work.base_size:
            if factor != 1:
                raise DocumentError('The base size stays at 100 percent')
            continue
        if name not in [s.name for s in work.sizes]:
            add(work, name)
        change = _size(work, name).changes
        change.points = {i: _vec(np.multiply(p, factor - 1)) for i, p in base.points.items()}
        change.handles = {i: tuple(_vec(np.multiply(h, factor - 1)) for h in hs) for i, hs in base.handles.items()}
        change.positions = {i: _vec(np.multiply(p, factor - 1)) for i, p in base.positions.items()}
    _put(work, _geometry(work, work.current_size))
    validate(work)
    _commit(garment, work)


def seam_differences(garment, tolerance=.001):
    """(size name, seam ID, side B minus side A in meters), for enabled seams."""
    from . import sewing
    result = []
    for size in garment.sizes:
        view = at_size(garment, size.name)
        for seam in view.seams:
            difference = sewing.side_length(view, seam.b) - sewing.side_length(view, seam.a)
            if seam.enabled and abs(difference) > tolerance:
                result.append((size.name, seam.id, difference))
    return result


def change_length(garment, spans, change, *, each_step=False, name=None):
    """Change a chain's total length, uniformly scaling its points about its start.

    Shared end points move with the chain. This may change neighboring edges.
    Validation checks all sizes before committing.
    """
    from . import editing, sewing
    if not spans or any(s.start != 0 or s.end != 1 for s in spans):
        raise DocumentError('Choose whole edges in their forward order')
    work = copy.deepcopy(garment)
    selected = name or work.current_size
    _size(work, selected)
    if not each_step and selected == work.base_size:
        raise DocumentError('Choose another size to set changes from the base')
    names = [s.name for s in work.sizes]
    for i, size in enumerate(work.sizes):
        if size.name == work.base_size or (not each_step and size.name != selected):
            continue
        view = at_size(work, size.name)
        base = at_size(work, work.base_size)
        owners = view.edge_owners()
        edges = [owners[s.edge][1] for s in spans]
        piece = owners[spans[0].edge][0]
        if any(owners[s.edge][0] is not piece for s in spans) or any(a.end != b.start for a, b in zip(edges, edges[1:])):
            raise DocumentError('Choose a connected chain on one piece')
        old = sewing.side_length(view, spans)
        step = i - names.index(work.base_size) if each_step else 1
        target = sewing.side_length(base, spans) + float(change) * step
        if target <= editing.MIN_LENGTH:
            raise DocumentError(f'Size {size.name!r}: the chain would have no length')
        pivot = editing.to_table(piece, piece.points[edges[0].start])
        ids = list(dict.fromkeys(p for e in edges for p in (e.start, e.end)))
        editing.transform_points(view, ids, matrix=np.eye(2) * target / old, pivot=pivot)
        geometry = capture(view)
        _size(work, size.name).changes = _difference(work.size_base, geometry)
    _put(work, _geometry(work, work.current_size))
    validate(work)
    _commit(garment, work)


def even_seam(garment, name, seam_id):
    """Keep side A and resize side B's piece to the same length in this size."""
    from . import editing, sewing
    work = copy.deepcopy(garment)
    if work.size_base is None:
        work.size_base = capture(work)
    switch(work, name)
    view = at_size(work, name)
    seam = next(s for s in view.seams if s.id == seam_id)
    owners = view.edge_owners()
    pieces = {owners[s.edge][0].id for s in seam.b}
    if len(pieces) != 1 or pieces & {owners[s.edge][0].id for s in seam.a}:
        raise DocumentError('Evening needs side B on a separate piece')
    piece = view.piece(next(iter(pieces)))
    link = editing.linked_partner(view, piece)
    if link and link[1].id in {owners[s.edge][0].id for s in seam.a}:
        raise DocumentError(f'Size {name!r}: linked sides must keep the same scale')
    ratio = sewing.side_length(view, seam.a) / sewing.side_length(view, seam.b)
    pivot = editing.to_table(piece, (0, 0) if piece.symmetry else
                             piece.points[owners[seam.b[0].edge][1].start])
    editing.transform_points(view, list(piece.points), matrix=np.eye(2) * ratio, pivot=pivot)
    if abs(sewing.side_length(view, seam.a) - sewing.side_length(view, seam.b)) > 1e-6:
        raise DocumentError(f'Size {name!r}: this seam cannot be evened with one piece scale')
    if name == work.base_size:
        before = capture(at_size(work, name))
        _record(work, before, view)
    else:
        _size(work, name).changes = _difference(work.size_base, capture(view))
        _put(work, _geometry(work, name))
    switch(work, garment.current_size)
    validate(work)
    _commit(garment, work)


def merge(target, source, replace_default_fabric, merge_one):
    """Union names in order, retaining the target base and current choice.

    An empty target adopts the source list. A missing name uses the respective
    base size. Each single-size merge carries all ID references as usual.
    """
    empty = not target.pieces
    names = [s.name for s in (source.sizes if empty else target.sizes)]
    names += [s.name for s in source.sizes if s.name not in names]
    base = source.base_size if empty else target.base_size
    current = source.current_size if empty else target.current_size
    target_names, source_names = {s.name for s in target.sizes}, {s.name for s in source.sizes}
    views, result = {}, None
    for name in names:
        view = at_size(target, name if name in target_names else target.base_size)
        addition = at_size(source, name if name in source_names else source.base_size)
        value = merge_one(view, addition, replace_default_fabric)
        _check_view(view, name)
        views[name] = view
        if name == current:
            result = value
    _pack(target, views, base, current)
    validate(target)
    return result
