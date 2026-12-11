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
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import fields, replace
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
    return [*piece.graphics, *piece.buttons, *piece.buttonholes, *piece.pins, *piece.hardware,
            *piece.tack_points]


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


# Entries contain snapshots, never references to a mutable document.
_geometry_cache = {}
_piece_geometry_cache = {}
_piece_checks = {}
_preview = ContextVar('size_preview', default=False)


@contextmanager
def preview():
    """Defer size recording and checking until a mouse tool commits its edit."""
    token = _preview.set(True)
    try:
        yield
    finally:
        _preview.reset(token)


def _remember(cache, key, value):
    if len(cache) >= 256:
        cache.pop(next(iter(cache)))
    cache[key] = value
    return value


def _geometry(garment, name):
    if garment.size_base is None:
        return capture(garment)
    key = repr((garment.size_base, _size(garment, name),
                [(p.id, tuple(p.points), [(e.id, e.start, e.end) for e in piece_edges(p)],
                  [e.id for e in p.outline], [a.id for a in _anchors(p)]) for p in garment.pieces]))
    if key not in _geometry_cache:
        _remember(_geometry_cache, key, _make_geometry(garment, name))
    return _geometry_cache[key]


def _copy_geometry(base):
    return replace(base, points={i: tuple(p) for i, p in base.points.items()},
                   handles={i: tuple(tuple(h) for h in pair) for i, pair in base.handles.items()},
                   positions={i: tuple(p) for i, p in base.positions.items()},
                   notches=dict(base.notches), spans=copy.deepcopy(base.spans))


def _make_geometry(garment, name):
    base = garment.size_base
    if base is None:
        return capture(garment)
    if name == garment.base_size:
        return _copy_geometry(base)
    change = _size(garment, name).changes
    geometry = _copy_geometry(base)
    for current in garment.pieces:
        edges, anchors = list(piece_edges(current)), _anchors(current)
        keys = (list(current.points), [e.id for e in edges if e.id in base.handles], [a.id for a in anchors])
        parts = tuple({i: getattr(base, attr)[i] for i in ids}
                      for attr, ids in zip(('points', 'handles', 'positions'), keys))
        changes = tuple({i: getattr(change, attr)[i] for i in ids if i in getattr(change, attr)}
                        for attr, ids in zip(('points', 'handles', 'positions'), keys))
        key = repr((parts, changes, [(e.id, e.start, e.end) for e in edges],
                    [e.id for e in current.outline]))
        if key in _piece_geometry_cache:
            saved = _piece_geometry_cache.pop(key)
            _piece_geometry_cache[key] = saved
            for attr, values in zip(('points', 'handles', 'positions'), saved):
                getattr(geometry, attr).update(values)
            continue
        piece = copy.copy(current)
        piece.outline = [copy.copy(e) for e in current.outline]
        piece.lines = [replace(line, edges=[copy.copy(e) for e in line.edges]) for line in current.lines]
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
        _remember(_piece_geometry_cache, key,
                  tuple({i: getattr(geometry, attr)[i] for i in ids}
                        for attr, ids in zip(('points', 'handles', 'positions'), keys)))
    geometry.notches.update(change.notches)
    geometry.spans.update(copy.deepcopy(change.spans))
    return geometry


def _view(garment, name):
    """A read-only view: copy geometry containers, share fabrics and settings."""
    result = replace(garment, sizes=[Size(name)], size_base=None,
                     base_size=name, current_size=name)
    result.pieces = []
    for piece in garment.pieces:
        result.pieces.append(replace(piece, points=dict(piece.points), steam=copy.deepcopy(piece.steam),
            outline=[copy.copy(e) for e in piece.outline],
            lines=[replace(line, edges=[copy.copy(e) for e in line.edges]) for line in piece.lines],
            graphics=[copy.copy(a) for a in piece.graphics], buttons=[copy.copy(a) for a in piece.buttons],
            buttonholes=[copy.copy(a) for a in piece.buttonholes], pins=[copy.copy(a) for a in piece.pins],
            hardware=[copy.copy(a) for a in piece.hardware], tack_points=[copy.copy(a) for a in piece.tack_points],
            notches=[copy.copy(n) for n in piece.notches]))
    for attr in ('seams', 'attachments', 'stitches', 'elastics', 'trims'):
        setattr(result, attr, [copy.copy(item) for item in getattr(garment, attr)])
    _put(result, _geometry(garment, name))
    return result


def at_size(garment, name):
    """Return an independent, ordinary garment for printing or any other tool.

    The source, selected size and drape are never changed. The returned garment
    has one size, so existing meshers and exporters need no size logic.
    """
    _size(garment, name)
    result = copy.deepcopy(replace(garment, sizes=[Size(name)], size_base=None))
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
    if any(s.name.strip().casefold() == name.strip().casefold() and s.name != ignore for s in garment.sizes):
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
    # Steam is shared in the base frame, including after a cut or join.
    if base_name != garment.base_size and garment.pieces:
        from . import steam
        old = at_size(garment, garment.base_size)
        for piece in views[base_name].pieces:
            if piece.id in {p.id for p in old.pieces}:
                steam.rebase(piece, old.piece(piece.id))
    fields = {p.id: p.steam for p in views[base_name].pieces}
    for view in views.values():
        for piece in view.pieces:
            piece.steam = copy.deepcopy(fields[piece.id])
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


def _check_view(view, name, *, geometry=True):
    from . import document, shaping
    try:
        document.validate(view)
        if geometry:
            for piece in view.pieces:
                key = (piece.particle_distance or view.particle_distance,
                       repr((piece.points, piece.outline, piece.lines)))
                if key not in _piece_checks:
                    shaping._check_piece_geometry(view, piece)
                    _remember(_piece_checks, key, True)
                else:
                    _piece_checks[key] = _piece_checks.pop(key)
    except (ValueError, KeyError, np.linalg.LinAlgError) as error:
        raise DocumentError(f'Size {name!r}: {error}') from error


def validate(garment, *, check_geometry=True):
    names = [s.name for s in garment.sizes]
    if not names or len({n.strip().casefold() for n in names}) != len(names):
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
        _check_view(_view(garment, size.name), size.name, geometry=check_geometry)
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
        raise DocumentError('This move would remove a part in one size. Move its buttons, pins or tacks farther inside the cloth first')
    if garment.current_size == garment.base_size:
        for attr in ('points', 'handles', 'positions', 'notches', 'spans'):
            old, new, dest = getattr(before, attr), getattr(after, attr), getattr(base, attr)
            for key in old:
                if old[key] != new[key]:
                    dest[key] = new[key]
    else:
        change = _size(garment, garment.current_size).changes
        for attr in ('points', 'handles', 'positions', 'notches', 'spans'):
            old, new = getattr(before, attr), getattr(after, attr)
            for key in old:
                if old[key] != new[key]:
                    if attr in ('notches', 'spans'):
                        getattr(change, attr)[key] = copy.deepcopy(new[key])
                    else:
                        difference = np.subtract(new[key], getattr(base, attr)[key])
                        getattr(change, attr)[key] = tuple(_vec(v) for v in difference) if attr == 'handles' else _vec(difference)
    _put(garment, _geometry(garment, garment.current_size))


def _mapped_arguments(function, args, kwargs, source, target):
    """Free marks drawn inside a piece follow that piece in the other sizes."""
    from . import editing
    bound = inspect.signature(function).bind(target, *args, **kwargs)
    values = bound.arguments
    pid = values.get('piece_id')
    if pid is None and 'item_id' in values:
        pid = next((p.id for p in source.pieces if any(a.id == values['item_id'] for a in _anchors(p))), None)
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
    for key in ('center', 'position', 'start', 'end'):
        if key in values and np.asarray(values[key]).shape == (2,):
            values[key] = _vec(local([values[key]])[0])
    if values.get('other_piece_id') is not None:  # a tack's second end can be on another piece
        a, b = source.piece(values['other_piece_id']), target.piece(values['other_piece_id'])
        ids = list(a.points)
        values['other_position'] = _vec(local([values['other_position']])[0])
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
    def call(garment, *args, **kwargs):
        from . import colorways
        result = function(garment, *args, **kwargs)
        colorways.sync(garment)
        return result
    @wraps(function)
    def wrapped(garment, *args, **kwargs):
        if garment.size_base is None or _preview.get():
            return call(garment, *args, **kwargs)
        from .editing import EditError
        try:
            if shared:
                source = at_size(garment, garment.current_size)
                views, result = {}, None
                for size in garment.sizes:
                    view = at_size(garment, size.name)
                    own_args, own_kwargs = _mapped_arguments(function, args, kwargs, source, view)
                    try:
                        value = call(view, *own_args, **own_kwargs)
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
            view = at_size(garment, garment.current_size)
            before = capture(view)
            result = call(view, *args, **kwargs)
            if before.handles.keys() != capture(view).handles.keys():
                # Bending a straight edge adds a shared cubic representation,
                # but only the selected size receives the bend.
                views = {s.name: at_size(garment, s.name) for s in garment.sizes}
                views[garment.current_size] = view
                for name, own in views.items():
                    _check_view(own, name)
                _pack(garment, views, garment.base_size, garment.current_size)
                return result
            if garment.current_size != garment.base_size:
                for piece in view.pieces:
                    piece.steam = copy.deepcopy(garment.piece(piece.id).steam)
            view.sizes, view.size_base = copy.deepcopy((garment.sizes, garment.size_base))
            view.base_size, view.current_size = garment.base_size, garment.current_size
            _record(view, before, view)
            validate(view)
            _commit(garment, view)
            return result
        except (DocumentError, np.linalg.LinAlgError) as error:
            raise EditError(str(error)) from error
    wrapped.size_edit = 'shared' if shared else 'geometry'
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
        view = _view(garment, size.name)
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
    if len({name.strip().casefold() for name in names}) != len(names):
        raise DocumentError('Size names in the two garments differ only in spaces or case; rename them before merging')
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
