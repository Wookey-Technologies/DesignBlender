# SPDX-License-Identifier: Apache-2.0
"""Independent cloth pins in each piece's flat frame."""

import copy
import math
from dataclasses import replace

import numpy as np

from . import buttons, cloth_lines, cloth_scale, curves, lines, polylines, sizes
from .document import DocumentError, Pin, PinArea, piece_edges, validate
from .editing import EditError, _vec


def path_edges(piece, path):
    """An edge stays on its own. A line includes all its current segments."""
    for line in piece.lines:
        if line.id == path:
            return line.edges
    return [e for e in piece_edges(piece) if e.id == path]


def outline(flat, chosen):
    """Trace the selected part of a triangle mesh in the pattern.

    Cross halfway between selected and unselected corners. Along a cloth
    boundary follow the edge itself, including a selected corner on its own.
    Only the resulting loops are saved, regardless of the number of points.
    """
    flat, chosen = np.asarray(flat), np.asarray(chosen, bool)
    following = {}
    middle = (flat + np.roll(flat, -1, axis=1)) / 2
    after = np.roll(chosen, -1, axis=1)
    for a, b in zip(middle[chosen & ~after], middle[~chosen & after]):
        following[_vec(a)] = _vec(b)
    for i, j in zip(*cloth_lines._border(flat)):
        if chosen[i, j] or after[i, j]:
            a = flat[i, j] if chosen[i, j] else middle[i, j]
            b = flat[i, (j+1) % 3] if after[i, j] else middle[i, j]
            following[_vec(a)] = _vec(b)
    loops = []
    while following:
        start = next(iter(following))
        loop = [start]
        while loop[-1] in following:
            loop.append(following.pop(loop[-1]))
        if loop[-1] != start:
            raise EditError('The cloth has an open boundary. Rebuild it before pinning')
        loops.append(loop)
    return loops


def _remap_frame(saved, ids, removed=None):
    """Rename points and samples. Keep deleted seam splits as samples of the whole join."""
    result = {}
    index = 0
    for key, point in saved.items():
        parts = key.split(':')
        ends = parts[:2]
        missing = next((p for p in ends if p not in ids), None)
        if missing is None:
            name = ':'.join([ids[p] for p in ends] + parts[2:])
        elif removed and missing in removed:
            a, b = removed[missing]
            name = f'{a}:{b}:{index}'
            index += 1
        else:
            continue
        result[name] = point
    return result


def _samples(keys):
    edges = {}
    for key in keys:
        parts = key.split(':')
        if len(parts) == 3:
            edges.setdefault((parts[0], parts[1]), []).append(key)
    return edges


def frame(piece, pattern=None):
    """Sample straight edges too, so a later bend can move the patch."""
    result = {}
    def sample(a, b, curve):
        result[a] = _vec(curve[0])
        result[b] = _vec(curve[-1])
        for i, point in enumerate(curves.sample(curve, 16)[1:-1]):
            result[f'{a}:{b}:{i}'] = _vec(point)
    for edge in piece.outline:
        sample(edge.start, edge.end, cloth_lines._made_curve(piece, edge, pattern))
    # A join can leave a former boundary inside the piece. Follow the
    # retained line in the original direction, or carry the old samples
    # with the two corners if the line was discarded.
    for pin in piece.pins:
        if not pin.area:
            continue
        saved = pin.area.frame
        for (a, b), samples in _samples(saved.keys() - result.keys()).items():
            if a not in piece.points or b not in piece.points or a not in saved or b not in saved:
                continue
            edge = next((e for e in piece_edges(piece) if {e.start, e.end} == {a, b}), None)
            if edge:
                curve = cloth_lines._made_curve(piece, edge, pattern)
                sample(a, b, curve if edge.start == a else curve[::-1])
            else:
                # Scale and turn the old curve with the chord between its ends.
                start, end = (complex(*saved[p]) for p in (a, b))
                if start == end:
                    continue
                move = complex(*piece.points[a]) - start
                change = (complex(*piece.points[b]) - end - move) / (end - start)
                for name in samples:
                    old = complex(*saved[name])
                    point = old + move + change * (old - start)
                    result[name] = point.real, point.imag
    return result


def contours(points, area):
    """Carry an area with the pattern, including grading and Fit."""
    keys = [i for i in area.frame if i in points]
    before = [area.frame[i] for i in keys]
    after = [points[i] for i in keys]
    if np.array_equal(before, after):
        return [np.asarray(loop) for loop in area.loops]
    loops = [sizes._field(before, after, loop) for loop in area.loops]
    # Interpolation between landmarks can bow a straight border across a join.
    # Keep points on that edge at their original fractions, even on a fine mesh.
    for (a, b), samples in _samples(keys).items():
        if a not in points or b not in points or a not in area.frame or b not in area.frame:
            continue
        start, end = np.asarray(area.frame[a]), np.asarray(area.frame[b])
        step = end - start
        if step @ step == 0 or any(polylines.point_segment_distance(
                [f[k] for k in samples], f[a], f[b]).max() > 1e-12 for f in (area.frame, points)):
            continue
        for loop, moved in zip(area.loops, loops):
            flat = np.asarray(loop)
            on = polylines.point_segment_distance(flat, start, end) <= max(1e-9, np.abs(flat).max()*2e-7)
            t = (flat[on] - start) @ step / (step @ step)
            moved[on] = points[a] + np.clip(t, 0, 1)[:, None] * np.subtract(points[b], points[a])
    return loops


def reframe(piece):
    """Record the current area before a cut changes the piece's landmarks."""
    if not any(pin.area for pin in piece.pins):
        return
    current = frame(piece)
    for pin in piece.pins:
        if pin.area:
            loops = contours(current, pin.area)
            pin.area = PinArea([list(map(_vec, path)) for path in loops], current.copy())


def _clip(piece, area):
    """Intersect a pin's rings with the new outline and its holes."""
    cloth = [lines._path(piece, piece.outline)]
    cloth.extend(lines._path(piece, line.edges) for line in piece.lines if line.hole)
    rings = [np.asarray(loop) for loop in area.loops]
    paths = rings + cloth
    a = np.concatenate([p[:-1] for p in paths])
    b = np.concatenate([p[1:] for p in paths])
    split = sum(len(p)-1 for p in rings)
    i, j = polylines.candidates(a[:split], b[:split], a[split:], b[split:])
    j += split
    # Split both boundaries at the same point, including a cut ending
    # halfway along an edge of the pin.
    steps = b - a
    cross = polylines._cross
    denom = cross(steps[i], steps[j])
    cuts = [[(0., _vec(start)), (1., _vec(end))] for start, end in zip(a, b)]
    for r, s, d in zip(i, j, denom):
        if abs(d) < 1e-20:
            # A pinned edge can have more samples than the same straight
            # edge on the pattern. Match their subdivisions before tracing.
            for first, other in ((r, s), (s, r)):
                length2 = steps[first] @ steps[first]
                if length2 > 0:
                    for point in (a[other], b[other]):
                        t = (point - a[first]) @ steps[first] / length2
                        if 0 < t < 1 and np.linalg.norm(a[first] + t*steps[first] - point) < 1e-12:
                            cuts[first].append((t, _vec(point)))
            continue
        delta = a[s] - a[r]
        u, v = cross(delta, steps[s])/d, cross(delta, steps[r])/d
        if -1e-10 <= u <= 1+1e-10 and -1e-10 <= v <= 1+1e-10:
            point = _vec(a[r] + u * steps[r])
            cuts[r].append((u, point))
            cuts[s].append((v, point))
    parts = []
    for row in cuts:
        points = [point for _, point in sorted(row)]
        parts.extend(zip(points, points[1:]))
    segments = np.round(np.asarray(parts), 12)
    step = segments[:, 1] - segments[:, 0]
    length = np.linalg.norm(step, axis=1)
    keep = length > 1e-12
    segments = segments[keep]
    # Keep a side only where the intersection lies on one side of it.
    # This also handles coincident borders and either winding of a hole.
    normal = step[keep, ::-1] * (-1, 1) / length[keep, None]
    probes = segments.mean(axis=1)[:, None] + normal[:, None] * np.array([1e-10, -1e-10])[:, None]
    def inside(loops):
        return np.logical_xor.reduce([polylines.contains(loop, probes) for loop in loops])
    left, right = (inside(rings) & inside(cloth)).T
    edges = {}
    for (start, end), forward in zip(segments[left != right], left[left != right]):
        x, y = (_vec(start), _vec(end)) if forward else (_vec(end), _vec(start))
        edges.setdefault(x, {})[y] = None
    loops = []
    while edges:
        loop = [next(iter(edges))]
        while loop[-1] in edges:
            key = loop[-1]
            loop.append(edges[key].popitem()[0])
            if not edges[key]:
                del edges[key]
            if loop[-1] == loop[0]:
                break
        if loop[-1] != loop[0]:
            raise EditError('The cut could not separate a pinned area. Move the cut or remove the pin first')
        loops.append(loop)
    return PinArea(loops, frame(piece)) if loops else None


def vertices(piece, pin, mesh):
    """The vertices held by a whole edge, internal line or area."""
    if pin.path is not None:
        paths = [mesh.edge_vertices[e.id] for e in path_edges(piece, pin.path) if e.id in mesh.edge_vertices]
        return np.unique(np.concatenate(paths)) if paths else np.empty(0, int)
    ids = np.flatnonzero(mesh.vertex_piece == mesh.pieces.index(piece.id))
    points = mesh.rest[ids]
    inside, border = np.zeros(len(ids), bool), np.zeros(len(ids), bool)
    loops = contours(frame(piece), pin.area)
    for loop in loops:
        # Include vertices on the cloth boundary despite float32 mesh storage.
        eps = max(1e-9, np.abs(loop).max() * 2e-7)
        near = np.flatnonzero(((points >= loop.min(0)-eps) & (points <= loop.max(0)+eps)).all(axis=1))
        inside[near] ^= polylines.contains(loop, points[near])
        a, b = loop[:-1], loop[1:]
        rows, edges = polylines.candidates(points[near], points[near], a, b, eps)
        touching = polylines.point_segment_distance(points[near[rows]], a[edges], b[edges]) <= eps
        border[near[rows[touching]]] = True
    held = ids[inside | border]
    if not len(held) and len(ids) and len(loops) == 1:
        # A coarse mesh may have no sample in a small patch.
        center = np.mean(loops[0][:-1], axis=0)
        if polylines.contains(loops[0], center) and buttons.on_cloth(piece, center):
            held = ids[[np.argmin(np.linalg.norm(points - center, axis=1))]]
    return held


def _point(value, dimensions, label):
    try:
        values = tuple(value)
    except TypeError:
        values = ()
    if len(values) != dimensions or any(
            isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating))
            or not math.isfinite(v) for v in values):
        raise EditError(f'{label} must be a finite {dimensions}D point')
    return tuple(float(v) for v in values)


def problems(piece, pin):
    """Field and cloth checks used by editing and document validation."""
    if type(pin.radius) not in (int, float) or not math.isfinite(pin.radius) or pin.radius <= 0:
        yield 'Radius must be positive and finite'
    if pin.hold not in ('space', 'body'):
        yield 'Hold must be space or body'
    if type(pin.enabled) is not bool:
        yield 'Enabled must be on or off'
    if sum(v is not None for v in (pin.position, pin.path, pin.area)) != 1:
        yield 'Choose one spot, edge, line or area'
    elif pin.path is not None:
        if not isinstance(pin.path, str) or not path_edges(piece, pin.path):
            yield 'The pinned edge or line must belong to this piece'
    elif pin.area is not None:
        area = pin.area
        if (not isinstance(area, PinArea) or not isinstance(area.loops, list) or not area.loops
                or not isinstance(area.frame, dict) or not area.frame.keys() & piece.points.keys()):
            yield 'A pinned area needs a boundary and pattern landmarks'
        else:
            try:
                for point in area.frame.values():
                    _point(point, 2, 'Landmark')
                for loop in area.loops:
                    if not isinstance(loop, list) or len(loop) < 4 or loop[0] != loop[-1]:
                        yield 'A pinned area must have closed boundaries'
                        continue
                    for point in loop:
                        _point(point, 2, 'Area point')
                    if abs(polylines._cross(np.asarray(loop[:-1]), np.asarray(loop[1:])).sum()) <= 1e-20:
                        yield 'A pinned area must enclose some cloth'
            except EditError as error:
                yield str(error)
    else:
        try:
            position = _point(pin.position, 2, 'Position')
        except EditError as error:
            yield str(error)
        else:
            if not buttons.on_cloth(piece, position):
                yield 'Place pins inside the piece and outside its holes'
    if pin.target is not None:
        if pin.position is None:
            yield 'Only single pins can be moved'
        try:
            _point(pin.target, 3, 'Target')
        except EditError as error:
            yield str(error)


def _find(garment, pin_id):
    for piece in garment.pieces:
        for pin in piece.pins:
            if pin.id == pin_id:
                return piece, pin
    raise EditError(f'Unknown pin {pin_id}')


def _checked(piece, pin, changes):
    if changes.keys() - {'position', 'radius', 'hold', 'target', 'enabled'}:
        raise EditError('Unknown pin field')
    value = replace(pin, **changes)
    if value.position is not None:
        value.position = _point(value.position, 2, 'Position')
    if value.target is not None:
        value.target = _point(value.target, 3, 'Target')
    errors = list(problems(piece, value))
    if errors:
        raise EditError('; '.join(errors))
    return value


def _validate(garment):
    try:
        validate(garment)
    except DocumentError as error:
        raise EditError(str(error)) from error


def add(garment, piece_id, position, **values):
    """Add one pin without repeating it onto symmetric or linked cloth."""
    piece = garment.piece(piece_id)
    values.setdefault("radius", Pin.radius * cloth_scale.pattern_unit(garment.pieces))
    pin = _checked(piece, Pin(f'pin-{garment.next_id}', position), values)
    work = copy.deepcopy(garment)
    work.next_id += 1
    work.piece(piece_id).pins.append(pin)
    _validate(work)
    pin.id = garment.new_id('pin')
    piece.pins.append(pin)
    return pin


def add_paths(garment, paths, hold='space'):
    """Pin each selected edge or line once. Reusing one turns it back on."""
    wanted = frozenset(paths)
    found = [(p, item.id) for p in garment.pieces for item in (*piece_edges(p), *p.lines)
             if item.id in wanted]
    if not found or len(found) != len(wanted) or hold not in ('space', 'body'):
        raise EditError('Choose edges or lines and where to hold them')
    result = []
    for piece, path in found:
        pin = next((p for p in piece.pins if p.path == path), None)
        if pin is None:
            pin = Pin(garment.new_id('pin'), None, path=path)
            piece.pins.append(pin)
        pin.hold, pin.enabled = hold, True
        result.append(pin.id)
    return result


def add_area(garment, piece_id, area, hold='space'):
    """The supplied frame belongs to the displayed size, shared by all sizes."""
    piece = garment.piece(piece_id)
    pin = _checked(piece, Pin('', None, area=copy.deepcopy(area), hold=hold), {})
    if area.frame.keys() <= piece.points.keys() and all(
            np.array_equal(area.frame.get(e.start), piece.points[e.start]) for e in piece.outline):
        pin.area.frame = frame(piece)
    pin.id = garment.new_id('pin')
    piece.pins.append(pin)
    return pin


def set(garment, pin_ids, **values):
    """Set several pins atomically, keeping references to existing pins."""
    changes = []
    for pin_id in dict.fromkeys(pin_ids):
        piece, pin = _find(garment, pin_id)
        changes.append((pin, _checked(piece, pin, values)))
    work = copy.deepcopy(garment)
    for pin, checked in changes:
        _find(work, pin.id)[1].__dict__.update(checked.__dict__)
    _validate(work)
    for pin, checked in changes:
        pin.__dict__.update(checked.__dict__)


def delete(garment, pin_ids):
    wanted = frozenset(pin_ids)
    for piece in garment.pieces:
        piece.pins[:] = [pin for pin in piece.pins if pin.id not in wanted]


def pins(garment):
    """(piece ID, pin) for enabled pins on active cloth."""
    return [(piece.id, pin) for piece in garment.pieces if piece.state == 'active'
            for pin in piece.pins if pin.enabled]


from .sizes import bind as _bind_sizes
_bind_sizes(globals(), geometry=('set',), shared=('add', 'add_paths', 'add_area', 'delete'))
