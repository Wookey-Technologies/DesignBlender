# SPDX-License-Identifier: Apache-2.0
"""Piping and folded binding, in pattern meters and on cloth surfaces."""
import copy
import math
from dataclasses import dataclass, replace

import numpy as np

from . import attachments, curves, drape, editing, polylines, shaping
from .document import Span, Trim
from .editing import EditError


def _overlap(a, b):
    return a.edge == b.edge and min(max(a.start, a.end), max(b.start, b.end)) > max(min(a.start, a.end), min(b.start, b.end)) + 1e-10


def problems(garment, trim):
    result = []
    if trim.kind not in ('piping', 'binding'):
        result.append('kind must be piping or binding')
    if not isinstance(trim.name, str):
        result.append('name must be text')
    if type(trim.width) not in (int, float) or not math.isfinite(trim.width) or trim.width <= 0:
        result.append('width must be positive and finite')
    if (not isinstance(trim.color, (tuple, list)) or len(trim.color) != 3
            or any(type(c) not in (int, float) or not math.isfinite(c) or not 0 <= c <= 1 for c in trim.color)):
        result.append('color must be linear RGB from 0 to 1')
    if trim.fabric is not None and trim.fabric not in {f.id for f in garment.fabrics}:
        result.append('fabric does not exist')
    owners = garment.edge_owners()
    boundary = {e.id for p in garment.pieces for e in p.outline}
    boundary.update(e.id for p in garment.pieces for line in p.lines if line.hole for e in line.edges)
    sewn = [s for seam in garment.seams for s in seam.a + seam.b]
    if not trim.spans:
        result.append('needs an edge or a seam')
    for span in trim.spans:
        if span.edge not in owners:
            result.append(f'uses missing edge {span.edge}')
        if any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in (span.start, span.end)) or span.start == span.end:
            result.append(f'must cover a length within 0 to 1 of {span.edge}')
            continue
        if trim.kind == 'binding':
            if span.edge not in boundary:
                result.append('Binding needs an open edge')
            elif any(_overlap(span, s) for s in sewn):
                result.append('Binding is only for open edges; it cannot cover a seam')
    return result


def find(garment, trim_id):
    item = next((t for t in garment.trims if t.id == trim_id), None)
    if item is None:
        raise EditError(f'Unknown piping or binding {trim_id}')
    return item


def _checked(garment, item, values):
    if values.keys() - {'name', 'kind', 'width', 'color', 'fabric', 'spans'}:
        raise EditError('Unknown piping or binding field')
    candidate = replace(item, **values)
    errors = problems(garment, candidate)
    if errors:
        raise EditError(errors[0])
    candidate.color = tuple(candidate.color)
    paths(garment, candidate, strict=True)
    return candidate


def add_trim(garment, edge_ids=(), kind='piping', spans=None, **values):
    owners = garment.edge_owners()
    wanted = set(edge_ids)
    if wanted - owners.keys():
        raise EditError(f'Unknown edge {min(wanted - owners.keys())}')
    spans = copy.deepcopy(spans) if spans is not None else attachments._ordered_spans(
        [e for eid, (_, e) in owners.items() if eid in wanted])
    item = _checked(garment, Trim('', kind.title(), spans, kind), values)
    if kind == 'piping':
        occupied = _cord_spans(garment, [s for old in garment.trims if old.kind == 'piping' for s in old.spans])
        if any(_overlap(a, b) for a in _cord_spans(garment, item.spans) for b in occupied):
            raise EditError('There is already piping on this part; select it to edit')
    item.id = garment.new_id('trim')
    garment.trims.append(item)
    return item


def set_trim(garment, trim_id, **values):
    item = find(garment, trim_id)
    candidate = _checked(garment, item, values)
    for key in values:
        setattr(item, key, getattr(candidate, key))
    return item


def delete_trims(garment, ids):
    wanted = set(ids)
    if wanted - {t.id for t in garment.trims}:
        raise EditError('Unknown piping or binding')
    garment.trims[:] = [t for t in garment.trims if t.id not in wanted]


def check_seam(garment, spans):
    if any(_overlap(a, b) for t in garment.trims if t.kind == 'binding' for a in t.spans for b in spans):
        raise EditError('Binding is only for open edges; remove it before sewing this edge')


@dataclass
class Path:
    piece: str
    points: np.ndarray
    inward: np.ndarray
    start: object
    end: object
    fabric_piece: str


@dataclass
class CordSpan(Span):
    piece: str = ''


def _key(owners, edge_id, fraction):
    edge = owners[edge_id][1]
    if abs(fraction) < 1e-8:
        return edge.start
    if abs(fraction-1) < 1e-8:
        return edge.end
    return edge_id, round(fraction, 8)


def _seam_map(garment):
    owners = garment.edge_owners()
    parent = {}
    def root(key):
        while key in parent:
            key = parent[key]
        return key
    def link(a, b):
        a, b = root(a), root(b)
        if a != b:
            parent[b] = a
    for seam in garment.seams:
        if not seam.enabled:
            continue
        lengths = []
        for side in (seam.a, seam.b):
            size = np.array([curves.length(editing.edge_curve(*owners[s.edge])) * abs(s.end-s.start) for s in side])
            lengths.append(np.r_[0, np.cumsum(size)] / max(size.sum(), 1e-30))
        stops = np.unique(np.concatenate(lengths))
        for f in stops:
            if seam.zipper is not None and (seam.zipper.closed == 0 or f > seam.zipper.closed+1e-9):
                continue
            keys = []
            for side, along in zip((seam.a, seam.b), lengths):
                i = min(len(side)-1, max(0, int(np.searchsorted(along, f, side='right'))-1))
                s = side[i]
                t = (f-along[i]) / max(along[i+1]-along[i], 1e-30)
                keys.append(_key(owners, s.edge, s.start+t*(s.end-s.start)))
            link(*keys)
    return lambda key: root(key)


def _cord_spans(garment, spans, exclude=()):
    """Map seam side b to a by arc length, then remove overlapping intervals."""
    owners = garment.edge_owners()
    result = [CordSpan(s.edge, s.start, s.end, owners[s.edge][0].id) for s in spans]
    for seam in garment.seams:
        if not seam.enabled:
            continue
        stops = []
        for side in (seam.a, seam.b):
            lengths = [curves.length(editing.edge_curve(*owners[s.edge]))*abs(s.end-s.start) for s in side]
            stops.append(np.r_[0, np.cumsum(lengths)]/max(sum(lengths), 1e-30))
        mapped = []
        for span in result:
            remaining = [span]
            for i, sewn in enumerate(seam.b):
                next_remaining = []
                for part in remaining:
                    if not _overlap(part, sewn):
                        next_remaining.append(part)
                        continue
                    lo = max(min(part.start, part.end), min(sewn.start, sewn.end))
                    hi = min(max(part.start, part.end), max(sewn.start, sewn.end))
                    first, last = (lo, hi) if part.end > part.start else (hi, lo)
                    f = stops[1][i] + (np.array([first, last])-sewn.start)/(sewn.end-sewn.start)*(stops[1][i+1]-stops[1][i])
                    pieces = []
                    for j, target in enumerate(seam.a):
                        a, b = max(min(f), stops[0][j]), min(max(f), stops[0][j+1])
                        if b-a <= 1e-10:
                            continue
                        a, b = (a, b) if f[1] > f[0] else (b, a)
                        low, high = (np.array([a, b])-stops[0][j])/max(stops[0][j+1]-stops[0][j], 1e-30)
                        pieces.append(CordSpan(target.edge, float(target.start+low*(target.end-target.start)),
                                           float(target.start+high*(target.end-target.start)), part.piece))
                    mapped.extend(pieces if f[1] > f[0] else reversed(pieces))
                    if abs(part.start-first) > 1e-10:
                        next_remaining.append(CordSpan(part.edge, part.start, first, part.piece))
                    if abs(part.end-last) > 1e-10:
                        next_remaining.append(CordSpan(part.edge, last, part.end, part.piece))
                remaining = next_remaining
            mapped.extend(remaining)
        result = mapped
    unique = list(exclude)
    first_new = len(unique)
    for span in result:
        remaining = [span]
        for old in unique:
            parts = []
            for part in remaining:
                if not _overlap(part, old):
                    parts.append(part)
                    continue
                lo = max(min(part.start, part.end), min(old.start, old.end))
                hi = min(max(part.start, part.end), max(old.start, old.end))
                first, last = (lo, hi) if part.end > part.start else (hi, lo)
                if abs(part.start-first) > 1e-10:
                    parts.append(CordSpan(part.edge, part.start, first, part.piece))
                if abs(part.end-last) > 1e-10:
                    parts.append(CordSpan(part.edge, last, part.end, part.piece))
            remaining = parts
        unique.extend(remaining)
    return unique[first_new:]


def paths(garment, trim, piece_id=None, strict=False):
    """Flat runs with sewn endpoint keys. Omit runs that cannot fit.

    strict=True raises EditError instead, for edits and user-facing reports.
    """
    owners = garment.edge_owners()
    key = _seam_map(garment)
    result = []
    earlier = []
    if trim.kind == 'piping':
        for other in garment.trims:
            if other.id == trim.id:
                break
            if other.kind == 'piping':
                earlier.extend(other.spans)
        else:
            earlier = []  # a candidate that has not been added yet
    spans = _cord_spans(garment, trim.spans, _cord_spans(garment, earlier)) if trim.kind == 'piping' else trim.spans
    for span in spans:
        piece, edge = owners[span.edge]
        if piece_id is not None and piece.id != piece_id:
            continue
        curve = editing.edge_curve(piece, edge)
        ts = curves.fraction_to_t(curve, [span.start, span.end])
        part = curves.flatten(curves.subcurve(curve, *map(float, ts)), min(.00003, trim.width/32))
        # Long straight edges need samples too, to follow the deformed cloth.
        samples = []
        for a, b in zip(part[:-1], part[1:]):
            count = max(1, int(np.ceil(np.linalg.norm(b-a)/.005)))
            samples.extend(a + np.arange(count)[:, None]/count*(b-a))
        part = np.array([*samples, part[-1]])
        part = part[np.r_[True, np.linalg.norm(np.diff(part, axis=0), axis=1) > 1e-12]]
        if len(part) < 2:
            continue
        side = 1 if shaping._path_signed_area(piece, piece.outline) > 0 else -1
        hole = next((line for line in piece.lines if line.hole and edge in line.edges), None)
        if hole:
            side = -1 if shaping._path_signed_area(piece, hole.edges) > 0 else 1
        side *= 1 if span.end > span.start else -1
        direction = np.gradient(part, axis=0)
        inward = np.column_stack((-direction[:, 1], direction[:, 0])) * side
        inward = _unit(inward)
        result.append(Path(piece.id, part, inward, key(_key(owners, edge.id, span.start)), key(_key(owners, edge.id, span.end)), getattr(span, 'piece', piece.id)))
    # Join in either direction, independent of selection order.
    joined = []
    while result:
        run = result.pop(0)
        while True:
            found = False
            for i, other in enumerate(result):
                if other.piece != run.piece or other.fabric_piece != run.fabric_piece:
                    continue
                if run.end == other.end:
                    other = Path(other.piece, other.points[::-1], other.inward[::-1], other.end, other.start, other.fabric_piece)
                if run.end == other.start and np.linalg.norm(run.points[-1]-other.points[0]) < 1e-9:
                    run = Path(run.piece, np.concatenate((run.points, other.points[1:])),
                               np.concatenate((run.inward, other.inward[1:])), run.start, other.end, run.fabric_piece)
                    result.pop(i)
                    found = True
                    break
                if run.start == other.end and np.linalg.norm(run.points[0]-other.points[-1]) < 1e-9:
                    run, other = other, run
                    result[i] = other
                    found = True
                    break
            if not found:
                break
        piece = garment.piece(run.piece)
        fabric = next(f for f in garment.fabrics if f.id == (trim.fabric or garment.piece(run.fabric_piece).fabric or garment.default_fabric))
        cloth = next(f for f in garment.fabrics if f.id == (piece.fabric or garment.default_fabric))
        loops = []
        if trim.kind == 'binding':
            for edges in [piece.outline, *[line.edges for line in piece.lines if line.hole]]:
                loop = np.concatenate([curves.flatten(editing.edge_curve(piece, e), .00003)[:-1] for e in edges]
                                      + [np.array([piece.points[edges[-1].end]])])
                loops.append(loop)
        try:
            joined.append(_corners(run, trim.width, trim.kind, cloth.thickness/2+fabric.thickness, loops))
        except EditError:
            if strict:
                raise
    return joined


def geometry_problem(garment, trim):
    try:
        paths(garment, trim, strict=True)
    except EditError as error:
        return str(error)
    return None


def _corners(run, width, kind, fold_radius=.0009, loops=()):
    """Round a cord with circular arcs and leave enough room for each mitre."""
    points = run.points
    closed = run.start == run.end and np.linalg.norm(points[0]-points[-1]) < 1e-9
    if closed and len(points) > 3:
        base = points[:-1]
        arms = _unit(np.roll(base, -1, axis=0)-base)
        turns = np.flatnonzero((np.roll(arms, 1, axis=0)*arms).sum(axis=1) < .95)
        if len(turns):
            along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
            distance = np.abs(along[:-1, None]-along[turns])
            distance = np.minimum(distance, along[-1]-distance).min(axis=1)
            index = int(distance.argmax())
            points = np.vstack((np.roll(base, -index, axis=0), base[index]))
            inward = np.roll(run.inward[:-1], -index, axis=0)
            run = Path(run.piece, points, np.vstack((inward, inward[:1])), run.start, run.end, run.fabric_piece)
    arm = _unit(np.diff(points, axis=0))
    cosine = (arm[:-1]*arm[1:]).sum(axis=1)
    corners = np.flatnonzero(cosine < .95)+1
    if not len(corners):
        return _safe_run(run, width, kind, fold_radius)
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    side = 1 if polylines._cross(arm[0], run.inward[0]) >= 0 else -1
    angles = np.arccos(np.clip(cosine[corners-1], -1, 1))
    tangent = np.tan(angles/2)
    turns = np.sign(polylines._cross(arm[corners-1], arm[corners]))
    radius = np.full(len(corners), width*.6) if kind == 'piping' else np.where(turns*side > 0, width, fold_radius)
    wanted = radius*tangent
    reach = wanted.copy()
    reach[0] = min(reach[0], (along[corners[0]]-along[0])*.95)
    reach[-1] = min(reach[-1], (along[-1]-along[corners[-1]])*.95)
    for i in range(len(corners)-1):
        available = (along[corners[i+1]]-along[corners[i]])*.95
        if reach[i]+reach[i+1] > available:
            reach[i:i+2] *= available/(reach[i]+reach[i+1])
    message = ('Piping is too wide for this corner; choose a smaller diameter' if kind == 'piping'
               else 'Binding cannot fit this corner; choose less coverage or a thinner fabric')
    if kind == 'piping':
        if (reach/np.maximum(tangent, 1e-30) < width*.51).any():
            raise EditError(message)
    elif (reach < wanted*(1-1e-9)).any():
        raise EditError(message)
    if kind == 'binding' and loops:
        before = np.column_stack((-arm[corners-1, 1], arm[corners-1, 0]))*side
        after = np.column_stack((-arm[corners, 1], arm[corners, 0]))*side
        across = _unit(before+after)
        across /= np.maximum((across*before).sum(axis=1)[:, None], 1e-12)
        lips = points[corners]+across*width
        inside = polylines.contains(loops[0], lips)
        for hole in loops[1:]:
            inside &= ~polylines.contains(hole, lips)
        if not inside.all():
            raise EditError(message)
    result = []
    low = 0
    for index, distance, angle, turn in zip(corners, reach, angles, turns):
        start, stop = along[index]-distance, along[index]+distance
        result.extend(points[low:np.searchsorted(along, start)].tolist())
        if kind == 'piping':
            a = np.array([np.interp(start, along, points[:, k]) for k in (0, 1)])
            r = distance/math.tan(angle/2)
            normal = np.array([-arm[index-1, 1], arm[index-1, 0]])*turn
            center = a+normal*r
            phi = math.atan2(*(a-center)[::-1]) + np.linspace(0, angle*turn, max(3, int(np.ceil(angle/(np.pi/18)))+1))
            result.extend((center+r*np.column_stack((np.cos(phi), np.sin(phi)))).tolist())
        else:
            result.append(points[index].tolist())
        low = int(np.searchsorted(along, stop, side='right'))
    result.extend(points[low:].tolist())
    result = np.asarray(result)
    direction = np.gradient(result, axis=0)
    across = np.column_stack((-direction[:, 1], direction[:, 0]))
    return _safe_run(Path(run.piece, result, _unit(across)*side, run.start, run.end, run.fabric_piece), width, kind, fold_radius)


def _safe_run(run, width, kind, fold_radius):
    """Offsets must keep moving forward and must not cross themselves."""
    points = run.points
    closed = np.linalg.norm(points[0]-points[-1]) < 1e-9
    base = points[:-1] if closed else points
    arms = _unit(np.diff(np.vstack((base, base[:1])) if closed else base, axis=0))
    before = np.roll(arms, 1, axis=0) if closed else np.vstack((arms[:1], arms))
    after = arms if closed else np.vstack((arms, arms[-1:]))
    a, b = np.column_stack((-before[:, 1], before[:, 0])), np.column_stack((-after[:, 1], after[:, 0]))
    side = 1 if np.dot(a[0], run.inward[0]) >= 0 else -1
    across = _unit(a+b)*side
    across /= np.maximum(np.abs((across*a).sum(axis=1))[:, None], 1e-12)
    distances = (width/2, -width/2) if kind == 'piping' else (width, -fold_radius)
    for distance in distances:
        offset = base+across*distance
        steps = np.diff(np.vstack((offset, offset[:1])) if closed else offset, axis=0)
        if ((steps*arms).sum(axis=1) < -1e-10).any() or polylines.self_intersects(offset, closed):
            raise EditError(f'{kind.title()} cannot fit this curve or corner; use a smaller width or thinner fabric')
    return run


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-30)


@dataclass
class Mesh:
    positions: np.ndarray
    faces: list
    uv: np.ndarray  # per corner, meters


def sweep(path, normals, inward, width, kind='piping', half_thickness=0.0003,
          thickness=0.0006, closed=False, cache=None):
    """Sweep a closed profile in the cloth's own frame. No global axis is used.

    Path is the cloth midsurface. Binding covers width on both faces. UV U is
    arc length, V is profile distance, both in meters, with a seam at U=0.
    """
    path = np.asarray(path, float)
    if len(path) < 2:
        return Mesh(np.empty((0, 3)), [], np.empty((0, 2)))
    normals, inward = np.asarray(normals, float), np.asarray(inward, float)
    keep = np.r_[True, np.linalg.norm(np.diff(path, axis=0), axis=1) > 1e-12]
    path, normals, inward = path[keep], normals[keep], inward[keep]
    h = np.broadcast_to(half_thickness, (len(keep),))[keep]
    fabric_thickness = np.broadcast_to(thickness, (len(keep),))[keep]
    if len(path) < 2:
        return Mesh(np.empty((0, 3)), [], np.empty((0, 2)))
    if closed and np.linalg.norm(path[0]-path[-1]) < 1e-9:
        path, normals, inward, h = path[:-1], normals[:-1], inward[:-1], h[:-1]
        fabric_thickness = fabric_thickness[:-1]
    if len(path) < 2:
        return Mesh(np.empty((0, 3)), [], np.empty((0, 2)))
    normals = _unit(normals)
    inward = _unit(inward - normals * (inward*normals).sum(axis=1)[:, None])
    # Miter frames meet on the bisector of the two cloth edge directions.
    arms = _unit(np.diff(np.vstack((path, path[:1])) if closed else path, axis=0))
    before = np.roll(arms, 1, axis=0) if closed else np.vstack((arms[:1], arms))
    after = arms if closed else np.vstack((arms, arms[-1:]))
    side_a, side_b = _unit(np.cross(normals, before)), _unit(np.cross(normals, after))
    sign = np.where(((side_a+side_b)*inward).sum(axis=1) < 0, -1, 1)
    across = _unit(side_a+side_b) * sign[:, None]
    denom = np.maximum(np.abs((across*side_a).sum(axis=1)), 1e-6)
    across /= denom[:, None]
    if kind == 'piping':
        angle = np.arange(16) * 2*np.pi/16
        x, z = np.cos(angle)*width/2, np.sin(angle)*width/2
        profile = np.broadcast_to(np.column_stack((x, z)), (len(path), len(x), 2)).copy()
        profile[:, :, 1] += h[:, None] + width*.425
    elif kind == 'binding':
        # The outside and inside of a U, with the two cut lips closed.
        angle = np.linspace(np.pi/2, 3*np.pi/2, 9)
        inner = np.maximum(h, fabric_thickness*.15)
        outer = inner+fabric_thickness
        profile = np.empty((len(path), 22, 2))
        profile[:, 0] = np.column_stack((np.full(len(path), width), outer))
        profile[:, 1:10, 0] = outer[:, None]*np.cos(angle)
        profile[:, 1:10, 1] = outer[:, None]*np.sin(angle)
        profile[:, 10] = np.column_stack((np.full(len(path), width), -outer))
        profile[:, 11] = np.column_stack((np.full(len(path), width), -inner))
        profile[:, 12:21, 0] = inner[:, None]*np.cos(angle[::-1])
        profile[:, 12:21, 1] = inner[:, None]*np.sin(angle[::-1])
        profile[:, 21] = np.column_stack((np.full(len(path), width), inner))
    else:
        raise ValueError('Unknown trim kind')
    vertices = path[:, None] + across[:, None]*profile[:, :, :1] + normals[:, None]*profile[:, :, 1:]
    n, ring = vertices.shape[:2]
    if cache is not None and cache.get('shape') == (n, ring, closed):
        return Mesh(vertices.reshape(-1, 3), cache['faces'], cache['uv'])
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    total = along[-1] + (np.linalg.norm(path[-1]-path[0]) if closed else 0)
    across_uv = np.column_stack((np.zeros(n), np.cumsum(np.linalg.norm(np.diff(profile, axis=1), axis=2), axis=1)))
    perimeter = across_uv[:, -1] + np.linalg.norm(profile[:, -1]-profile[:, 0], axis=1)
    faces, uv = [], []
    # The frame may follow either winding; choose outward face winding locally.
    positive = np.einsum('ij,ij->i', np.cross(before, across), normals).mean() > 0
    for i in range(n if closed else n-1):
        j = (i+1) % n
        u0, u1 = along[i], total if j == 0 else along[j]
        for k in range(ring):
            q = (k+1) % ring
            face = [i*ring+k, j*ring+k, j*ring+q, i*ring+q]
            coords = [(u0, across_uv[i, k]), (u1, across_uv[j, k]),
                      (u1, perimeter[j] if q == 0 else across_uv[j, q]),
                      (u0, perimeter[i] if q == 0 else across_uv[i, q])]
            if positive:
                face.reverse(); coords.reverse()
            faces.append(face); uv.extend(coords)
    if not closed:
        # End faces close the fabric section rather than leaving open tubes.
        for i, reverse in ((0, True), (n-1, False)):
            face = list(range(i*ring, (i+1)*ring))
            coords = profile[i].tolist()
            if reverse == positive:
                face.reverse(); coords.reverse()
            faces.append(face); uv.extend(coords)
    result = Mesh(vertices.reshape(-1, 3), faces, np.asarray(uv))
    if cache is not None:
        cache.update(shape=(n, ring, closed), faces=faces, uv=result.uv)
    return result


def pick(garment, pointer, reach):
    from .picking import Hit
    best = None
    for trim in garment.trims:
        for run in paths(garment, trim):
            piece = garment.piece(run.piece)
            local = editing.to_local(piece, pointer)
            distance = polylines.point_segment_distance(local, run.points[:-1], run.points[1:]).min()
            if distance <= reach + trim.width and (best is None or distance < best[0]):
                best = distance, Hit('trim', trim.id, piece.id, tuple(pointer))
    return best[1] if best else None


def _sample(flat, solid, points, inward, cache):
    """Cache only rest-space lookup; all positions and normals stay live."""
    if not (np.array_equal(cache.get('flat'), flat) and np.array_equal(cache.get('points'), points)):
        triangles = np.arange(flat.size//2).reshape(-1, 3)
        found, weights = drape._locate(flat.reshape(-1, 2), triangles, points)
        # Subdivision can shrink the boundary slightly. Continue its nearest
        # triangle rather than dropping an entire trim at an edited corner.
        missing = found < 0
        for i in np.flatnonzero(missing):
            distances = polylines.point_segment_distance(points[i], flat[:, 0], flat[:, 1])
            for j in (1, 2):
                distances = np.minimum(distances, polylines.point_segment_distance(points[i], flat[:, j], flat[:, (j+1)%3]))
            found[i] = int(distances.argmin())
            tri = flat[found[i]]
            uv = np.linalg.solve((tri[1:]-tri[0]).T, points[i]-tri[0])
            weights[i] = [1-uv.sum(), *uv]
        _, shared = np.unique(flat.reshape(-1, 2), axis=0, return_inverse=True)
        cache.update(flat=flat.copy(), points=points.copy(), found=found, weights=weights, shared=shared)
    found, weights, shared = (cache[k] for k in ('found', 'weights', 'shared'))
    face_normal = np.cross(solid[:, 1]-solid[:, 0], solid[:, 2]-solid[:, 0])
    normal = np.column_stack([np.bincount(shared, weights=np.repeat(face_normal[:, k], 3)) for k in range(3)])
    corner_normal = _unit(normal)[shared].reshape(-1, 3, 3)
    normals = _unit((corner_normal[found] * weights[:, :, None]).sum(axis=1))
    centers = (solid[found] * weights[:, :, None]).sum(axis=1)
    a, b = flat[found, 1]-flat[found, 0], flat[found, 2]-flat[found, 0]
    denom = polylines._cross(a, b)
    u = polylines._cross(inward, b) / denom
    v = polylines._cross(a, inward) / denom
    direction = _unit(u[:, None]*(solid[found, 1]-solid[found, 0]) + v[:, None]*(solid[found, 2]-solid[found, 0]))
    return centers, normals, direction


def on_surface(garment, surface, cache):
    """Return mesh and material keys for all trims on the evaluated cloth.

    Surface has front triangles plus optional back triangles. Keys include the
    effective fabric, allowing a continuous trim to cross unlike cloth pieces.
    """
    pieces, own, flat, solid = surface
    back = getattr(surface, 'back', None)
    positions, faces, uv, material = [], [], [], []
    count = 0
    fabrics = {f.id: f for f in garment.fabrics}
    plan_stamp = repr((garment.default_fabric, [(f.id, f.thickness) for f in garment.fabrics], garment.trims, [(p.id, p.points, p.outline, p.lines, p.fabric, p.state) for p in garment.pieces], garment.seams))
    if cache.get('plan_stamp') != plan_stamp:
        cache.clear()
        cache['plan_stamp'] = plan_stamp
        cache['plans'] = [(t, paths(garment, t)) for t in garment.trims]
    cache['rings'] = []
    # The plan owns no mutable document records from a previous load.
    for trim_index, (_, runs) in enumerate(cache['plans']):
        trim = garment.trims[trim_index]
        mapped = []
        for run_index, run in enumerate(runs):
            piece = garment.piece(run.piece)
            if run.piece not in pieces or piece.state == 'off':
                continue
            mask = own == pieces.index(run.piece)
            if not mask.any():
                continue
            rest, cloth = flat[mask], solid[mask]
            sample_cache = cache.setdefault((trim.id, run_index, 'front'), {})
            centers, normals, inward = _sample(rest, cloth, run.points, run.inward, sample_cache)
            fid = trim.fabric or garment.piece(run.fabric_piece).fabric or garment.default_fabric
            fabric = fabrics[fid]
            h = np.full(len(centers), fabrics[piece.fabric or garment.default_fabric].thickness/2)
            if back is not None:
                back_own, back_flat, back_solid = back
                mask = back_own == pieces.index(run.piece)
                if mask.any():
                    rear, _, _ = _sample(back_flat[mask], back_solid[mask], run.points, run.inward,
                                         cache.setdefault((trim.id, run_index, 'back'), {}))
                    h = np.maximum(0, ((centers-rear)*normals).sum(axis=1)/2)
                    centers = (centers+rear)/2
                elif not getattr(surface, 'mid_surface', True):
                    h[:] = 0
            mapped.append([run.start, run.end, centers, normals, inward, h, fid, np.full(len(centers), fabric.thickness)])
        # Sewn endpoints form one ring, including loops across several pieces.
        # Fabric transitions retain their material slot at each segment.
        while mapped:
            run = mapped.pop(0)
            keys = [run[6]] * (len(run[2])-1)
            while run[0] != run[1]:
                match = next((i for i, other in enumerate(mapped) if run[1] in other[:2]), None)
                if match is None:
                    if not any(run[0] in other[:2] for other in mapped):
                        break
                    run[0], run[1] = run[1], run[0]
                    for k in (2, 3, 4, 5, 7):
                        run[k] = run[k][::-1].copy()
                    keys.reverse()
                    continue
                other = mapped.pop(match)
                if run[1] == other[1]:
                    other[0], other[1] = other[1], other[0]
                    for k in (2, 3, 4, 5, 7):
                        other[k] = other[k][::-1]
                # Average both sides at the weld, including their cloth frames.
                for k in (2, 3, 4, 5, 7):
                    run[k][-1] = (run[k][-1]+other[k][0])/2
                    run[k] = np.concatenate((run[k], other[k][1:]))
                run[1] = other[1]
                keys.extend([other[6]]*(len(other[2])-1))
            closed = run[0] == run[1]
            if closed:
                for k in (2, 3, 4, 5, 7):
                    run[k][0] = run[k][-1] = (run[k][0]+run[k][-1])/2
            mesh = sweep(run[2], run[3], run[4], trim.width, trim.kind, run[5], run[7], closed,
                         cache.setdefault(('sweep', trim.id, count), {}))
            if not len(mesh.positions):
                continue
            positions.append(mesh.positions)
            faces.extend([[v+count for v in face] for face in mesh.faces])
            uv.append(mesh.uv)
            ring = 16 if trim.kind == 'piping' else 22
            cache['rings'].append((count, len(mesh.positions)//ring, ring))
            sections = len(mesh.faces)-(0 if closed else 2)
            ids = [(trim.id, keys[min(i//ring, len(keys)-1)]) for i in range(sections)]
            if not closed:
                ids += [(trim.id, keys[0]), (trim.id, keys[-1])]
            material.extend(ids)
            count += len(mesh.positions)
    mesh = Mesh(np.concatenate(positions) if positions else np.empty((0, 3)), faces,
                np.concatenate(uv) if uv else np.empty((0, 2)))
    return mesh, material
