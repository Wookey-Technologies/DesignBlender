# SPDX-License-Identifier: Apache-2.0
"""Topstitching in flat pattern meters. No mesher or Blender is needed."""

import copy
import math
from dataclasses import dataclass, replace

import numpy as np

from . import attachments, curves, editing, polylines, shaping
from .document import MAX_STITCH_ROWS, Span, Stitch
from .editing import EditError


@dataclass
class Segments:
    """Parallel arrays returned by segments(), including empty results.

    positions: (n, 2, 2) segment endpoints in the piece's local flat frame.
    thickness: (n,) thread diameters in meters; color: (n, 3) linear RGB.
    ids: (n,) document stitch IDs, for picking and material assignment.
    A dash turning a sharp corner has two segments with a shared endpoint.
    These are also the inputs for a future texture exporter.
    """
    positions: np.ndarray
    thickness: np.ndarray
    color: np.ndarray
    ids: np.ndarray


def find(garment, stitch_id):
    stitch = next((s for s in garment.stitches if s.id == stitch_id), None)
    if stitch is None:
        raise EditError(f"Unknown topstitching {stitch_id}")
    return stitch


def _checked(garment, stitch, changes):
    if changes.keys() - {'name', 'offset', 'rows', 'spacing', 'length', 'gap', 'thickness', 'color'}:
        raise EditError('Unknown topstitching field')
    candidate = replace(stitch, **changes)
    if not isinstance(candidate.name, str):
        raise EditError('Name must be text')
    if type(candidate.rows) is not int or not 1 <= candidate.rows <= MAX_STITCH_ROWS:
        raise EditError(f'Rows must be from 1 to {MAX_STITCH_ROWS}')
    for field in ('offset', 'spacing', 'length', 'gap', 'thickness'):
        value = getattr(candidate, field)
        if type(value) not in (int, float) or not math.isfinite(value) or (field != 'offset' and value <= 0):
            raise EditError(f'{field.title()} must be {"finite" if field == "offset" else "positive and finite"}')
    outline = {e.id for p in garment.pieces for e in p.outline}
    if candidate.offset < 0 and any(s.edge in outline for s in candidate.spans):
        raise EditError('Outline offset must not be negative')
    try:
        color = tuple(candidate.color)
    except TypeError:
        raise EditError('Color must be linear RGB from 0 to 1') from None
    if len(color) != 3 or any(type(c) not in (int, float) or not math.isfinite(c) or not 0 <= c <= 1 for c in color):
        raise EditError('Color must be linear RGB from 0 to 1')
    candidate.color = color
    return candidate


def add_stitch(garment, edge_ids, name='Topstitching', *, spans=None, **values):
    """Add selected edges, walking each connected run in document order."""
    wanted = set(edge_ids)
    owners = garment.edge_owners()
    if not wanted:
        raise EditError('Select edges, an internal line or a seam')
    if wanted - owners.keys():
        raise EditError(f'Unknown edge {min(wanted - owners.keys())}')
    spans = copy.deepcopy(spans) if spans is not None else attachments._ordered_spans(
        [e for eid, (_, e) in owners.items() if eid in wanted])
    stitch = _checked(garment, Stitch('', name, spans), values)
    stitch.id = garment.new_id('stitch')
    garment.stitches.append(stitch)
    return stitch


def set_stitch(garment, stitch_id, **values):
    stitch = find(garment, stitch_id)
    checked = _checked(garment, stitch, values)
    for key in values:
        setattr(stitch, key, getattr(checked, key))
    return stitch


def delete_stitches(garment, stitch_ids):
    wanted = set(stitch_ids)
    missing = wanted - {s.id for s in garment.stitches}
    if missing:
        raise EditError(f'Unknown topstitching {min(missing)}')
    garment.stitches[:] = [s for s in garment.stitches if s.id not in wanted]


def _split_off(garment, stitch, edge_ids):
    """The item holding only the spans on these edges, or None without any."""
    moved = [s for s in stitch.spans if s.edge in edge_ids]
    kept = [s for s in stitch.spans if s.edge not in edge_ids]
    if not moved or not kept:
        return stitch if moved else None
    other = copy.deepcopy(stitch)
    other.id, other.spans = garment.new_id('stitch'), moved
    stitch.spans = kept
    garment.stitches.append(other)
    return other


def _flip(garment, stitch):
    """Put rows on the other side of their internal line."""
    if stitch.offset == 0 and stitch.rows > 1:
        extra = copy.deepcopy(stitch)
        extra.id = garment.new_id('stitch')
        extra.offset, extra.rows = -stitch.spacing, stitch.rows - 1
        stitch.rows = 1
        garment.stitches.append(extra)
    else:
        stitch.offset = -stitch.offset


def flip_offsets(garment, edge_ids):
    """Preserve the side when internal edges are reflected or reversed."""
    for stitch in list(garment.stitches):
        target = _split_off(garment, stitch, edge_ids)
        if target:
            _flip(garment, target)


def cut_spans(garment, piece, line, first, second):
    """Move stitching on a cut to the boundary on its original side."""
    winding = 1 if shaping._path_signed_area(piece, piece.outline) > 0 else -1
    for stitch in list(garment.stitches):
        target = _split_off(garment, stitch, {e.id for e in line.edges})
        if target is None:
            continue
        forward = target.offset * winding >= 0
        mapped = dict(zip([e.id for e in line.edges], second if forward else reversed(first)))
        target.spans = [Span(mapped[s.edge].id, s.start if forward else 1 - s.start,
                             s.end if forward else 1 - s.end) for s in target.spans]
        target.offset = abs(target.offset)


def closed_cut_spans(garment, piece, line, target):
    """Stitches inside a closed cut follow the cut-out piece."""
    winding = 1 if shaping._path_signed_area(piece, line.edges) > 0 else -1
    mapped = dict(zip([e.id for e in line.edges], [e.id for e in target.outline]))
    for stitch in list(garment.stitches):
        if stitch.offset * winding < 0:
            continue
        other = _split_off(garment, stitch, mapped)
        if other:
            other.spans = [Span(mapped[s.edge], s.start, s.end) for s in other.spans]
            other.offset = abs(other.offset)


def join_spans(garment, edge_ids, move, left):
    """Move stitching from a joined outline run onto the line that replaces it.

    move(span) gives the spans on that line; left says whether the cloth
    lies to the left of it, so that the thread stays on the same cloth.
    """
    for stitch in list(garment.stitches):
        target = _split_off(garment, stitch, edge_ids)
        if target:
            target.spans = [new for span in target.spans for new in move(span)]
            if not left:
                _flip(garment, target)


def _path(piece, edges, tolerance):
    return np.concatenate([curves.flatten(editing.edge_curve(piece, e), tolerance)[:-1] for e in edges]
                          + [np.array([piece.points[edges[-1].end]])])


def _offset(path, distance):
    """Miter a sampled path on its left, then omit collapsed stretches."""
    path = path[np.r_[True, np.linalg.norm(np.diff(path, axis=0), axis=1) > 1e-12]]
    if len(path) < 2:
        return []
    closed = np.linalg.norm(path[0] - path[-1]) < 1e-10
    arm = np.diff(path, axis=0)
    arm /= np.linalg.norm(arm, axis=1)[:, None]
    normal = np.column_stack((-arm[:, 1], arm[:, 0]))
    before = np.concatenate((normal[-1:] if closed else normal[:1], normal))
    after = np.concatenate((normal, normal[:1] if closed else normal[-1:]))
    denominator = 1 + (before * after).sum(axis=1)
    shifts = distance * (before + after) / np.maximum(denominator[:, None], 1e-12)
    # A nearly reversing corner has no useful miter.
    reach = np.linalg.norm(shifts, axis=1)
    shifts *= np.minimum(1, 8 * abs(distance) / np.maximum(reach, 1e-30))[:, None]
    offset = path + shifts
    forward = (np.diff(offset, axis=0) * arm).sum(axis=1) > 1e-12
    breaks = np.flatnonzero(~forward)
    return [offset[a:b + 1] for a, b in zip(np.r_[0, breaks + 1], np.r_[breaks, len(arm)]) if b > a]


def _dashes(path, length, gap):
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    total = along[-1]
    if total < length * .5:
        return np.empty((0, 2, 2))
    closed = np.linalg.norm(path[0] - path[-1]) < 1e-10
    count = max(1, round((total + (0 if closed else gap)) / (length + gap)))
    factor = total / (count * (length + gap) - (0 if closed else gap))
    pitch, dash = factor * (length + gap), factor * length
    starts = np.arange(count) * pitch + (pitch - dash) / 2 if closed else np.arange(count) * pitch
    # Split a dash at sharp corners so it follows the turn rather than cutting it.
    unit = np.diff(path, axis=0) / np.diff(along)[:, None]
    sharp = along[1:-1][(unit[:-1] * unit[1:]).sum(axis=1) < math.cos(math.radians(10))]
    pairs = np.column_stack((starts, np.minimum(starts + dash, total))).tolist()
    for corner in sharp:
        pairs = [part for a, b in pairs for part in ([(a, corner), (corner, b)] if a < corner < b else [(a, b)])]
    at = np.array(pairs)
    return np.stack([np.interp(at, along, path[:, k]) for k in (0, 1)], axis=-1)


def _inside(loops, points):
    result = polylines.contains(loops[0], points)
    for hole in loops[1:]:
        result &= ~polylines.contains(hole, points)
    return result


def _clip(segments, loops, radius, clearance=0):
    """Cut at every boundary crossing, including holes between dash endpoints."""
    if not len(segments):
        return segments
    c = np.concatenate([loop[:-1] for loop in loops])
    d = np.concatenate([loop[1:] for loop in loops])
    a, b = segments[:, 0], segments[:, 1]
    i, j = polylines.candidates(a, b, c, d)
    arm, other, delta = (b - a)[i], (d - c)[j], c[j] - a[i]
    denom = polylines._cross(arm, other)
    valid = np.abs(denom) > 1e-20
    t = polylines._cross(delta, other) / np.where(valid, denom, 1)
    u = polylines._cross(delta, arm) / np.where(valid, denom, 1)
    valid &= (t > 0) & (t < 1) & (u >= 0) & (u <= 1)
    hits = {}
    for index, fraction in zip(i[valid], t[valid]):
        hits.setdefault(int(index), []).append(float(fraction))
    parts = []
    for index in hits:
        start, end = segments[index]
        cuts = [0, *sorted(set(hits.get(index, ()))), 1]
        arm = end - start
        for low, high in zip(cuts, cuts[1:]):
            if high > low:
                parts.append([start + low * arm, start + high * arm])
    untouched = np.ones(len(segments), bool)
    untouched[list(hits)] = False
    parts = np.concatenate((segments[untouched], np.array(parts).reshape(-1, 2, 2)))
    if not len(parts):
        return parts
    parts = parts[_inside(loops, parts.mean(axis=1))]
    return _trim_margin(parts, c, d, max(radius, clearance))


def _trim_margin(segments, c, d, margin):
    """Trim centerlines so the thread's radius also stays on the cloth."""
    # Two cuts at a corner can round to the same point.
    segments = segments[np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1) > 1e-15]
    if not len(segments):
        return segments
    i, j = polylines.candidates(segments[:, 0], segments[:, 1], c, d, margin)
    distance = polylines.segment_distance(segments[i, 0], segments[i, 1], c[j], d[j])
    near = distance < margin - 1e-10
    if not near.any():
        return segments
    i, j = i[near], j[near]
    removed = {}
    for index, boundary in zip(i, j):
        a, b = segments[index]
        arm, edge = b-a, d[boundary]-c[boundary]
        length = float(np.linalg.norm(edge))
        if length < 1e-15:
            continue
        low, high = 0.0, 1.0
        # The strip beside the boundary, then the two round ends of it.
        for start, slope, lower, upper in (
                (polylines._cross(edge, a-c[boundary])/length,
                 polylines._cross(edge, arm)/length, -margin, margin),
                ((a-c[boundary]) @ edge / length**2, arm @ edge / length**2, 0, 1)):
            if abs(slope) < 1e-15:
                if not lower <= start <= upper:
                    high = -1
            else:
                bounds = sorted(((lower-start)/slope, (upper-start)/slope))
                low, high = max(low, bounds[0]), min(high, bounds[1])
        intervals = [(low, high)] if high > low else []
        square = arm @ arm
        for center in (c[boundary], d[boundary]):
            delta = a-center
            middle = -float(arm @ delta) / square
            discriminant = middle**2 - (delta @ delta-margin**2)/square
            if discriminant > 0:
                reach = math.sqrt(discriminant)
                low, high = max(0, middle-reach), min(1, middle+reach)
                if high > low:
                    intervals.append((low, high))
        removed.setdefault(int(index), []).extend(intervals)
    result = []
    untouched = np.ones(len(segments), bool)
    for index, intervals in removed.items():
        untouched[index] = False
        a, b = segments[index]
        low = 0.0
        for start, end in sorted(intervals) + [(1.0, 1.0)]:
            if start - low > 1e-9:
                result.append([a+low*(b-a), a+start*(b-a)])
            low = max(low, end)
    return np.concatenate((segments[untouched], np.array(result).reshape(-1, 2, 2)))


def segments(garment, piece_id):
    """Return Segments for every row on this piece, clipped to cloth and holes.

    Rows meet with miter joins. Each connected run shares a dash phase, with a
    slightly adjusted pitch to fit a whole number of dashes. Collapsed offset
    stretches are omitted. Thread dimensions do not depend on particle distance.
    """
    piece = garment.piece(piece_id)
    positions, thickness, colors, ids = [], [], [], []
    owners = {e.id: e for e in editing.piece_edges(piece)}
    present = [s for s in garment.stitches if any(span.edge in owners for span in s.spans)]
    if not present:
        return Segments(np.empty((0, 2, 2)), np.empty(0), np.empty((0, 3)), np.array([], dtype=str))
    tolerance = min(0.00002, min(s.thickness for s in present) / 8)
    loops = [_path(piece, piece.outline, tolerance)]
    loops += [_path(piece, line.edges, tolerance) for line in piece.lines if line.hole]
    outline = {e.id for e in piece.outline}
    winding = 1 if shaping._path_signed_area(piece, piece.outline) > 0 else -1
    extent = float(np.linalg.norm(np.ptp(loops[0], axis=0)))
    for stitch in present:
        runs = []
        for span in stitch.spans:
            edge = owners.get(span.edge)
            if edge is None:
                continue
            curve = editing.edge_curve(piece, edge)
            ts = curves.fraction_to_t(curve, [span.start, span.end])
            part = curves.flatten(curves.subcurve(curve, *map(float, ts)), tolerance)
            direction = 1 if span.end > span.start else -1
            side = winding * direction if span.edge in outline else direction
            boundary = span.edge in outline
            if runs and runs[-1][1:] == (side, boundary) and np.linalg.norm(runs[-1][0][-1] - part[0]) < 1e-9:
                runs[-1] = (np.concatenate((runs[-1][0], part[1:])), side, boundary)
            else:
                runs.append((part, side, boundary))
        if (len(runs) > 1 and runs[-1][1:] == runs[0][1:]
                and np.linalg.norm(runs[-1][0][-1] - runs[0][0][0]) < 1e-9):
            runs[0] = (np.concatenate((runs[-1][0], runs[0][0][1:])), *runs[0][1:])
            runs.pop()
        for path, side, boundary in runs:
            for row in range(stitch.rows):
                amount = stitch.offset + math.copysign(row * stitch.spacing, stitch.offset or 1)
                if abs(amount) > extent:
                    continue
                for offset in _offset(path, amount * side):
                    dashed = _dashes(offset, stitch.length, stitch.gap)
                    clipped = _clip(dashed, loops, stitch.thickness / 2 + tolerance,
                                    max(0, amount - tolerance * 3)
                                    if boundary and np.linalg.norm(path[0] - path[-1]) < 1e-9 else 0)
                    if len(clipped):
                        positions.append(clipped)
                        thickness.extend([stitch.thickness] * len(clipped))
                        colors.extend([stitch.color] * len(clipped))
                        ids.extend([stitch.id] * len(clipped))
    return Segments(np.concatenate(positions) if positions else np.empty((0, 2, 2)),
                    np.array(thickness), np.array(colors).reshape(-1, 3), np.array(ids))


def pick(garment, pointer, reach):
    """Pick the nearest visible dash within reach."""
    from .picking import Hit
    best = None
    for piece in reversed(garment.pieces):
        local = editing.to_local(piece, pointer)
        data = segments(garment, piece.id)
        if not len(data.positions):
            continue
        distance = polylines.point_segment_distance(local, data.positions[:, 0], data.positions[:, 1])
        index = int(distance.argmin())
        if distance[index] <= reach and (best is None or distance[index] < best[0]):
            best = distance[index], Hit('stitch', str(data.ids[index]), piece.id, tuple(pointer))
    return best[1] if best else None


from .sizes import bind as _bind_sizes
_bind_sizes(globals(), shared=('add_stitch', 'set_stitch', 'delete_stitches'))
