# SPDX-License-Identifier: Apache-2.0
"""Symmetric editing about a piece's local Y axis."""

import copy
import math

import numpy as np

from . import curves, editing, mirroring, placement, shaping
from .document import Edge, Notch, Span, piece_edges
from .editing import EditError, MIN_LENGTH, _vec, edge_curve

TOLERANCE = 0.0005
_NEW_TOLERANCE = 0.0001
_FLIP = np.array([-1.0, 1.0])


def require_asymmetric(piece):
    if piece.symmetry is not None:
        raise EditError(f"Turn off symmetric editing of {piece.name} first")


def _require_unlinked(garment, piece):
    link = editing.linked_partner(garment, piece)
    if link:
        raise EditError(f"Turn off the shape link with {link[1].name} first")


def _curve_gap(a, b):
    if len(a) != len(b):
        a = curves.line_to_cubic(a) if curves.is_line(a) else a
        b = curves.line_to_cubic(b) if curves.is_line(b) else b
    difference = a - b
    power = curves._power_basis(difference)
    slope = np.polynomial.polynomial.polyder(power)
    dot = sum(np.convolve(power[:, k], slope[:, k]) for k in (0, 1))
    ts = np.concatenate([[0.0, 1.0], curves._roots_in_unit_interval(dot)])
    return float(np.linalg.norm(curves.evaluate(difference, ts), axis=1).max())


def _path_error(piece, ours, theirs, forward=False):
    return max(_curve_gap(edge_curve(piece, a) * _FLIP,
                          edge_curve(piece, b) if forward else edge_curve(piece, b)[::-1])
               for a, b in zip(ours, theirs))


def _extend(ids, added):
    if added is None or any(a in ids and ids[a] != b for a, b in added.items()):
        return None
    result = {**ids, **added}
    if any(b in result and result[b] != a for a, b in result.items()):
        return None
    result.update({b: a for a, b in list(result.items())})
    return result


def _complete_match(piece, ids, tolerance, reversals=None):
    remaining = {line.id: line for line in piece.lines}
    error = 0.0
    while remaining:
        line = next(iter(remaining.values()))
        best = None
        for other in remaining.values():
            if (line.closed, line.hole, line.fold, len(line.edges)) != (other.closed, other.hole, other.fold, len(other.edges)):
                continue
            orders = [other.edges[i:] + other.edges[:i] for i in range(len(other.edges) if other.closed else 1)]
            forward_orders = [(path, True) for path in orders]
            orders = [(list(reversed(path)), False) for path in orders]
            if reversals is not None and line.id != other.id:
                orders += forward_orders
            if line.id == other.id and all(abs(piece.points[p][0]) <= tolerance for e in line.edges for p in (e.start, e.end)):
                orders.append((other.edges, True))
            for path, forward in orders:
                added = mirroring._path_ids(line.edges, path, {}, reverse=not forward)
                if added is not None:
                    added[line.id] = other.id
                candidate = _extend(ids, added)
                if candidate is None:
                    continue
                gap = _path_error(piece, line.edges, path, forward)
                if best is None or gap < best[0]:
                    best = gap, candidate, other.id, forward
        if best is None:
            return None, math.inf
        gap, ids, other_id, forward = best
        if forward and other_id != line.id:
            mirroring._reverse_path(None, piece, remaining[other_id].edges)
            reversals.append(other_id)
        error = max(error, gap)
        remaining.pop(line.id)
        remaining.pop(other_id, None)
    edges = {e.id: e for e in piece_edges(piece)}
    remaining = {n.id: n for n in piece.notches}
    while remaining:
        notch = next(iter(remaining.values()))
        target = ids[notch.edge]
        edge = edges[notch.edge]
        forward = (target == edge.id and ids[edge.start] == edge.start)
        fraction = notch.position if forward else 1 - notch.position
        choices = [n for n in remaining.values() if n.edge == target]
        if not choices:
            return None, math.inf
        other = min(choices, key=lambda n: abs(n.position - fraction))
        error = max(error, abs(other.position - fraction) * curves.length(edge_curve(piece, edges[target])))
        ids[notch.id], ids[other.id] = other.id, notch.id
        remaining.pop(notch.id)
        remaining.pop(other.id, None)
    return ids, error


def _outline_match(piece, shift):
    edges = piece.outline
    return mirroring._path_ids(edges, [edges[(shift - i) % len(edges)] for i in range(len(edges))], {}, reverse=True)


def rematch(piece, garment, tolerance=1e-7):
    """Repair IDs after changing symmetric topology without moving the frame."""
    best = None
    notches = piece.notches
    old_ids = piece.symmetry or {}
    piece.notches = []
    for shift in range(len(piece.outline)):
        other = [piece.outline[(shift - i) % len(piece.outline)] for i in range(len(piece.outline))]
        gap = _path_error(piece, piece.outline, other)
        if gap > tolerance:
            continue
        ids, gap = _complete_match(piece, _outline_match(piece, shift), tolerance)
        if ids is not None and gap <= tolerance:
            best = ids
            break
    piece.notches = notches
    if best is None:
        raise EditError("The halves do not match")
    kept = {n.id: n for n in notches}
    done = set()
    edges = {e.id: e for e in piece_edges(piece)}
    for notch in notches:
        if notch.id in done:
            continue
        other_id = old_ids.get(notch.id)
        if other_id not in kept:
            continue
        other = kept[other_id]
        if other is notch and best[notch.edge] != notch.edge:
            other = Notch(garment.new_id("notch"), best[notch.edge], 1 - notch.position)
            piece.notches.append(other)
            kept[other.id] = other
        other.edge = best[notch.edge]
        edge = edges[notch.edge]
        forward = best[edge.id] == edge.id and best[edge.start] == edge.start
        other.position = notch.position if forward else 1 - notch.position
        best[notch.id], best[other.id] = other.id, notch.id
        done.update((notch.id, other.id))
    piece.notches = [n for n in notches if n.id in best]
    from . import buttons
    buttons.symmetrize(garment, piece, best)
    piece.symmetry = best
    exact(piece)


def exact(piece):
    """Average matching geometry, eliminating rounding differences."""
    ids = piece.symmetry
    done = set()
    for pid in piece.points:
        if pid in done:
            continue
        other = ids[pid]
        pos = (np.array(piece.points[pid]) + np.array(piece.points[other]) * _FLIP) / 2
        piece.points[pid], piece.points[other] = _vec(pos), _vec(pos * _FLIP)
        done.update((pid, other))
    edges = {e.id: e for e in piece_edges(piece)}
    done.clear()
    for edge in edges.values():
        if edge.id in done:
            continue
        other = edges[ids[edge.id]]
        if edge.seam_allowance != other.seam_allowance:
            raise EditError(f"The halves have different seam allowances on {edge.id} and {other.id}")
        forward = edge.id == other.id and ids[edge.start] == edge.start
        if edge.start_handle is not None or other.start_handle is not None:
            a = edge_curve(piece, edge)
            a = curves.line_to_cubic(a) if curves.is_line(a) else a
            b = edge_curve(piece, other)
            b = curves.line_to_cubic(b) if curves.is_line(b) else b
            shape = (a + (b if forward else b[::-1]) * _FLIP) / 2
            editing._set_handles(edge, shape)
            editing._set_handles(other, (shape if forward else shape[::-1]) * _FLIP)
        done.update((edge.id, other.id))
    notches = {n.id: n for n in piece.notches}
    done.clear()
    for notch in piece.notches:
        if notch.id in done:
            continue
        other = notches[ids[notch.id]]
        edge = edges[notch.edge]
        forward = ids[edge.id] == edge.id and ids[edge.start] == edge.start
        position = (notch.position + (other.position if forward else 1 - other.position)) / 2
        notch.position, other.position = position, position if forward else 1 - position
        done.update((notch.id, other.id))


def _frame(piece, normal, origin):
    """Put local Y on the axis through `origin`. Returns the turn."""
    basis = np.array([normal, [-normal[1], normal[0]]]).T
    angle = math.atan2(normal[1], normal[0])
    if np.allclose(origin, 0, atol=1e-12, rtol=0) and abs(angle) < 1e-12:
        return 0.0
    position = editing.to_table(piece, origin)
    piece.points = {pid: _vec((np.array(pos) - origin) @ basis) for pid, pos in piece.points.items()}
    for edge in piece_edges(piece):
        if edge.start_handle is not None:
            edge.start_handle = _vec(np.array(edge.start_handle) @ basis)
            edge.end_handle = _vec(np.array(edge.end_handle) @ basis)
    piece.layout.position = _vec(position)
    piece.layout.rotation = math.remainder(piece.layout.rotation + angle, math.tau)
    piece.grain = math.remainder(piece.grain - angle, math.tau)
    return angle


def _marks_gap(piece):
    marks = [mirroring._samples(piece, line.edges) for line in piece.lines]
    edges = {e.id: e for e in piece_edges(piece)}
    for notch in piece.notches:
        curve = edge_curve(piece, edges[notch.edge])
        marks.append(curves.evaluate(curve, curves.fraction_to_t(curve, notch.position))[None])
    if not marks:
        return 0.0
    marks = np.concatenate(marks)
    return float(np.linalg.norm(marks[:, None] * _FLIP - marks[None], axis=2).min(axis=1).max())


def _make_symmetric(garment, piece_id):
    piece = garment.piece(piece_id)
    _require_unlinked(garment, piece)
    if piece.symmetry is not None:
        return
    points = mirroring._samples(piece, piece.outline)
    center = points.mean(axis=0)
    candidates = []
    best_gap = math.inf
    for shift in range(len(piece.outline)):
        other = [piece.outline[(shift - i) % len(piece.outline)] for i in range(len(piece.outline))]
        target = np.concatenate([curves.evaluate(edge_curve(piece, e), np.linspace(1, 0, 5)) for e in other])
        u, _, vt = np.linalg.svd((points - center).T @ (target - center))
        u[:, -1] *= -np.linalg.det(u @ vt)
        reflection = (u @ vt).T
        _, vectors = np.linalg.eigh(reflection)
        normal = vectors[:, 0]
        if normal[0] < 0 or (abs(normal[0]) < 1e-12 and normal[1] < 0):
            normal = -normal
        for local_y in (True, False):
            n = np.array([1.0, 0.0]) if local_y else normal
            origin = np.zeros(2) if local_y else n * (center @ n)
            temp = copy.deepcopy(piece)
            _frame(temp, n, origin)
            gap = _path_error(temp, temp.outline, [temp.outline[(shift - i) % len(temp.outline)] for i in range(len(temp.outline))])
            reversals = []
            ids, marks_gap = _complete_match(temp, _outline_match(temp, shift), TOLERANCE, reversals)
            diagnostic = marks_gap
            if not math.isfinite(diagnostic):
                diagnostic = _marks_gap(temp)
            best_gap = min(best_gap, max(gap, diagnostic))
            if ids is not None and max(gap, marks_gap) <= TOLERANCE:
                table_angle = math.remainder(piece.layout.rotation + math.atan2(n[1], n[0]), math.pi)
                candidates.append(((not local_y, abs(table_angle), max(gap, marks_gap)), n, origin, ids, reversals))
    if not candidates:
        amount = f"{best_gap * 1000:.3f} mm"
        raise EditError(f"The halves of {piece.name} do not match ({amount} for the best axis)")
    _, normal, origin, ids, reversals = min(candidates, key=lambda c: c[0])
    placement.move_origin(garment, piece, origin, _frame(piece, normal, origin))
    for line in piece.lines:
        if line.id in reversals:
            mirroring._reverse_path(garment, piece, line.edges)
    from . import buttons
    buttons.symmetrize(garment, piece, ids)
    piece.symmetry = ids
    exact(piece)


def make_symmetric(garment, piece_id):
    """Find a matching outline axis and make both halves exactly symmetric."""
    return shaping._apply(garment, lambda g, check: _make_symmetric(g, piece_id))


def clear_symmetry(garment, piece_ids):
    """Stop repeating edits within these pieces."""
    for pid in piece_ids:
        garment.piece(pid).symmetry = None


def _unfold(garment, piece_id, edge_id):
    piece = garment.piece(piece_id)
    _require_unlinked(garment, piece)
    require_asymmetric(piece)
    edge = next((e for e in piece.outline if e.id == edge_id), None)
    if edge is None or edge.start_handle is not None:
        raise EditError("Select a straight outline edge to unfold")
    a, b = np.array(piece.points[edge.start]), np.array(piece.points[edge.end])
    tangent = b - a
    tangent /= np.linalg.norm(tangent)
    normal = np.array([tangent[1], -tangent[0]])
    basis = np.array([normal, tangent]).T
    bounds = [curves.bounds((edge_curve(piece, e) - a) @ basis) for e in piece_edges(piece)]
    if min(low[0] for low, _ in bounds) < -MIN_LENGTH and max(high[0] for _, high in bounds) > MIN_LENGTH:
        raise EditError("The rest of the piece must lie on one side of the fold edge")
    if normal[0] < 0:
        normal = -normal
    origin = normal * (a @ normal)
    placement.move_origin(garment, piece, origin, _frame(piece, normal, origin))
    fold_points = {p for p, pos in piece.points.items() if abs(pos[0]) < MIN_LENGTH}
    for pid in fold_points:
        piece.points[pid] = (0.0, piece.points[pid][1])
    fold_edges = {e.id for e in piece.outline if np.abs(edge_curve(piece, e)[:, 0]).max() < MIN_LENGTH}
    on_fold = [line for line in piece.lines if all(abs(x) < MIN_LENGTH for e in line.edges for x, y in edge_curve(piece, e))]
    dropped = fold_edges | {e.id for line in on_fold for e in line.edges}
    editing._drop_edges(garment, piece, dropped)
    piece.lines[:] = [line for line in piece.lines if line not in on_fold]
    used = {p for e in piece_edges(piece) if e.id not in dropped for p in (e.start, e.end)}
    piece.points = {p: pos for p, pos in piece.points.items() if p in used}
    ids = {p: p if p in fold_points else garment.new_id("point") for p in piece.points}
    piece.points.update({ids[p]: (-pos[0], pos[1]) for p, pos in list(piece.points.items())})

    def mirror_path(edges):
        result = []
        for e in reversed(edges):
            new = Edge(garment.new_id("edge"), ids[e.end], ids[e.start],
                       None if e.end_handle is None else _vec(np.array(e.end_handle) * _FLIP),
                       None if e.start_handle is None else _vec(np.array(e.start_handle) * _FLIP),
                       e.seam_allowance, e.pucker)
            ids[e.id] = new.id
            result.append(new)
        return result

    index = piece.outline.index(edge)
    ordered = piece.outline[index + 1:] + piece.outline[:index]
    rest = [e for e in ordered if e.id not in fold_edges]
    if any(a.end != b.start for a, b in zip(rest, rest[1:])):
        raise EditError("The fold must be one connected stretch of the outline")
    piece.outline[:] = rest + mirror_path(rest)
    for line in list(piece.lines):
        mirrored = mirror_path(line.edges)
        ends = line.edges[0].start in fold_points, line.edges[-1].end in fold_points
        if any(ends):
            outline_points = {e.start for e in rest} | {rest[-1].end}
            if any(pid in outline_points for pid in (line.edges[0].start, line.edges[-1].end) if pid in fold_points):
                raise EditError("A line ending at a fold corner cannot join its image inside the piece")
            if line.closed or line.hole:
                raise EditError("A closed line touching the fold cannot be unfolded")
            if all(ends):
                line.edges += mirrored
                line.closed = True
            elif ends[1]:
                line.edges += mirrored
            else:
                line.edges = mirrored + line.edges
            ids[line.id] = line.id
        else:
            other = copy.deepcopy(line)
            other.id, other.edges = garment.new_id("line"), mirrored
            ids[line.id] = other.id
            piece.lines.append(other)
    for notch in list(piece.notches):
        other = Notch(garment.new_id("notch"), ids[notch.edge], 1 - notch.position)
        ids[notch.id] = other.id
        piece.notches.append(other)
    for attachment in [*garment.attachments, *garment.elastics]:
        attachment.spans += [Span(ids[s.edge], 1 - s.end, 1 - s.start)
                             for s in reversed(attachment.spans) if s.edge in ids]
    for stitch in [*garment.stitches, *garment.trims]:
        stitch.spans += [Span(ids[s.edge], 1 - s.end, 1 - s.start)
                         for s in reversed(stitch.spans) if s.edge in ids]
    from . import buttons
    buttons.symmetrize(garment, piece, ids)
    piece.symmetry = {**ids, **{b: a for a, b in ids.items()}}
    exact(piece)
    return piece.id


def unfold(garment, piece_id, edge_id):
    """Join a half pattern to its mirror at a straight outline edge.

    Lines along the fold, notches on it and seam spans on it disappear.
    Lines ending there join their images; held spans extend onto the mirror.
    Other seam spans stay on the original half.
    """
    return shaping._apply(garment, lambda g, check: _unfold(g, piece_id, edge_id))


def image_fraction(piece, edge_id, fraction):
    edge = next(e for e in piece_edges(piece) if e.id == edge_id)
    forward = piece.symmetry[edge_id] == edge_id and piece.symmetry[edge.start] == edge.start
    return fraction if forward else 1 - fraction


def new_line_shape(shape, closed):
    """An exactly symmetric copy of a new line, or None for separate images."""
    n = len(shape)
    candidates = []
    for shift in range(n) if closed else [n - 1]:
        image = [shape[(shift - i) % n][::-1] * _FLIP for i in range(n)]
        gap = max(_curve_gap(a, b) for a, b in zip(shape, image))
        if gap <= _NEW_TOLERANCE:
            candidates.append((gap, image))
    if max(abs(c[:, 0]).max() for c in shape) * 2 <= _NEW_TOLERANCE:
        image = [c * _FLIP for c in shape]
        candidates.append((0, image))
    if not candidates:
        return None
    _, image = min(candidates, key=lambda c: c[0])
    result = []
    for a, b in zip(shape, image):
        if len(a) != len(b):
            a = curves.line_to_cubic(a) if curves.is_line(a) else a
            b = curves.line_to_cubic(b) if curves.is_line(b) else b
        result.append((a + b) / 2)
    return result


def snap_axis(piece, position, reach):
    """Snap a table position near the symmetric editing axis."""
    if piece.symmetry is not None:
        local = editing.to_local(piece, position)
        if abs(local[0]) <= reach:
            return editing.to_table(piece, (0.0, local[1]))
    return position


from .sizes import bind as _bind_sizes
_bind_sizes(globals(), shared=('make_symmetric', 'clear_symmetry', 'unfold'))
