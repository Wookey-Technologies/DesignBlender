# SPDX-License-Identifier: Apache-2.0
"""Internal lines, holes, folds and notches, with shape-linked edits.

Only open ends may attach to the outline; other geometry stays inside cloth,
clear of boundaries and lines by MIN_LENGTH. Open lines may share an attachment.
Refused edits leave the document unchanged; line_to_piece creates one piece.
"""

import copy
import math
from functools import lru_cache

import numpy as np

from . import curves, editing, polylines
from .document import Edge, Fold, InternalLine, Notch
from .editing import EditError, MIN_LENGTH

_FLATTEN_TOL = 5e-6  # m
_FOLD_DIRECTIONS = ("mountain", "valley")


def expand_selection(garment, ids):
    """Include the edges of selected internal lines."""
    wanted = set(ids)
    for piece in garment.pieces:
        for line in piece.lines:
            if line.id in wanted:
                wanted.update(e.id for e in line.edges)
    return wanted


def _find(garment, item_id, collection):
    for piece in garment.pieces:
        for item in [piece] if collection == "pieces" else getattr(piece, collection):
            if item.id == item_id:
                return piece, item
    raise EditError(f"Unknown {item_id}")


def _targets(garment, item_ids, collection):
    targets = dict.fromkeys(item_ids)
    for item_id in list(targets):
        piece, item = _find(garment, item_id, collection)
        targets[item_id] = piece, item
        if piece.symmetry is not None:
            other_id = piece.symmetry[item_id]
            targets[other_id] = _find(garment, other_id, collection)
        link = editing.linked_partner(garment, piece)
        if link:
            pair, partner = link
            other_id = editing._partner_ids(pair, piece)[item_id]
            targets[other_id] = _find(garment, other_id, collection)
    return targets.values()


def _check_fraction(value, label="Position along an edge"):
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise EditError(f"{label} must be from 0 to 1")
    return float(value)


@lru_cache(maxsize=512)
def _sample(control_points, spacing=None):
    curve = np.array(control_points)
    length = curves.length(curve)
    poly = (curves.sample(curve, max(1, round(length / spacing))) if spacing and not curves.is_line(curve)
            else curves.flatten(curve, _FLATTEN_TOL))
    return poly, length


def _polyline(local_curves, splits=None, spacing=None):
    runs = []
    for i, curve in enumerate(local_curves):
        cuts = (splits or {}).get(i, ())
        ts = curves.fraction_to_t(curve, [0.0, *cuts, 1.0]) if cuts else [0.0, 1.0]
        for t0, t1 in zip(ts, ts[1:]):
            if t1 <= t0:
                continue
            part = curves.subcurve(curve, t0, t1)
            runs.append(_sample(tuple(map(tuple, part)), spacing)[0])
    return np.concatenate([run[:-1] for run in runs] + [runs[-1][-1:]])


def _path(piece, edges, splits=None, spacing=None):
    cuts = {i: splits[e.id] for i, e in enumerate(edges) if splits and e.id in splits}
    return _polyline([editing.edge_curve(piece, e) for e in edges], cuts, spacing)


def _check_self(local_curves, closed, poly):
    samples = [_sample(tuple(map(tuple, c))) for c in local_curves]
    if any(length < MIN_LENGTH for _, length in samples):
        raise EditError("Two points of the line are at the same place")
    corners = np.array([c[0] for c in local_curves] + ([] if closed else [local_curves[-1][-1]]))
    i, j = np.triu_indices(len(corners), 1)
    if (np.linalg.norm(corners[i] - corners[j], axis=1) < MIN_LENGTH).any():
        raise EditError("Two points of the line are at the same place")
    owner = np.concatenate([np.full(len(run) - 1, k) for k, (run, _) in enumerate(samples)])
    if polylines.self_intersects(poly[:-1] if closed else poly, closed, MIN_LENGTH, owner):
        raise EditError("The internal line crosses itself")


def _check_paths(piece, poly, closed, specs, splits, spacing=None, junctions=()):
    attached = [spec[2] for spec in specs if spec[0] != "free"]
    ends = [poly[0]] if closed else [spec[2] for spec in specs if spec[0] == "free"]
    points = np.concatenate([poly[1:-1], (poly[:-1] + poly[1:]) / 2, np.asarray(ends).reshape(-1, 2)])
    outline = _path(piece, piece.outline, splits, spacing)
    if not polylines.contains(outline, points).all():
        raise EditError("The internal line must stay inside the piece")
    if polylines.collide(poly, outline, MIN_LENGTH, attached):
        raise EditError("The internal line cannot cross or touch the outline")
    for other in piece.lines:
        path = _path(piece, other.edges, splits, spacing)
        if other.hole and polylines.contains(path, points).any():
            raise EditError("The internal line cannot enter a hole")
        other_points = {p for e in other.edges for p in (e.start, e.end)}
        shared = [pos for kind, ref, pos in specs if kind == "point" and ref in other_points and not other.hole]
        shared += [pos for kind, ref, pos in specs if kind == "edge" and ref[0] in {e.id for e in other.edges} and not other.hole]
        shared += [piece.points[pid] for pid in junctions if pid in other_points and not other.hole]
        if polylines.collide(poly, path, MIN_LENGTH, shared):
            raise EditError("The internal line crosses another internal line")


def _check_geometry(garment, piece, local_curves, closed, specs=()):
    targets = [(piece, local_curves, specs)]
    if piece.symmetry is not None:
        from . import symmetry
        shape = symmetry.new_line_shape(local_curves, closed)
        if shape is None:
            image = [c[::-1] * (-1, 1) for c in reversed(local_curves)]
            if polylines.collide(_polyline(local_curves), _polyline(image), MIN_LENGTH):
                raise EditError("The internal line crosses another internal line")
            ids = piece.symmetry
            other_specs = [(kind, ids[ref] if kind == "point" else
                            (ids[ref[0]], symmetry.image_fraction(piece, ref[0], ref[1])) if kind == "edge" else None,
                            pos * (-1, 1)) for kind, ref, pos in reversed(specs)]
            targets.append((piece, image, other_specs))
        else:
            targets[0] = piece, shape, specs
    link = editing.linked_partner(garment, piece)
    if link:
        pair, partner = link
        ids = editing._partner_ids(pair, piece)
        other_specs = [(kind, ids[ref] if kind == "point" else (ids[ref[0]], ref[1]) if kind == "edge" else None,
                        pos * (-1, 1)) for kind, ref, pos in specs]
        targets.append((partner, [c * (-1, 1) for c in local_curves], other_specs))
    for piece, local_curves, specs in targets:
        splits = {}
        for kind, ref, _ in specs:
            if kind == "edge":
                splits.setdefault(ref[0], []).append(ref[1])
        for cuts in splits.values():
            cuts.sort()
        poly = _polyline(local_curves)
        _check_self(local_curves, closed, poly)
        _check_paths(piece, poly, closed, specs, splits)
        spacing = piece.particle_distance or garment.particle_distance
        sampled = _polyline(local_curves, spacing=spacing)
        try:
            if closed and polylines.self_intersects(sampled[:-1], True):
                raise EditError("The sampled line crosses itself")
            _check_paths(piece, sampled, closed, specs, splits, spacing)
        except EditError as error:
            raise EditError("Reduce the particle distance or move the line farther from curved boundaries") from error


def check_line(garment, piece_id, places, closed=False):
    """Validate add_line arguments without changing the garment."""
    return _check_line(garment, piece_id, places, closed)


def _check_line(garment, piece_id, places, closed=False, internal=False):
    piece, _ = _find(garment, piece_id, "pieces")
    places = list(places)
    minimum = 3 if closed else 2
    if len(places) < minimum:
        raise EditError(f"A {'closed' if closed else 'internal'} line needs at least {minimum} points")

    edges = piece.outline + [e for line in piece.lines if internal and not line.hole for e in line.edges]
    outline_points = {point for e in edges for point in (e.start, e.end)}
    outline_edges = {e.id: e for e in edges}
    specs = []
    for index, place in enumerate(places):
        attachment = isinstance(place, str) or isinstance(place[0], str)
        if attachment and (closed or index not in (0, len(places) - 1)):
            raise EditError("Only the ends of an open line can attach to the outline")
        if isinstance(place, str):
            if place not in outline_points:
                raise EditError("Lines can only attach to points on the piece's outline")
            kind, ref, local = "point", place, np.array(piece.points[place])
        elif attachment:
            edge_id, fraction = place
            if edge_id not in outline_edges:
                raise EditError("Lines can only attach to edges of the piece's outline")
            fraction = _check_fraction(fraction)
            edge = outline_edges[edge_id]
            curve = editing.edge_curve(piece, edge)
            total = curves.length(curve)
            point = edge.start if fraction * total <= MIN_LENGTH else edge.end if (1 - fraction) * total <= MIN_LENGTH else None
            if point:
                kind, ref, local = "point", point, np.array(piece.points[point])
            else:
                kind, ref, local = "edge", (edge_id, fraction), curves.evaluate(curve, float(curves.fraction_to_t(curve, fraction)))
        else:
            if not np.isfinite(place).all():
                raise EditError("Line positions must be finite")
            kind, ref, local = "free", None, editing.to_local(piece, place)
        specs.append((kind, ref, local))
    coords = [spec[2] for spec in specs]
    local_curves = [np.array(pair, float) for pair in zip(coords, coords[1:] + (coords[:1] if closed else []))]
    _check_geometry(garment, piece, local_curves, closed, specs)
    return piece, specs, local_curves


def check_curved_line(garment, piece_id, table_curves):
    """Validate a closed loop of table-space curves without changing the garment."""
    piece, _ = _find(garment, piece_id, "pieces")
    local_curves = [editing.to_local(piece, c) for c in table_curves]
    if not all(np.isfinite(c).all() for c in local_curves):
        raise EditError("Curve control points must be finite")
    minimum = 3 if all(curves.is_line(c) for c in local_curves) else 2
    if len(local_curves) < minimum:
        raise EditError(f"A closed line needs at least {minimum} curves")
    for curve, following in zip(local_curves, local_curves[1:] + local_curves[:1]):
        if np.linalg.norm(curve[-1] - following[0]) > MIN_LENGTH:
            raise EditError("Curves of a closed line must connect end to start")
        curve[-1] = following[0]
    _check_geometry(garment, piece, local_curves, True)
    return piece, local_curves


def _attach_edges(garment, specs):
    resolved = {i: ref for i, (kind, ref, _) in enumerate(specs) if kind == "point"}
    cuts = sorted([(ref[0], ref[1], i) for i, (kind, ref, _) in enumerate(specs) if kind == "edge"], reverse=True)
    previous = {}
    for edge_id, fraction, i in cuts:
        piece, path, _ = editing._find_edge(garment, edge_id)
        if piece.symmetry is not None:
            pos = specs[i][2]
            point = next((p for p in {pid for e in path for pid in (e.start, e.end)}
                          if np.linalg.norm(np.array(piece.points[p]) - pos) < MIN_LENGTH), None)
            if point is None:
                edge = min(path, key=lambda e: curves.nearest(editing.edge_curve(piece, e), pos)[2])
                curve = editing.edge_curve(piece, edge)
                t = curves.nearest(curve, pos)[0]
                point = editing.split_edge(garment, edge.id, float(curves.t_to_fraction(curve, t)))[0]
            resolved[i] = point
            continue
        resolved[i] = editing.split_edge(garment, edge_id, fraction / previous.get(edge_id, 1.0))[0]
        previous[edge_id] = fraction
    return resolved


def _make_line(garment, target, shape, closed, attachments):
    coords = [c[0] for c in shape] + ([] if closed else [shape[-1][-1]])
    point_ids = [attachments.get(i) or garment.new_id("point") for i in range(len(coords))]
    target.points.update({pid: editing._vec(pos) for i, (pid, pos) in enumerate(zip(point_ids, coords)) if i not in attachments})
    edges = []
    for i, curve in enumerate(shape):
        edge = Edge(garment.new_id("edge"), point_ids[i], point_ids[(i + 1) % len(point_ids)])
        editing._set_handles(edge, curve)
        edges.append(edge)
    line = InternalLine(garment.new_id("line"), edges, closed=closed)
    target.lines.append(line)
    return line, point_ids


def _insert_line(garment, piece, local_curves, closed, specs=()):
    attached = _attach_edges(garment, specs)

    if piece.symmetry is not None:
        from . import symmetry
        shape = symmetry.new_line_shape(local_curves, closed)
        if shape is not None:
            local_curves = shape
    line, points = _make_line(garment, piece, local_curves, closed, attached)
    if piece.symmetry is not None:
        if shape is None:
            ids = piece.symmetry
            count = len(local_curves) if closed else len(local_curves) + 1
            mirrored_attachments = {(count - i) % count if closed else count - 1 - i: ids[pid]
                                    for i, pid in attached.items()}
            _make_line(garment, piece, [c[::-1] * (-1, 1) for c in reversed(local_curves)], closed, mirrored_attachments)
        symmetry.rematch(piece, garment)
        return line.id
    link = editing.linked_partner(garment, piece)
    if link:
        pair, partner = link
        ids = editing._partner_ids(pair, piece)
        other, other_points = _make_line(garment, partner, [c * (-1, 1) for c in local_curves], closed,
                                   {i: ids[pid] for i, pid in attached.items()})
        own = points + [e.id for e in line.edges] + [line.id]
        theirs = other_points + [e.id for e in other.edges] + [other.id]
        for a, b in zip(own, theirs):
            editing._match(pair, piece, a, b)
    return line.id


def add_line(garment, piece_id, places, closed=False):
    """Add a line from table positions, outline point IDs or (edge ID, fraction) ends."""
    piece, specs, local_curves = check_line(garment, piece_id, places, closed)
    return _insert_line(garment, piece, local_curves, closed, specs)


def add_curved_line(garment, piece_id, table_curves):
    """Add a closed internal line from table-space Bezier curves and return its ID."""
    piece, local_curves = check_curved_line(garment, piece_id, table_curves)
    return _insert_line(garment, piece, local_curves, True)


def add_rectangle(garment, piece_id, corner, opposite):
    """Add a closed rectangular internal line between two table-space corners."""
    return add_curved_line(garment, piece_id, editing.rectangle_curves(corner, opposite))


def add_ellipse(garment, piece_id, corner, opposite):
    """Add a closed elliptical internal line filling the box between two table-space corners."""
    return add_curved_line(garment, piece_id, editing.ellipse_curves(corner, opposite))


def set_hole(garment, line_ids, hole):
    """Turn closed internal lines into holes or back into cloth."""
    targets = list(_targets(garment, line_ids, "lines"))
    if hole:
        for piece, line in targets:
            if not line.closed:
                raise EditError("Only closed lines can be holes")
            path = _path(piece, line.edges)
            outline = _path(piece, piece.outline)
            if not polylines.contains(outline, path[:-1]).all() or polylines.collide(path, outline, MIN_LENGTH):
                raise EditError("A hole must stay inside the piece")
            for other in piece.lines:
                if other.id == line.id:
                    continue
                other_path = _path(piece, other.edges)
                if polylines.contains(path, other_path).any() or polylines.collide(path, other_path, MIN_LENGTH):
                    raise EditError("A hole cannot contain or touch another internal line")
    for _, line in targets:
        line.hole = bool(hole)
        if hole:
            line.fold = Fold()
    from . import buttons
    buttons.reconcile(garment)


def set_fold(garment, line_ids, angle, direction="mountain"):
    """Set the fold angle (0 to pi radians) and direction on internal lines."""
    if not math.isfinite(angle) or not 0.0 <= angle <= math.pi:
        raise EditError("Fold angle must be from 0 to pi")
    if direction not in _FOLD_DIRECTIONS:
        raise EditError("Fold direction must be mountain or valley")
    targets = list(_targets(garment, line_ids, "lines"))
    if any(line.hole for _, line in targets):
        raise EditError("Holes cannot fold")
    for _, line in targets:
        line.fold = Fold(float(angle), direction)


def line_to_piece(garment, line_id):
    """Make one new piece from a closed internal line, lying right over it."""
    piece, line = _find(garment, line_id, "lines")
    if not line.closed:
        raise EditError("Only closed lines can be made into pieces")
    local_curves = [editing.edge_curve(piece, edge) for edge in line.edges]
    name = editing._unused_name({p.name for p in garment.pieces}, f"{piece.name} Cutout")
    new_piece = editing._add_piece(garment, name, local_curves)
    new_piece.print_x, new_piece.print_y = editing._vec(
        np.subtract((piece.print_x, piece.print_y), new_piece.layout.position))
    new_piece.print_angle = piece.print_angle
    new_piece.layout.position = editing._vec(editing.to_table(piece, new_piece.layout.position))
    new_piece.layout.rotation = piece.layout.rotation
    new_piece.grain, new_piece.fabric = piece.grain, piece.fabric
    new_piece.particle_distance = piece.particle_distance
    new_piece.shrink_warp, new_piece.shrink_weft = piece.shrink_warp, piece.shrink_weft
    new_piece.interfacing = copy.deepcopy(piece.interfacing)
    new_piece.layer, new_piece.pressure = piece.layer, piece.pressure
    from .document import Elastic, Span
    mapped = dict(zip((e.id for e in line.edges), (e.id for e in new_piece.outline)))
    for item in list(garment.elastics):
        spans = [Span(mapped[s.edge], s.start, s.end) for s in item.spans if s.edge in mapped]
        if spans:
            garment.elastics.append(Elastic(garment.new_id('elastic'), spans, item.relaxed, item.strength))
    for item in list(garment.trims):
        spans = [Span(mapped[s.edge], s.start, s.end) for s in item.spans if s.edge in mapped]
        if spans:
            other = copy.deepcopy(item)
            other.id, other.spans = garment.new_id('trim'), spans
            garment.trims.append(other)
    return new_piece.id


def add_notch(garment, edge_id, position):
    """Place a notch on an outline or internal edge and return its notch ID."""
    position = _check_fraction(position, "Notch position")
    owners = garment.edge_owners()
    if edge_id not in owners:
        raise EditError(f"Unknown edge {edge_id}")
    piece, _ = owners[edge_id]
    if piece.symmetry is not None:
        from . import symmetry
        other_edge = piece.symmetry[edge_id]
        other_position = symmetry.image_fraction(piece, edge_id, position)
        _, edge = owners[edge_id]
        self_image = (other_edge == edge_id and
                      abs(other_position - position) * curves.length(editing.edge_curve(piece, edge)) <= 0.0001)
        if self_image:
            position = (position + other_position) / 2
        notch = Notch(garment.new_id("notch"), edge_id, position)
        piece.notches.append(notch)
        other = notch if self_image else Notch(garment.new_id("notch"), other_edge, other_position)
        if not self_image:
            piece.notches.append(other)
        piece.symmetry[notch.id], piece.symmetry[other.id] = other.id, notch.id
        return notch.id
    notch = Notch(garment.new_id("notch"), edge_id, position)
    piece.notches.append(notch)
    link = editing.linked_partner(garment, piece)
    if link:
        pair, partner = link
        other_edge = editing._partner_ids(pair, piece)[edge_id]
        other = Notch(garment.new_id("notch"), other_edge, position)
        partner.notches.append(other)
        editing._match(pair, piece, notch.id, other.id)
    return notch.id


def move_notch(garment, notch_id, position):
    """Slide a notch to a new fraction along its edge."""
    position = _check_fraction(position, "Notch position")
    piece, notch = _find(garment, notch_id, "notches")
    if piece.symmetry is not None:
        from . import symmetry
        other = next(n for n in piece.notches if n.id == piece.symmetry[notch_id])
        image = symmetry.image_fraction(piece, notch.edge, position)
        notch.position = (position + image) / 2 if other is notch else position
        other.position = image if other is not notch else notch.position
    else:
        for _, notch in _targets(garment, [notch_id], "notches"):
            notch.position = position


def delete_notches(garment, ids):
    """Remove notches by ID, along with their shape-linked partner notches."""
    existing = {n.id for p in garment.pieces for n in p.notches}
    for piece, notch in list(_targets(garment, set(ids) & existing, "notches")):
        piece.notches.remove(notch)
    for piece in garment.pieces:
        if piece.symmetry is not None:
            existing = {n.id for n in piece.notches}
            piece.symmetry = {a: b for a, b in piece.symmetry.items() if not a.startswith("notch-") or a in existing}
    for pair in garment.pairs:
        if pair.shape:
            editing._forget_missing_matches(garment, pair)


from .sizes import bind as _bind_sizes
_bind_sizes(globals(), shared=('add_line', 'add_curved_line', 'add_rectangle', 'add_ellipse',
                               'set_hole', 'set_fold', 'line_to_piece', 'add_notch', 'move_notch', 'delete_notches'))
