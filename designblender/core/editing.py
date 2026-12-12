# SPDX-License-Identifier: Apache-2.0
"""Pattern editing operations on a garment document.

Each function changes the garment in place and leaves it structurally valid:
seam and attachment spans and notches stay on the same stretch of cloth. A
shape-linked partner piece receives the mirrored edit. A function that cannot do what was
asked raises EditError, with a message for the user, before changing anything.

"Table" coordinates are positions on the pattern table, after `Piece.layout`.
"Local" coordinates are the piece's own frame, where points are stored. A
shape-linked partner is the mirror image across its local Y axis.
"""

import copy
import dataclasses
import math
import re

import numpy as np

from . import curves
from .document import Edge, Layout, Pair, Piece, Span, piece_edges

# Points closer together than this are treated as the same place.
MIN_LENGTH = 1e-5  # m


class EditError(ValueError):
    """The edit is not possible. The message is written for the user."""


# --- Geometry access ----------------------------------------------------------


def _vec(value):
    return (float(value[0]), float(value[1]))


def edge_curve(piece, edge):
    """Local control points of an edge, as core.curves expects them."""
    start, end = np.array(piece.points[edge.start]), np.array(piece.points[edge.end])
    if edge.start_handle is None:
        return np.array([start, end])
    return np.array([start, start + edge.start_handle, end + edge.end_handle, end])


def _set_handles(edge, curve):
    """Take an edge's handles from a curve between the edge's end points."""
    if curves.is_line(curve):
        edge.start_handle = edge.end_handle = None
    else:
        edge.start_handle = _vec(curve[1] - curve[0])
        edge.end_handle = _vec(curve[2] - curve[3])


def _rotation(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]])


def to_table(piece, points):
    """Convert local points to table coordinates."""
    return np.asarray(points, dtype=float) @ _rotation(piece.layout.rotation).T + piece.layout.position


def to_local(piece, points):
    """Convert table points to the piece's local coordinates."""
    return (np.asarray(points, dtype=float) - piece.layout.position) @ _rotation(piece.layout.rotation)


# --- Lookup -------------------------------------------------------------------


def _paths(piece):
    """Yield (edges, closed, line) for the outline, where line is None, and each line."""
    yield piece.outline, True, None
    for line in piece.lines:
        yield line.edges, line.closed, line


def _find_edge(garment, edge_id):
    """Return (piece, path containing the edge, index in the path)."""
    for piece in garment.pieces:
        for edges, _, _ in _paths(piece):
            for i, edge in enumerate(edges):
                if edge.id == edge_id:
                    return piece, edges, i
    raise KeyError(edge_id)


def _find_point(garment, point_id):
    for piece in garment.pieces:
        if point_id in piece.points:
            return piece
    raise KeyError(point_id)


def linked_partner(garment, piece):
    """Return (pair, partner piece) if the piece's shape is linked, else None."""
    for pair in garment.pairs:
        if pair.shape and piece.id in (pair.a, pair.b):
            return pair, garment.piece(pair.b if piece.id == pair.a else pair.a)
    return None


def _partner_ids(pair, piece):
    """Map the piece's IDs to its partner's."""
    if piece.id == pair.a:
        return dict(pair.match)
    return {b: a for a, b in pair.match.items()}


def _match(pair, piece, own_id, partner_id):
    if piece.id == pair.a:
        pair.match[own_id] = partner_id
    else:
        pair.match[partner_id] = own_id


def _forget_missing_matches(garment, pair):
    """Drop matches for parts that an edit removed from both pieces."""
    piece = garment.piece(pair.a)
    parts = set(piece.points) | {e.id for e in piece_edges(piece)}
    parts |= {line.id for line in piece.lines} | {n.id for n in piece.notches}
    parts |= {item.id for item in piece.buttons + piece.buttonholes + piece.hardware}
    pair.match = {a: b for a, b in pair.match.items() if a in parts}


def _mirror_geometry(garment, piece, point_ids=None, edge_ids=None, handle=None):
    """Repeat point and handle edits on a partner or on images in this piece."""
    from . import buttons
    if piece.symmetry is not None:
        _mirror_within(piece, point_ids, edge_ids, handle)
        buttons.reconcile(garment)
        return
    link = linked_partner(garment, piece)
    if link is None:
        buttons.reconcile(garment)
        return
    pair, partner = link
    ids = _partner_ids(pair, piece)
    for point_id, (x, y) in piece.points.items():
        partner.points[ids[point_id]] = (-x, y)
    partner.seam_allowance = piece.seam_allowance
    partner_edges = {e.id: e for e in piece_edges(partner)}
    for edge in piece_edges(piece):
        other = partner_edges[ids[edge.id]]
        other.seam_allowance = edge.seam_allowance
        for name in ("start_handle", "end_handle"):
            handle = getattr(edge, name)
            setattr(other, name, None if handle is None else (-handle[0], handle[1]))

    from . import hardware
    hardware.mirror(garment, piece)
    buttons.mirror(garment, piece)
    from . import steam
    steam.mirror(garment, piece)
    buttons.reconcile(garment)


def _mirror_within(piece, point_ids=None, edge_ids=None, handle=None):
    ids = piece.symmetry
    done = set()
    points = list(piece.points) if point_ids is None else point_ids
    for pid in points:
        if pid in done:
            continue
        other = ids[pid]
        x, y = piece.points[pid]
        if pid == other:
            piece.points[pid] = (0.0, y)
        else:
            piece.points[other] = (-x, y)
        done.update((pid, other))
    edges = {e.id: e for e in piece_edges(piece)}
    active = list(edges) if edge_ids is None else edge_ids
    done.clear()
    for eid in active:
        if eid in done:
            continue
        edge, other = edges[eid], edges[ids[eid]]
        other.seam_allowance = edge.seam_allowance
        if edge.id == other.id:
            if edge.start_handle is not None:
                if ids[edge.start] == edge.start:
                    edge.start_handle = (0.0, edge.start_handle[1])
                    edge.end_handle = (0.0, edge.end_handle[1])
                elif handle is not None:
                    own = getattr(edge, handle)
                    setattr(edge, "end_handle" if handle == "start_handle" else "start_handle", (-own[0], own[1]))
                else:
                    a, b = edge.start_handle, edge.end_handle
                    h = ((a[0] - b[0]) / 2, (a[1] + b[1]) / 2)
                    edge.start_handle, edge.end_handle = h, (-h[0], h[1])
        else:
            for own_name, other_name in (("start_handle", "end_handle"), ("end_handle", "start_handle")):
                h = getattr(edge, own_name)
                setattr(other, other_name, None if h is None else (-h[0], h[1]))
        done.update((eid, other.id))


def copy_pieces(garment, piece_ids):
    """A garment to preview geometry edits of some pieces on.

    Only those pieces and their shape-linked partners are copied. Everything
    else is shared with the original, so do not add or remove anything.
    """
    if any(p.buttons or p.buttonholes or p.pins or p.hardware or p.tack_points for p in garment.pieces):
        return copy.deepcopy(garment)
    touched = set(piece_ids)
    for piece_id in piece_ids:
        link = linked_partner(garment, garment.piece(piece_id))
        if link:
            touched.add(link[1].id)
    pieces = [copy.deepcopy(p) if p.id in touched else p for p in garment.pieces]
    return dataclasses.replace(garment, pieces=pieces,
                               sizes=copy.deepcopy(garment.sizes), size_base=copy.deepcopy(garment.size_base))


def check_edges(garment, piece_ids):
    """Raise EditError if an edge of the pieces has shrunk to nothing."""
    for piece_id in piece_ids:
        piece = garment.piece(piece_id)
        if any(curves.length(edge_curve(piece, edge)) < MIN_LENGTH for edge in piece_edges(piece)):
            raise EditError("Two corners would be at the same place")


# --- Spans and notches --------------------------------------------------------


def _rewrite_spans(garment, rewrite):
    """Replace every seam, attachment and stitch span by rewrite(span).

    Neighboring spans that now continue each other are joined. Seams that lose
    a whole side and marks that lose all spans are removed.
    """
    for collection, sides in ((garment.seams, ("a", "b")), (garment.attachments, ("spans",)),
                              (garment.stitches, ("spans",)), (garment.elastics, ("spans",)), (garment.trims, ("spans",))):
        kept = []
        for item in collection:
            for side in sides:
                spans = []
                for span in (new for old in getattr(item, side) for new in rewrite(old)):
                    last = spans[-1] if spans else None
                    if (last and last.edge == span.edge and abs(last.end - span.start) < 1e-9
                            and (last.end > last.start) == (span.end > span.start)):
                        last.end = span.end
                    else:
                        spans.append(span)
                setattr(item, side, spans)
            if all(getattr(item, side) for side in sides):
                kept.append(item)
        collection[:] = kept


def _drop_edges(garment, piece, edge_ids):
    """Remove spans and notches that use edges about to disappear."""
    _rewrite_spans(garment, lambda span: [] if span.edge in edge_ids else [span])
    piece.notches[:] = [n for n in piece.notches if n.edge not in edge_ids]
    lost = edge_ids | {line.id for line in piece.lines if all(e.id in edge_ids for e in line.edges)}
    piece.pins[:] = [pin for pin in piece.pins if pin.path not in lost]


# --- Creating and deleting pieces ---------------------------------------------


def _add_piece(garment, name, outline_curves):
    """Add a piece from a closed loop of table-space curves."""
    boxes = [curves.bounds(c) for c in outline_curves]
    low = np.min([b[0] for b in boxes], axis=0)
    high = np.max([b[1] for b in boxes], axis=0)
    if (high - low).min() < MIN_LENGTH:
        raise EditError("The piece has no area")
    # The local origin is the middle of the piece, which placement bends around.
    center = (low + high) / 2.0
    ids = [garment.new_id("point") for _ in outline_curves]
    points = {i: _vec(c[0] - center) for i, c in zip(ids, outline_curves)}
    outline = []
    for i, curve in enumerate(outline_curves):
        edge = Edge(garment.new_id("edge"), ids[i], ids[(i + 1) % len(ids)])
        _set_handles(edge, curve)
        outline.append(edge)
    piece = Piece(garment.new_id("piece"), name, points, outline, layout=Layout(_vec(center)))
    garment.pieces.append(piece)
    return piece


def add_polygon(garment, name, corners):
    """Add a straight-edged piece from table-space corners."""
    corners = np.asarray(corners, dtype=float)
    if len(corners) < 3:
        raise EditError("A piece needs at least 3 corners")
    following = np.roll(corners, -1, axis=0)
    if np.hypot(*(following - corners).T).min() < MIN_LENGTH:
        raise EditError("Two corners are at the same place")
    return _add_piece(garment, name, [np.array(pair) for pair in zip(corners, following)])


def rectangle_curves(corner, opposite):
    """Closed loop of straight curves for a rectangle between two opposite corners."""
    (x0, x1), (y0, y1) = (sorted(pair) for pair in zip(corner, opposite))
    corners = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], dtype=float)
    return [np.array(pair) for pair in zip(corners, np.roll(corners, -1, axis=0))]


def ellipse_curves(corner, opposite):
    """Closed loop of cubic Bezier curves filling the box between two opposite corners."""
    corner, opposite = np.asarray(corner, dtype=float), np.asarray(opposite, dtype=float)
    center, radii = (corner + opposite) / 2.0, np.abs(opposite - corner) / 2.0
    k = 4.0 / 3.0 * (math.sqrt(2.0) - 1.0)  # cubic approximation of a quarter circle
    quarter = np.array([(1.0, 0.0), (1.0, k), (k, 1.0), (0.0, 1.0)])
    turn = np.array([[0.0, 1.0], [-1.0, 0.0]])  # row vectors, counterclockwise
    arcs = []
    for _ in range(4):
        arcs.append(quarter * radii + center)
        quarter = quarter @ turn
    return arcs


def add_rectangle(garment, name, corner, opposite):
    """Add a rectangle between two opposite table-space corners."""
    return _add_piece(garment, name, rectangle_curves(corner, opposite))


def add_ellipse(garment, name, corner, opposite):
    """Add an ellipse that fills the box between two table-space corners."""
    return _add_piece(garment, name, ellipse_curves(corner, opposite))


def delete_pieces(garment, piece_ids):
    """Delete pieces and their marks. Sewn and held lines keep any other spans."""
    piece_ids = set(piece_ids)
    for piece_id in piece_ids:
        piece = garment.piece(piece_id)
        _drop_edges(garment, piece, {e.id for e in piece_edges(piece)})
    garment.pairs[:] = [p for p in garment.pairs if not {p.a, p.b} & piece_ids]
    garment.pieces[:] = [p for p in garment.pieces if p.id not in piece_ids]
    from . import buttons
    buttons.reconcile(garment)


def _copy_pieces(garment, piece_ids, *, cloth_only=False):
    """Copy pieces and complete seams and pairs, optionally leaving fittings and finishes behind."""
    new = {}  # old ID -> new ID

    def renew(old_id):
        new[old_id] = garment.new_id(old_id.split("-")[0])
        return new[old_id]

    copies = []
    for piece_id in piece_ids:
        piece = copy.deepcopy(garment.piece(piece_id))
        if cloth_only:
            piece.graphics, piece.buttons, piece.buttonholes, piece.hardware = [], [], [], []
        piece.id = renew(piece.id)
        piece.points = {renew(i): p for i, p in piece.points.items()}
        for edge in piece_edges(piece):
            edge.id, edge.start, edge.end = renew(edge.id), new[edge.start], new[edge.end]
        for line in piece.lines:
            line.id = renew(line.id)
        for notch in piece.notches:
            notch.id, notch.edge = renew(notch.id), new[notch.edge]
        for graphic in piece.graphics:
            graphic.id = renew(graphic.id)
        for item in piece.buttons + piece.buttonholes + piece.hardware:
            item.id = renew(item.id)
        piece.pins, piece.tack_points = [], []
        piece.placement = None
        if piece.symmetry is not None:
            piece.symmetry = {new[a]: new[b] for a, b in piece.symmetry.items() if a in new}
        copies.append(piece)
    from . import buttons
    buttons.remap_copies(copies, new)
    garment.pieces.extend(copies)

    for seam in list(garment.seams):
        if cloth_only and seam.zipper is not None:
            continue
        if all(span.edge in new for span in seam.a + seam.b):
            seam = copy.deepcopy(seam)
            seam.id = renew(seam.id)
            for span in seam.a + seam.b:
                span.edge = new[span.edge]
            garment.seams.append(seam)
    if not cloth_only:
        _copy_finishes(garment, new)
    for pair in list(garment.pairs):
        if pair.a in new and pair.b in new:
            match = {new[a]: new[b] for a, b in pair.match.items() if a in new and b in new}
            garment.pairs.append(Pair(
                garment.new_id("pair"), new[pair.a], new[pair.b], pair.shape, pair.placement, match))
    return copies, new


def _copy_finishes(garment, new):
    for collection, kind in ((garment.attachments, 'attachment'), (garment.elastics, 'elastic'), (garment.trims, 'trim')):
        for item in list(collection):
            spans = [s for s in item.spans if s.edge in new]
            if spans and (kind in ('elastic', 'trim') or len(spans) == len(item.spans)):
                other = copy.deepcopy(item)
                other.id = garment.new_id(kind)
                other.spans = [Span(new[s.edge], s.start, s.end) for s in spans]
                collection.append(other)
    for stitch in list(garment.stitches):
        if all(span.edge in new for span in stitch.spans):
            other = copy.deepcopy(stitch)
            other.id = garment.new_id("stitch")
            for span in other.spans:
                span.edge = new[span.edge]
            garment.stitches.append(other)


def _unused_name(names, base):
    name, number = base, 2
    while name in names:
        name = f"{base} {number}"
        number += 1
    names.add(name)
    return name


def duplicate_pieces(garment, piece_ids, offset):
    """Copy pieces on the table, with complete seams, attachments and pairs.

    The copies are not placed in 3D. Returns them in the order given.
    """
    names = {p.name for p in garment.pieces}
    copies, _ = _copy_pieces(garment, piece_ids)
    for piece in copies:
        base = re.sub(r" Copy(?: \d+)?$", "", piece.name) + " Copy"
        piece.name = _unused_name(names, base)
        piece.layout.position = _vec(np.add(piece.layout.position, offset))
    return copies


# --- Moving whole pieces ------------------------------------------------------


def scale_garment(garment, factor, center=(0, 0, 0)):
    """Resize the pattern, spacing and free placements. Body and fabric stay put."""
    from .document import DocumentError, validate
    from . import buttons
    try:
        if np.ndim(factor) != 0 or isinstance(factor, (bool, str)):
            raise ValueError
        factor = float(factor)
        center = np.asarray(center, dtype=float)
        if not math.isfinite(factor) or factor <= 0 or center.shape != (3,) or not np.isfinite(center).all():
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        raise EditError("Use one positive, finite size factor and a finite 3D center") from None

    # Check the entire result before changing the caller's document.
    work = copy.deepcopy(garment)
    work.particle_distance *= factor
    from . import steam
    for piece in work.pieces:
        steam.transform(piece, np.eye(2) * factor)
        piece.points = {i: _vec(np.multiply(p, factor)) for i, p in piece.points.items()}
        for edge in piece_edges(piece):
            if edge.start_handle is not None:
                edge.start_handle = _vec(np.multiply(edge.start_handle, factor))
                edge.end_handle = _vec(np.multiply(edge.end_handle, factor))
        for item in buttons.anchors(piece):
            item.position = _vec(np.multiply(item.position, factor))
        for item in piece.hardware:
            item.scale = tuple(v * factor for v in item.scale)
            item.lift *= factor
        for pin in piece.pins:
            if pin.target is not None:
                pin.target = tuple(float(v) for v in center + (np.array(pin.target) - center) * factor)
        piece.layout.position = _vec(np.multiply(piece.layout.position, factor))
        if piece.particle_distance is not None:
            piece.particle_distance *= factor
        for graphic in piece.graphics:
            graphic.position = _vec(np.multiply(graphic.position, factor))
            graphic.width *= factor
            graphic.height *= factor
        if piece.placement is not None and piece.placement.guide is None:
            piece.placement.location = tuple(float(v) for v in
                                             center + (np.array(piece.placement.location) - center) * factor)
    for attachment in work.attachments:
        attachment.width *= factor
    for stitch in work.stitches:
        stitch.offset *= factor
        stitch.spacing *= factor
    # Remove allowed mirror noise before it can grow past the document tolerance.
    for piece in work.pieces:
        if piece.symmetry is not None:
            _mirror_within(piece)
    for pair in work.pairs:
        if pair.shape:
            _mirror_geometry(work, work.piece(pair.a))
    buttons.reconcile(work)
    from . import colorways
    colorways.sync(work)
    try:
        validate(work)
    except DocumentError as error:
        raise EditError(str(error)) from error
    garment.particle_distance = work.particle_distance
    # One within rounding of an edge can be lost, like in any other edit.
    places = {item.id: item.position for piece in work.pieces for item in buttons.anchors(piece)}
    lost = [item.id for piece in garment.pieces for item in buttons.items(piece) if item.id not in places]
    if lost:
        buttons.delete(garment, lost)
    for piece, scaled in zip(garment.pieces, work.pieces):
        piece.pins[:] = [pin for pin in piece.pins if pin.position is None or pin.id in places]
        piece.hardware[:] = [item for item in piece.hardware if item.id in places]
        piece.tack_points[:] = [point for point in piece.tack_points if point.id in places]
        for item, other in zip(piece.hardware, scaled.hardware):
            item.scale, item.lift = other.scale, other.lift
        for item in buttons.anchors(piece):
            item.position = places[item.id]
        for pin, other in zip(piece.pins, scaled.pins):
            pin.target = other.target
        piece.steam = scaled.steam
        piece.points = scaled.points
        piece.layout.position = scaled.layout.position
        piece.particle_distance = scaled.particle_distance
        for edge, other in zip(piece_edges(piece), piece_edges(scaled)):
            edge.start_handle, edge.end_handle = other.start_handle, other.end_handle
        for graphic, other in zip(piece.graphics, scaled.graphics):
            graphic.position, graphic.width, graphic.height = other.position, other.width, other.height
        if piece.placement is not None:
            piece.placement.location = scaled.placement.location
    for attachment, scaled in zip(garment.attachments, work.attachments):
        attachment.width = scaled.width
    garment.tacks = work.tacks
    for stitch, scaled in zip(garment.stitches, work.stitches):
        stitch.offset, stitch.spacing = scaled.offset, scaled.spacing


def move_pieces(garment, piece_ids, offset):
    for piece_id in dict.fromkeys(piece_ids):
        layout = garment.piece(piece_id).layout
        layout.position = _vec(np.add(layout.position, offset))


def rotate_pieces(garment, piece_ids, angle, pivot):
    """Turn pieces on the table, counterclockwise. The cloth does not change."""
    for piece_id in dict.fromkeys(piece_ids):
        layout = garment.piece(piece_id).layout
        arm = np.subtract(layout.position, pivot)
        layout.position = _vec(_rotation(angle) @ arm + pivot)
        layout.rotation = math.remainder(layout.rotation + angle, math.tau)


def scale_pieces(garment, piece_ids, scale, pivot):
    """Resize pieces along the table's X and Y axes.

    Artwork sides scale by the stretch along each side's own direction.
    """
    if min(scale) <= 0:
        raise EditError("Scale must be more than zero")
    matrix = np.diag(np.asarray(scale, dtype=float))
    resized = set()
    for piece_id in dict.fromkeys(piece_ids):
        piece = garment.piece(piece_id)
        piece.layout.position = _vec(matrix @ np.subtract(piece.layout.position, pivot) + pivot)
        if piece.id in resized:  # already resized as its partner's mirror image
            continue
        _transform_locally(garment, piece, list(piece.points), matrix, np.zeros(2), np.zeros(2))
        link = linked_partner(garment, piece)
        _mirror_geometry(garment, piece)
        resized |= {piece.id} | ({link[1].id} if link else set())


def _transform_locally(garment, piece, point_ids, table_matrix, local_pivot, local_offset):
    turn = _rotation(piece.layout.rotation)
    matrix = turn.T @ table_matrix @ turn
    if set(point_ids) == set(piece.points):
        from . import graphics
        side = next((piece.points[i][0] for i in point_ids if piece.symmetry[i] != i), 1) if piece.symmetry else None
        graphics.transform(piece, matrix, local_pivot, local_offset, side=side)
        link = linked_partner(garment, piece)
        if link:
            flip = np.diag([-1.0, 1.0])
            graphics.transform(link[1], flip @ matrix @ flip, flip @ local_pivot, flip @ local_offset)
    point_ids = set(point_ids)
    for point_id in point_ids:
        arm = np.subtract(piece.points[point_id], local_pivot)
        piece.points[point_id] = _vec(matrix @ arm + local_pivot + local_offset)
    for edge in piece_edges(piece):
        # An edge between a moved and a still point keeps its handles, so
        # the curve leaves both ends in the same direction as before.
        if edge.start_handle is not None and edge.start in point_ids and edge.end in point_ids:
            edge.start_handle = _vec(matrix @ edge.start_handle)
            edge.end_handle = _vec(matrix @ edge.end_handle)


# --- Moving points and shaping edges ------------------------------------------


def transform_points(garment, point_ids, offset=(0.0, 0.0), matrix=((1.0, 0.0), (0.0, 1.0)), pivot=(0.0, 0.0)):
    """Turn or scale points about a pivot, then move them. All in table space.

    If both pieces of a shape-linked pair are included, the piece that comes
    first in the garment decides the result. Within a symmetric piece, the
    half with the first named point off the axis decides.
    """
    ordered = list(dict.fromkeys(point_ids))
    point_ids = set(ordered)
    matrix = np.asarray(matrix, dtype=float)
    missing = point_ids - {p for piece in garment.pieces for p in piece.points}
    if missing:
        raise KeyError(min(missing))
    done = set()
    for piece in garment.pieces:
        own = [i for i in ordered if i in piece.points]
        if not own or piece.id in done:
            continue
        local_offset = np.asarray(offset, dtype=float) @ _rotation(piece.layout.rotation)
        active = set(own)
        changed_edges = [e.id for e in piece_edges(piece) if e.start in active and e.end in active]
        if piece.symmetry is not None:
            x = {i: piece.points[i][0] for i in own if piece.symmetry[i] != i}
            side = math.copysign(1.0, next(iter(x.values()), 1.0))
            ends = {e.id: (e.start, e.end) for e in piece_edges(piece)}
            own.sort(key=lambda i: x.get(i, 0.0) * side < 0)
            changed_edges.sort(key=lambda e: any(x.get(i, 0.0) * side < 0 for i in ends[e]))
        _transform_locally(garment, piece, own, matrix, to_local(piece, pivot), local_offset)
        _mirror_geometry(garment, piece, own, changed_edges)
        link = linked_partner(garment, piece)
        if link:
            done.add(link[1].id)


def set_point_position(garment, point_id, position):
    """Move one point to a local position (meters from the piece's local origin)."""
    pos = np.asarray(position, dtype=float)
    if pos.shape != (2,) or not np.isfinite(pos).all():
        raise EditError("Point position must be two finite numbers")
    piece = _find_point(garment, point_id)
    link = linked_partner(garment, piece)
    touched = [piece.id, link[1].id] if link else [piece.id]
    table_offset = to_table(piece, pos) - to_table(piece, piece.points[point_id])

    def apply(doc):
        transform_points(doc, [point_id], offset=table_offset)
        check_edges(doc, touched)

    apply(copy_pieces(garment, [piece.id]))
    apply(garment)


def set_edge_length(garment, edge_id, length):
    """Set one edge's length in meters, keeping its start point and direction.

    Moves the end point and, for a curved edge, scales its handles along. On a
    symmetric piece, a self-symmetric edge scales around the symmetry axis and
    an edge ending on the axis moves its free start point instead.
    """
    if not isinstance(length, (int, float, np.floating, np.integer)) or isinstance(length, bool):
        raise EditError("Edge length must be a number")
    length = float(length)
    if not math.isfinite(length) or length < MIN_LENGTH:
        raise EditError("Two corners would be at the same place")
    piece, path, i = _find_edge(garment, edge_id)
    edge = path[i]
    current = curves.length(edge_curve(piece, edge))
    if current < MIN_LENGTH:
        raise EditError("Two corners would be at the same place")
    ratio = length / current
    start = np.array(piece.points[edge.start], dtype=float)
    end = np.array(piece.points[edge.end], dtype=float)
    if (piece.symmetry is not None and piece.symmetry[edge_id] == edge_id
            and piece.symmetry[edge.start] == edge.end):
        move_id = edge.end
        target = np.array([end[0] * ratio, end[1]], dtype=float)
    elif (piece.symmetry is not None and piece.symmetry[edge.end] == edge.end
            and piece.symmetry[edge.start] != edge.start):
        move_id = edge.start
        target = end + (start - end) * ratio
    else:
        move_id = edge.end
        target = start + (end - start) * ratio
    link = linked_partner(garment, piece)
    touched = [piece.id, link[1].id] if link else [piece.id]

    def apply(doc):
        p = doc.piece(piece.id)
        e = next(x for x in piece_edges(p) if x.id == edge_id)
        table_offset = to_table(p, target) - to_table(p, p.points[move_id])
        if e.start_handle is None:
            transform_points(doc, [move_id], offset=table_offset)
        else:
            local_offset = table_offset @ _rotation(p.layout.rotation)
            _transform_locally(doc, p, [move_id], np.eye(2), np.zeros(2), local_offset)
            e.start_handle = _vec(np.multiply(e.start_handle, ratio))
            e.end_handle = _vec(np.multiply(e.end_handle, ratio))
            _mirror_geometry(doc, p, [move_id], [edge_id])
        check_edges(doc, touched)

    apply(copy_pieces(garment, [piece.id]))
    apply(garment)


def set_curved(garment, edge_id, curved):
    """Switch an edge between straight and curved. A new curve starts straight."""
    piece, path, i = _find_edge(garment, edge_id)
    edge = path[i]
    if curved == (edge.start_handle is not None):
        return
    closed = next(closed for edges, closed, _ in _paths(piece) if edges is path)
    if (not curved and closed and len(path) == 2
            and (path[1 - i].start_handle is None
                 or (piece.symmetry is not None and piece.symmetry[edge_id] == path[1 - i].id))):
        raise EditError("A shape with two edges needs at least one curve")
    curve = edge_curve(piece, edge)
    _set_handles(edge, curves.line_to_cubic(curve) if curved else curve[[0, -1]])
    _mirror_geometry(garment, piece, [], [edge_id])


def set_handles(garment, edge_id, start_handle=None, end_handle=None):
    """Move one or both handles of a curved edge. Values are local offsets."""
    piece, path, i = _find_edge(garment, edge_id)
    edge = path[i]
    if edge.start_handle is None:
        raise EditError("Make the edge curved first")
    if start_handle is not None:
        edge.start_handle = _vec(start_handle)
    if end_handle is not None:
        edge.end_handle = _vec(end_handle)
    _mirror_geometry(garment, piece, [], [edge_id], "start_handle" if start_handle is not None else "end_handle")


def bend_edge(garment, edge_id, fraction, offset):
    """Move the cloth at a fraction of an edge by a table-space offset.

    The ends stay where they are. A straight edge becomes curved. Close to an
    end the curve follows less than asked, or the handles would grow wild.
    """
    piece, path, i = _find_edge(garment, edge_id)
    curve = edge_curve(piece, path[i])
    t = min(max(float(curves.fraction_to_t(curve, fraction)), 0.15), 0.85)
    if curves.is_line(curve):
        curve = curves.line_to_cubic(curve)
    local = np.asarray(offset, dtype=float) @ _rotation(piece.layout.rotation)
    weights = np.array([3 * (1 - t) ** 2 * t, 3 * (1 - t) * t**2])
    curve = np.array(curve, dtype=float)
    if (piece.symmetry is not None and piece.symmetry[edge_id] == edge_id
            and piece.symmetry[path[i].start] == path[i].end):
        # Sideways motion fades near the axis, where it would need huge handles.
        difference = weights[0] - weights[1]
        x = local[0] * difference / max(difference ** 2, .05 ** 2)
        y = local[1] / sum(weights)
        curve[1] += (x, y)
        curve[2] += (-x, y)
    else:
        curve[1:3] += np.outer(weights / (weights @ weights), local)
    _set_handles(path[i], curve)
    _mirror_geometry(garment, piece, [], [edge_id])


# --- Adding and removing points -----------------------------------------------


def split_edge(garment, edge_id, fraction):
    """Add a point on an edge without changing its shape.

    `fraction` is a fraction of the edge's length. The edge keeps its ID for
    the part before the point. Returns the new point ID and new edge ID.
    """
    piece, path, i = _find_edge(garment, edge_id)
    total = curves.length(edge_curve(piece, path[i]))
    if not (MIN_LENGTH < fraction * total and MIN_LENGTH < (1.0 - fraction) * total):
        raise EditError("There is already a point here")
    if piece.symmetry is not None:
        from . import symmetry
        other_id = piece.symmetry[edge_id]
        if other_id == edge_id:
            forward = piece.symmetry[path[i].start] == path[i].start
            if not forward and abs(fraction - .5) * 2 * total <= MIN_LENGTH:
                fraction = .5
            cuts = [fraction] if forward or fraction == .5 else sorted([fraction, 1 - fraction], reverse=True)
            previous, result = 1.0, None
            for cut in cuts:
                added = _split_edge(garment, piece, path, i, cut / previous)
                if abs(cut - fraction) < 1e-10:
                    result = added
                previous = cut
        else:
            result = _split_edge(garment, piece, path, i, fraction)
            _, other_path, j = _find_edge(garment, other_id)
            _split_edge(garment, piece, other_path, j, 1 - fraction)
        symmetry.rematch(piece, garment)
        return result
    result = _split_edge(garment, piece, path, i, fraction)
    link = linked_partner(garment, piece)
    if link:
        pair, partner = link
        _, other_path, j = _find_edge(garment, _partner_ids(pair, piece)[edge_id])
        for own, other in zip(result, _split_edge(garment, partner, other_path, j, fraction)):
            _match(pair, piece, own, other)
        _mirror_geometry(garment, piece)
    return result


def _split_pins(garment, piece, edge, added):
    for pin in piece.pins[:]:
        if pin.path == edge.id:
            piece.pins.append(dataclasses.replace(pin, id=garment.new_id('pin'), path=added.id))


def _split_edge(garment, piece, path, i, fraction):
    edge = path[i]
    curve = edge_curve(piece, edge)
    first, second = curves.split(curve, float(curves.fraction_to_t(curve, fraction)))
    point_id = garment.new_id("point")
    piece.points[point_id] = _vec(second[0])
    added = Edge(garment.new_id("edge"), point_id, edge.end, seam_allowance=edge.seam_allowance, pucker=edge.pucker)
    edge.end = point_id
    _set_handles(edge, first)
    _set_handles(added, second)
    path.insert(i + 1, added)
    _split_pins(garment, piece, edge, added)

    def halves(span):
        if span.edge != edge.id:
            return [span]
        low, high = sorted((span.start, span.end))
        parts = []
        if low < fraction - 1e-9:
            parts.append(Span(edge.id, low / fraction, min(1.0, high / fraction)))
        if high > fraction + 1e-9:
            rest = 1.0 - fraction
            parts.append(Span(added.id, max(0.0, (low - fraction) / rest), min(1.0, (high - fraction) / rest)))
        if span.start > span.end:
            parts = [Span(p.edge, p.end, p.start) for p in reversed(parts)]
        return parts

    _rewrite_spans(garment, halves)
    for notch in piece.notches:
        if notch.edge == edge.id:
            if notch.position <= fraction:
                notch.position = notch.position / fraction
            else:
                notch.edge = added.id
                notch.position = min(1.0, (notch.position - fraction) / (1.0 - fraction))
    return point_id, added.id


def delete_point(garment, point_id):
    """Remove a point. Its two edges become one, which keeps the first one's ID.

    At the end of an open internal line, the last edge is removed instead.
    """
    piece = _find_point(garment, point_id)
    if piece.symmetry is not None:
        from . import shaping, symmetry
        other = piece.symmetry[point_id]
        def run(g, check):
            target = g.piece(piece.id)
            old = target.symmetry
            target.symmetry = None
            for pid in dict.fromkeys((point_id, other)):
                delete_point(g, pid)
            target.symmetry = old
            symmetry.rematch(target, g)
        return shaping._apply(garment, run)
    uses = [(path, closed) for path, closed, _ in _paths(piece)
            if any(point_id in (e.start, e.end) for e in path)]
    if len(uses) > 1:
        raise EditError("An internal line is attached to this point")
    path, closed = uses[0]
    if closed:
        curved = any(e.start_handle is not None for e in path)
        if len(path) - 1 < (2 if curved else 3):
            raise EditError("This shape has too few points to remove one")
    elif len(path) == 1:
        raise EditError("This is the line's last edge. Delete the line instead")

    before = next((e for e in path if e.end == point_id), None)
    after = next((e for e in path if e.start == point_id), None)
    if before and after:
        from .seam_allowance import amount
        if amount(piece, before) != amount(piece, after):
            raise EditError("Cannot merge edges with different seam allowances; set them alike first")
    link = linked_partner(garment, piece)
    _delete_point(garment, piece, point_id)
    if link:
        pair, partner = link
        _delete_point(garment, partner, _partner_ids(pair, piece)[point_id])
        _forget_missing_matches(garment, pair)
        _mirror_geometry(garment, piece)
    from . import buttons
    buttons.reconcile(garment)


def _delete_point(garment, piece, point_id):
    path = next(path for path, _, _ in _paths(piece)
                if any(point_id in (e.start, e.end) for e in path))
    before = next((e for e in path if e.end == point_id), None)
    after = next((e for e in path if e.start == point_id), None)
    if before is None or after is None:
        edge = before or after
        _drop_edges(garment, piece, {edge.id})
        path.remove(edge)
        del piece.points[point_id]
        return

    before.pucker = before.pucker or after.pucker
    first, second = edge_curve(piece, before), edge_curve(piece, after)
    lengths = curves.length(first), curves.length(second)
    ratio = lengths[0] / sum(lengths) if sum(lengths) else 0.5
    ratio = min(max(ratio, 1e-6), 1.0 - 1e-6)
    _set_handles(before, _join(first, second, ratio))
    before.end = after.end
    path.remove(after)
    del piece.points[point_id]

    def moved(edge_id, position):
        return position * ratio if edge_id == before.id else ratio + position * (1.0 - ratio)

    both = (before.id, after.id)
    _rewrite_spans(garment, lambda span: [span] if span.edge not in both else [
        Span(before.id, moved(span.edge, span.start), moved(span.edge, span.end))])
    for notch in piece.notches:
        if notch.edge in both:
            notch.position = moved(notch.edge, notch.position)
            notch.edge = before.id


def _join(first, second, length_ratio):
    """One curve close to two that meet, with the same directions at its ends.

    Joining the two halves of a split curve gives back the original.
    """
    if curves.is_line(first) and curves.is_line(second):
        return np.array([first[0], second[-1]])
    u = np.linspace(0.0, 1.0, 17)
    target = np.concatenate([curves.evaluate(first, u), curves.evaluate(second, u[1:])])
    start, end = first[0], second[-1]
    directions = curves.tangent(first, 0.0), -curves.tangent(second, 1.0)

    # Where on the new curve the old point falls. The handles at the old point
    # tell exactly, if both curves came from splitting one.
    ratios = [length_ratio]
    if not curves.is_line(first) and not curves.is_line(second):
        left, right = np.hypot(*(first[3] - first[2])), np.hypot(*(second[1] - second[0]))
        if left > 0 and right > 0:
            ratios.append(left / (left + right))
    best = None
    for ratio in ratios:
        t = np.concatenate([u * ratio, ratio + u[1:] * (1.0 - ratio)])
        s = 1.0 - t
        weights = 3 * s * s * t, 3 * s * t * t
        fixed = np.outer(s**3 + weights[0], start) + np.outer(t**3 + weights[1], end)
        columns = np.column_stack([np.outer(w, d).ravel() for w, d in zip(weights, directions)])
        reach = np.linalg.lstsq(columns, (target - fixed).ravel(), rcond=None)[0]
        if min(reach) <= 0:  # the fit would leave an end backward
            reach = np.full(2, np.hypot(*(end - start)) / 3.0)
        curve = np.array([start, start + reach[0] * directions[0], end + reach[1] * directions[1], end])
        error = np.abs(curves.evaluate(curve, t) - target).max()
        if best is None or error < best[0]:
            best = error, curve
    return best[1]


def delete_line(garment, line_id):
    """Delete an internal line with its seams, attachments and notches."""
    piece = next(p for p in garment.pieces if any(line.id == line_id for line in p.lines))
    link = linked_partner(garment, piece)
    targets = [(piece, line_id)]
    if piece.symmetry is not None and piece.symmetry[line_id] != line_id:
        targets.append((piece, piece.symmetry[line_id]))
    if link:
        targets.append((link[1], _partner_ids(link[0], piece)[line_id]))
    for owner, target in targets:
        line = next(line for line in owner.lines if line.id == target)
        _drop_edges(garment, owner, {e.id for e in line.edges})
        owner.lines.remove(line)
        used = {p for e in piece_edges(owner) for p in (e.start, e.end)}
        owner.points = {i: p for i, p in owner.points.items() if i in used}
    if piece.symmetry is not None:
        from . import symmetry
        symmetry.rematch(piece, garment)
    if link:
        _forget_missing_matches(garment, link[0])


# Public edits are the transaction boundaries for named sizes.
from .sizes import bind as _bind_sizes
_bind_sizes(globals(),
    geometry=('scale_pieces', 'transform_points', 'set_point_position', 'set_edge_length', 'set_handles', 'bend_edge'),
    shared=('add_polygon', 'add_rectangle', 'add_ellipse', 'delete_pieces', 'duplicate_pieces',
            'scale_garment', 'set_curved', 'split_edge', 'delete_point', 'delete_line'))
