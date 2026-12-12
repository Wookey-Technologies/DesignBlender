# SPDX-License-Identifier: Apache-2.0
"""The mirror image of a seam, topstitching or held line, and edits that act on both.

Shape-linked pairs and symmetric pieces already say which cloth mirrors which.
Nothing here looks at names, at a body, or at which side is left.
"""

import copy
from dataclasses import replace

import numpy as np

from . import attachments, editing, lines, mirroring, placement, polylines, sewing, stitches, zippers
from .document import Seam, Span, Stitch, piece_edges
from .editing import EditError
from .sizes import edit as _size_edit

_CLOSE = 1e-6  # of an edge, between two places that count as the same


# --- Images of spans ----------------------------------------------------------


def _edge_images(garment):
    """Edge ID -> (image edge ID, whether the image runs the other way)."""
    result = {}
    for piece in garment.pieces:
        if piece.symmetry is not None:
            for edge in piece_edges(piece):
                other = piece.symmetry[edge.id]
                along = other == edge.id and piece.symmetry[edge.start] == edge.start
                result[edge.id] = other, not along
        else:
            link = editing.linked_partner(garment, piece)
            if link:
                ids = editing._partner_ids(link[0], piece)
                result.update((e.id, (ids[e.id], False)) for e in piece_edges(piece))
    return result


def _image(images, spans):
    """The same walk on the mirrored cloth, or None if a piece has no mirror image."""
    if any(s.edge not in images for s in spans):
        return None
    result = []
    for span in spans:
        edge, turned = images[span.edge]
        result.append(Span(edge, 1 - span.start, 1 - span.end) if turned else Span(edge, span.start, span.end))
    return result


def _backward(spans):
    return [Span(s.edge, s.end, s.start) for s in reversed(spans)]


def _joined(spans):
    """Spans with neighbors that continue each other on one edge made one."""
    result = []
    for span in spans:
        last = result[-1] if result else None
        if (last and last.edge == span.edge and abs(last.end - span.start) < _CLOSE
                and (last.end > last.start) == (span.end > span.start)):
            last.end = span.end
        else:
            result.append(copy.copy(span))
    return result


def _same_walk(a, b):
    a, b = _joined(a), _joined(b)
    return len(a) == len(b) and all(
        x.edge == y.edge and abs(x.start - y.start) < _CLOSE and abs(x.end - y.end) < _CLOSE for x, y in zip(a, b))


def _relation(a, b, seam):
    """How a seam sews side a to side b: (sides swapped, walked backward), or None if it doesn't."""
    for swapped, (x, y) in ((False, (seam.a, seam.b)), (True, (seam.b, seam.a))):
        for backward in (False, True):
            if (_same_walk(a, _backward(x) if backward else x)
                    and _same_walk(b, _backward(y) if backward else y)):
                return swapped, backward
    return None


def _covered(span, spans):
    """Share of a span that others cover."""
    low, high = sorted((span.start, span.end))
    at, total = low, 0.0
    for start, end in sorted(sorted((s.start, s.end)) for s in spans if s.edge == span.edge):
        start, end = max(start, at), min(end, high)
        if end > start:
            total += end - start
            at = end
    return total / (high - low)


def _overlap(a, b):
    return any(_covered(span, b) > _CLOSE for span in a)


# --- Local symmetry of sewn-on pieces ----------------------------------------


def _placed_across(garment, pieces):
    """Local symmetry of panels around a tube is not a mirror pair.

    Explicit pairs keep their matches wherever they are placed. For pieces
    with only their own symmetry, placement can show different mirror axes.
    """
    pieces = list(pieces)
    if any(p.symmetry is None for p in pieces):
        return False
    for on_guide in (False, True):
        directions = []
        for piece in pieces:
            if piece.placement is None or (piece.placement.guide is not None) != on_guide:
                continue
            own = [e.start for e in piece.outline]
            try:
                here = placement.positions(garment, piece, [piece.points[i] for i in own])
                there = placement.positions(garment, piece, [piece.points[piece.symmetry[i]] for i in own])
            except placement.PlacementError:
                continue
            _, lengths, axes = np.linalg.svd(there - here)
            if lengths[0] > editing.MIN_LENGTH and lengths[1] <= 0.3 * lengths[0]:
                directions.append(axes[0])
        if any(abs(a @ b) < 0.9 for i, a in enumerate(directions) for b in directions[:i]):
            return True
    return False


def _lies_beside(garment, a, b, owners):
    """Whether a symmetric piece sewn onto a line lies off the mirror plane of the cloth under it.

    A pocket on one side of the chest mirrors about its own middle. Its other
    edge belongs beside the first one, not on the far side of the garment.
    """
    for side, under in ((a, b), (b, a)):
        patches, bases = ({owners[s.edge][0].id for s in spans} for spans in (side, under))
        if len(patches) != 1 or len(bases) != 1 or patches == bases:
            continue
        patch, base = (garment.piece(next(iter(ids))) for ids in (patches, bases))
        inside = {e.id for line in base.lines for e in line.edges}
        on_top = {e.id for e in patch.outline}
        if (patch.symmetry is None or any(s.edge not in inside for s in under)
                or any(s.edge not in on_top for s in side)):
            continue
        along = np.linspace(0, 1, 17)
        own, below = (np.array([p[1] for p in zippers.side_points(garment, spans, along)]) for spans in (side, under))
        _, rotation, translation = mirroring._fit(own, below)
        lands = own * (-1, 1) @ rotation.T + translation
        if base.symmetry is not None:
            half = max(abs(x) for x, _ in patch.points.values())
            if np.linalg.norm(lands.mean(axis=0) - below.mean(axis=0) * (-1, 1)) > 0.5 * half:
                return True
        elif polylines.contains(lines._path(base, base.outline), lands.mean(axis=0)[None])[0]:
            return True
    return False


# --- Seams --------------------------------------------------------------------


def image(garment, a, b, ignore=None):
    """The mirror image to sew together with a seam, as its two sides, or None.

    None if a piece has no mirror image, if the seam is its own image, if the
    image is sewn already, and wherever sewing it would be a guess: cloth that
    would be in two places, a pocket's own middle mistaken for the garment's,
    and cloth sewn to something else while the first side was still free.
    """
    if not a or not b:
        return None
    images = _edge_images(garment)
    sides = _image(images, a), _image(images, b)
    if None in sides or _overlap([*sides[0], *sides[1]], [*a, *b]):
        return None
    if any(_relation(*sides, seam) for seam in garment.seams):
        return None
    owners = garment.edge_owners()
    sewn = [s for seam in garment.seams if seam.id != ignore for s in seam.a + seam.b]
    for own, other in zip([*a, *b], [*sides[0], *sides[1]]):
        if _covered(other, sewn) > _covered(own, sewn) + 0.01:
            return None
    pieces = {owners[s.edge][0].id: owners[s.edge][0] for s in [*a, *b]}
    if _lies_beside(garment, a, b, owners) or _placed_across(garment, pieces.values()):
        return None
    try:
        sewing._check_seam(garment, *sides)
    except EditError:
        return None
    return sides


def side_image(garment, spans):
    """The mirror image of one side while the other is not chosen yet, or None."""
    other = _image(_edge_images(garment), spans)
    return None if other is None or _overlap(other, spans) else other


def _partner(garment, seam, images):
    """The seam that is this one's mirror image with its relation, or None. It may be the seam itself."""
    sides = _image(images, seam.a), _image(images, seam.b)
    if None in sides:
        return None
    for other in [seam, *garment.seams]:
        relation = _relation(*sides, other)
        if relation:
            return other, *relation
    return None


@_size_edit(shared=True)
def _add(garment, seams=(), threads=(), extended=None):
    """Add copies of marks under new IDs, and add spans to existing marks."""
    added = []
    for collection, items, kind in ((garment.seams, seams, "seam"), (garment.stitches, threads, "stitch")):
        for item in items:
            item = copy.deepcopy(item)
            item.id = garment.new_id(kind)
            collection.append(item)
            added.append(item)
    for item in [*garment.attachments, *garment.stitches]:
        item.spans += copy.deepcopy((extended or {}).get(item.id, []))
    return added


def sew(garment, a, b):
    """Sew one side to the other, and the mirror image if there is one. Returns the first seam."""
    sewing._check_seam(garment, a, b)
    other = image(garment, a, b)
    return _add(garment, [Seam("", list(a), list(b))] + ([Seam("", *other)] if other else []))[0]


@_size_edit(shared=True)
def _set_sides(garment, sides):
    """Replace changed sides, retaining each size's untouched spans."""
    seams = {s.id: s for s in garment.seams}
    for seam_id, values in sides.items():
        seam = seams[seam_id]
        sewing._check_seam(garment, values.get('a', seam.a), values.get('b', seam.b), ignore=seam_id)
    for seam_id, values in sides.items():
        for side, spans in values.items():
            setattr(seams[seam_id], side, list(spans))


def mirrors_itself(garment, seam_id, side):
    """Whether one side of a seam is its own mirror image, so its two ends slide together."""
    seam = next(s for s in garment.seams if s.id == seam_id)
    found = _partner(garment, seam, _edge_images(garment))
    return found is not None and found[0] is seam and found[1:] == (False, True)


def _slide_both_ends(garment, images, old, new):
    """Repeat a moved end of a side that is its own image at the other end."""
    length, was = sewing.side_length(garment, new), sewing.side_length(garment, old)
    if 2 * length - was <= editing.MIN_LENGTH:
        raise EditError("Keep the end on its own side of the middle")
    end_moved = _same_walk([replace(new[0], end=old[0].end)], old[:1])
    path = sewing.side_path(garment, new)
    if path is not None:
        start, end, forward = path
        moved, = _image(images, [Span(*(end if end_moved else start), 0.5)])
        place = moved.edge, moved.start
        result = sewing.path_spans(garment, *((place, end) if end_moved else (start, place)), forward)
    else:
        # Separate runs: only the last or first one changed.
        count = len(new) - len(old) + 1
        if end_moved:
            result = _backward(_image(images, new[-count:])) + new[1:]
        else:
            result = new[:-1] + _backward(_image(images, new[:count]))
    if abs(sewing.side_length(garment, result) - (2 * length - was)) > 1e-6:
        raise EditError("Keep the end on its own side of the middle")
    return result


def slide(garment, seam_id, side, spans):
    """Replace side "a" or "b" of a seam, and change its mirror image to match.

    A seam without a mirror image changes alone.
    """
    if side not in ("a", "b"):
        raise EditError("Choose an end of the seam to slide")
    seam = next((s for s in garment.seams if s.id == seam_id), None)
    if seam is None:
        raise EditError("Select a seam first")
    if not spans:
        raise EditError("A seam needs two sides")
    images = _edge_images(garment)
    found = _partner(garment, seam, images)
    sides = {seam_id: {side: list(spans)}}
    if found is not None:
        other, swapped, backward = found
        target = ("b" if side == "a" else "a") if swapped else side
        if other is seam and not swapped:
            if backward and not _same_walk(getattr(seam, side), spans):
                sides[seam_id][side] = _slide_both_ends(garment, images, getattr(seam, side), list(spans))
        else:
            moved = _image(images, spans)
            if moved is None:
                raise EditError("The mirrored cloth has no such place")
            sides.setdefault(other.id, {})[target] = _backward(moved) if backward else moved
    _set_sides(garment, sides)


def align_zippers(garment, seam_ids):
    """Let mirror images among these new zippers start closing at the mirrored end."""
    seams, images, done, turned = {s.id: s for s in garment.seams}, _edge_images(garment), set(), []
    inherited = {}
    for seam_id in seam_ids:
        done.add(seam_id)
        found = _partner(garment, seams[seam_id], images)
        if found and found[0].zipper is not None and found[0].id not in seam_ids:
            inherited[seam_id] = vars(found[0].zipper).copy()
            if found[2]:
                turned.append(seam_id)
        elif found and found[2] and found[0].id in seam_ids and found[0].id not in done:
            turned.append(found[0].id)
    for seam_id, values in inherited.items():
        sewing.set_zipper(garment, [seam_id], **values)
    if turned:
        sewing.flip_zipper(garment, turned)


# --- Topstitching and held lines ----------------------------------------------


def _opposite_offset(span, images, owners):
    piece, edge = owners[span.edge]
    return span.edge in images and not images[span.edge][1] and all(e is not edge for e in piece.outline)


def _mark_images(garment, spans, others=(), *, offsets=False):
    """Images of marked spans, as (same offset, opposite offset).

    An offset beside an internal line counts from the line's own direction,
    so the image on a linked piece needs the opposite one. Images that are
    marked already by `others`, or by the spans themselves, are left out.
    """
    images, owners = _edge_images(garment), garment.edge_owners()
    marked = [s for item in others for s in item.spans]
    same, opposite = [], []
    for span in spans:
        found = _image(images, [span])
        inside = _opposite_offset(span, images, owners)
        if (found is None or _overlap(found, spans) and not (offsets and inside)
                or _covered(found[0], marked) > _covered(span, marked) + 0.01):
            continue
        (opposite if inside else same).extend(found)
    return same, opposite


def _same_cloth(a, b):
    return bool(a) and bool(b) and all(_covered(x, b) > 1 - _CLOSE for x in a) and all(_covered(x, a) > 1 - _CLOSE for x in b)


def _mark_partners(garment, item, collection):
    """Marks with the same settings on the mirrored cloth, with whether their offset is opposite."""
    def settings(mark, opposite=False):
        values = {k: v for k, v in vars(mark).items() if k not in ("id", "name", "spans")}
        if opposite:
            values["offset"] = -values["offset"]
        return values
    same, opposite = _mark_images(garment, item.spans, offsets=isinstance(item, Stitch))
    kinds = ((False, same), (True, opposite)) if isinstance(item, Stitch) else ((False, same + opposite),)
    for opposite, spans in kinds:
        for other in collection:
            if (other is not item and _same_cloth(other.spans, spans)
                    and settings(other) == settings(item, opposite)):
                yield other, opposite


def add_stitch(garment, edge_ids, spans=None):
    """Topstitch edges, or the spans of a seam's side, and their mirror images. Returns the first row."""
    owners = garment.edge_owners()
    edge_ids = list(dict.fromkeys(edge_ids))
    if not edge_ids or set(edge_ids) - owners.keys():
        return stitches.add_stitch(garment, edge_ids, spans=spans)
    whole = attachments._ordered_spans([e for eid, (_, e) in owners.items() if eid in edge_ids]) if spans is None else spans
    images, result = _edge_images(garment), None
    for turned in (False, True):
        own = [s for s in whole if _opposite_offset(s, images, owners) == turned]
        if not own:
            continue
        same, opposite = _mark_images(garment, own, garment.stitches, offsets=True)
        added = stitches.add_stitch(garment, [s.edge for s in own + same], spans=own + same)
        result = result or added
        if opposite:
            stitches.add_stitch(garment, [s.edge for s in opposite], spans=opposite, offset=-Stitch.offset)
    return result


def covers(marks, spans):
    """Whether some marks cover all of these spans."""
    marked = [s for item in marks for s in item.spans]
    return all(_covered(span, marked) > 1 - _CLOSE for span in spans)


@_size_edit(shared=True)
def _set_stitch(garment, stitch_id, partners, values):
    own = stitches.set_stitch(garment, stitch_id, **values)
    split = own.offset == 0 and own.rows > 1 and any(opposite for _, opposite in partners)
    for other, opposite in partners:
        turned = {"offset": -values["offset"]} if opposite and "offset" in values else {}
        row = stitches.set_stitch(garment, other, **{**values, **turned})
        if split and opposite:
            stitches._flip(garment, row)
    if split:
        garment.stitches.append(replace(own, id=garment.new_id('stitch'),
                                       offset=own.spacing, rows=own.rows-1))
        own.rows = 1


def set_stitch(garment, stitch_id, **values):
    """Change topstitching, and its separate mirror image if it has one."""
    partners = [(other.id, opposite) for other, opposite
                in _mark_partners(garment, stitches.find(garment, stitch_id), garment.stitches)]
    _set_stitch(garment, stitch_id, partners, values)


def add_attachment(garment, edge_ids, region):
    """Hold edges and their mirror images on the body, as one attachment."""
    owners = garment.edge_owners()
    edge_ids = list(dict.fromkeys(edge_ids))
    same, opposite = _mark_images(garment, [Span(i) for i in edge_ids if i in owners], garment.attachments)
    return attachments.add_attachment(garment, [*edge_ids, *(s.edge for s in same + opposite)], region)


def with_images(garment, ids, *, include_edges=False):
    """Add mirror images of seams, topstitching, attachments and optionally edges."""
    ids = list(ids)
    result = dict.fromkeys(ids)
    images = _edge_images(garment)
    if include_edges:
        result.update((images[key][0], None) for key in ids if key in images)
    for seam in garment.seams:
        if seam.id in ids:
            found = _partner(garment, seam, images)
            if found:
                result[found[0].id] = None
    for collection in (garment.stitches, garment.attachments):
        for item in collection:
            if item.id in ids:
                result.update((other.id, None) for other, _ in _mark_partners(garment, item, collection))
    return list(result)


# --- Mirror Copy --------------------------------------------------------------


@_size_edit(shared=True)
def mirror_copy(garment, piece_ids):
    """Mirror Copy pieces, then sew, topstitch and hold the copies like the originals.

    Returns the copies, and messages for sewing that has no mirror image.
    """
    chosen = set(piece_ids)
    owners = garment.edge_owners()

    def partly(spans):
        inside = [owners[s.edge][0].id in chosen for s in spans]
        return any(inside) and not all(inside)  # complete marks are copied with the pieces

    seams = [s.id for s in garment.seams if partly(s.a + s.b)]
    marks = [m.id for m in [*garment.attachments, *garment.stitches] if partly(m.spans)]
    copies = mirroring.mirror_copy(garment, piece_ids)

    added, messages = [], []
    images, owners = _edge_images(garment), garment.edge_owners()
    for seam in garment.seams:
        if seam.id not in seams:
            continue
        sides = image(garment, seam.a, seam.b, ignore=seam.id)
        if sides is not None:
            added.append(replace(seam, a=sides[0], b=sides[1]))
        elif _partner(garment, seam, images) is None:
            spans = seam.a + seam.b
            copied = dict.fromkeys(owners[images[s.edge][0]][0].name for s in spans if owners[s.edge][0].id in chosen)
            others = dict.fromkeys(owners[s.edge][0].name for s in spans if owners[s.edge][0].id not in chosen)
            messages.append(f"{' and '.join(copied)} still needs sewing to {' and '.join(others)}")
    extended, threads, sources = {}, [], []
    for item in [*garment.attachments, *garment.stitches]:
        if item.id not in marks:
            continue
        own = [s for s in item.spans if owners[s.edge][0].id in chosen]
        same, opposite = _mark_images(garment, own)
        if item in garment.attachments:
            same, opposite = same + opposite, []
        extended[item.id] = same
        if opposite:
            source = stitches._split_off(garment, item,
                {s.edge for s in own if _opposite_offset(s, images, owners)})
            sources.append(source.id)
            threads.append(replace(source, spans=opposite, offset=-source.offset))
    if added or threads or any(extended.values()):
        created = _add(garment, added, threads, extended)
        for source, row in zip(sources, created[len(added):]):
            _set_stitch(garment, source, [(row.id, True)], {})
    return copies, list(dict.fromkeys(messages))
