# SPDX-License-Identifier: Apache-2.0
"""Create and repair mirror pairs."""

import copy
import math
import re

import numpy as np

from . import curves, editing, placement, shaping
from .document import Pair, Span, piece_edges, validate
from .editing import EditError, _vec, edge_curve, to_table


_STRAIGHT = math.radians(15)  # pairing pieces whose shapes differ turns them by more than this or not at all


def find_pair(garment, piece_id):
    """The piece's pair, including pairs with only placement linked."""
    return next((p for p in garment.pairs if piece_id in (p.a, p.b)), None)


def _mirror_name(name):
    def swap(match):
        word = match[0]
        other = "right" if word.lower() == "left" else "left"
        if word.isupper():
            return other.upper()
        if word.istitle():
            return other.title()
        return other
    result, count = re.subn(r"^(?:left|right)\b|\b(?:left|right)$", swap, name,
                            count=1, flags=re.IGNORECASE)
    return result if count else name + " Mirrored"


def mirror_copy(garment, piece_ids, gap=0.05):
    """Copy pieces across a table line to their right and link each mirror."""
    from .symmetry import require_asymmetric
    pieces = [garment.piece(i) for i in dict.fromkeys(piece_ids)]
    for piece in pieces:
        require_asymmetric(piece)
    for piece in pieces:
        if find_pair(garment, piece.id):
            raise EditError(f"{piece.name} is already in a mirror pair")
    if not pieces:
        return []
    if not math.isfinite(gap) or gap < 0:
        raise EditError("Mirror gap must be nonnegative")
    right = max(curves.bounds(to_table(p, edge_curve(p, e)))[1][0]
                for p in pieces for e in p.outline)
    copies, ids = editing._copy_pieces(garment, [p.id for p in pieces])
    for source, target in zip(pieces, copies):
        target.graphics = []
        target.name = _mirror_name(source.name)
        x, y = source.layout.position
        target.layout.position = (float(2 * right + gap - x), y)
        target.layout.rotation = -source.layout.rotation
        target.grain = -source.grain
        target.print_x, target.print_angle = -source.print_x, -source.print_angle
        parts = [*source.points, *(e.id for e in piece_edges(source)),
                 *(l.id for l in source.lines), *(n.id for n in source.notches),
                 *(x.id for x in source.buttons + source.buttonholes + source.hardware)]
        garment.pairs.append(Pair(garment.new_id("pair"), source.id, target.id,
                                  match={i: ids[i] for i in parts}))
        editing._mirror_geometry(garment, source)
    for source, target in zip(pieces, copies):
        for original, button in zip(source.buttons, target.buttons):
            button.hole = ids.get(original.hole)
            button.fastened = original.fastened and button.hole is not None
    from . import stitches
    stitches.flip_offsets(garment, {e.id for p in copies for l in p.lines for e in l.edges})
    return copies


def _count(source, target, a, b, kind):
    if a != b:
        raise EditError(f"{source.name} has {a} {kind} and {target.name} has {b}")


def _orders(edges, closed):
    for reverse in (False, True):
        ordered = [shaping._reverse_edge(e, e.id) for e in reversed(edges)] if reverse else edges
        for start in range(len(edges) if closed else 1):
            yield ordered[start:] + ordered[:start], reverse


def _samples(piece, edges):
    return np.concatenate([curves.evaluate(edge_curve(piece, e), np.linspace(0, 1, 5)) for e in edges])


def _fit(a, b):
    """Best rotation and translation taking rows of a onto rows of b."""
    ac, bc = a.mean(axis=0), b.mean(axis=0)
    u, _, vt = np.linalg.svd((a - ac).T @ (b - bc))
    u[:, -1] *= np.linalg.det(u @ vt)
    rotation = (u @ vt).T
    translation = bc - rotation @ ac
    error = float(np.sum((a @ rotation.T + translation - b) ** 2))
    return error, rotation, translation


def _path_ids(ours, theirs, ids, reverse=False):
    result = dict(ids)
    for a, b in zip(ours, theirs):
        start, end = (b.end, b.start) if reverse else (b.start, b.end)
        for own, other in ((a.id, b.id), (a.start, start), (a.end, end)):
            if own in result and result[own] != other:
                return None
            result[own] = other
    if len(set(result.values())) != len(result):
        return None
    return result


def _path_match(source, target, ours, theirs, ids):
    result = _path_ids(ours, theirs, ids)
    if result is None:
        return None
    for a, b in zip(ours, theirs):
        if sum(n.edge == a.id for n in source.notches) != sum(n.edge == b.id for n in target.notches):
            return None
    return result


def _line_matches(source, target, ids, rotation, translation):
    """Match line paths by distance in the fitted target frame.

    Returns (distance, IDs, target paths in the source's order), or None if
    some line has no counterpart.
    """
    n = len(source.lines)
    costs, paths = np.full((n, n), np.inf), {}
    for i, line in enumerate(source.lines):
        points = (_samples(source, line.edges) * (-1, 1)) @ rotation.T + translation
        for j, other in enumerate(target.lines):
            if (line.closed, line.hole, len(line.edges)) != (other.closed, other.hole, len(other.edges)):
                continue
            for edges, reverse in _orders(other.edges, other.closed):
                cost = float(np.sum((points - _samples(target, edges)) ** 2))
                if cost < costs[i, j] and _path_match(source, target, line.edges, edges, ids) is not None:
                    costs[i, j], paths[i, j] = cost, (other, edges, reverse)

    # Take the nearest lines first, then swap partners while that brings lines closer.
    chosen, free = {}, set(range(n))
    for flat in np.argsort(costs, axis=None, kind="stable"):
        i, j = divmod(int(flat), n)
        if i not in chosen and j in free and np.isfinite(costs[i, j]):
            chosen[i] = j
            free.remove(j)
    if len(chosen) < n:
        return None
    improved = True
    while improved:
        improved = False
        for a in range(n):
            for b in range(a):
                now = costs[a, chosen[a]] + costs[b, chosen[b]]
                if costs[a, chosen[b]] + costs[b, chosen[a]] < now * (1 - 1e-9) - 1e-15:
                    chosen[a], chosen[b] = chosen[b], chosen[a]
                    improved = True

    result = [paths[i, chosen[i]] for i in range(n)]
    for line, (other, edges, _) in zip(source.lines, result):
        ids = _path_match(source, target, line.edges, edges, ids)
        if ids is None:
            return None
        ids[line.id] = other.id
    return float(sum(costs[i, j] for i, j in chosen.items())), ids, result


def _reverse_path(garment, piece, edges):
    """Reverse a path while keeping marks and spans on the same cloth."""
    reversed_ids = {e.id for e in edges}
    edges[:] = [shaping._reverse_edge(e, e.id) for e in reversed(edges)]
    for notch in piece.notches:
        if notch.edge in reversed_ids:
            notch.position = 1 - notch.position
    if garment is not None:
        from . import stitches
        internal = {e.id for line in piece.lines for e in line.edges}
        stitches.flip_offsets(garment, reversed_ids & internal)
        editing._rewrite_spans(garment, lambda s:
                               [Span(s.edge, 1 - s.start, 1 - s.end)] if s.edge in reversed_ids else [s])


def _pair_pieces(garment, source_id, target_id):
    from .symmetry import require_asymmetric
    source, target = garment.piece(source_id), garment.piece(target_id)
    for piece in (source, target):
        require_asymmetric(piece)
    if source_id == target_id:
        raise EditError("Select two different pieces to pair")
    pair = find_pair(garment, source_id)
    for piece in (source, target):
        existing = find_pair(garment, piece.id)
        if existing and {existing.a, existing.b} != {source_id, target_id}:
            raise EditError(f"{piece.name} is already in a mirror pair with another piece")
    _count(source, target, len(source.outline), len(target.outline), "outline points")
    _count(source, target, len(source.points), len(target.points), "points")
    _count(source, target, len(source.lines), len(target.lines), "internal lines")
    _count(source, target, len(source.notches), len(target.notches), "notches")
    for closed, hole, label in ((False, False, "open internal lines"),
                                (True, False, "closed internal lines"), (True, True, "holes")):
        ours = [l for l in source.lines if (l.closed, l.hole) == (closed, hole)]
        theirs = [l for l in target.lines if (l.closed, l.hole) == (closed, hole)]
        _count(source, target, len(ours), len(theirs), label)
        if sorted(len(l.edges) for l in ours) != sorted(len(l.edges) for l in theirs):
            raise EditError(f"{source.name} and {target.name} have different edge counts in {label}")

    points = _samples(source, source.outline) * (-1, 1)
    candidates = []
    for edges, reverse in _orders(target.outline, True):
        error, rotation, translation = _fit(points, _samples(target, edges))
        candidates.append((error, edges, reverse, rotation, translation))
    best = None
    for error, edges, reverse, rotation, translation in sorted(candidates, key=lambda c: c[0]):
        if best is not None and error > best[0] + 1e-12:
            break
        ids = _path_match(source, target, source.outline, edges, {})
        if ids is None:
            continue
        result = _line_matches(source, target, ids, rotation, translation)
        if result is not None:
            # Symmetric outlines can fit equally well. Use the internal marks,
            # then prefer keeping the target's frame when it already fits.
            rank = (round(result[0], 12), abs(math.atan2(rotation[1, 0], rotation[0, 0])),
                    float(np.linalg.norm(translation)))
            if best is None or rank < best[1]:
                best = error, rank, edges, reverse, rotation, translation, result
    if best is None:
        raise EditError(f"{source.name} and {target.name} have different connections or notches on matched edges")
    error, _, edges, reverse, rotation, translation, result = best
    if error > 1e-9 and rotation[0, 0] > math.cos(_STRAIGHT):
        # Shapes that differ always fit best at some slight angle. Keep the piece straight.
        rotation = np.eye(2)
        translation = np.mean(_samples(target, edges) - points, axis=0)
    _, ids, paths = result
    if reverse:
        _reverse_path(garment, target, target.outline)
    target.outline[:] = edges
    for line, ordered, reverse in paths:
        if reverse:
            _reverse_path(garment, target, line.edges)
        line.edges[:] = ordered
    for edge in piece_edges(source):
        ours = sorted((n for n in source.notches if n.edge == edge.id), key=lambda n: n.position)
        theirs = sorted((n for n in target.notches if n.edge == ids[edge.id]), key=lambda n: n.position)
        for a, b in zip(ours, theirs):
            ids[a.id] = b.id
            b.position = a.position
    for line in source.lines:
        other = next(l for l in target.lines if l.id == ids[line.id])
        other.fold = copy.deepcopy(line.fold)
    for name in ('buttons', 'buttonholes', 'hardware'):
        ours, theirs = getattr(source, name), list(getattr(target, name))
        _count(source, target, len(ours), len(theirs), name)
        for item in ours:
            expected = rotation @ (np.array(item.position) * (-1, 1)) + translation
            other = min(theirs, key=lambda x: np.linalg.norm(np.array(x.position) - expected))
            ids[item.id] = other.id
            theirs.remove(other)
    target.grain = -source.grain
    if pair is None:
        # Nothing moves in 3D here, so placement isn't mirrored until asked for.
        pair = Pair(garment.new_id("pair"), source_id, target_id, placement=False)
        garment.pairs.append(pair)
    pair.shape = True
    pair.match = ids if pair.a == source_id else {b: a for a, b in ids.items()}
    # Avoid changing a frame that already fits, so its existing drape can stay.
    if not (np.allclose(rotation, np.eye(2), atol=1e-10, rtol=0)
            and np.allclose(translation, 0, atol=1e-10, rtol=0)):
        target.layout.position = _vec(to_table(target, translation))
        angle = math.atan2(rotation[1, 0], rotation[0, 0])
        target.layout.rotation = math.remainder(target.layout.rotation + angle, math.tau)
        if pair.placement:
            from . import graphics
            graphics.reframe(target, translation, angle)
        if not pair.placement:  # a linked placement already mirrors the source's frame
            placement.move_origin(garment, target, translation, angle)
    editing._mirror_geometry(garment, source)
    return pair


def pair_pieces(garment, source_id, target_id):
    """Match two pieces and keep the source's shape, leaving the target in place."""
    work = copy.deepcopy(garment)
    _pair_pieces(work, source_id, target_id)
    from . import colorways
    colorways.sync(work)
    validate(work)
    return _pair_pieces(garment, source_id, target_id)


def set_link(garment, pair_id, *, shape=None, placement=None, source_id=None):
    """Change links; re-match from the source when enabling shape.

    With both links off the pieces still know their partner. Use unpair to
    forget it.
    """
    pair = next(p for p in garment.pairs if p.id == pair_id)
    if shape and not pair.shape:
        source_id = source_id or pair.a
        if source_id not in (pair.a, pair.b):
            raise EditError("The source must belong to this mirror pair")
        pair_pieces(garment, source_id, pair.b if source_id == pair.a else pair.a)
    if shape is not None:
        pair.shape = bool(shape)
        if not pair.shape:
            pair.match.clear()
    if placement is not None:
        pair.placement = bool(placement)


def unpair(garment, piece_ids):
    """Remove pairs touching these pieces, keeping their shapes."""
    chosen = set(piece_ids)
    garment.pairs[:] = [p for p in garment.pairs if not chosen.intersection((p.a, p.b))]


from .sizes import bind as _bind_sizes
_bind_sizes(globals(), shared=('mirror_copy', 'pair_pieces', 'set_link', 'unpair'))
