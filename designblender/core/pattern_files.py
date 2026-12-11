# SPDX-License-Identifier: Apache-2.0
"""Shared geometry and limits for pattern text formats."""

from dataclasses import dataclass, field
import copy
import math

import numpy as np

from . import curves, document, editing, picking, polylines, shaping
from .document import Fold, InternalLine, Notch, Piece

MAX_TEXT = 8 * 1024 * 1024
MAX_ITEMS = 30000
MAX_PATH = 4096
MAX_PIECES = 1000
TOLERANCE = 0.0001


class PatternError(ValueError):
    """A pattern file cannot be read or written."""


@dataclass(eq=False)
class Path:
    curves: list
    closed: bool = False
    kind: str = ""
    fold: Fold = field(default_factory=Fold)
    source: int = 0
    rule: str = "nonzero"
    breaks: list = field(default_factory=list)


@dataclass
class Result:
    pieces: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    skipped: int = 0
    garment: object = None  # our all-size files can restore the complete document

    def message(self):
        parts = [f"Imported {len(self.pieces)} pieces"]
        if self.skipped:
            parts.append(f"skipped {self.skipped} unsupported entities")
        return "; ".join(parts + self.warnings)


def check_text(text):
    if not isinstance(text, str) or not text.strip():
        raise PatternError("The pattern file is empty")
    if len(text) > MAX_TEXT:
        raise PatternError("The pattern file exceeds 8 MB")
    if "\x00" in text:
        raise PatternError("The pattern file contains binary data")


def number(value):
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise PatternError(f"Invalid number: {str(value)[:60]}") from error
    if not math.isfinite(result) or abs(result) > 1e9:
        raise PatternError("A coordinate or number is nonfinite or too large")
    return result


def chosen(garment, piece_ids):
    document.validate(garment)
    ids = None if piece_ids is None else set(piece_ids)
    pieces = garment.pieces if ids is None else [p for p in garment.pieces if p.id in ids]
    if not pieces:
        raise PatternError("Choose at least one piece to export")
    return pieces


def transform(shape, matrix):
    result = [np.asarray(c, float) @ matrix[:2, :2].T + matrix[:2, 2] for c in shape]
    if any(not np.isfinite(c).all() or np.abs(c).max() > 100 for c in result):
        raise PatternError("Pattern coordinates exceed 100 meters")
    return result


def polyline(points, closed=False):
    pts = np.asarray(points, float)
    if len(pts) > MAX_PATH:
        raise PatternError("A path has too many points")
    if len(pts) < 2:
        return []
    pts = pts[np.r_[True, np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-10]]
    if closed and np.linalg.norm(pts[0] - pts[-1]) > 1e-10:
        pts = np.vstack([pts, pts[0]])
    return [np.array([a, b]) for a, b in zip(pts, pts[1:])]


def samples(shape, tolerance=TOLERANCE / 4):
    chunks = []
    total = 1
    for c in shape:
        # Bound allocation before calling flatten, including hostile handles.
        bend = np.linalg.norm(np.diff(c, n=2, axis=0), axis=1).max(initial=0)
        count = max(1, math.ceil(math.sqrt(.75 * bend / tolerance)))
        total += count
        if total > MAX_PATH:
            raise PatternError("A path needs too many curve samples")
        chunks.append(curves.flatten(c, tolerance)[:-1])
    if not chunks:
        raise PatternError("An empty path cannot be a pattern")
    return np.vstack([*chunks, shape[-1][-1:]])


def fit_points(points, turns=None, closed=True, breaks=()):
    """Rebuild straight runs and fit curved runs between marked corners."""
    pts = np.asarray(points, float)
    if len(pts) > MAX_PATH:
        raise PatternError("A path has too many vertices")
    if closed and np.linalg.norm(pts[0] - pts[-1]) < 1e-8:
        pts = pts[:-1]
    if len(pts) < 2:
        return []
    cuts = []
    if turns is None:
        for i in range(len(pts)):
            if not closed and i in (0, len(pts) - 1):
                cuts.append(i)
                continue
            a, b = pts[i] - pts[i - 1], pts[(i + 1) % len(pts)] - pts[i]
            size = np.linalg.norm(a) * np.linalg.norm(b)
            if size and np.dot(a, b) / size < math.cos(math.radians(25)):
                cuts.append(i)
    if turns is not None or breaks:
        cells = {}
        for i, p in enumerate(pts):
            key = tuple(np.floor(p / 2e-6).astype(int))
            cells.setdefault(key, []).append(i)
        found = set(cuts)
        for turn in [*(turns or ()), *breaks]:
            key = np.floor(np.asarray(turn) / 2e-6).astype(int)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for i in cells.get((key[0] + dx, key[1] + dy), ()):
                        if np.linalg.norm(pts[i] - turn) < 2e-6:
                            found.add(i)
        cuts = sorted(found)
    if not closed:
        cuts = sorted({0, len(pts) - 1, *cuts})
    elif len(cuts) < 2:
        cuts = sorted({0, len(pts) // 2, *cuts})
    result = []

    def fit(run, depth=0):
        if len(run) < 3:
            return [np.array([run[0], run[-1]])]
        chord = np.array([run[0], run[-1]])
        if polylines.distance_to_segments(run, chord[:1], chord[1:]).max() < 1e-8:
            return [chord]
        u = np.linspace(0., 1., len(run))[1:-1]
        v = 1 - u
        rhs = run[1:-1] - np.outer(v ** 3, run[0]) - np.outer(u ** 3, run[-1])
        handles = np.linalg.lstsq(np.column_stack([3 * v * v * u, 3 * v * u * u]), rhs, rcond=None)[0]
        uniform = np.array([run[0], *handles, run[-1]])
        candidates = [uniform]
        # Check both directions: fitting only vertices can miss loops and overshoot.
        for attempt in range(2):
            c = candidates[-1]
            try:
                dense = samples([c], TOLERANCE / 8)
                forward = polylines.distance_to_segments(run, dense[:-1], dense[1:]).max()
                backward = polylines.distance_to_segments(dense, run[:-1], run[1:]).max()
                if max(forward, backward) <= TOLERANCE * .65:
                    return [c]
            except PatternError:
                pass
            if attempt == 0:
                candidates.append(curves.fit_cubic(run[0], run[-1], run[1:-1]))
        mid = len(run) // 2
        return fit(run[:mid + 1], depth + 1) + fit(run[mid:], depth + 1)

    pairs = list(zip(cuts, cuts[1:]))
    if closed:
        pairs.append((cuts[-1], cuts[0] + len(pts)))
    for a, b in pairs:
        run = pts[np.arange(a, b + 1) % len(pts)]
        result.extend(fit(run))
    return result


def add_path(garment, piece, shape, closed):
    if not shape or len(shape) > MAX_PATH:
        raise PatternError("A path is empty or has too many edges")
    ids = [garment.new_id("point") for _ in range(len(shape) + (not closed))]
    for pid, c in zip(ids, shape):
        piece.points[pid] = editing._vec(c[0])
    if not closed:
        piece.points[ids[-1]] = editing._vec(shape[-1][-1])
    edges = []
    for i, c in enumerate(shape):
        if i and np.linalg.norm(shape[i - 1][-1] - c[0]) > 1e-7:
            raise PatternError("Path edges do not meet")
        edge = document.Edge(garment.new_id("edge"), ids[i], ids[(i + 1) % len(ids)])
        editing._set_handles(edge, c)
        edges.append(edge)
    if closed and np.linalg.norm(shape[-1][-1] - shape[0][0]) > 1e-7:
        raise PatternError("A closed path has a gap")
    return edges


def build_piece(garment, name, boundary, internals=(), grain=0., notches=()):
    name = str(name) or "Pattern"
    if len(name) > 4096:
        raise PatternError("The piece name exceeds 4096 characters")
    piece = Piece(garment.new_id("piece"), name, {}, [])
    sample_count = len(samples(boundary)) + sum(len(samples(p.curves)) for p in internals)
    if sample_count > MAX_ITEMS:
        raise PatternError("The piece needs too many geometry samples")
    piece.outline = add_path(garment, piece, boundary, True)
    for path in internals:
        edges = add_path(garment, piece, path.curves, path.closed)
        # Reuse outline endpoints for attached internal lines.
        for edge in edges:
            for end in ("start", "end"):
                pid = getattr(edge, end)
                match = next((p for p in (e.start for e in piece.outline)
                              if np.linalg.norm(np.subtract(piece.points[p], piece.points[pid])) < 1e-8), None)
                if match:
                    setattr(edge, end, match)
        piece.lines.append(InternalLine(garment.new_id("line"), edges, path.closed,
                                        path.kind == "cutout", copy.deepcopy(path.fold)))
    used = {p for e in document.piece_edges(piece) for p in (e.start, e.end)}
    piece.points = {p: v for p, v in piece.points.items() if p in used}
    piece.grain = number(grain)
    paths = [piece.outline, *(line.edges for line in piece.lines)]
    for path_index, edge_index, fraction in notches:
        if (not isinstance(path_index, int) or not isinstance(edge_index, int)
                or not 0 <= path_index < len(paths) or not 0 <= edge_index < len(paths[path_index])
                or not 0 <= number(fraction) <= 1):
            raise PatternError(f"{name}: invalid notch position")
        piece.notches.append(Notch(garment.new_id("notch"), paths[path_index][edge_index].id, float(fraction)))
    if any(not np.isfinite(v).all() or np.abs(v).max() > 100 for v in map(np.asarray, piece.points.values())):
        raise PatternError(f"{name}: coordinates exceed 100 meters")
    shaping._check_piece_geometry(garment, piece)
    return piece


def classify(paths):
    """Return boundaries with their contained marks, compound holes and islands."""
    closed = [p for p in paths if p.closed]
    if len(closed) > MAX_PIECES or len(paths) > MAX_PATH:
        raise PatternError("The drawing has too many closed shapes or paths")
    loops, total = {}, 0
    for p in paths:
        loops[id(p)] = samples(p.curves)
        total += len(loops[id(p)])
        if total > MAX_ITEMS:
            raise PatternError("The drawing needs too many geometry samples")
    areas = {id(p): sum(shaping._curve_signed_area(c) for c in p.curves) for p in closed}
    boxes = {id(p): (loops[id(p)].min(axis=0), loops[id(p)].max(axis=0)) for p in closed}
    parent = {}
    for p in closed:
        lo, hi = boxes[id(p)]
        containers = [q for q in closed if q is not p and abs(areas[id(q)]) > abs(areas[id(p)])
                      and (boxes[id(q)][0] <= lo).all() and (boxes[id(q)][1] >= hi).all()
                      and polylines.contains(loops[id(q)], loops[id(p)][:-1]).all()]
        if containers:
            parent[id(p)] = min(containers, key=lambda q: abs(areas[id(q)]))
    islands = set()
    for p in closed:
        if p.kind or not p.source:
            continue
        ancestors, q = [], parent.get(id(p))
        while q is not None:
            if q.source == p.source:
                ancestors.append(q)
            q = parent.get(id(q))
        if not ancestors:
            continue
        before = (len(ancestors) % 2 if p.rule == "evenodd" else
                  sum(math.copysign(1, areas[id(q)]) for q in ancestors))
        after = (1 - before if p.rule == "evenodd" else before + math.copysign(1, areas[id(p)]))
        if before and not after:
            p.kind = "cutout"
        elif not before and after:
            islands.add(id(p))
        else:
            p.kind = "internal"
    roots = [p for p in closed if (id(p) not in parent or id(p) in islands)
             and p.kind not in {"internal", "cutout"}]
    root_ids = {id(p) for p in roots}
    result = [(p, []) for p in roots]
    for p in paths:
        if id(p) in root_ids:
            continue
        if p.closed:
            q = parent.get(id(p))
            while q is not None and id(q) not in root_ids:
                q = parent.get(id(q))
        else:
            containers = [q for q in roots if polylines.contains(loops[id(q)], loops[id(p)]).all()]
            q = min(containers, key=lambda q: abs(areas[id(q)])) if containers else None
        if q is not None:
            next(inside for root, inside in result if root is q).append(p)
    return result


def append_pieces(garment, pieces):
    """Renew IDs and place an imported group to the right of existing pieces."""
    copies = copy.deepcopy(pieces)
    if not copies:
        raise PatternError("The file contains no usable pattern outlines")
    existing = [picking.piece_bounds(p) for p in garment.pieces]
    incoming = [picking.piece_bounds(p) for p in copies]
    low = np.min([b[0] for b in incoming], axis=0)
    offset = (np.array([max(b[1][0] for b in existing) + .05, 0]) - low
              if existing else -low)
    for piece in copies:
        ids = {i: garment.new_id(i.split("-")[0]) for i in
               [piece.id, *piece.points, *(e.id for e in document.piece_edges(piece)),
                *(l.id for l in piece.lines), *(n.id for n in piece.notches)]}
        piece.id = ids[piece.id]
        piece.points = {ids[i]: p for i, p in piece.points.items()}
        for e in document.piece_edges(piece):
            e.id, e.start, e.end = ids[e.id], ids[e.start], ids[e.end]
        for line in piece.lines:
            line.id = ids[line.id]
        for n in piece.notches:
            n.id, n.edge = ids[n.id], ids[n.edge]
        piece.layout.position = editing._vec(np.add(piece.layout.position, offset))
        garment.pieces.append(piece)
    document.validate(garment)
    return copies


def arc(center, rx, ry, rotation, start, sweep):
    if not rx or not ry or not sweep:
        return []
    # Short arcs keep the cubic approximation well below a micron at garment size.
    count = max(1, math.ceil(abs(sweep) / (math.pi / 8)))
    a = math.radians(rotation)
    basis = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) @ np.diag([rx, ry])
    result = []
    for i in range(count):
        t, u = start + sweep * i / count, start + sweep * (i + 1) / count
        k = 4 / 3 * math.tan((u - t) / 4)
        p, q = np.array([math.cos(t), math.sin(t)]), np.array([math.cos(u), math.sin(u)])
        c = np.array([p, p + k * np.array([-math.sin(t), math.cos(t)]),
                      q - k * np.array([-math.sin(u), math.cos(u)]), q])
        result.append(c @ basis.T + center)
    return result


def recover_allowance(piece, cutting, warnings, exact=None):
    """Recover constant normal distances, or the explicit values in our files."""
    from . import seam_allowance
    if exact is not None:
        base, values = exact
        if len(values) != len(piece.outline):
            raise PatternError(f'{piece.name}: seam allowance edge count does not match the sew line')
        piece.seam_allowance = seam_allowance._value(base)
        for edge, value in zip(piece.outline, values):
            edge.seam_allowance = seam_allowance._value(value, True)
        if not cutting:
            return
        actual = samples(cutting, seam_allowance.TOLERANCE)
        matches = False
        if max(seam_allowance.amount(piece, e) for e in piece.outline) <= max(1, np.ptp(actual, axis=0).max() * 2):
            try:
                expected = seam_allowance.cutting_line(piece)
                matches = (polylines.distance_to_segments(actual, expected[:-1], expected[1:]).max() <= TOLERANCE
                           and polylines.distance_to_segments(expected, actual[:-1], actual[1:]).max() <= TOLERANCE)
            except editing.EditError:
                pass
        if matches:
            return
        warnings.append(f'{piece.name}: saved allowance does not match the cutting line; measured the lines instead')
        piece.seam_allowance = 0.
        for edge in piece.outline:
            edge.seam_allowance = None
    if not cutting:
        return
    path = samples(cutting, seam_allowance.TOLERANCE)
    if polylines.self_intersects(path[:-1], True):
        warnings.append(f'{piece.name}: cutting line crosses itself; seam allowance was not imported')
        return
    winding = 1 if shaping._path_signed_area(piece, piece.outline) > 0 else -1
    values = []
    incomplete = False
    for edge in piece.outline:
        c = editing.edge_curve(piece, edge)
        ts = curves.fraction_to_t(c, np.linspace(.1, .9, 17))
        positions = curves.evaluate(c, ts)
        tangents = np.array([curves.tangent(c, float(t)) for t in ts])
        normals = winding * np.column_stack([tangents[:, 1], -tangents[:, 0]])
        distances = []
        a, v = path[:-1], np.diff(path, axis=0)
        for p, normal in zip(positions, normals):
            denom = polylines._cross(normal, v)
            safe = np.where(np.abs(denom) > 1e-15, denom, 1)
            d = polylines._cross(a - p, v) / safe
            u = polylines._cross(a - p, normal) / safe
            valid = (np.abs(denom) > 1e-15) & (d >= -TOLERANCE) & (u >= -1e-8) & (u <= 1 + 1e-8)
            distances.append(max(0, float(d[valid].min())) if valid.any() else math.inf)
        if not np.isfinite(distances).all() or np.ptp(distances) > TOLERANCE:
            warnings.append(f'{piece.name}: {edge.id} cutting line is not a constant distance from the sew line; allowance left at zero')
            values.append(0.)
            incomplete = True
        else:
            values.append(float(np.mean(distances)))
    if not incomplete and np.ptp(values) <= TOLERANCE:
        piece.seam_allowance = float(np.mean(values))
    else:
        for edge, value in zip(piece.outline, values):
            edge.seam_allowance = value


from .sizes import bind as _bind_sizes
_bind_sizes(globals(), shared=('append_pieces',))
