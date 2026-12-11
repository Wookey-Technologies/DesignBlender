# SPDX-License-Identifier: Apache-2.0
"""ASCII DXF R12 pattern blocks and plain planar DXF drawings."""

from dataclasses import dataclass, field
import math
import re

import numpy as np

from . import curves, document, editing, polylines, seam_allowance, symmetry
from .shaping import _curve_signed_area as curves_area
from .pattern_files import (MAX_ITEMS, MAX_PATH, MAX_PIECES, TOLERANCE, Path, PatternError, Result, arc,
                            build_piece, check_text, chosen, classify, fit_points, number,
                            polyline, recover_allowance, samples, transform)

# Leave room for curve reconstruction within the 0.15 mm round-trip budget.
_FLATTEN_TOLERANCE = TOLERANCE / 2

BOUNDARY = "1"
TURN_POINTS = "2"
CURVE_POINTS = "3"
NOTCHES = "4"
MIRROR = "6"
GRAIN = "7"
INTERNAL = "8"
CUTOUT = "11"
SEW_LINE = "14"
ANNOTATION = "15"
_NOTCH_REACH = .001  # m from a notch to its edge
_ALLOWANCE_REACH = .04  # m, when notches sit on the cutting line and we keep the sew line
_LAYERS = (BOUNDARY, TURN_POINTS, CURVE_POINTS, NOTCHES, MIRROR, GRAIN, INTERNAL, CUTOUT, SEW_LINE, ANNOTATION)
_UNITS = {1: .0254, 2: .3048, 4: .001, 5: .01, 6: 1., 7: 1000., 8: .0000000254,
          9: .0000254, 10: .9144, 11: 1e-10, 12: 1e-9, 13: 1e-6, 14: .1,
          15: 10., 16: 100., 17: 1e9 / 1000, 18: 149597870700., 19: 9.4607304725808e15,
          20: 3.085677581491367e16, 21: 1200 / 3937}


def _ascii(text):
    return "".join(c if 32 <= ord(c) < 127 and c != "\\" else
                   "".join(f"\\U+{int.from_bytes(b, 'big'):04X}" for b in
                           [c.encode('utf-16-be', 'replace')[i:i + 2] for i in range(0, len(c.encode('utf-16-be', 'replace')), 2)])
                   for c in text)


def _unicode(text):
    raw = re.sub(r"\\U\+([0-9a-fA-F]{4})", lambda m: chr(int(m[1], 16)), text)
    return raw.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


def dumps(garment, piece_ids=None, *, all_sizes=False, _size_names=None):
    """Return an R12 drawing with one block and insert per whole piece."""
    if all_sizes:
        from . import pattern_sizes
        return pattern_sizes.dxf(garment, piece_ids, dumps)
    pieces = chosen(garment, piece_ids)
    size_names = _size_names or {}
    layers = {}
    for name in size_names.values():
        if name not in layers:
            safe = ''.join(c if c.isascii() and (c.isalnum() or c in ' _-.') else '_' for c in name)
            layers[name] = f'SIZE_{len(layers) + 1}_{safe}'[:31]
    out = []
    def put(*pairs):
        for code, value in pairs:
            out.extend((str(code), format(float(value), ".15g") if isinstance(value, (float, np.floating)) else str(value)))
    def point(kind, layer, p):
        put((0, kind), (8, layer), (10, p[0]), (20, p[1]), (30, 0))
    def line(layer, a, b):
        point("LINE", layer, a)
        put((11, b[0]), (21, b[1]), (31, 0))
    def path(piece, edges, layer, closed, shape=None):
        put((0, "POLYLINE"), (8, layer), (66, 1), (10, 0), (20, 0), (30, 0), (70, int(closed)))
        shape = [editing.edge_curve(piece, e) for e in edges] if shape is None else shape
        for c in shape:
            for p in curves.flatten(c, _FLATTEN_TOLERANCE)[:-1] * 1000:
                point("VERTEX", layer, p)
                put((70, 0))
        if not closed:
            point("VERTEX", layer, np.array(piece.points[edges[-1].end]) * 1000)
        put((0, "SEQEND"), (8, layer))
    put((0, "SECTION"), (2, "HEADER"), (9, "$ACADVER"), (1, "AC1009"), (0, "ENDSEC"))
    put((0, "SECTION"), (2, "TABLES"), (0, "TABLE"), (2, "LTYPE"), (70, 1),
        (0, "LTYPE"), (2, "CONTINUOUS"), (70, 0), (3, "Solid line"), (72, 65), (73, 0), (40, 0), (0, "ENDTAB"))
    put((0, "TABLE"), (2, "LAYER"), (70, len(_LAYERS) + 1 + len(layers)))
    for layer in ("0", *_LAYERS, *layers.values()):
        put((0, "LAYER"), (2, layer), (70, 0), (62, 7), (6, "CONTINUOUS"))
    put((0, "ENDTAB"), (0, "ENDSEC"), (0, "SECTION"), (2, "BLOCKS"))
    for index, p in enumerate(pieces):
        name = f"PATTERN_{index + 1}"
        put((0, "BLOCK"), (8, 0), (2, name), (70, 0), (10, 0), (20, 0), (30, 0), (3, name), (1, ""))
        cutting = None
        if seam_allowance.has_allowance(p):
            try:
                cutting = seam_allowance.cutting_line(p)
            except editing.EditError as error:
                raise PatternError(f'{p.name}: {error}') from error
            path(p, [], BOUNDARY, True, [cutting[i:i + 2] for i in range(len(cutting) - 1)])
            path(p, p.outline, SEW_LINE, True)
        else:
            path(p, p.outline, BOUNDARY, True)
        values = ' '.join('default' if e.seam_allowance is None else f'{e.seam_allowance:.15g}' for e in p.outline)
        put((999, f'DBALLOW {p.seam_allowance:.15g} {values}'))
        for e in p.outline:
            point("POINT", TURN_POINTS, np.array(p.points[e.start]) * 1000)
            for v in curves.flatten(editing.edge_curve(p, e), _FLATTEN_TOLERANCE)[1:-1] * 1000:
                point("POINT", CURVE_POINTS, v)
        for l in p.lines:
            path(p, l.edges, CUTOUT if l.hole else INTERNAL, l.closed)
        # R12 comments preserve exact curves, allowances, folds and notch fractions.
        # Other software can read the ordinary geometry without these comments.
        for pi, edges in enumerate([p.outline, *(l.edges for l in p.lines)]):
            for ei, e in enumerate(edges):
                v = np.array(p.points[e.start]) * 1000
                put((999, f"DBTURN {pi} {ei} {v[0]:.15g} {v[1]:.15g}"))
                c = editing.edge_curve(p, e) * 1000
                coordinates = ' '.join(f'{x:.15g}' for x in c.ravel())
                put((999, f'DBEDGE {pi} {ei} {len(c)} {coordinates}'))
        for i, l in enumerate(p.lines):
            put((999, f"DBFOLD {i} {l.fold.angle:.15g} {l.fold.direction}"))
        owners = {e.id: (pi, ei, e) for pi, path_edges in enumerate([p.outline, *(l.edges for l in p.lines)])
                  for ei, e in enumerate(path_edges)}
        for n in p.notches:
            pi, ei, e = owners[n.edge]
            c = editing.edge_curve(p, e)
            t = float(curves.fraction_to_t(c, n.position))
            v, tangent = curves.evaluate(c, t) * 1000, curves.tangent(c, t)
            if cutting is not None and pi == 0:
                v = seam_allowance.notch_position(p, e, n.position, cutting) * 1000
            # A short tick starts on the cutting line.
            line(NOTCHES, v, v + 3 * np.array([-tangent[1], tangent[0]]))
            put((999, f"DBNOTCH {pi} {ei} {n.position:.15g}"))
        low, high = np.min(list(p.points.values()), axis=0), np.max(list(p.points.values()), axis=0)
        center = (low + high) / 2 * 1000
        v = np.array([-math.sin(p.grain), math.cos(p.grain)]) * np.min(high - low) * 300
        line(GRAIN, center - v, center + v)
        for i, text in enumerate((f"Piece Name: {_ascii(p.name)}", "Quantity: 1", "Units: METRIC",
                                  f'Size: {_ascii(size_names.get(p.id, garment.current_size))}')):
            point("TEXT", ANNOTATION, center + [0, -6 * i])
            put((40, 4), (1, text))
        put((0, "ENDBLK"), (8, 0))
    put((0, "ENDSEC"), (0, "SECTION"), (2, "ENTITIES"))
    for index, p in enumerate(pieces):
        point("INSERT", layers[size_names[p.id]] if p.id in size_names else "0", np.array(p.layout.position) * 1000)
        put((2, f"PATTERN_{index + 1}"), (41, 1), (42, 1), (43, 1), (50, math.degrees(p.layout.rotation)))
    put((0, "ENDSEC"), (0, "EOF"))
    return "\n".join(out) + "\n"


@dataclass
class _Entity:
    kind: str
    tags: list
    vertices: list = field(default_factory=list)

    def get(self, code, default=None):
        return next((v for c, v in self.tags if c == code), default)

    def num(self, code, default=0):
        return number(self.get(code, default))

    def point(self, code=10):
        return np.array([self.num(code), self.num(code + 10)])


def _records(tags):
    result, current = [], None
    for code, value in tags:
        if code == 0:
            current = _Entity(value.upper(), [])
            result.append(current)
        elif current is not None:
            current.tags.append((code, value))
        else:
            raise PatternError("DXF data appears outside an entity")
    return result


def _entities(records):
    result, i = [], 0
    while i < len(records):
        e = records[i]
        i += 1
        if e.kind == "POLYLINE":
            while i < len(records) and records[i].kind == "VERTEX":
                e.vertices.append(records[i])
                i += 1
            if i == len(records) or records[i].kind != "SEQEND":
                raise PatternError("Truncated DXF POLYLINE: missing SEQEND")
            e.tags.extend((c, v) for c, v in records[i].tags if c == 999)
            i += 1
        elif e.kind in {"VERTEX", "SEQEND"}:
            raise PatternError("DXF vertex appears outside a POLYLINE")
        result.append(e)
    return result


def _read(text):
    lines = text.splitlines()
    if len(lines) % 2:
        raise PatternError("Truncated DXF group code/value pair")
    if len(lines) > MAX_ITEMS * 30:
        raise PatternError("DXF has too many group codes")
    tags = []
    for a, b in zip(lines[::2], lines[1::2]):
        try:
            code = int(a.strip())
        except ValueError as error:
            raise PatternError("Invalid DXF group code") from error
        if not 0 <= code <= 1071:
            raise PatternError("DXF group code is out of range")
        tags.append((code, b.strip()))
    if not tags or tags[-1] != (0, "EOF"):
        raise PatternError("Truncated DXF: missing EOF")
    sections, i = {}, 0
    while i < len(tags) - 1:
        if tags[i] != (0, "SECTION") or i + 1 >= len(tags) or tags[i + 1][0] != 2:
            raise PatternError("DXF expected SECTION")
        name = tags[i + 1][1].upper()
        end = i + 2
        while end < len(tags) and tags[end] != (0, "ENDSEC"):
            end += 1
        if end == len(tags):
            raise PatternError("Truncated DXF section")
        if name in sections:
            raise PatternError(f"Duplicate DXF {name} section")
        sections[name] = tags[i + 2:end]
        i = end + 1
    blocks, block = {}, None
    for e in _records(sections.get("BLOCKS", [])):
        if e.kind == "BLOCK":
            if block is not None:
                raise PatternError("DXF block is missing ENDBLK")
            name = e.get(2)
            if not name or name in blocks:
                raise PatternError("Missing or duplicate DXF block name")
            block = (e, [])
            blocks[name] = block
        elif e.kind == "ENDBLK":
            if block is None:
                raise PatternError("DXF ENDBLK has no BLOCK")
            block = None
        elif block is not None:
            block[1].append(e)
    if block is not None:
        raise PatternError("Truncated DXF block: missing ENDBLK")
    blocks = {name: (e, _entities(children)) for name, (e, children) in blocks.items()}
    return sections.get("HEADER", []), blocks, _entities(_records(sections.get("ENTITIES", [])))


def _unit(entities, fallback):
    for e in entities:
        if e.kind in {"TEXT", "MTEXT"}:
            text = e.get(1, "").upper()
            if re.search(r"\bMETRIC\b", text):
                return .001
            if re.search(r"\bENGLISH\b", text):
                return .0254
    return fallback


def _bulges(points, bulges, closed):
    shape = []
    for i in range(len(points) if closed else len(points) - 1):
        a, b, bulge = points[i], points[(i + 1) % len(points)], bulges[i]
        chord = b - a
        length = np.linalg.norm(chord)
        if length < 1e-12:
            continue
        if abs(bulge) < 1e-12:
            shape.append(np.array([a, b]))
            continue
        center = (a + b) / 2 + np.array([-chord[1], chord[0]]) * (1 - bulge ** 2) / (4 * bulge)
        radius = length * (1 + bulge ** 2) / (4 * abs(bulge))
        run = arc(center, radius, radius, 0, math.atan2(*(a - center)[::-1]), 4 * math.atan(bulge))
        run[0][0], run[-1][-1] = a, b
        shape.extend(run)
    return shape


def _spline(e, tolerance):
    degree = int(e.num(71))
    points = _coords(e.tags)
    knots = [number(v) for c, v in e.tags if c == 40]
    weights = [number(v) for c, v in e.tags if c == 41] or [1.] * len(points)
    if (not 1 <= degree <= 8 or len(points) <= degree or len(points) > MAX_PATH
            or len(knots) != len(points) + degree + 1 or len(weights) != len(points)
            or min(weights) <= 0 or max(weights) / min(weights) > 1e12
            or any(a > b for a, b in zip(knots, knots[1:]))
            or int(e.num(72, len(knots))) != len(knots)
            or int(e.num(73, len(points))) != len(points)):
        raise PatternError("Invalid DXF SPLINE degree, knots, controls or weights")
    if int(e.num(70)) & 2 and not np.array_equal(points[:degree], points[-degree:]):
        # Some periodic writers omit the repeated controls at the end.
        # Complete one period before converting knot spans to Beziers.
        points.extend(points[:degree])
        weights.extend(weights[:degree])
        tail = knots[-1]
        knots.extend(tail + knots[degree + j] - knots[degree] for j in range(1, degree + 1))
    weights = np.array(weights) / max(weights)
    controls = np.column_stack([np.array(points) * weights[:, None], weights])
    start, end = knots[degree], knots[len(points)]
    if end <= start:
        raise PatternError("DXF SPLINE has an empty knot interval")
    # Insert knots until each span is a rational Bezier. Positive weights give
    # a convex hull bound, including narrow bends uniform sampling can miss.
    for value in sorted(set(k for k in knots if start <= k <= end)):
        multiplicity = degree + (value in (start, end))
        while knots.count(value) < multiplicity:
            k = min(len(controls), int(np.searchsorted(knots, value, side="right")) - 1)
            count = knots.count(value)
            added = np.empty((len(controls) + 1, 3))
            added[:k - degree + 1] = controls[:k - degree + 1]
            added[k - count + 1:] = controls[k - count:]
            for i in range(k - degree + 1, k - count + 1):
                low, high = knots[i], knots[i + degree]
                alpha = (value - low) / (high - low) if high > low else 0
                added[i] = (1 - alpha) * controls[i - 1] + alpha * controls[i]
            controls = added
            knots.insert(k + 1, value)
    result, breaks = [], []
    def flatten(c, depth=0):
        projected = c[:, :2] / c[:, 2, None]
        chord = projected[[0, -1]]
        if polylines.distance_to_segments(projected, chord[:1], chord[1:]).max() <= tolerance:
            result.append(projected[0])
            if len(result) >= MAX_PATH - 1:
                raise PatternError("DXF SPLINE needs too many samples")
            return
        if depth >= 24:
            raise PatternError("DXF SPLINE cannot be flattened within tolerance")
        left, right = [c[0]], [c[-1]]
        while len(c) > 1:
            c = (c[:-1] + c[1:]) / 2
            left.append(c[0])
            right.append(c[-1])
        flatten(np.array(left), depth + 1)
        flatten(np.array(right[::-1]), depth + 1)
    last = None
    for i in range(degree, len(controls)):
        if knots[i] < knots[i + 1] and start <= knots[i] < end:
            span = controls[i - degree:i + 1]
            breaks.append(span[0, :2] / span[0, 2])
            flatten(span)
            last = span[-1, :2] / span[-1, 2]
    if last is None:
        raise PatternError("DXF SPLINE has no usable knot spans")
    return np.vstack([*result, last]), breaks


def _coords(tags):
    result, x, y = [], None, None
    for code, value in tags:
        if code == 10:
            if x is not None:
                if y is None:
                    raise PatternError("DXF point is missing Y")
                result.append(np.array([x, y]))
            x, y = number(value), None
        elif code == 20:
            y = number(value)
    if x is not None:
        if y is None:
            raise PatternError("DXF point is missing Y")
        result.append(np.array([x, y]))
    return result


def _geometry(e, tolerance):
    kind = e.kind
    if kind in {"POLYLINE", "LWPOLYLINE"}:
        closed = bool(int(e.num(70)) & 1)
        if kind == "POLYLINE":
            if int(e.num(70)) & (8 | 16 | 64):
                return None
            pts = [v.point() for v in e.vertices]
            bulges = [v.num(42) for v in e.vertices]
        else:
            pts = _coords(e.tags)
            bulges = []
            for c, v in e.tags:
                if c == 10:
                    if len(bulges) < len(pts):
                        bulges.append(0.)
                elif c == 42 and bulges:
                    bulges[-1] = number(v)
            if int(e.num(90, len(pts))) != len(pts):
                raise PatternError("Truncated DXF LWPOLYLINE vertices")
        if len(pts) > MAX_PATH or len(pts) < 2:
            raise PatternError("DXF polyline has too few or too many vertices")
        return Path(_bulges(pts, bulges, closed), closed)
    if kind == "LINE":
        if np.linalg.norm(e.point() - e.point(11)) < 1e-12:
            raise PatternError("DXF LINE has no length")
        return Path([np.array([e.point(), e.point(11)])])
    if kind in {"CIRCLE", "ARC", "ELLIPSE"}:
        center = e.point()
        if kind == "ELLIPSE":
            major = e.point(11)
            rx = np.linalg.norm(major)
            ry, angle = rx * e.num(40), math.degrees(math.atan2(major[1], major[0]))
            start, end = e.num(41), e.num(42, math.tau)
        else:
            rx = ry = e.num(40)
            angle = 0
            start, end = (0, math.tau) if kind == "CIRCLE" else (math.radians(e.num(50)), math.radians(e.num(51)))
        if min(rx, ry) <= 0:
            raise PatternError(f"DXF {kind} radius must be positive")
        sweep = (end - start) % math.tau
        if abs(sweep) < 1e-10:
            sweep = math.tau
        return Path(arc(center, rx, ry, angle, start, sweep), abs(sweep - math.tau) < 1e-8)
    if kind == "SPLINE":
        pts, breaks = _spline(e, tolerance)
        closed = bool(int(e.num(70)) & 3) or np.linalg.norm(pts[0] - pts[-1]) < 1e-8
        return Path(polyline(pts, closed), closed, "spline", breaks=breaks)
    return None


def _join(paths):
    """Join open LINE/ARC runs in either direction, keeping closed paths."""
    if len(paths) > MAX_PATH:
        raise PatternError("DXF has too many paths to join")
    closed = [p for p in paths if p.closed]
    opened = {i: p for i, p in enumerate(paths) if not p.closed}
    cells = {}
    def key(point):
        return tuple(np.floor(point / 1e-7).astype(int))
    for i, p in opened.items():
        for end in (p.curves[0][0], p.curves[-1][-1]):
            cells.setdefault(key(end), set()).add(i)
    def nearby(point):
        x, y = key(point)
        return set().union(*(cells.get((x + dx, y + dy), set())
                             for dx in (-1, 0, 1) for dy in (-1, 0, 1))) & opened.keys()
    while opened:
        first = next(iter(opened))
        p = opened.pop(first)
        while True:
            a, b = p.curves[0][0], p.curves[-1][-1]
            if np.linalg.norm(b - a) < 1e-7:
                p.curves[-1][-1] = a
                p.closed = True
                break
            found = False
            for i in sorted(nearby(a) | nearby(b)):
                other = opened[i]
                c, d = other.curves[0][0], other.curves[-1][-1]
                if np.linalg.norm(b - c) < 1e-7:
                    p.curves += other.curves
                elif np.linalg.norm(b - d) < 1e-7:
                    p.curves += [v[::-1] for v in reversed(other.curves)]
                elif np.linalg.norm(a - d) < 1e-7:
                    p.curves = other.curves + p.curves
                elif np.linalg.norm(a - c) < 1e-7:
                    p.curves = [v[::-1] for v in reversed(other.curves)] + p.curves
                else:
                    continue
                p.source = min(p.source, other.source)
                opened.pop(i)
                found = True
                break
            if not found:
                break
        closed.append(p)
    return closed


def _loads(text, unit=.001):
    """Return pieces and warnings from a DXF. `unit` is meters per drawing unit."""
    check_text(text)
    unit = number(unit)
    if not 0 < unit <= 1000:
        raise PatternError("Choose a positive DXF unit")
    header, blocks, entities = _read(text)
    for i, (code, value) in enumerate(header[:-1]):
        if code == 9 and value == "$INSUNITS":
            key = int(number(header[i + 1][1]))
            if key and key not in _UNITS:
                raise PatternError("Unsupported DXF $INSUNITS")
            unit = _UNITS.get(key, unit)
    unit = _unit(entities, unit)
    result, garment, batches = Result(), document.new_garment("DXF"), []
    visits = 0
    geometry_size = sample_size = 0
    def expand(items, matrix, stack=()):
        nonlocal visits
        local = []
        for e in items:
            visits += 1
            if visits > MAX_ITEMS:
                raise PatternError("DXF expands to too many entities")
            if e.kind == "INSERT":
                block_name = e.get(2)
                if block_name not in blocks:
                    raise PatternError(f"DXF INSERT references missing block {block_name}")
                if block_name in stack or len(stack) >= 8:
                    raise PatternError("DXF INSERT nesting is cyclic or exceeds 8 levels")
                block, children = blocks[block_name]
                scale = np.diag([e.num(41, 1), e.num(42, 1)])
                if abs(np.linalg.det(scale)) < 1e-12:
                    raise PatternError("DXF INSERT has zero scale")
                a = math.radians(e.num(50))
                rotation = editing._rotation(a)
                rows, cols = int(e.num(71, 1)), int(e.num(70, 1))
                if min(rows, cols) < 1 or rows * cols > MAX_PIECES:
                    raise PatternError("DXF INSERT array is too large")
                for row in range(rows):
                    for col in range(cols):
                        visits += 1
                        if visits > MAX_ITEMS:
                            raise PatternError("DXF expands to too many INSERT instances")
                        op = np.eye(3)
                        op[:2, :2] = rotation @ scale
                        op[:2, 2] = e.point() + rotation @ [col * e.num(44), row * e.num(45)] - op[:2, :2] @ block.point()
                        if e.num(210) or e.num(220) or abs(e.num(30)) > 1e-8:
                            result.skipped += 1
                            continue
                        if e.num(230, 1) < 0:
                            op = np.diag([-1., 1., 1.]) @ op
                        # Unit text in a block describes its unscaled coordinates.
                        child_unit = _unit(children, unit)
                        if not stack:
                            base = np.diag([child_unit, child_unit, 1.])
                        else:
                            base = matrix
                        expanded = expand(children, base @ op, stack + (block_name,))
                        if stack:
                            local.extend(expanded)
                        else:
                            batches.append((_unicode(block_name), expanded))
            else:
                local.append((e, matrix))
        return local
    plain = expand(entities, np.diag([unit, unit, 1.]))
    if plain:
        batches.append(("Pattern", plain))
    for default_name, items in batches:
        layers, turns, notches, grains, mirrors, comments = {}, [], [], [], [], []
        analytic_ends = []
        name, quantity = default_name, 1
        for source, (e, matrix) in enumerate(items, 1):
            comments.extend((v, matrix) for c, v in e.tags if c == 999)
            layer = e.get(8, "0")
            if e.kind in {"TEXT", "MTEXT"}:
                text_value = _unicode(e.get(1, ""))
                match = re.match(r"(?:PIECE\s*NAME|NAME)\s*[:=]\s*(.*)", text_value, re.I)
                if match:
                    name = match[1]
                match = re.match(r"(?:QUANTITY|QTY)\s*[:=]\s*(\d+)", text_value, re.I)
                if match:
                    quantity = int(match[1])
                continue
            if e.kind == "POINT":
                p = transform([np.array([e.point(), e.point()])], matrix)[0][0]
                if layer == TURN_POINTS:
                    turns.append(p)
                elif layer == NOTCHES:
                    notches.append((p, p))
                elif layer != CURVE_POINTS:
                    result.skipped += 1
                continue
            if any(abs(e.num(c)) > 1e-8 for c in (30, 31, 38)) or e.num(210) or e.num(220):
                result.skipped += 1
                continue
            op = matrix.copy()
            if e.num(230, 1) < 0:
                op = op @ np.diag([-1., 1., 1.])
            path = _geometry(e, .00002 / max(np.linalg.norm(op[:2, :2], 2), 1e-20))
            if path is None:
                result.skipped += 1
                continue
            geometry_size += len(path.curves)
            if geometry_size > MAX_ITEMS:
                raise PatternError("DXF has too many geometry segments")
            path.curves = transform(path.curves, op)
            path.source = source
            if not path.curves:
                continue
            if path.breaks:
                analytic_ends.extend(c[0] for c in transform([np.array([p, p]) for p in path.breaks], op))
            if e.kind in {"ARC", "CIRCLE", "ELLIPSE", "SPLINE"}:
                analytic_ends.extend((path.curves[0][0], path.curves[-1][-1]))
            if path.kind == "spline":
                path.kind = ""
            if layer == GRAIN:
                v = path.curves[-1][-1] - path.curves[0][0]
                if np.linalg.norm(v) < 1e-10:
                    raise PatternError("DXF grain line has no length")
                grains.append(((path.curves[-1][-1] + path.curves[0][0]) / 2, math.atan2(-v[0], v[1])))
            elif layer == NOTCHES:
                notches.append((path.curves[0][0], path.curves[-1][-1]))
            elif layer == MIRROR:
                mirrors.append((path.curves[0][0], path.curves[-1][-1]))
            elif layer in {TURN_POINTS, CURVE_POINTS, ANNOTATION}:
                result.skipped += 1
            else:
                layers.setdefault(layer, []).append(path)
        joined = {layer: _join(paths) for layer, paths in layers.items()}
        use_sew = any(p.closed for p in joined.get(SEW_LINE, []))
        cutting_paths = joined.pop(BOUNDARY, []) if use_sew else []
        paths = []
        path_turns, exact_notches, folds, exact_edges = {}, [], {}, {}
        exact_allowance = None
        for comment, matrix in comments:
            parts = comment.split()
            if not parts or not parts[0].startswith("DB"):
                continue
            try:
                if parts[0] == 'DBALLOW' and len(parts) >= 3:
                    basis = matrix[:2, :2]
                    scale = np.linalg.norm(basis[:, 0]) * 1000
                    if np.allclose(basis.T @ basis, np.eye(2) * (scale / 1000) ** 2, rtol=1e-8, atol=1e-20):
                        base = number(parts[1]) * scale
                        values = [None if v == 'default' else number(v) * scale for v in parts[2:]]
                        exact_allowance = base, values
                elif parts[0] == 'DBEDGE' and len(parts) in (8, 12):
                    pi, ei, count = map(int, parts[1:4])
                    if count not in (2, 4) or len(parts) != 4 + count * 2:
                        raise PatternError('Invalid DXF edge comment')
                    c = np.array([number(x) for x in parts[4:]]).reshape(count, 2)
                    exact_edges.setdefault(pi, {})[ei] = transform([c], matrix)[0]
                elif parts[0] == "DBTURN" and len(parts) == 5:
                    pi, ei = int(parts[1]), int(parts[2])
                    p = transform([np.array([[number(parts[3]), number(parts[4])]] * 2)], matrix)[0][0]
                    path_turns.setdefault(pi, []).append((ei, p))
                elif parts[0] == "DBNOTCH" and len(parts) == 4:
                    exact_notches.append((int(parts[1]), int(parts[2]), number(parts[3])))
                elif parts[0] == "DBFOLD" and len(parts) == 4:
                    angle = number(parts[2])
                    if not 0 <= angle <= math.pi or parts[3] not in {"mountain", "valley"}:
                        raise PatternError("Invalid DXF fold")
                    folds[int(parts[1])] = document.Fold(angle, parts[3])
                else:
                    raise PatternError("Invalid DXF pattern comment")
            except ValueError as error:
                raise PatternError("Invalid DXF pattern comment") from error
        internal_index = 0
        ordered = sorted(((layer, p) for layer, group in joined.items() for p in group), key=lambda item: item[1].source)
        for _, p in ordered:  # before fitting, which is slow
            sample_size += len(samples(p.curves))
            if sample_size > MAX_ITEMS:
                raise PatternError("The drawing needs too many geometry samples")
        for layer, p in ordered:
            pi = 0 if layer in {BOUNDARY, SEW_LINE} else internal_index + 1
            if layer in {INTERNAL, CUTOUT}:
                p.kind = "cutout" if layer == CUTOUT else "internal"
                p.fold = folds.get(internal_index, document.Fold())
                internal_index += 1
            own_turns = path_turns.get(pi)
            marks = [t for _, t in sorted(own_turns)] if own_turns else (turns if layer in {BOUNDARY, SEW_LINE} and turns else None)
            # Explicit turn points can lie within an ARC or a bulged segment.
            if marks:
                for mark in marks:
                    for i, c in enumerate(p.curves):
                        t, _, distance = curves.nearest(c, mark)
                        if distance < 2e-6 and 1e-8 < t < 1 - 1e-8:
                            p.curves[i:i + 1] = list(curves.split(c, t))
                            break
            own_edges = exact_edges.get(pi)
            exact = [own_edges[i] for i in range(len(own_edges))] if own_edges and sorted(own_edges) == list(range(len(own_edges))) else None
            if exact:
                a, b = samples(exact), samples(p.curves)
                if (polylines.distance_to_segments(a, b[:-1], b[1:]).max() > TOLERANCE
                        or polylines.distance_to_segments(b, a[:-1], a[1:]).max() > TOLERANCE):
                    exact = None
            p.curves = exact if exact else fit_points(samples(p.curves), marks, p.closed, analytic_ends)
            paths.append(p)
        candidates = classify(paths)
        assigned_notches = {id(boundary): [] for boundary, _ in candidates}
        assigned_mirrors = {}
        assigned_grain = {}
        def nearest_boundary(point, include_internal=False):
            if not candidates:
                return None
            return min(candidates, key=lambda item: min(curves.nearest(c, point)[2]
                       for path in [item[0], *(item[1] if include_internal else [])] for c in path.curves))[0]
        for point in notches:
            target = nearest_boundary(point[0], True)
            if target is not None:
                assigned_notches[id(target)].append(point)
        for mirror in mirrors:
            target = nearest_boundary(mirror[0])
            if target is not None:
                assigned_mirrors[id(target)] = mirror
        for center, angle in grains:
            containing = [b for b, _ in candidates if polylines.contains(samples(b.curves), center)]
            target = (min(containing, key=lambda b: abs(sum(curves_area(c) for c in b.curves)))
                      if containing else nearest_boundary(center))
            if target is not None:
                assigned_grain[id(target)] = angle
        for boundary, inside in candidates:
            piece = None
            mirror = assigned_mirrors.get(id(boundary))
            grain = assigned_grain.get(id(boundary), 0.)
            if len(result.pieces) >= MAX_PIECES:
                raise PatternError("DXF has too many pieces")
            try:
                piece = build_piece(garment, name, boundary.curves, inside, grain, exact_notches)
                cut = min((p for p in cutting_paths if p.closed),
                          key=lambda p: np.linalg.norm(samples(p.curves).mean(axis=0) - samples(boundary.curves).mean(axis=0)), default=None)
                recover_allowance(piece, cut.curves if cut else None, result.warnings, exact_allowance)
                if not exact_notches:
                    edges = list(document.piece_edges(piece))
                    missed = 0
                    for ends in assigned_notches[id(boundary)]:
                        hits = [(curves.nearest(editing.edge_curve(piece, e), point), e) for e in edges for point in ends]
                        if cut is not None:
                            projected = []
                            for e in piece.outline:
                                c = editing.edge_curve(piece, e)
                                for point in ends:
                                    t = curves.nearest(c, point)[0]
                                    fraction = float(curves.t_to_fraction(c, t))
                                    try:
                                        mark = seam_allowance.notch_position(piece, e, fraction)
                                        projected.append(((t, mark, float(np.linalg.norm(mark - point))), e))
                                    except editing.EditError:
                                        pass
                            hits += projected
                        (t, _, distance), edge = min(hits, key=lambda hit: hit[0][2])
                        if distance > (_ALLOWANCE_REACH if use_sew else _NOTCH_REACH):
                            missed += 1
                            continue
                        fraction = float(curves.t_to_fraction(editing.edge_curve(piece, edge), t))
                        piece.notches.append(document.Notch(garment.new_id("notch"), edge.id, fraction))
                    if missed:
                        result.warnings.append(f"{name}: left out {missed} notch{'es' if missed > 1 else ''} away from any edge")
                garment.pieces.append(piece)
                fold_edge = None
                if mirror is not None:
                    for edge in piece.outline:
                        c = editing.edge_curve(piece, edge)
                        if len(c) != 2:
                            continue
                        a, b = mirror
                        v = b - a
                        if np.linalg.norm(v) < 1e-10:
                            raise PatternError("Mirror line has no length")
                        if np.abs((c[:, 0] - a[0]) * v[1] - (c[:, 1] - a[1]) * v[0]).max() / np.linalg.norm(v) < 1e-6:
                            fold_edge = edge
                            break
                if fold_edge:
                    symmetry.unfold(garment, piece.id, fold_edge.id)
                    piece = garment.piece(piece.id)
                    piece.symmetry = None
                    result.warnings.append(f"{name}: unfolded mirrored half")
                elif mirror is not None:
                    raise PatternError("Mirror line must follow a straight outline edge")
                if quantity != 1:
                    # A count to cut, often a left and a right. It doesn't say which way they face.
                    result.warnings.append(f"{name}: the file asks for {quantity} of this piece")
                result.pieces.append(piece)
            except (ValueError, np.linalg.LinAlgError) as error:
                if piece is not None:
                    garment.pieces[:] = [p for p in garment.pieces if p.id != piece.id]
                result.warnings.append(f"{name}: {error}")
    if not result.pieces:
        raise PatternError("; ".join(result.warnings) or "DXF contains no closed pattern outlines")
    return result


def loads(text, unit=.001):
    """Return validated pieces and a report from DXF text."""
    from . import pattern_sizes
    restored = pattern_sizes.read_dxf(text)
    if restored is not None:
        return restored
    try:
        return _loads(text, unit)
    except PatternError:
        raise
    except (ValueError, OverflowError, ZeroDivisionError, IndexError, RecursionError) as error:
        raise PatternError(f"Invalid DXF geometry: {error}") from error
