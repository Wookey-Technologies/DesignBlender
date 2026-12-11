# SPDX-License-Identifier: Apache-2.0
"""SVG pattern text, in meters in memory and millimeters on export."""

import math
import re
import xml.etree.ElementTree as ET

import numpy as np

from . import curves, document, editing, seam_allowance
from .pattern_files import (MAX_ITEMS, MAX_PATH, MAX_PIECES, Fold, Path, PatternError, Result,
                            arc as _arc, build_piece, check_text, chosen, classify, number, polyline, recover_allowance, transform)

_NS = "http://www.w3.org/2000/svg"
_NUM = r"[-+]?(?:\d*\.\d+|\d+\.?\d*)(?:[eE][-+]?\d+)?"
_TOKEN = re.compile(r"[A-Za-z]|" + _NUM)
_UNITS = {"": .0254 / 96, "px": .0254 / 96, "mm": .001, "cm": .01,
          "in": .0254, "pt": .0254 / 72, "pc": .0254 / 6, "m": 1.}
ET.register_namespace("", _NS)


def _fmt(value):
    return format(float(value), ".15g")


def _element(parent, tag, **attrs):
    return ET.SubElement(parent, f"{{{_NS}}}{tag}", {k.replace("_", "-"): str(v) for k, v in attrs.items()})


def _path_text(piece, edges, shape=None):
    commands = []
    shape = [editing.edge_curve(piece, e) for e in edges] if shape is None else shape
    for i, c in enumerate(shape):
        c = editing.to_table(piece, c) * [1000, -1000]
        if i == 0:
            commands.append("M" + " ".join(map(_fmt, c[0])))
        commands.append(("L" if len(c) == 2 else "C") + " ".join(_fmt(v) for v in c[1:].ravel()))
    return " ".join(commands)


def dumps(garment, piece_ids=None, *, all_sizes=False):
    """Return a true-size SVG of all pieces or the given piece IDs."""
    if all_sizes:
        from . import pattern_sizes
        return pattern_sizes.svg(garment, piece_ids, dumps)
    pieces = chosen(garment, piece_ids)
    cutting = {}
    for p in pieces:
        if seam_allowance.has_allowance(p):
            try:
                cutting[p.id] = seam_allowance.cutting_line(p)
            except editing.EditError as error:
                raise PatternError(f'{p.name}: {error}') from error
    bounds = [curves.bounds(editing.to_table(p, editing.edge_curve(p, e)) * [1000, -1000])
              for p in pieces for e in p.outline]
    bounds += [(v.min(axis=0), v.max(axis=0)) for p in pieces if p.id in cutting
               for v in [editing.to_table(p, cutting[p.id]) * [1000, -1000]]]
    low, high = np.min([b[0] for b in bounds], axis=0) - 10, np.max([b[1] for b in bounds], axis=0) + 10
    root = ET.Element(f"{{{_NS}}}svg", {"version": "1.1", "width": _fmt(high[0] - low[0]) + "mm",
                                     "height": _fmt(high[1] - low[1]) + "mm",
                                     "viewBox": " ".join(map(_fmt, [*low, *(high - low)]))})
    styles = {"sew": "#3987a8", "boundary": "#222", "internal": "#3987a8", "cutout": "#ce4b59",
              "notch": "#c48b12", "grain": "#69915a"}
    for p in pieces:
        name = "".join(c if (ord(c) >= 32 and not 0xD800 <= ord(c) <= 0xDFFF
                              and ord(c) not in (0xFFFE, 0xFFFF)) or c in "\t\n\r" else "�" for c in p.name)
        g = _element(root, "g", data_pattern_piece="1", data_name=name)
        cut = cutting.get(p.id)
        if cut is not None:
            _element(g, 'path', d=_path_text(p, [], [cut[i:i + 2] for i in range(len(cut) - 1)]) + ' Z',
                     **{'class': 'cutting'}, data_kind='boundary', fill='none', stroke=styles['boundary'], stroke_width='0.5')
        for kind, edges, closed, fold in [("sew" if cut is not None else "boundary", p.outline, True, Fold()),
                *(("cutout" if l.hole else "internal", l.edges, l.closed, l.fold) for l in p.lines)]:
            attrs = {}
            if edges is p.outline:
                attrs['data-seam-allowance'] = _fmt(p.seam_allowance)
                attrs['data-edge-allowances'] = ' '.join('default' if e.seam_allowance is None else _fmt(e.seam_allowance) for e in edges)
            _element(g, "path", **attrs, d=_path_text(p, edges) + (" Z" if closed else ""),
                     **{"class": kind}, data_kind=kind, data_fold_angle=_fmt(fold.angle),
                     data_fold_direction=fold.direction, fill="none", stroke=styles[kind], stroke_width="0.5")
        edges = {e.id: (pi, ei, e) for pi, path in enumerate([p.outline, *(l.edges for l in p.lines)])
                 for ei, e in enumerate(path)}
        for n in p.notches:
            pi, ei, e = edges[n.edge]
            c = editing.to_table(p, editing.edge_curve(p, e)) * [1000, -1000]
            t = float(curves.fraction_to_t(c, n.position))
            pos, tangent = curves.evaluate(c, t), curves.tangent(c, t)
            if cut is not None and pi == 0:
                pos = editing.to_table(p, seam_allowance.notch_position(p, e, n.position, cut)) * [1000, -1000]
            normal = np.array([-tangent[1], tangent[0]]) * 3
            _element(g, "path", d="M" + " ".join(map(_fmt, pos)) + " L" + " ".join(map(_fmt, pos + normal)),
                     **{"class": "notch"}, data_kind="notch", data_path=pi, data_edge=ei,
                     data_position=_fmt(n.position), stroke=styles["notch"], stroke_width="0.7")
        low_p, high_p = np.min(list(p.points.values()), axis=0), np.max(list(p.points.values()), axis=0)
        center = (low_p + high_p) / 2
        vector = np.array([-math.sin(p.grain), math.cos(p.grain)]) * np.min(high_p - low_p) * .3
        a, b = editing.to_table(p, [center - vector, center + vector]) * [1000, -1000]
        _element(g, "line", x1=_fmt(a[0]), y1=_fmt(a[1]), x2=_fmt(b[0]), y2=_fmt(b[1]),
                 **{"class": "grain"}, data_kind="grain", stroke=styles["grain"], stroke_width="0.5")
    return ET.tostring(root, encoding="unicode", xml_declaration=True)


def _numbers(text):
    if re.sub(_NUM, "", text).strip(" ,\t\r\n"):
        raise PatternError("Invalid SVG numeric list")
    return [number(t) for t in re.findall(_NUM, text)]


def _matrix(text):
    m = np.eye(3)
    rest = text
    if len(rest) > 4096:
        raise PatternError("SVG transform list is too long")
    while rest.strip():
        match = re.match(r"\s*,?\s*([A-Za-z]+)\s*\(([^()]*)\)", rest)
        if not match:
            raise PatternError("Invalid SVG transform")
        kind, values = match[1], _numbers(match[2])
        op = np.eye(3)
        if kind == "matrix" and len(values) == 6:
            a, b, c, d, e, f = values
            op = np.array([[a, c, e], [b, d, f], [0, 0, 1.]])
        elif kind == "translate" and len(values) in (1, 2):
            op[:2, 2] = (values + [0])[:2]
        elif kind == "scale" and len(values) in (1, 2):
            op[0, 0], op[1, 1] = values[0], values[-1]
        elif kind == "rotate" and len(values) in (1, 3):
            a = math.radians(values[0])
            op[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
            if len(values) == 3:
                op[:2, 2] = np.array(values[1:]) - op[:2, :2] @ values[1:]
        elif kind in ("skewX", "skewY") and len(values) == 1:
            op[0 if kind == "skewX" else 1, 1 if kind == "skewX" else 0] = math.tan(math.radians(values[0]))
        else:
            raise PatternError(f"Invalid SVG {kind} transform")
        m = m @ op
        if not np.isfinite(m).all() or np.abs(m).max() > 1e12:
            raise PatternError("SVG transform is too large")
        rest = rest[match.end():]
    return m



def _endpoint_arc(a, b, rx, ry, angle, large, sweep):
    if large not in (0, 1) or sweep not in (0, 1):
        raise PatternError("SVG arc flags must be 0 or 1")
    rx, ry = abs(rx), abs(ry)
    if np.linalg.norm(b - a) < 1e-12:
        return []
    if rx < 1e-100 or ry < 1e-100:
        return [np.array([a, b])]
    phi = math.radians(angle)
    rot = np.array([[math.cos(phi), -math.sin(phi)], [math.sin(phi), math.cos(phi)]])
    p = rot.T @ (a - b) / 2
    ratio = (p[0] / rx) ** 2 + (p[1] / ry) ** 2
    if ratio > 1:
        rx, ry = rx * math.sqrt(ratio), ry * math.sqrt(ratio)
    factor = math.sqrt(max(0, (rx * ry) ** 2 - (rx * p[1]) ** 2 - (ry * p[0]) ** 2)
                       / max((rx * p[1]) ** 2 + (ry * p[0]) ** 2, 1e-300))
    if large == sweep:
        factor = -factor
    cp = factor * np.array([rx * p[1] / ry, -ry * p[0] / rx])
    center = rot @ cp + (a + b) / 2
    u, v = (p - cp) / [rx, ry], (-p - cp) / [rx, ry]
    start = math.atan2(u[1], u[0])
    delta = math.atan2(u[0] * v[1] - u[1] * v[0], u @ v)
    if sweep and delta < 0:
        delta += math.tau
    if not sweep and delta > 0:
        delta -= math.tau
    result = _arc(center, rx, ry, angle, start, delta)
    result[0][0], result[-1][-1] = a, b
    return result


def _path(text):
    if _TOKEN.sub("", text).strip(" ,\t\n\r"):
        raise PatternError("Invalid SVG path data")
    tokens = _TOKEN.findall(text)
    if len(tokens) > MAX_ITEMS * 8:
        raise PatternError("SVG path has too many commands")
    i, command, previous = 0, None, None
    pos = np.zeros(2)
    start, shape, result = pos.copy(), [], []
    cubic, quad = None, None
    arity = {"M": 2, "L": 2, "H": 1, "V": 1, "C": 6, "S": 4, "Q": 4, "T": 2, "A": 7}
    while i < len(tokens):
        if tokens[i].isalpha():
            command = tokens[i]
            i += 1
        if command is None:
            raise PatternError("SVG path must begin with a command")
        kind, relative = command.upper(), command.islower()
        if kind == "Z":
            if shape:
                if np.linalg.norm(pos - start) > 1e-10:
                    shape.append(np.array([pos, start]))
                result.append(Path(shape, True))
            shape, pos, command, previous = [], start.copy(), None, "Z"
            continue
        if kind not in arity:
            raise PatternError(f"Unsupported SVG path command {command}")
        if previous is None and kind != "M":
            raise PatternError("SVG path must start with moveto")
        values = []
        for index in range(arity[kind]):
            if i >= len(tokens) or tokens[i].isalpha():
                raise PatternError(f"Truncated SVG {command} command")
            if kind == "A" and index in (3, 4):
                if tokens[i][0] not in "01":
                    raise PatternError("SVG arc flags must be 0 or 1")
                values.append(float(tokens[i][0]))
                tokens[i] = tokens[i][1:]
                if not tokens[i]:
                    i += 1
            else:
                values.append(number(tokens[i]))
                i += 1
        v = np.array(values)
        origin = pos.copy() if relative else np.zeros(2)
        if kind == "M":
            if shape:
                result.append(Path(shape))
            pos = start = v + origin
            shape = []
            command = "l" if relative else "L"
        elif kind in {"L", "H", "V"}:
            end = v + origin if kind == "L" else pos.copy()
            if kind == "H":
                end[0] = v[0] + origin[0]
            if kind == "V":
                end[1] = v[0] + origin[1]
            if np.linalg.norm(end - pos) > 1e-12:
                shape.append(np.array([pos, end]))
            pos = end
        elif kind in {"C", "S"}:
            v = v.reshape(-1, 2) + origin
            c1 = v[0] if kind == "C" else (2 * pos - cubic if previous in {"C", "S"} else pos)
            c2, end = v[-2:]
            shape.append(np.array([pos, c1, c2, end]))
            pos, cubic = end, c2
        elif kind in {"Q", "T"}:
            v = v.reshape(-1, 2) + origin
            q = v[0] if kind == "Q" else (2 * pos - quad if previous in {"Q", "T"} else pos)
            end = v[-1]
            shape.append(np.array([pos, pos + 2 / 3 * (q - pos), end + 2 / 3 * (q - end), end]))
            pos, quad = end, q
        elif kind == "A":
            end = v[-2:] + origin
            shape.extend(_endpoint_arc(pos, end, *v[:5]))
            pos = end
        previous = kind
        if len(shape) > MAX_PATH:
            raise PatternError("SVG path has too many edges")
    if shape:
        result.append(Path(shape, np.linalg.norm(shape[0][0] - shape[-1][-1]) < 1e-10))
    return result


def _length(text, pixel_size):
    match = re.fullmatch(r"\s*(" + _NUM + r")\s*([a-z]*)\s*", text)
    if not match or match[2] not in _UNITS:
        raise PatternError(f"Unsupported SVG length: {text[:60]}")
    return number(match[1]) * (pixel_size if match[2] in ("", "px") else _UNITS[match[2]])


def _viewport(node, pixel_size):
    vb = _numbers(node.get("viewBox", ""))
    if vb and (len(vb) != 4 or min(vb[2:]) <= 0):
        raise PatternError("Invalid SVG viewBox")
    width = _length(node.get("width", str(vb[2] if vb else 300)), pixel_size)
    height = _length(node.get("height", str(vb[3] if vb else 150)), pixel_size)
    if min(width, height) <= 0:
        raise PatternError("SVG dimensions must be positive")
    sx, sy = (width / vb[2], height / vb[3]) if vb else (pixel_size, pixel_size)
    x, y = (vb[0], vb[1]) if vb else (0, 0)
    offset = np.zeros(2)
    aspect = node.get("preserveAspectRatio", "xMidYMid meet").split()
    if vb and aspect and aspect[0] != "none":
        s = max(sx, sy) if "slice" in aspect else min(sx, sy)
        spare = np.array([width - vb[2] * s, height - vb[3] * s])
        for j, axis in enumerate(("x", "Y")):
            offset[j] = spare[j] * (1 if axis + "Max" in aspect[0] else .5 if axis + "Mid" in aspect[0] else 0)
        sx = sy = s
    return np.array([[sx, 0, offset[0] - x * sx], [0, -sy, -offset[1] + y * sy], [0, 0, 1.]])


def _shapes(node, pixel_size):
    tag = node.tag.rsplit("}", 1)[-1]
    def val(key, default="0"):
        text = node.get(key, default)
        # Lengths on geometry use user units; physical lengths use the current px scale.
        return _length(text, pixel_size) / pixel_size
    if tag == "path":
        return _path(node.get("d", ""))
    if tag in {"polyline", "polygon"}:
        v = _numbers(node.get("points", ""))
        if len(v) % 2:
            raise PatternError("SVG points need coordinate pairs")
        pts = np.array(v).reshape(-1, 2)
        closed = tag == "polygon" or (len(pts) > 2 and np.linalg.norm(pts[0] - pts[-1]) < 1e-10)
        return [Path(polyline(pts, closed), closed)]
    if tag == "line":
        return [Path(polyline([(val("x1"), val("y1")), (val("x2"), val("y2"))]))]
    if tag in {"ellipse", "circle"}:
        rx, ry = (val("r"), val("r")) if tag == "circle" else (val("rx"), val("ry"))
        if min(rx, ry) <= 0:
            raise PatternError("SVG radii must be positive")
        return [Path(_arc(np.array([val("cx"), val("cy")]), rx, ry, 0, 0, math.tau), True)]
    if tag == "rect":
        x, y, w, h = (val(k) for k in ("x", "y", "width", "height"))
        if min(w, h) <= 0:
            raise PatternError("SVG rectangle dimensions must be positive")
        rx = min(abs(val("rx", node.get("ry", "0"))), w / 2)
        ry = min(abs(val("ry", node.get("rx", "0"))), h / 2)
        if not rx or not ry:
            return [Path(polyline([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], True), True)]
        shape = []
        centers = [(x + w - rx, y + ry), (x + w - rx, y + h - ry),
                   (x + rx, y + h - ry), (x + rx, y + ry)]
        for i, center in enumerate(centers):
            arc = _arc(np.array(center), rx, ry, 0, -math.pi / 2 + i * math.pi / 2, math.pi / 2)
            if shape and np.linalg.norm(shape[-1][-1] - arc[0][0]) > 1e-12:
                shape.append(np.array([shape[-1][-1], arc[0][0]]))
            shape.extend(arc)
        shape.append(np.array([shape[-1][-1], shape[0][0]]))
        return [Path(shape, True)]
    return []


def _loads(text, pixel_size=.0254 / 96):
    """Return pieces and warnings from SVG text. Bare pixels default to 96 dpi."""
    check_text(text)
    pixel_size = number(pixel_size)
    if not 0 < pixel_size <= 1:
        raise PatternError("SVG pixel size must be between zero and one meter")
    if re.search(r"<!\s*(?:DOCTYPE|ENTITY)\b", text, re.I):
        raise PatternError("SVG DTD and entity declarations are not allowed")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as error:
        raise PatternError(f"Invalid SVG XML: {error}") from error
    if root.tag.rsplit("}", 1)[-1] != "svg":
        raise PatternError("The document is not an SVG")
    result, garment = Result(), document.new_garment("SVG")
    generic, groups, names = [], [], {}
    count = 0
    total_edges = 0
    def walk(node, matrix, paths, extras, name, rule="nonzero", depth=0):
        nonlocal count, total_edges
        count += 1
        if count > MAX_ITEMS or depth > 32:
            raise PatternError("SVG has too many elements or nested groups")
        tag = node.tag.rsplit("}", 1)[-1]
        if tag in {"script", "image", "text", "a", "defs", "metadata", "style", "title", "desc"}:
            return
        matrix = matrix @ _matrix(node.get("transform", ""))
        if tag == "svg" and depth:
            viewport = np.diag([1 / pixel_size, -1 / pixel_size, 1.]) @ _viewport(node, pixel_size)
            viewport[:2, 2] += [_length(node.get("x", "0"), pixel_size) / pixel_size,
                                _length(node.get("y", "0"), pixel_size) / pixel_size]
            matrix = matrix @ viewport
        if tag == "g" and node.get("data-pattern-piece") is not None:
            if node.get("data-pattern-piece") != "1":
                raise PatternError("Invalid SVG pattern group")
            local, marks = [], {"notches": [], "grain": 0.}
            for child in node:
                walk(child, matrix, local, marks, node.get("data-name", "Pattern"), rule, depth + 1)
            groups.append((node.get("data-name", "Pattern"), local, marks))
            return
        name = node.get("data-name", node.get("id", name))
        style = dict(part.split(":", 1) for part in node.get("style", "").split(";") if ":" in part)
        rule = node.get("fill-rule", style.get("fill-rule", rule)).strip()
        if rule not in {"nonzero", "evenodd"}:
            raise PatternError("Invalid SVG fill rule")
        shapes = _shapes(node, pixel_size)
        kind = node.get("data-kind", "")
        if not kind:
            classes = set(node.get('class', '').split())
            if classes & {'sew', 'sew-line'}:
                kind = 'sew'
            elif classes & {'cutting', 'cutting-line'}:
                kind = 'boundary'
        kind = {'sew-line': 'sew', 'cutting-line': 'boundary'}.get(kind, kind)
        if kind not in {"", "boundary", "sew", "internal", "cutout", "grain", "notch"}:
            raise PatternError("Invalid SVG pattern mark")
        for p in shapes:
            if not p.curves:
                continue
            p.curves = transform(p.curves, matrix)
            total_edges += len(p.curves)
            if total_edges > MAX_ITEMS:
                raise PatternError("SVG has too many edges")
            if kind == "grain":
                v = p.curves[-1][-1] - p.curves[0][0]
                if np.linalg.norm(v) < 1e-10:
                    raise PatternError("SVG grain line has no length")
                extras["grain"] = math.atan2(-v[0], v[1])
                continue
            if kind == "notch":
                try:
                    pi, ei = int(node.get("data-path", "")), int(node.get("data-edge", ""))
                except ValueError as error:
                    raise PatternError("Invalid SVG notch edge") from error
                extras["notches"].append((pi, ei, number(node.get("data-position"))))
                continue
            if node.get('data-seam-allowance') is not None:
                scale = np.linalg.norm(matrix[:2, 0]) * 1000
                if np.allclose(matrix[:2, :2].T @ matrix[:2, :2], np.eye(2) * (scale / 1000) ** 2, rtol=1e-8, atol=1e-20):
                    extras['allowance'] = (number(node.get('data-seam-allowance')) * scale,
                        [None if v == 'default' else number(v) * scale for v in node.get('data-edge-allowances', '').split()])
            p.kind, p.source, p.rule = kind, count, rule
            p.fold = Fold(number(node.get("data-fold-angle", "0")), node.get("data-fold-direction", "mountain"))
            if not 0 <= p.fold.angle <= math.pi or p.fold.direction not in {"mountain", "valley"}:
                raise PatternError("Invalid SVG fold")
            if kind in {"boundary", "sew", "cutout"} and not p.closed:
                raise PatternError("SVG boundary and cutout paths must be closed")
            names[id(p)] = name
            paths.append(p)
        if tag not in {"svg", "g", "path", "rect", "circle", "ellipse", "line", "polygon", "polyline"}:
            result.skipped += 1
            return
        for child in node:
            walk(child, matrix, paths, extras, name, rule, depth + 1)
    walk(root, _viewport(root, pixel_size), generic, {"notches": [], "grain": 0.}, "Pattern")
    tasks = []
    for name, paths, marks in groups:
        boundaries = [p for p in paths if p.kind == "boundary"]
        if len(boundaries) != 1:
            raise PatternError(f"{name}: expected one SVG boundary")
        sew = [p for p in paths if p.kind == 'sew']
        if len(sew) > 1:
            raise PatternError(f'{name}: expected one SVG sew line')
        if sew:
            marks['cutting'] = boundaries[0].curves
        tasks.append((name, sew[0] if sew else boundaries[0], [p for p in paths if p.kind in {"internal", "cutout"}], marks))
    sew_paths = [p for p in generic if p.kind == 'sew']
    for boundary, inside in classify([p for p in generic if p.kind != 'sew']):
        marks = {"notches": [], "grain": 0.}
        sew = min(sew_paths, key=lambda p: np.linalg.norm(p.curves[0][0] - boundary.curves[0][0]), default=None)
        if sew is not None and boundary.kind == 'boundary':
            marks['cutting'] = boundary.curves
            marks['allowance'] = None
            sew_paths.remove(sew)
            tasks.append((names[id(boundary)], sew, inside, marks))
        else:
            tasks.append((names[id(boundary)], boundary, inside, marks))
    if len(tasks) > MAX_PIECES:
        raise PatternError("SVG has too many pattern pieces")
    for name, boundary, inside, marks in tasks:
        try:
            piece = build_piece(garment, name, boundary.curves, inside, marks["grain"], marks["notches"])
            recover_allowance(piece, marks.get('cutting'), result.warnings, marks.get('allowance'))
            result.pieces.append(piece)
        except (ValueError, np.linalg.LinAlgError) as error:
            result.warnings.append(f"{name}: {error}")
    if not result.pieces:
        raise PatternError("; ".join(result.warnings) or "SVG contains no closed pattern outlines")
    return result


def loads(text, pixel_size=.0254 / 96):
    """Return validated pieces and a report from SVG text."""
    from . import pattern_sizes
    restored = pattern_sizes.read_svg(text)
    if restored is not None:
        return restored
    try:
        return _loads(text, pixel_size)
    except PatternError:
        raise
    except (ValueError, OverflowError, ZeroDivisionError, IndexError, RecursionError) as error:
        raise PatternError(f"Invalid SVG geometry: {error}") from error
