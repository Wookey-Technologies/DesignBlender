# SPDX-License-Identifier: Apache-2.0
"""Detached nested print drawings. Coordinates stay in each piece's own frame."""

import copy
import math
import re
from dataclasses import replace

import numpy as np

from . import curves, pattern_files, sizes
from .pdf import PT_PER_METER, text_width_pt, wrap_text
from . import print_pattern as printing

LINE_TOLERANCE = .00005  # printed curves stay within 0.05 mm, like cutting lines with an allowance


def _style(index):
    patterns = ((), (9, 3), (3, 2), (9, 2, 1, 2), (9, 2, 1, 2, 1, 2))
    return patterns[index] if index < len(patterns) else (12, 2) + (1, 2) * (index - 2)


def _chosen(garment, piece_ids):
    try:
        return pattern_files.chosen(garment, piece_ids)
    except ValueError as error:
        detail = str(error)
        match = re.search(r'garment.sizes\[(\d+)\]', detail)
        if match:
            size = garment.sizes[int(match[1])]
            names = [p.name for p in garment.pieces if any(pid in detail for pid in p.points)
                     or any(e.id in detail for e in printing.piece_edges(p))
                     or any(n.id in detail for n in p.notches)]
            if not names:
                names = [p.name for p in garment.pieces]
            raise printing.PrintError(f'Size {size.name}, {", ".join(names)}: {detail}') from error
        raise


def _prepare(garment, piece_ids, on_fold, provider):
    chosen = _chosen(garment, piece_ids)
    expected = {p.id: p.name for p in chosen}
    groups = {}
    for size in garment.sizes:
        view = None
        try:
            view = _view(garment, size.name)
            found = {p.id for p in view.pieces}
            missing = [name for pid, name in expected.items() if pid not in found]
            if missing:
                raise printing.PrintError('Missing pieces: ' + ', '.join(missing))
            for piece in view.pieces:
                if piece.id in expected and on_fold and piece.symmetry is not None:
                    if printing.halve_symmetric_piece(piece) is None:
                        raise printing.PrintError(f'{piece.name}: cannot print this piece on the fold')
            marks = printing.prepare_printable_pieces(view, piece_ids=piece_ids, on_fold=on_fold,
                                                     seam_letters=False, text_outlines=provider)
        except (ValueError, KeyError, StopIteration) as error:
            # The ordinary collector can fail before returning a piece. Name that piece too.
            failures = []
            if view is not None:
                for piece in view.pieces:
                    if piece.id not in expected:
                        continue
                    try:
                        printing.prepare_printable_pieces(view, {piece.id}, on_fold=on_fold,
                                                         seam_letters=False, text_outlines=provider)
                    except (ValueError, KeyError, StopIteration) as problem:
                        failures.append(f'{piece.name}: {problem}')
            detail = '; '.join(failures) or str(error)
            raise printing.PrintError(f'Size {size.name}: {detail}') from error
        for mark in marks:
            if not np.isfinite(mark.cut_polygon).all() or len(mark.cut_polygon) < 4:
                raise printing.PrintError(f'Size {size.name}, {mark.name}: invalid cutting line')
            # The packing outline is too coarse to print as a curve.
            mark.cut_polygon = printing._flatten_closed_curves(mark.cut_curves, LINE_TOLERANCE)
            groups.setdefault(mark.piece_id, []).append((size.name, mark))
    result = []
    for variants in groups.values():
        if len(variants) != len(garment.sizes):
            present = {name for name, _ in variants}
            missing = ', '.join(s.name for s in garment.sizes if s.name not in present)
            raise printing.PrintError(f'{variants[0][1].name}: missing in size {missing}')
        first = copy.deepcopy(variants[0][1])
        # Assembly notes belong to the single-size print. Keep the cut instructions and fold.
        first.labels = [label for label in first.labels if label.bold_first]
        first.nested = variants
        # Include every outline, hole, and callout in packing and tile bounds.
        first.bounds = (np.min([m.bounds[0] for _, m in variants], axis=0) - .004,
                        np.max([m.bounds[1] for _, m in variants], axis=0) + .004)
        _name_callouts(first, provider)
        result.append(first)
    return result


def _view(garment, name):
    try:
        return sizes.at_size(garment, name)
    except (ValueError, KeyError) as error:
        key = str(error.args[0]) if error.args else ''
        pieces = [p.name for p in garment.pieces if key in p.points
                  or any(key == e.id for e in printing.piece_edges(p))
                  or any(key == n.id for n in p.notches)]
        detail = ', '.join(pieces) or ', '.join(p.name for p in garment.pieces)
        raise printing.PrintError(f'{detail}: cannot read size {name}: {error}') from error


def _name_callouts(mark, provider):
    low, high = (p.copy() for p in mark.bounds)
    cursor = high[1]
    for index, (name, variant) in enumerate(mark.nested):
        if text_width_pt(name, 6, text_outlines=provider) <= 95:
            continue
        rows = wrap_text(f'#{index+1} {name}', 160, 6.5, text_outlines=provider)
        height = (len(rows)*8.5 + 8)/PT_PER_METER
        pos = np.array([high[0] + .01 + 80/PT_PER_METER, cursor-height/2])
        right = variant.cut_polygon[np.argmax(variant.cut_polygon[:, 0])]
        box = printing._rotated_box(pos, 160/PT_PER_METER, height, 0)
        label = printing.PlacedLabel(pos, rows, 6.5, box=box,
                                    leader=(right, np.array([box[0]-.002, pos[1]])))
        mark.labels.append(label)
        cursor -= height
        mark.bounds = (np.minimum(mark.bounds[0], [low[0], cursor]),
                       np.maximum(mark.bounds[1], [box[2], high[1]]))


def _covers(a, b, poly):
    """A shared line needs continuous coverage, not just several crossings."""
    direction = b-a
    length = np.linalg.norm(direction)
    t = (poly-a) @ direction / (length*length)
    distance = np.linalg.norm(poly - (a + t[:, None]*direction), axis=1)
    on_line = (distance[:-1] < 1e-7) & (distance[1:] < 1e-7)
    intervals = np.sort(np.column_stack([t[:-1], t[1:]])[on_line], axis=1)
    covered = 0.
    tolerance = 1e-7/length
    for low, high in sorted(intervals.tolist()):
        if high < 0 or low > 1:
            continue
        if low > covered + tolerance:
            return False
        covered = max(covered, high)
        if covered >= 1-tolerance:
            return True
    return False


def _runs(variants):
    """Split shared edges without moving any cutting line, including partial overlaps."""
    return _split_runs([mark.cut_polygon for _, mark in variants])


def _split_runs(polygons):
    output = []
    for index, poly in enumerate(polygons):
        runs = []
        for a, b in zip(poly[:-1], poly[1:]):
            length = np.linalg.norm(b-a)
            if length < 1e-10:
                continue
            cuts = list(np.linspace(0, 1, max(2, math.ceil(length / .012) + 1)))
            for other in polygons:
                t = (other - a) @ (b-a) / (length*length)
                distance = np.linalg.norm(other - (a + t[:, None]*(b-a)), axis=1)
                cuts.extend(t[(distance < 1e-7) & (t > 0) & (t < 1)])
            cuts = np.unique(cuts)
            for low, high in zip(cuts[:-1], cuts[1:]):
                ends = a + np.array([low, (low+high)/2, high])[:, None]*(b-a)
                if np.linalg.norm(ends[-1]-ends[0]) < 1e-10:
                    continue
                members = tuple(j for j, other in enumerate(polygons)
                                if j == index or _covers(ends[0], ends[-1], other))
                if runs and runs[-1][0] == members:
                    runs[-1][1].append(ends[-1])
                else:
                    runs.append((members, [ends[0], ends[-1]]))
        if (len(runs) > 1 and runs[0][0] == runs[-1][0]
                and np.linalg.norm(poly[0]-poly[-1]) < 1e-10):
            members, tail = runs.pop()
            runs[0] = (members, tail + runs[0][1][1:])
        output.extend((members, np.array(points)) for members, points in runs if members[0] == index)
    return output


def _tag(names, members, provider=None):
    text = ' / '.join(names[i] for i in members)
    if text_width_pt(text, 6, text_outlines=provider) > 95:
        text = '/'.join(f'#{i+1}' for i in members)
    return text


def _label_path(page, points, text, index, scale, *, single=False):
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cum = np.r_[0, np.cumsum(lengths)]
    total = cum[-1]
    width = text_width_pt(text, 6, text_outlines=page.doc.text_outlines)
    if total < width + 12:
        return
    count = 1 if single else max(1, int(total // (110 * max(.3, scale / PT_PER_METER))))
    for k in range(count):
        distance = (k + .3 + .12*(index % 4)) / count * total
        distance = float(np.clip(distance, width/2 + 3, total - width/2 - 3))
        segment = min(len(lengths)-1, max(0, np.searchsorted(cum, distance, side='right')-1))
        tangent = points[segment+1] - points[segment]
        unit = tangent / max(lengths[segment], 1e-12)
        center = points[segment] + unit*(distance - cum[segment])
        angle = math.atan2(unit[1], unit[0])
        if angle > math.pi/2 or angle <= -math.pi/2:
            angle = math.remainder(angle + math.pi, math.tau)
        # Names sit beside the line; the exact cut path stays visible underneath.
        normal = np.array([-math.sin(angle), math.cos(angle)])
        pos = center + normal*2.4
        page.draw_text(*pos, text, 6, angle=angle, align='center', color=(0, 0, 0))


def _mark_paths(mark):
    for line in mark.internal_lines:
        if line.hole or line.is_diamond_dart or line.fold_angle > 1e-4:
            points = np.vstack([*[curves.flatten(c, LINE_TOLERANCE)[:-1] for c in line.curves],
                                line.curves[-1][-1:]])
            yield ('Hole' if line.hole else 'Dart' if line.is_diamond_dart else 'Fold'), points
    for dart in mark.darts:
        # The diamond outline already gives both tips and all four dart legs.
        if dart.other_tip is None:
            yield 'Dart', np.array([dart.opening_mid, dart.tip])
    for notch in mark.notches:
        yield 'Notch', np.array([notch.cut_point, notch.cut_point - notch.outward*.0025])
    for pleat in mark.pleats:
        yield 'Pleat', np.array([pleat.start, pleat.end])
        direction = pleat.end - pleat.start
        length = np.linalg.norm(direction)
        if length > .001:
            u = direction/length
            n = np.array([-u[1], u[0]])
            tip = pleat.end
            yield 'Pleat arrow', np.array([tip-u*.0015+n*.0007, tip, tip-u*.0015-n*.0007])
    for button in mark.buttons:
        yield 'Button', np.array([button.center + [-.0012, 0], button.center + [.0012, 0]])
        yield 'Button', np.array([button.center + [0, -.0012], button.center + [0, .0012]])
    for hole in mark.buttonholes:
        yield 'Buttonhole', np.array([hole.start, hole.end])


def _draw(page, mark, mapping, scale, rotation, line_scale, text_scale):
    names = [name for name, _ in mark.nested]
    # Piece name, cloth, cut count, grain and the fold bracket are shown once.
    common = replace(mark, nested=[], cut_curves=[], sew_curves=[], internal_lines=[],
                     notches=[], darts=[], pleats=[], buttons=[], buttonholes=[],
                     edge_marks=[e for e in mark.edge_marks if e.kind == 'fold_edge'])
    printing.draw_piece_markings(page, common, mapping, scale_pt_per_m=scale, rotation=rotation,
                                line_scale=line_scale, text_scale=text_scale)
    page.save()
    page.set_stroke_color(0, 0, 0)
    page.set_line_cap(0)
    page.set_line_join(1)
    for members, points in _runs(mark.nested):
        page.set_line_width(.55 * max(.4, line_scale))
        page.set_dash(_style(members[0]) if len(members) == 1 else ())
        mapped = mapping(points)
        page.draw_polyline(mapped)
        _label_path(page, mapped, _tag(names, members, page.doc.text_outlines), members[0], scale)
    paths = {}
    for index, (_, variant) in enumerate(mark.nested):
        for kind, points in _mark_paths(variant):
            key = kind, points.shape, np.round(points, 7).tobytes()
            if key not in paths:
                paths[key] = (kind, points, [])
            paths[key][2].append(index)
    families = {}
    for kind, points, members in paths.values():
        families.setdefault(kind, []).append((points, members))
    marks = []
    for kind, family in families.items():
        for local_members, points in _split_runs([points for points, _ in family]):
            members = tuple(sorted({i for j in local_members for i in family[j][1]}))
            marks.append((kind, points, members))
    labelled = set()
    for kind, points, members in marks:
        shared = len(members) == len(names)
        dash = () if shared else _style(members[0])
        page.set_dash(tuple(v*.45 for v in dash) if kind in ('Notch', 'Button') else dash)
        page.set_line_width(.4 * max(.4, line_scale))
        mapped = mapping(points)
        page.draw_polyline(mapped)
        if not shared:
            # Tiny marks carry a key number; full names are on the cutting lines and key.
            tag = '/'.join(f'#{i+1}' for i in members)
            key = (kind, tuple(members), tuple(np.round(points.mean(axis=0), 6)))
            if key in labelled or kind == 'Pleat arrow':
                continue
            labelled.add(key)
            if kind == 'Buttonhole':
                # Fan short slit labels into free space instead of stacking text on the slits.
                pos = mapped[-1] + [10 + 4*(members[0] % 2), (members[0] - (len(names)-1)/2)*7]
                page.set_dash()
                page.set_line_width(.25)
                page.draw_line(*mapped[-1], *(pos - [2, 0]))
                page.draw_text(*pos, tag, 5, color=(0, 0, 0))
            elif kind in ('Hole', 'Dart', 'Pleat'):
                _label_path(page, mapped, tag, members[0], scale, single=True)
            else:
                pos = mapped[-1] + [2, 2 + (members[0] % 2)*3]
                page.draw_text(*pos, tag, 5, color=(0, 0, 0))
    page.restore()


def _key_rows(plan, provider):
    width = max(100, plan.page_width*PT_PER_METER - 100)
    # The key uses ordinary paper even when the pattern is a wide roll.
    width = min(width, .210*PT_PER_METER - 100)
    pages, rows, used = [], [], 0
    limit = 240 if plan.page_size == 'LETTER' else 270
    for index, name in enumerate(plan.size_names):
        lines = wrap_text(f'#{index+1}  {name}', width - 75, 9, text_outlines=provider)
        height = max(24, 12*len(lines) + 8)
        if rows and used + height > limit:
            pages.append(rows)
            rows, used = [], 0
        # Even a very long name is continued, with no truncation.
        for start in range(0, len(lines), 18):
            chunk = lines[start:start+18]
            height = max(24, 12*len(chunk) + 8)
            if rows and used + height > limit:
                pages.append(rows)
                rows, used = [], 0
            rows.append((index, chunk, height))
            used += height
    if rows:
        pages.append(rows)
    return pages


def _draw_key(doc, plan):
    pages = _key_rows(plan, doc.text_outlines)
    for number, rows in enumerate(pages, 1):
        width, height = printing.PAGE_SIZES['LETTER' if plan.page_size == 'LETTER' else 'A4']
        page = doc.add_page(width*PT_PER_METER, height*PT_PER_METER)
        y = page.height_pt - 40
        for line in wrap_text(plan.garment_name + ' - All Sizes Nested', page.width_pt-64, 12,
                              bold=True, text_outlines=doc.text_outlines):
            page.draw_text(32, y, line, 12, bold=True)
            y -= 16
        notes = ('Print at 100% (Actual Size). Check the test square before cutting.',
                 'Follow your size name and line style. Shared edges are solid and name all sizes.',
                 'Long names use numbered callouts and key numbers on the lines. No cutting lines are shifted.',
                 'Sewing lines and assembly details are omitted for clarity. Cut lines include any seam allowance.',
                 'Keep holes, darts, notches, pleats, button positions and fold lines. Grain is shown once.')
        for note in notes:
            for line in wrap_text(note, page.width_pt-64, 8, text_outlines=doc.text_outlines):
                page.draw_text(32, y-8, line, 8)
                y -= 11
        y -= 24
        for index, lines, height in rows:
            page.save()
            page.set_stroke_color(0, 0, 0)
            page.set_line_width(.65)
            page.set_dash(_style(index))
            page.draw_line(32, y+3, 95, y+3)
            page.restore()
            for offset, line in enumerate(lines):
                page.draw_text(108, y-offset*12, line, 9)
            y -= height
        printing.draw_test_square(page, 34, 52, plan.unit)
        page.draw_text(page.width_pt-32, 28, f'Key {number}/{len(pages)} - Page {number}/{plan.page_count}',
                       8, align='right')
