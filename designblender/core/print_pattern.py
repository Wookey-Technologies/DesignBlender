# SPDX-License-Identifier: Apache-2.0
"""True-size 1:1 printable sewing patterns as PDF.

Pure core code (numpy and standard library only). All internal coordinates are
meters. Converted to PDF points (72 pt/in) only at render time.
"""

from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from . import (
    buttons,
    curves,
    document,
    editing,
    pattern_files,
    polylines,
    seam_allowance,
    sewing,
    shaping,
    trims,
)
from .document import Edge, InternalLine, Notch, Piece, Span, piece_edges
from .pdf import (
    MAX_PAGE_PT,
    PDFDocument,
    PDFPage,
    PT_PER_INCH,
    PT_PER_METER,
    PT_PER_MM,
    TextOutlinesFn,
    text_width_pt,
    wrap_text,
)

# Standard sheet dimensions in meters (portrait: width <= height).
PAGE_SIZES: dict[str, tuple[float, float]] = {
    "A4": (0.210, 0.297),
    "LETTER": (0.2159, 0.2794),
    "A3": (0.297, 0.420),
    "A0": (0.841, 1.189),
}
PAGE_SIZE_CHOICES = ("A4", "LETTER", "A3", "A0", "ROLL")

DEFAULT_MARGIN = 0.010      # 10 mm printer margin
DEFAULT_OVERLAP = 0.015     # 15 mm tape overlap
DEFAULT_ROLL_WIDTH = 0.9144  # 36 in plotter roll
DEFAULT_PIECE_GAP = 0.015   # 15 mm spacing between pieces on print sheet
TILE_HEADER = 0.012        # keep page headings outside the assembled pattern
CUT_TOLERANCE = 0.0004     # maximum distance between an original curve and its sampled cut polygon
MAX_ROLL_SEGMENT = (MAX_PAGE_PT / PT_PER_METER) - 0.15  # ~4.93 m, safely under PDF 1.4 limit

# Black-and-white friendly line styles (also subtle color accents on color printers).
_COLOR_CUT = (0.05, 0.05, 0.05)
_COLOR_SEW = (0.18, 0.34, 0.48)
_COLOR_INTERNAL = (0.25, 0.40, 0.50)
_COLOR_FOLD = (0.10, 0.40, 0.38)
_COLOR_HOLE = (0.55, 0.14, 0.18)
_COLOR_NOTCH = (0.10, 0.10, 0.10)
_COLOR_GRAIN = (0.22, 0.30, 0.24)
_COLOR_HARDWARE = (0.22, 0.22, 0.22)
_COLOR_ZIPPER = (0.20, 0.20, 0.45)
_COLOR_ELASTIC = (0.45, 0.16, 0.55)
_COLOR_TRIM = (0.48, 0.30, 0.10)
_COLOR_SEAM_LETTER = (0.14, 0.28, 0.44)
_COLOR_TILE_MARK = (0.35, 0.35, 0.35)
_COLOR_TILE_BORDER = (0.65, 0.65, 0.65)
_COLOR_TEXT = (0.08, 0.08, 0.08)
_COLOR_MUTED = (0.38, 0.38, 0.38)


class PrintError(ValueError):
    """Pattern printing failed with a plain message for the user."""


# --- Marking data structures (one central place for all piece markings) -------


@dataclass
class LineMark:
    curves: list[np.ndarray]
    closed: bool = False
    hole: bool = False
    fold_angle: float = 0.0
    fold_direction: str = "mountain"
    is_diamond_dart: bool = False


@dataclass
class NotchMark:
    sew_point: np.ndarray
    cut_point: np.ndarray
    outward: np.ndarray
    on_outline: bool = True


@dataclass
class DartMark:
    tip: np.ndarray
    opening_mid: np.ndarray
    other_tip: Optional[np.ndarray] = None  # set for diamond darts


@dataclass
class PleatMark:
    start: np.ndarray
    end: np.ndarray


@dataclass
class ButtonMark:
    center: np.ndarray
    radius: float


@dataclass
class ButtonholeMark:
    start: np.ndarray
    end: np.ndarray
    rotation: float
    length: float


@dataclass
class EdgeMark:
    """An edge finish or assembly mark."""

    kind: str  # "zipper", "elastic", "seam_letter", "fold_edge", ...
    curves: list[np.ndarray] = field(default_factory=list)
    points: Optional[np.ndarray] = None
    inward: Optional[np.ndarray] = None
    label: str = ""
    extra: dict = field(default_factory=dict)


@dataclass
class PlacedLabel:
    position: np.ndarray  # (2,) in piece local meters
    lines: list[str]
    size_pt: float
    angle: float = 0.0
    bold_first: bool = False
    color: tuple[float, float, float] = _COLOR_TEXT
    box: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)  # (x0, y0, x1, y1) local m
    leader: Optional[tuple[np.ndarray, np.ndarray]] = None


@dataclass
class PieceMarkings:
    """All true-size geometry and markings for one printable piece in its local frame."""

    piece_id: str
    name: str
    fabric_id: str
    fabric_name: str
    cut_count: int
    is_pair: bool
    on_fold: bool
    has_allowance: bool
    cut_curves: list[np.ndarray]
    cut_polygon: np.ndarray      # (N, 2) closed
    sew_curves: list[np.ndarray]  # empty when has_allowance is False
    sew_polygon: np.ndarray      # (M, 2) closed
    internal_lines: list[LineMark] = field(default_factory=list)
    notches: list[NotchMark] = field(default_factory=list)
    darts: list[DartMark] = field(default_factory=list)
    pleats: list[PleatMark] = field(default_factory=list)
    buttons: list[ButtonMark] = field(default_factory=list)
    buttonholes: list[ButtonholeMark] = field(default_factory=list)
    edge_marks: list[EdgeMark] = field(default_factory=list)
    grain_start: Optional[np.ndarray] = None
    grain_end: Optional[np.ndarray] = None
    fold_bracket: Optional[tuple[np.ndarray, np.ndarray, np.ndarray]] = None  # (p0, p1, inward)
    labels: list[PlacedLabel] = field(default_factory=list)
    bounds: tuple[np.ndarray, np.ndarray] = field(default_factory=lambda: (np.zeros(2), np.zeros(2)))
    nested: list[tuple[str, "PieceMarkings"]] = field(default_factory=list)

    @property
    def cut_text(self) -> str:
        if self.on_fold:
            return "Cut 1 on fold"
        if self.is_pair:
            return "Cut 2 (1 pair)"
        return f"Cut {self.cut_count}"


# --- Column / Seam letter naming ----------------------------------------------


def alpha_label(index: int) -> str:
    """0 -> 'A', 25 -> 'Z', 26 -> 'AA', ..."""
    chars = []
    n = index
    while True:
        chars.append(chr(ord("A") + (n % 26)))
        n = n // 26 - 1
        if n < 0:
            break
    return "".join(reversed(chars))


def _pair_display_name(name_a: str, name_b: str) -> str:
    """Clean combined label for a linked mirror pair."""
    if name_b == name_a + " Mirrored":
        return name_a
    if name_a == name_b + " Mirrored":
        return name_b
    strip_lr = lambda s: re.sub(r"^(?:left|right)\s+|\s+(?:left|right)$", "", s, flags=re.IGNORECASE).strip()
    base_a, base_b = strip_lr(name_a), strip_lr(name_b)
    if base_a and base_a.lower() == base_b.lower():
        return base_a
    return f"{name_a} / {name_b}"


# --- Symmetric half ("on the fold") helper ------------------------------------


@dataclass
class HalfPieceResult:
    piece: Piece
    fold_edge_id: str
    fold_start: np.ndarray
    fold_end: np.ndarray
    inward_normal: np.ndarray
    edge_map: dict[str, tuple[str, float, float]]  # orig_edge_id -> (new_edge_id, frac_start, frac_end)


def halve_symmetric_piece(piece: Piece, keep_sign: float = 1.0) -> Optional[HalfPieceResult]:
    """Build a detached half-piece along local x = 0 with zero allowance on the fold.

    `keep_sign = +1.0` keeps the x >= 0 half; `-1.0` keeps the x <= 0 half.
    Returns None if the piece is not symmetric or cannot be cleanly split into
    one connected half along x = 0 (for example, a hole straddling x = 0).
    """
    if piece.symmetry is None:
        return None
    sym = piece.symmetry
    tol = 1e-5

    # Reject if any hole crosses x = 0 (would split the fold edge into multiple segments).
    for line in piece.lines:
        if line.hole:
            pts = np.vstack([curves.flatten(editing.edge_curve(piece, e), 1e-4) for e in line.edges])
            if pts[:, 0].min() < -tol and pts[:, 0].max() > tol:
                return None

    kept_outline: list[tuple[Edge, np.ndarray, float, float]] = []
    for edge in piece.outline:
        c = editing.edge_curve(piece, edge)
        if sym.get(edge.id) == edge.id:
            # Self-symmetric outline edge crosses x = 0 at t = 0.5.
            first, second = curves.split(c, 0.5)
            f_xs = curves.flatten(first, 1e-4)[:, 0] * keep_sign
            s_xs = curves.flatten(second, 1e-4)[:, 0] * keep_sign
            if f_xs.min() >= -tol and f_xs.max() > tol:
                sub = first.copy()
                sub[-1, 0] = 0.0
                kept_outline.append((edge, sub, 0.0, 0.5))
            elif s_xs.min() >= -tol and s_xs.max() > tol:
                sub = second.copy()
                sub[0, 0] = 0.0
                kept_outline.append((edge, sub, 0.5, 1.0))
            else:
                return None
        else:
            xs = curves.flatten(c, 1e-4)[:, 0] * keep_sign
            if xs.min() >= -tol and xs.max() > tol:
                kept_outline.append((edge, c.copy(), 0.0, 1.0))
            elif xs.min() < -tol and xs.max() > tol:
                return None

    if not kept_outline:
        return None

    # Reorder kept_outline into a single connected open chain starting on x = 0 and ending on x = 0.
    start_indices = [
        i for i, (_, c, _, _) in enumerate(kept_outline)
        if abs(c[0, 0]) <= tol
    ]
    if len(start_indices) != 1:
        return None
    idx0 = start_indices[0]
    ordered = kept_outline[idx0:] + kept_outline[:idx0]
    for a, b in zip(ordered, ordered[1:]):
        if np.linalg.norm(a[1][-1] - b[1][0]) > 1e-4:
            return None
    if abs(ordered[-1][1][-1, 0]) > tol:
        return None

    # Build fresh detached half Piece.
    new_points: dict[str, tuple[float, float]] = {}
    new_outline: list[Edge] = []
    edge_map: dict[str, tuple[str, float, float]] = {}
    counter = [1]

    def nid(prefix: str) -> str:
        val = f"{prefix}-{counter[0]}"
        counter[0] += 1
        return val

    chain_pids = [nid("point") for _ in range(len(ordered) + 1)]
    for i, (_, c, _, _) in enumerate(ordered):
        pt = c[0].copy()
        if i == 0:
            pt[0] = 0.0
        new_points[chain_pids[i]] = editing._vec(pt)
    end_pt = ordered[-1][1][-1].copy()
    end_pt[0] = 0.0
    new_points[chain_pids[-1]] = editing._vec(end_pt)

    for i, (orig_edge, c, f0, f1) in enumerate(ordered):
        eid = nid("edge")
        c_fixed = c.copy()
        c_fixed[0] = np.array(new_points[chain_pids[i]])
        c_fixed[-1] = np.array(new_points[chain_pids[i + 1]])
        ne = Edge(eid, chain_pids[i], chain_pids[i + 1], seam_allowance=orig_edge.seam_allowance)
        editing._set_handles(ne, c_fixed)
        new_outline.append(ne)
        edge_map[orig_edge.id] = (eid, f0, f1)

    # Fold edge closes the loop along x = 0 with explicit zero seam allowance.
    fold_eid = nid("edge")
    fold_edge = Edge(fold_eid, chain_pids[-1], chain_pids[0], seam_allowance=0.0)
    new_outline.append(fold_edge)

    # Keep internal lines on the kept side (split self-symmetric lines if needed).
    new_lines: list[InternalLine] = []
    seen_lines: set[str] = set()
    for line in piece.lines:
        if line.id in seen_lines:
            continue
        mirror_lid = sym.get(line.id, line.id)
        seen_lines.add(line.id)
        seen_lines.add(mirror_lid)

        if mirror_lid != line.id:
            pts = np.vstack([curves.flatten(editing.edge_curve(piece, e), 1e-4) for e in line.edges])
            target_line = line if (pts[:, 0] * keep_sign).mean() >= 0 else next(
                (l for l in piece.lines if l.id == mirror_lid), None
            )
            if target_line is None:
                continue
            target_pts = np.vstack([curves.flatten(editing.edge_curve(piece, e), 1e-4) for e in target_line.edges])
            if (target_pts[:, 0] * keep_sign).min() < -tol:
                continue
            line_edges = []
            pids = [nid("point") for _ in range(len(target_line.edges) + (0 if target_line.closed else 1))]
            for k, e in enumerate(target_line.edges):
                c = editing.edge_curve(piece, e)
                new_points[pids[k]] = editing._vec(c[0])
                if not target_line.closed and k == len(target_line.edges) - 1:
                    new_points[pids[k + 1]] = editing._vec(c[-1])
                eid = nid("edge")
                ne = Edge(eid, pids[k], pids[(k + 1) % len(pids)])
                editing._set_handles(ne, c)
                line_edges.append(ne)
                edge_map[e.id] = (eid, 0.0, 1.0)
            new_lines.append(InternalLine(nid("line"), line_edges, target_line.closed, target_line.hole, copy.deepcopy(target_line.fold)))
        else:
            # Self-symmetric internal line: keep edges on the kept side, split crossing edges at 0.5.
            sub_edges_data = []
            for e in line.edges:
                c = editing.edge_curve(piece, e)
                if sym.get(e.id) == e.id:
                    if np.abs(c[:, 0]).max() <= tol:
                        # Lies directly along fold axis: skip (already the fold edge).
                        continue
                    first, second = curves.split(c, 0.5)
                    if (curves.flatten(first, 1e-4)[:, 0] * keep_sign).min() >= -tol:
                        sub_edges_data.append((e, first, 0.0, 0.5))
                    elif (curves.flatten(second, 1e-4)[:, 0] * keep_sign).min() >= -tol:
                        sub_edges_data.append((e, second, 0.5, 1.0))
                else:
                    if (curves.flatten(c, 1e-4)[:, 0] * keep_sign).min() >= -tol:
                        sub_edges_data.append((e, c, 0.0, 1.0))
            if sub_edges_data:
                # Emit each contiguous chain as an open internal line.
                chains: list[list[tuple]] = [[sub_edges_data[0]]]
                for item in sub_edges_data[1:]:
                    if np.linalg.norm(chains[-1][-1][1][-1] - item[1][0]) < 1e-4:
                        chains[-1].append(item)
                    else:
                        chains.append([item])
                for ch in chains:
                    pids = [nid("point") for _ in range(len(ch) + 1)]
                    for k, (_, c, _, _) in enumerate(ch):
                        new_points[pids[k]] = editing._vec(c[0])
                    new_points[pids[-1]] = editing._vec(ch[-1][1][-1])
                    l_edges = []
                    for k, (orig_e, c, f0, f1) in enumerate(ch):
                        eid = nid("edge")
                        ne = Edge(eid, pids[k], pids[k + 1])
                        editing._set_handles(ne, c)
                        l_edges.append(ne)
                        edge_map[orig_e.id] = (eid, f0, f1)
                    new_lines.append(InternalLine(nid("line"), l_edges, False, False, copy.deepcopy(line.fold)))

    # Keep notches on mapped edges.
    new_notches: list[Notch] = []
    seen_notches: set[str] = set()
    for notch in piece.notches:
        if notch.id in seen_notches:
            continue
        if notch.edge not in edge_map:
            continue
        new_eid, f0, f1 = edge_map[notch.edge]
        if f0 - 1e-6 <= notch.position <= f1 + 1e-6:
            pos = float(np.clip((notch.position - f0) / max(f1 - f0, 1e-12), 0.0, 1.0))
            new_notches.append(Notch(nid("notch"), new_eid, pos))
            seen_notches.add(notch.id)
            seen_notches.add(sym.get(notch.id, notch.id))

    # Keep buttons & buttonholes on the kept side.
    new_buttons = []
    seen_b: set[str] = set()
    for b in piece.buttons:
        if b.id in seen_b:
            continue
        if b.position[0] * keep_sign >= -tol:
            new_buttons.append(copy.deepcopy(b))
            seen_b.add(b.id)
            seen_b.add(sym.get(b.id, b.id))

    new_holes = []
    seen_h: set[str] = set()
    for h in piece.buttonholes:
        if h.id in seen_h:
            continue
        if h.position[0] * keep_sign >= -tol:
            new_holes.append(copy.deepcopy(h))
            seen_h.add(h.id)
            seen_h.add(sym.get(h.id, h.id))

    half_piece = Piece(
        id=piece.id,
        name=piece.name,
        points=new_points,
        outline=new_outline,
        lines=new_lines,
        notches=new_notches,
        grain=piece.grain,
        fabric=piece.fabric,
        particle_distance=piece.particle_distance,
        state=piece.state,
        layout=copy.deepcopy(piece.layout),
        placement=None,
        symmetry=None,
        graphics=[],
        buttons=new_buttons,
        buttonholes=new_holes,
        hardware=[copy.deepcopy(h) for h in piece.hardware if h.position[0] * keep_sign >= -tol],
        seam_allowance=piece.seam_allowance,
    )
    if abs(shaping._path_signed_area(half_piece, half_piece.outline)) <= 1e-8:
        return None

    fold_start = np.array(new_points[fold_edge.start], dtype=float)
    fold_end = np.array(new_points[fold_edge.end], dtype=float)
    inward_normal = np.array([keep_sign, 0.0], dtype=float)
    return HalfPieceResult(half_piece, fold_eid, fold_start, fold_end, inward_normal, edge_map)


# --- Geometry helpers ---------------------------------------------------------


def _flatten_closed_curves(curve_list: list[np.ndarray], tol: float = 0.0005) -> np.ndarray:
    parts = [curves.flatten(c, tol)[:-1] for c in curve_list]
    pts = np.vstack(parts)
    return np.vstack([pts, pts[0:1]])


def _cutting_curves_and_poly(piece: Piece) -> tuple[list[np.ndarray], np.ndarray, bool]:
    """Return `(cut_curves, cut_polygon, has_allowance)` in piece local meters."""
    if not seam_allowance.has_allowance(piece):
        sew_curves = [editing.edge_curve(piece, e) for e in piece.outline]
        return sew_curves, _flatten_closed_curves(sew_curves, CUT_TOLERANCE), False
    try:
        cut_poly = seam_allowance.cutting_line(piece)
    except editing.EditError as error:
        raise PrintError(f"{piece.name}: {error}") from error
    # Keep the cutting line itself; fitting another curve can move it past the allowance.
    segs = [np.array([a, b], dtype=float) for a, b in zip(cut_poly[:-1], cut_poly[1:])]
    return segs, np.array(cut_poly, dtype=float), True


def _edge_inward_normal(piece: Piece, edge: Edge, fraction: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(point, tangent, inward_normal)` on an outline or internal edge."""
    c = editing.edge_curve(piece, edge)
    t = float(curves.fraction_to_t(c, fraction))
    p = curves.evaluate(c, t)
    u = curves.tangent(c, t)
    area = shaping._path_signed_area(piece, piece.outline)
    winding = 1.0 if area > 0 else -1.0
    inward = np.array([-winding * u[1], winding * u[0]], dtype=float)
    return p, u, inward


def _interior_anchor_and_spans(
    sew_poly: np.ndarray,
    hole_polys: list[np.ndarray],
) -> tuple[np.ndarray, float, float, float]:
    """Find pole of inaccessibility `(center, clearance, horiz_span, vert_span)` inside piece."""
    lo, hi = sew_poly.min(axis=0), sew_poly.max(axis=0)
    span = hi - lo
    nx, ny = 15, 15
    xs = np.linspace(lo[0] + span[0] * 0.06, hi[0] - span[0] * 0.06, nx)
    ys = np.linspace(lo[1] + span[1] * 0.06, hi[1] - span[1] * 0.06, ny)
    gx, gy = np.meshgrid(xs, ys)
    grid = np.column_stack([gx.ravel(), gy.ravel()])

    inside = polylines.contains(sew_poly, grid)
    for hp in hole_polys:
        inside &= ~polylines.contains(hp, grid)

    if not inside.any():
        center = 0.5 * (lo + hi)
        return center, 0.0, float(span[0]), float(span[1])

    pts = grid[inside]
    all_a = [sew_poly[:-1]] + [hp[:-1] for hp in hole_polys]
    all_b = [sew_poly[1:]] + [hp[1:] for hp in hole_polys]
    a_cat = np.vstack(all_a)
    b_cat = np.vstack(all_b)
    dists = polylines.distance_to_segments(pts, a_cat, b_cat)
    best_idx = int(np.argmax(dists))
    center = pts[best_idx].copy()
    best_dist = float(dists[best_idx])

    # Local refinement around best grid point.
    step = span / max(nx, ny)
    for _ in range(2):
        offsets = np.array([[dx, dy] for dx in (-0.5, 0.0, 0.5) for dy in (-0.5, 0.0, 0.5)])
        cand = center + offsets * step
        c_in = polylines.contains(sew_poly, cand)
        for hp in hole_polys:
            c_in &= ~polylines.contains(hp, cand)
        if c_in.any():
            c_pts = cand[c_in]
            c_d = polylines.distance_to_segments(c_pts, a_cat, b_cat)
            j = int(np.argmax(c_d))
            if float(c_d[j]) > best_dist:
                best_dist = float(c_d[j])
                center = c_pts[j].copy()
        step *= 0.5

    def ray_span(axis: np.ndarray) -> tuple[float, float]:
        # Intersect line center + s * axis with all boundary + hole segments.
        perp = np.array([-axis[1], axis[0]])
        da = (a_cat - center) @ perp
        db = (b_cat - center) @ perp
        hits_pos = [float(np.max(span)) * 2.0]
        hits_neg = [-float(np.max(span)) * 2.0]
        cross = (da <= 0) != (db <= 0)
        if cross.any():
            denom = da[cross] - db[cross]
            valid = np.abs(denom) > 1e-14
            if valid.any():
                u = da[cross][valid] / denom[valid]
                p_hit = a_cat[cross][valid] + u[:, None] * (b_cat[cross][valid] - a_cat[cross][valid])
                s = (p_hit - center) @ axis
                pos = s[s > 1e-7]
                neg = s[s < -1e-7]
                if len(pos):
                    hits_pos.append(float(pos.min()))
                if len(neg):
                    hits_neg.append(float(neg.max()))
        return min(hits_pos), max(hits_neg)

    px, nx_s = ray_span(np.array([1.0, 0.0]))
    py, ny_s = ray_span(np.array([0.0, 1.0]))
    # Center slightly inside the chord so label sits cleanly.
    cx_chord = center[0] + 0.5 * (px + nx_s) * 0.25
    cy_chord = center[1] + 0.5 * (py + ny_s) * 0.25
    probe = np.array([[cx_chord, cy_chord]])
    if polylines.contains(sew_poly, probe)[0] and not any(polylines.contains(hp, probe)[0] for hp in hole_polys):
        if float(polylines.distance_to_segments(probe, a_cat, b_cat)[0]) >= best_dist * 0.75:
            center = probe[0]
            px, nx_s = ray_span(np.array([1.0, 0.0]))
            py, ny_s = ray_span(np.array([0.0, 1.0]))

    return center, best_dist, float(px - nx_s), float(py - ny_s)


def _chord_interval(center: np.ndarray, direction: np.ndarray, sew_poly: np.ndarray, hole_polys: list[np.ndarray]) -> tuple[float, float]:
    """Longest continuous interior segment through `center` along unit `direction`."""
    all_a = np.vstack([sew_poly[:-1]] + [hp[:-1] for hp in hole_polys])
    all_b = np.vstack([sew_poly[1:]] + [hp[1:] for hp in hole_polys])
    perp = np.array([-direction[1], direction[0]])
    da = (all_a - center) @ perp
    db = (all_b - center) @ perp
    cross = (da <= 0) != (db <= 0)
    pos_min = 0.0
    neg_max = 0.0
    if cross.any():
        denom = da[cross] - db[cross]
        valid = np.abs(denom) > 1e-14
        if valid.any():
            u = da[cross][valid] / denom[valid]
            p_hit = all_a[cross][valid] + u[:, None] * (all_b[cross][valid] - all_a[cross][valid])
            s = (p_hit - center) @ direction
            pos = s[s > 1e-7]
            neg = s[s < -1e-7]
            if len(pos):
                pos_min = float(pos.min())
            if len(neg):
                neg_max = float(neg.max())
    return neg_max, pos_min


def _boxes_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float], pad: float = 0.001) -> bool:
    return not (a[2] + pad <= b[0] or b[2] + pad <= a[0] or a[3] + pad <= b[1] or b[3] + pad <= a[1])


def _text_block_size_m(
    lines: list[str],
    size_pt: float,
    bold_first: bool,
    text_outlines: Optional[TextOutlinesFn],
) -> tuple[float, float]:
    widths = [
        text_width_pt(line, size_pt, bold=(bold_first and i == 0), text_outlines=text_outlines)
        for i, line in enumerate(lines)
    ]
    w_pt = max(widths, default=0.0)
    h_pt = size_pt * (1.0 + 1.28 * max(0, len(lines) - 1))
    return w_pt / PT_PER_METER, h_pt / PT_PER_METER


def _rotated_box(center: np.ndarray, w: float, h: float, angle: float) -> tuple[float, float, float, float]:
    ca, sa = abs(math.cos(angle)), abs(math.sin(angle))
    rw = 0.5 * (w * ca + h * sa)
    rh = 0.5 * (w * sa + h * ca)
    return (float(center[0] - rw), float(center[1] - rh), float(center[0] + rw), float(center[1] + rh))


# --- Seam, dart, pleat, zipper, elastic analysis ------------------------------


def _detect_darts_and_seam_letters(
    garment: document.Garment,
) -> tuple[dict[str, list[DartMark]], set[str], set[str], dict[str, str]]:
    """Classify darts and assign deterministic seam letters to non-dart seams.

    Returns `(piece_darts, diamond_dart_line_ids, dart_seam_ids, seam_letters)`.
    """
    owners = garment.edge_owners()
    piece_darts: dict[str, list[DartMark]] = {p.id: [] for p in garment.pieces}
    diamond_lines: set[str] = set()
    dart_seams: set[str] = set()

    for seam in garment.seams:
        if not seam.enabled:
            continue
        # V-dart: 1 outline edge sewn to adjacent outline edge on the same piece, reversed.
        if len(seam.a) == 1 and len(seam.b) == 1:
            sa, sb = seam.a[0], seam.b[0]
            if sa.edge in owners and sb.edge in owners:
                pa, ea = owners[sa.edge]
                pb, eb = owners[sb.edge]
                if pa.id == pb.id and ea.id != eb.id:
                    outline_ids = {e.id for e in pa.outline}
                    if ea.id in outline_ids and eb.id in outline_ids:
                        shared = None
                        if ea.end == eb.start:
                            shared, o1, o2 = ea.end, ea.start, eb.end
                        elif eb.end == ea.start:
                            shared, o1, o2 = eb.end, eb.start, ea.end
                        if shared is not None and (sa.start < sa.end) != (sb.start < sb.end):
                            tip = np.array(pa.points[shared], dtype=float)
                            mid = 0.5 * (np.array(pa.points[o1], dtype=float) + np.array(pa.points[o2], dtype=float))
                            piece_darts[pa.id].append(DartMark(tip=tip, opening_mid=mid))
                            dart_seams.add(seam.id)
                            continue
        # Diamond dart: 2 edges of a 4-edge hole sewn to its other 2 edges.
        if len(seam.a) == 2 and len(seam.b) == 2:
            eids = {s.edge for s in (*seam.a, *seam.b)}
            if len(eids) == 4 and all(eid in owners for eid in eids):
                first_piece = owners[seam.a[0].edge][0]
                if all(owners[eid][0].id == first_piece.id for eid in eids):
                    hole_line = next(
                        (l for l in first_piece.lines if l.hole and len(l.edges) == 4 and {e.id for e in l.edges} == eids),
                        None,
                    )
                    if hole_line is not None:
                        e0, e1, e2, e3 = hole_line.edges
                        tip_a = np.array(first_piece.points[e0.start], dtype=float)
                        tip_b = np.array(first_piece.points[e2.start], dtype=float)
                        piece_darts[first_piece.id].append(
                            DartMark(tip=tip_a, opening_mid=0.5 * (tip_a + tip_b), other_tip=tip_b)
                        )
                        diamond_lines.add(hole_line.id)
                        dart_seams.add(seam.id)

    seam_letters: dict[str, str] = {}
    letter_idx = 0
    for seam in garment.seams:
        if not seam.enabled or seam.id in dart_seams:
            continue
        seam_letters[seam.id] = alpha_label(letter_idx)
        letter_idx += 1

    return piece_darts, diamond_lines, dart_seams, seam_letters


def _detect_pleats(piece: Piece) -> list[PleatMark]:
    """Find parallel straight full-fold internal lines and build directional pleat arrows."""
    outline_pts = {e.start for e in piece.outline}
    candidates = []
    for line in piece.lines:
        if line.closed or line.hole or not line.edges:
            continue
        p0_id, p1_id = line.edges[0].start, line.edges[-1].end
        if p0_id not in outline_pts or p1_id not in outline_pts:
            continue
        a = np.array(piece.points[p0_id], dtype=float)
        b = np.array(piece.points[p1_id], dtype=float)
        chord = b - a
        length = float(np.linalg.norm(chord))
        if length < 1e-4:
            continue
        u = chord / length
        # Check straightness.
        straight = True
        for e in line.edges:
            c = editing.edge_curve(piece, e)
            perp = np.abs((c - a) @ np.array([-u[1], u[0]]))
            if perp.max() > 1e-4:
                straight = False
                break
        if straight:
            candidates.append((line, a, b, u, length))

    fold_lines = [item for item in candidates if item[0].fold.angle >= 0.5 * math.pi]
    if not fold_lines:
        return []

    marks: list[PleatMark] = []
    used: set[str] = set()
    # Group parallel lines (within ~3 deg).
    for item in fold_lines:
        line, a, b, u, length = item
        if line.id in used:
            continue
        n = np.array([-u[1], u[0]], dtype=float)
        group = []
        for other in candidates:
            ol, oa, ob, ou, olen = other
            if abs(float(u @ ou)) > 0.998:
                # Distance across normal.
                dist = float((oa - a) @ n)
                if abs(dist) < 0.30:
                    # Align oa, ob with direction u.
                    if float(u @ ou) < 0:
                        oa, ob = ob, oa
                    group.append((dist, ol, oa, ob))
        group.sort(key=lambda g: g[0])
        folds_in_group = [g for g in group if g[1].fold.angle >= 0.5 * math.pi]
        if len(folds_in_group) < 2:
            continue
        for _, ol, _, _ in folds_in_group:
            used.add(ol.id)
        # Draw fold-direction arrows between mountain folds and their target/return lines.
        for idx, (dist, ol, oa, ob) in enumerate(group):
            if ol.fold.angle < 0.5 * math.pi or ol.fold.direction != "mountain":
                continue
            # Look for nearest valley neighbor to know fold side, then arrow across pleat step.
            step_dir = 0
            if idx + 1 < len(group) and group[idx + 1][1].fold.direction == "valley" and group[idx + 1][1].fold.angle >= 0.5 * math.pi:
                step_dir = 1
            elif idx - 1 >= 0 and group[idx - 1][1].fold.direction == "valley" and group[idx - 1][1].fold.angle >= 0.5 * math.pi:
                step_dir = -1
            if step_dir == 0:
                continue
            target_idx = idx + 2 * step_dir if 0 <= idx + 2 * step_dir < len(group) else idx + step_dir
            _, _, ta, tb = group[target_idx]
            # Place arrows near both ends (12% and 88%) when long enough, else center.
            fracs = (0.12, 0.88) if np.linalg.norm(ob - oa) > 0.12 else (0.5,)
            for frac in fracs:
                p_start = oa + frac * (ob - oa)
                p_end = ta + frac * (tb - ta)
                if np.linalg.norm(p_end - p_start) > 0.002:
                    marks.append(PleatMark(start=p_start, end=p_end))
    return marks


def _subcurve_for_span(piece: Piece, edge: Edge, start_frac: float, end_frac: float) -> np.ndarray:
    c = editing.edge_curve(piece, edge)
    t0, t1 = curves.fraction_to_t(c, [start_frac, end_frac])
    return curves.subcurve(c, float(t0), float(t1))


def _remap_span_to_half(
    span: Span,
    edge_map: dict[str, tuple[str, float, float]],
) -> Optional[Span]:
    if span.edge not in edge_map:
        return None
    new_eid, f0, f1 = edge_map[span.edge]
    lo, hi = sorted((span.start, span.end))
    a, b = max(lo, f0), min(hi, f1)
    if b - a <= 1e-6:
        return None
    na = (a - f0) / (f1 - f0)
    nb = (b - f0) / (f1 - f0)
    if span.start > span.end:
        na, nb = nb, na
    return Span(new_eid, float(na), float(nb))


# --- Central marking collector ----------------------------------------------


def collect_piece_markings(
    garment: document.Garment,
    piece: Piece,
    *,
    cut_count: int = 1,
    is_pair: bool = False,
    pair_partner: Optional[Piece] = None,
    pair_match: Optional[dict[str, str]] = None,
    display_name: Optional[str] = None,
    on_fold: bool = False,
    seam_letters: bool = True,
    dart_info: Optional[tuple[dict, set, set, dict]] = None,
    text_outlines: Optional[TextOutlinesFn] = None,
    keep_sign: float = 1.0,
) -> PieceMarkings:
    """Collect every curve, line, notch, dart, pleat, hardware, edge mark and label for a piece.

    All piece markings live in this single function so new edge details (such
    as trims) only need a few lines added to `edge_marks`.
    """
    if dart_info is None:
        dart_info = _detect_darts_and_seam_letters(garment)
    piece_darts_map, diamond_lines, dart_seams, seam_letter_map = dart_info

    fabric_id = piece.fabric or garment.default_fabric
    fabric = next(f for f in garment.fabrics if f.id == fabric_id)
    name = display_name if display_name is not None else piece.name

    half_res: Optional[HalfPieceResult] = None
    work_piece = piece
    actual_on_fold = False
    if on_fold and piece.symmetry is not None:
        half_res = halve_symmetric_piece(piece, keep_sign=keep_sign)
        if half_res is not None:
            work_piece = half_res.piece
            actual_on_fold = True

    cut_curves, cut_poly, has_sa = _cutting_curves_and_poly(work_piece)
    sew_curves_full = [editing.edge_curve(work_piece, e) for e in work_piece.outline]
    sew_poly = _flatten_closed_curves(sew_curves_full, 0.0004)
    sew_curves = sew_curves_full if has_sa else []

    # Internal lines (holes, folds, plain internal lines, diamond darts).
    internal_lines: list[LineMark] = []
    hole_polys: list[np.ndarray] = []
    for line in work_piece.lines:
        l_curves = [editing.edge_curve(work_piece, e) for e in line.edges]
        is_diamond = line.id in diamond_lines
        internal_lines.append(
            LineMark(
                curves=l_curves,
                closed=line.closed,
                hole=line.hole and not is_diamond,
                fold_angle=line.fold.angle,
                fold_direction=line.fold.direction,
                is_diamond_dart=is_diamond,
            )
        )
        if line.hole and not is_diamond:
            hole_polys.append(_flatten_closed_curves(l_curves, 0.0004))

    # Notches reaching the cut line.
    work_edges = {e.id: e for e in piece_edges(work_piece)}
    outline_set = {e.id for e in work_piece.outline}
    notches: list[NotchMark] = []
    for notch in work_piece.notches:
        if notch.edge not in work_edges:
            continue
        edge = work_edges[notch.edge]
        p_sew, _, inward = _edge_inward_normal(work_piece, edge, notch.position)
        outward = -inward
        on_out = edge.id in outline_set
        if on_out and has_sa:
            try:
                p_cut = seam_allowance.notch_position(work_piece, edge, notch.position, cut_poly)
            except editing.EditError:
                p_cut = p_sew
        else:
            p_cut = p_sew
        notches.append(NotchMark(sew_point=p_sew, cut_point=np.array(p_cut, dtype=float), outward=outward, on_outline=on_out))

    # Darts (keep only darts on kept half if halved).
    darts: list[DartMark] = []
    for d in piece_darts_map.get(piece.id, ()):
        if actual_on_fold and d.tip[0] * keep_sign < -1e-5:
            continue
        darts.append(d)

    # Pleats.
    pleats = _detect_pleats(work_piece)

    # Buttons & buttonholes.
    btn_marks = [ButtonMark(center=np.array(b.position, dtype=float), radius=b.diameter / 2.0) for b in work_piece.buttons]
    bh_marks = []
    for bh in work_piece.buttonholes:
        ends = buttons.slit(bh)
        bh_marks.append(ButtonholeMark(start=ends[0], end=ends[1], rotation=bh.rotation, length=bh.length))

    # Edge finishes and assembly marks.
    edge_marks: list[EdgeMark] = []
    edge_marks.extend(EdgeMark(kind="hardware", points=np.array([h.position], dtype=float), label=h.name)
                      for h in work_piece.hardware)

    def map_span_to_work(span: Span, from_partner: bool = False) -> Optional[Span]:
        eid = span.edge
        if from_partner:
            if pair_match is None or eid not in pair_match:
                return None
            eid = pair_match[eid]
            span = Span(eid, span.start, span.end)
        if half_res is not None:
            return _remap_span_to_half(span, half_res.edge_map)
        return span if eid in work_edges else None

    # 1) Fold edge mark (if halved on fold).
    fold_bracket = None
    if half_res is not None:
        fold_bracket = (half_res.fold_start, half_res.fold_end, half_res.inward_normal)
        edge_marks.append(
            EdgeMark(
                kind="fold_edge",
                curves=[np.array([half_res.fold_start, half_res.fold_end], dtype=float)],
                inward=half_res.inward_normal,
                label="ON FOLD",
            )
        )

    # 2) Zippers on this piece (and partner if collapsed pair).
    for seam in garment.seams:
        if seam.zipper is None:
            continue
        for side_spans in (seam.a, seam.b):
            mapped = []
            for sp in side_spans:
                m = map_span_to_work(sp, False)
                if m is not None:
                    mapped.append(m)
            if not mapped:
                continue
            z_curves = [_subcurve_for_span(work_piece, work_edges[m.edge], m.start, m.end) for m in mapped]
            pts = np.vstack([curves.flatten(c, 0.001) for c in z_curves])
            mid_span = mapped[len(mapped) // 2]
            _, _, inward = _edge_inward_normal(work_piece, work_edges[mid_span.edge], 0.5 * (mid_span.start + mid_span.end))
            edge_marks.append(
                EdgeMark(
                    kind="zipper",
                    curves=z_curves,
                    points=pts,
                    inward=inward,
                    label="Zipper",
                    extra={"closed": seam.zipper.closed if seam.enabled else 0.0, "width": seam.zipper.width},
                )
            )

    # 3) Elastics on this piece.
    for el in garment.elastics:
        mapped = []
        for sp in el.spans:
            m = map_span_to_work(sp, False)
            if m is not None:
                mapped.append(m)
        if not mapped:
            continue
        el_curves = [_subcurve_for_span(work_piece, work_edges[m.edge], m.start, m.end) for m in mapped]
        pts = np.vstack([curves.flatten(c, 0.001) for c in el_curves])
        mid_span = mapped[len(mapped) // 2]
        _, _, inward = _edge_inward_normal(work_piece, work_edges[mid_span.edge], 0.5 * (mid_span.start + mid_span.end))
        edge_marks.append(
            EdgeMark(
                kind="elastic",
                curves=el_curves,
                points=pts,
                inward=inward,
                label=f"Elastic {el.relaxed:g}%",
            )
        )

    # Piping and binding mark the covered spans, including a collapsed partner.
    for trim in garment.trims:
        mapped = []
        sides = set()
        for sp in trim.spans:
            for from_partner in ((False, True) if pair_partner is not None else (False,)):
                m = map_span_to_work(sp, from_partner)
                if m is not None:
                    sides.add(from_partner)
                    if m not in mapped:
                        mapped.append(m)
        if not mapped:
            continue
        trim_curves = [_subcurve_for_span(work_piece, work_edges[m.edge], m.start, m.end) for m in mapped]
        mid_span = mapped[len(mapped)//2]
        _, _, inward = _edge_inward_normal(work_piece, work_edges[mid_span.edge], (mid_span.start+mid_span.end)/2)
        # Count a sewn piping run once, even when both seam sides were selected.
        spans = trims._cord_spans(garment, trim.spans) if trim.kind == "piping" else trim.spans
        length = sewing.side_length(garment, spans)
        label = f"{trim.kind.title()}: {trim.name}"
        if pair_partner is not None and len(sides) == 1:
            label += f" ({pair_partner.name if True in sides else piece.name} only)"
        edge_marks.append(EdgeMark(
            kind=trim.kind, curves=trim_curves,
            points=np.vstack([curves.flatten(c, 0.001) for c in trim_curves]), inward=inward,
            label=label,
            extra={"edge_length": length, "prepare": f"Whole trim: {length:.4g} m along edges; add for joins"},
        ))

    # Seam letters on each side of every enabled non-dart seam.
    if seam_letters:
        # Collect letters per (work_edge_id, rounded mid fraction) so mirror pairs combine cleanly as "A/B".
        grouped_letters: dict[tuple[str, int], list[tuple[str, float, np.ndarray, np.ndarray]]] = {}
        partner_to_piece = None
        if is_pair and pair_partner is not None and pair_match is not None:
            partner_to_piece = pair_match

        for seam in garment.seams:
            letter = seam_letter_map.get(seam.id)
            if letter is None:
                continue
            for side_spans in (seam.a, seam.b):
                for from_partner in ((False, True) if partner_to_piece is not None else (False,)):
                    mapped = []
                    for sp in side_spans:
                        m = map_span_to_work(sp, from_partner)
                        if m is not None:
                            mapped.append(m)
                    if not mapped:
                        continue
                    # Pick the midpoint of the mapped side.
                    lens = [curves.length(_subcurve_for_span(work_piece, work_edges[m.edge], m.start, m.end)) for m in mapped]
                    total = sum(lens)
                    if total <= 1e-6:
                        continue
                    acc = 0.0
                    chosen_m = mapped[0]
                    mid_f = 0.5 * (chosen_m.start + chosen_m.end)
                    for m, seg_len in zip(mapped, lens):
                        if acc + seg_len >= 0.5 * total:
                            local_frac = (0.5 * total - acc) / max(seg_len, 1e-12)
                            chosen_m = m
                            mid_f = m.start + local_frac * (m.end - m.start)
                            break
                        acc += seg_len
                    pos, _, inward = _edge_inward_normal(work_piece, work_edges[chosen_m.edge], mid_f)
                    key = (chosen_m.edge, int(round(mid_f * 20)))
                    entries = grouped_letters.setdefault(key, [])
                    if not any(e[0] == letter for e in entries):
                        entries.append((letter, mid_f, pos, inward))

        for (eid, _), entries in grouped_letters.items():
            combined = "/".join(e[0] for e in entries)
            _, mid_f, pos, inward = entries[0]
            edge_marks.append(
                EdgeMark(
                    kind="seam_letter",
                    points=pos[None],
                    inward=inward,
                    label=combined,
                    extra={"edge_id": eid, "fraction": mid_f},
                )
            )

    # --- Grain arrow & non-overlapping labels ---------------------------------
    markings = PieceMarkings(
        piece_id=piece.id,
        name=name,
        fabric_id=fabric_id,
        fabric_name=fabric.name,
        cut_count=cut_count,
        is_pair=is_pair,
        on_fold=actual_on_fold,
        has_allowance=has_sa,
        cut_curves=cut_curves,
        cut_polygon=cut_poly,
        sew_curves=sew_curves,
        sew_polygon=sew_poly,
        internal_lines=internal_lines,
        notches=notches,
        darts=darts,
        pleats=pleats,
        buttons=btn_marks,
        buttonholes=bh_marks,
        edge_marks=edge_marks,
        fold_bracket=fold_bracket,
    )
    _layout_piece_grain_and_labels(markings, work_piece, hole_polys, text_outlines)
    return markings


def _layout_piece_grain_and_labels(
    markings: PieceMarkings,
    piece: Piece,
    hole_polys: list[np.ndarray],
    text_outlines: Optional[TextOutlinesFn],
) -> None:
    """Place grain arrow, piece info block, and edge labels without overlaps."""
    sew_poly = markings.sew_polygon
    cut_poly = markings.cut_polygon
    center, clearance, h_span, v_span = _interior_anchor_and_spans(sew_poly, hole_polys)
    grain_dir = np.array([-math.sin(piece.grain), math.cos(piece.grain)], dtype=float)
    grain_perp = np.array([-grain_dir[1], grain_dir[0]], dtype=float)

    placed_boxes: list[tuple[float, float, float, float]] = []
    for mark in markings.edge_marks:
        if mark.kind == "hardware":
            x, y = mark.points[0]
            placed_boxes.append((x - 0.003, y - 0.003, x + 0.003, y + 0.003))
            label_lines = wrap_text(mark.label, 100, 6.5, text_outlines=text_outlines)
            if label_lines:
                w, h = _text_block_size_m(label_lines, 6.5, False, text_outlines)
                pos = mark.points[0] + (0.004 + w/2, 0)
                box = _rotated_box(pos, w, h, 0)
                markings.labels.append(PlacedLabel(pos, label_lines, 6.5, color=_COLOR_HARDWARE, box=box))
                placed_boxes.append(box)
    # Reserve space occupied by buttons, buttonholes, and dart tips so labels never sit on hardware.
    for btn in markings.buttons:
        r = btn.radius + 0.002
        placed_boxes.append((float(btn.center[0] - r), float(btn.center[1] - r), float(btn.center[0] + r), float(btn.center[1] + r)))
    for bh in markings.buttonholes:
        lo_bh = np.minimum(bh.start, bh.end) - 0.003
        hi_bh = np.maximum(bh.start, bh.end) + 0.003
        placed_boxes.append((float(lo_bh[0]), float(lo_bh[1]), float(hi_bh[0]), float(hi_bh[1])))
    for dart in markings.darts:
        r = 0.004
        placed_boxes.append((float(dart.tip[0] - r), float(dart.tip[1] - r), float(dart.tip[0] + r), float(dart.tip[1] + r)))

    # Bound callout width even for long names without spaces.
    info_lines = wrap_text(markings.name, 170, 10, bold=True, text_outlines=text_outlines)
    info_lines += [markings.cut_text]
    info_lines += wrap_text(markings.fabric_name, 170, 10, text_outlines=text_outlines)
    cut_lo, cut_hi = cut_poly.min(axis=0), cut_poly.max(axis=0)
    piece_w, piece_h = float(cut_hi[0] - cut_lo[0]), float(cut_hi[1] - cut_lo[1])

    # Choose font size and angle (0 or 90 deg) that fits best inside the piece without hitting hardware.
    chosen_label: Optional[PlacedLabel] = None
    best_orientations = [(0.0, h_span, v_span), (math.pi / 2.0, v_span, h_span)]
    if v_span > h_span * 1.45:
        best_orientations.reverse()

    candidate_centers = [center]
    for step in (0.015, -0.015, 0.03, -0.03):
        candidate_centers.append(center + np.array([0.0, step]))
        candidate_centers.append(center + np.array([step, 0.0]))

    for size_pt in (10.0, 8.5, 7.5, 6.5):
        bw, bh = _text_block_size_m(info_lines, size_pt, True, text_outlines)
        for angle, avail_w, avail_h in best_orientations:
            if bw + 0.008 <= avail_w * 0.90 and bh + 0.008 <= avail_h * 0.85:
                ca, sa = math.cos(angle), math.sin(angle)
                rot = np.array([[ca, -sa], [sa, ca]])
                base_corners = np.array([
                    [-bw / 2, -bh / 2],
                    [bw / 2, -bh / 2],
                    [bw / 2, bh / 2],
                    [-bw / 2, bh / 2],
                ]) @ rot.T
                for c_try in candidate_centers:
                    box = _rotated_box(c_try, bw, bh, angle)
                    if any(_boxes_overlap(box, b, pad=0.0015) for b in placed_boxes):
                        continue
                    corners = base_corners + c_try
                    if polylines.contains(sew_poly, corners).all() and not any(
                        polylines.contains(hp, corners).any() for hp in hole_polys
                    ):
                        chosen_label = PlacedLabel(
                            position=c_try.copy(),
                            lines=info_lines,
                            size_pt=size_pt,
                            angle=angle,
                            bold_first=True,
                            color=_COLOR_TEXT,
                            box=box,
                        )
                        break
            if chosen_label is not None:
                break
        if chosen_label is not None:
            break

    # Place grain arrow inside the piece, avoiding the info label box.
    grain_placed = False
    candidate_offsets = [0.0, 0.025, -0.025, 0.05, -0.05, 0.08, -0.08]
    if chosen_label is not None:
        lbl_w = chosen_label.box[2] - chosen_label.box[0]
        lbl_h = chosen_label.box[3] - chosen_label.box[1]
        proj_half = 0.5 * (lbl_w * abs(grain_perp[0]) + lbl_h * abs(grain_perp[1]))
        shift_dist = max(0.014, proj_half + 0.014)
        candidate_offsets = [shift_dist, -shift_dist, shift_dist * 1.5, -shift_dist * 1.5, shift_dist * 2.0, -shift_dist * 2.0]

    for off in candidate_offsets:
        g_center = center + off * grain_perp
        if not polylines.contains(sew_poly, g_center[None])[0]:
            continue
        if any(polylines.contains(hp, g_center[None])[0] for hp in hole_polys):
            continue
        s_neg, s_pos = _chord_interval(g_center, grain_dir, sew_poly, hole_polys)
        usable = s_pos - s_neg
        if usable < 0.012:
            continue
        margin_end = min(0.012, usable * 0.18)
        s0 = s_neg + margin_end
        s1 = s_pos - margin_end
        max_arrow = min(0.28, max(0.025, min(piece_w, piece_h) * 0.55))
        if s1 - s0 > max_arrow:
            mid_s = 0.5 * (s0 + s1)
            s0, s1 = mid_s - 0.5 * max_arrow, mid_s + 0.5 * max_arrow
        p0 = g_center + s0 * grain_dir
        p1 = g_center + s1 * grain_dir
        g_box = (
            float(min(p0[0], p1[0]) - 0.004),
            float(min(p0[1], p1[1]) - 0.004),
            float(max(p0[0], p1[0]) + 0.004),
            float(max(p0[1], p1[1]) + 0.004),
        )
        if chosen_label is not None and _boxes_overlap(g_box, chosen_label.box, pad=0.002):
            continue
        markings.grain_start, markings.grain_end = p0, p1
        placed_boxes.append(g_box)
        grain_placed = True
        break

    if not grain_placed:
        # Short compact grain arrow right at interior center.
        s_neg, s_pos = _chord_interval(center, grain_dir, sew_poly, hole_polys)
        usable = max(0.0, s_pos - s_neg)
        half_len = min(0.018, usable * 0.35)
        if half_len >= 0.004:
            mid_s = 0.5 * (s_neg + s_pos)
            p0 = center + (mid_s - half_len) * grain_dir
            p1 = center + (mid_s + half_len) * grain_dir
            markings.grain_start, markings.grain_end = p0, p1
            g_box = (
                float(min(p0[0], p1[0]) - 0.003),
                float(min(p0[1], p1[1]) - 0.003),
                float(max(p0[0], p1[0]) + 0.003),
                float(max(p0[1], p1[1]) + 0.003),
            )
            if chosen_label is not None and _boxes_overlap(g_box, chosen_label.box, pad=0.002):
                # Move info label outside so small piece has zero overlap.
                chosen_label = None
            placed_boxes.append(g_box)

    if chosen_label is None:
        # Small piece callout: place compact label just outside the cut line with a leader.
        size_pt = 7.0
        bw, bh = _text_block_size_m(info_lines, size_pt, True, text_outlines)
        callout_pos = np.array([cut_hi[0] + 0.006 + bw / 2.0, center[1]], dtype=float)
        box = _rotated_box(callout_pos, bw, bh, 0.0)
        leader_end = np.array([box[0] - 0.002, callout_pos[1]], dtype=float)
        chosen_label = PlacedLabel(
            position=callout_pos,
            lines=info_lines,
            size_pt=size_pt,
            angle=0.0,
            bold_first=True,
            color=_COLOR_TEXT,
            box=box,
            leader=(center.copy(), leader_end),
        )

    markings.labels.append(chosen_label)
    placed_boxes.append(chosen_label.box)

    # Reserve fold bracket zone so labels never hit "ON FOLD".
    if markings.fold_bracket is not None:
        fs, fe, fn = markings.fold_bracket
        f_mid = 0.5 * (fs + fe) + fn * 0.011
        f_size = 7.0
        fw, fh = _text_block_size_m(["ON FOLD"], f_size, True, text_outlines)
        f_box = _rotated_box(f_mid, fw, fh, math.pi / 2.0)
        if not any(_boxes_overlap(f_box, b, pad=0.001) for b in placed_boxes):
            markings.labels.append(
                PlacedLabel(
                    position=f_mid,
                    lines=["ON FOLD"],
                    size_pt=f_size,
                    angle=math.pi / 2.0,
                    bold_first=True,
                    color=_COLOR_FOLD,
                    box=f_box,
                )
            )
            placed_boxes.append(f_box)

    # Place edge mark labels (seam letters, zipper, elastic) with collision avoidance.
    for em in markings.edge_marks:
        if em.kind == "seam_letter" and em.label and em.points is not None:
            pt = em.points[0]
            inward = em.inward if em.inward is not None else np.zeros(2)
            size_pt = 8.0 if min(piece_w, piece_h) >= 0.08 else 6.5
            lw, lh = _text_block_size_m([em.label], size_pt, True, text_outlines)
            tang = np.array([-inward[1], inward[0]], dtype=float)
            placed = False
            for d_in, d_along in (
                (0.008, 0.0),
                (0.013, 0.0),
                (0.008, 0.012),
                (0.008, -0.012),
                (-0.008, 0.0),
                (-0.012, 0.012),
                (-0.012, -0.012),
            ):
                cand = pt + inward * d_in + tang * d_along
                box = _rotated_box(cand, lw, lh, 0.0)
                if any(_boxes_overlap(box, b, pad=0.0015) for b in placed_boxes):
                    continue
                markings.labels.append(
                    PlacedLabel(
                        position=cand,
                        lines=[em.label],
                        size_pt=size_pt,
                        bold_first=True,
                        color=_COLOR_SEAM_LETTER,
                        box=box,
                    )
                )
                placed_boxes.append(box)
                placed = True
                break
            if not placed:
                # Place neatly outside cut box if interior is completely full.
                out_dir = -inward if np.linalg.norm(inward) > 0.5 else np.array([0.0, 1.0])
                cand = pt + out_dir * (max(0.010, piece.seam_allowance + 0.007))
                box = _rotated_box(cand, lw, lh, 0.0)
                while any(_boxes_overlap(box, b, pad=0.0015) for b in placed_boxes):
                    cand = cand + tang * 0.010
                    box = _rotated_box(cand, lw, lh, 0.0)
                markings.labels.append(
                    PlacedLabel(
                        position=cand,
                        lines=[em.label],
                        size_pt=size_pt,
                        bold_first=True,
                        color=_COLOR_SEAM_LETTER,
                        box=box,
                    )
                )
                placed_boxes.append(box)

        elif em.kind in ("zipper", "elastic", "piping", "binding") and em.label and em.points is not None and len(em.points) >= 2:
            mid = em.points[len(em.points) // 2]
            inward = em.inward if em.inward is not None else np.zeros(2)
            size_pt = 6.5
            label_lines = wrap_text(em.label, 180, size_pt, text_outlines=text_outlines)
            if "prepare" in em.extra:
                label_lines += wrap_text(em.extra["prepare"], 180, size_pt, text_outlines=text_outlines)
            lw, lh = _text_block_size_m(label_lines, size_pt, False, text_outlines)
            tang = np.array([-inward[1], inward[0]], dtype=float)
            color = _COLOR_ZIPPER if em.kind == "zipper" else _COLOR_ELASTIC if em.kind == "elastic" else _COLOR_TRIM
            for d_in, d_along in ((0.011, 0.0), (0.016, 0.015), (0.016, -0.015), (-0.011, 0.0)):
                cand = mid + inward * d_in + tang * d_along
                box = _rotated_box(cand, lw, lh, 0.0)
                if not any(_boxes_overlap(box, b, pad=0.0015) for b in placed_boxes):
                    markings.labels.append(
                        PlacedLabel(position=cand, lines=label_lines, size_pt=size_pt, color=color, box=box)
                    )
                    placed_boxes.append(box)
                    break
            else:
                cand = np.array([cut_hi[0] + 0.006 + lw/2, cut_hi[1] + lh/2])
                box = _rotated_box(cand, lw, lh, 0)
                while any(_boxes_overlap(box, b, pad=0.0015) for b in placed_boxes):
                    cand[1] += lh + 0.003
                    box = _rotated_box(cand, lw, lh, 0)
                markings.labels.append(PlacedLabel(position=cand, lines=label_lines, size_pt=size_pt,
                                                    color=color, box=box, leader=(mid, cand.copy())))
                placed_boxes.append(box)

    # Compute total bounds including cut line + any outside callouts/labels.
    lo = cut_lo.copy()
    hi = cut_hi.copy()
    for lbl in markings.labels:
        lo[0] = min(lo[0], lbl.box[0] - 0.002)
        lo[1] = min(lo[1], lbl.box[1] - 0.002)
        hi[0] = max(hi[0], lbl.box[2] + 0.002)
        hi[1] = max(hi[1], lbl.box[3] + 0.002)
    markings.bounds = (lo, hi)


# --- Printable piece preparation (mirror pair collapsing + on-fold) -----------


def prepare_printable_pieces(
    garment: document.Garment,
    piece_ids: Optional[set[str]] = None,
    *,
    on_fold: bool = False,
    seam_letters: bool = True,
    text_outlines: Optional[TextOutlinesFn] = None,
) -> list[PieceMarkings]:
    """Collect markings for all printable pieces, deduplicating shape-linked pairs."""
    pieces = pattern_files.chosen(garment, piece_ids)
    chosen_ids = {p.id for p in pieces}
    dart_info = _detect_darts_and_seam_letters(garment)

    pair_by_piece: dict[str, document.Pair] = {}
    for pair in garment.pairs:
        if pair.shape and pair.a in chosen_ids and pair.b in chosen_ids:
            pa, pb = garment.piece(pair.a), garment.piece(pair.b)
            fa = pa.fabric or garment.default_fabric
            fb = pb.fabric or garment.default_fabric
            if fa == fb:
                pair_by_piece[pair.a] = pair
                pair_by_piece[pair.b] = pair

    result: list[PieceMarkings] = []
    skipped: set[str] = set()
    for piece in pieces:
        if piece.id in skipped:
            continue
        pair = pair_by_piece.get(piece.id)
        if pair is not None:
            partner_id = pair.b if pair.a == piece.id else pair.a
            partner = garment.piece(partner_id)
            skipped.add(partner_id)
            partner_to_piece = (
                {b: a for a, b in pair.match.items()} if pair.a == piece.id else dict(pair.match)
            )
            result.append(
                collect_piece_markings(
                    garment,
                    piece,
                    cut_count=2,
                    is_pair=True,
                    pair_partner=partner,
                    pair_match=partner_to_piece,
                    display_name=_pair_display_name(piece.name, partner.name),
                    on_fold=False,  # shape-linked pieces cannot have piece.symmetry
                    seam_letters=seam_letters,
                    dart_info=dart_info,
                    text_outlines=text_outlines,
                )
            )
        else:
            result.append(
                collect_piece_markings(
                    garment,
                    piece,
                    cut_count=1,
                    is_pair=False,
                    on_fold=on_fold,
                    seam_letters=seam_letters,
                    dart_info=dart_info,
                    text_outlines=text_outlines,
                )
            )
    return result


# --- Sheet placement & tiling planner -----------------------------------------


@dataclass
class SheetPiece:
    markings: PieceMarkings
    offset: np.ndarray  # (2,) shift from piece local origin to sheet meters
    rotation: float = 0.0  # 0 or pi/2 (CCW)

    def transform_points(self, pts: np.ndarray) -> np.ndarray:
        arr = np.asarray(pts, dtype=float)
        if abs(self.rotation) < 1e-9:
            return arr + self.offset
        ca, sa = math.cos(self.rotation), math.sin(self.rotation)
        rot = np.array([[ca, -sa], [sa, ca]])
        return arr @ rot.T + self.offset

    def world_box(self) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = self.markings.bounds
        corners = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
        w = self.transform_points(corners)
        return w.min(axis=0), w.max(axis=0)


@dataclass
class Tile:
    row: int       # 0-based from top
    col: int       # 0-based from left
    label: str     # e.g. "A1"
    trim_lo: np.ndarray  # (2,) in sheet meters
    trim_hi: np.ndarray  # (2,) in sheet meters


@dataclass
class PrintPlan:
    garment_name: str
    page_size: str
    orientation: str      # "portrait", "landscape", or "roll"
    page_width: float     # meters
    page_height: float    # meters
    margin: float         # meters
    overlap: float        # meters
    is_tiled: bool
    rows: int
    cols: int
    tiles: list[Tile]     # non-blank tiles in reading order (row-major)
    page_count: int       # includes overview sheet when is_tiled is True
    sheet_pieces: list[SheetPiece]
    sheet_lo: np.ndarray
    sheet_hi: np.ndarray
    unit: str = "CM"
    warnings: list[str] = field(default_factory=list)
    size_names: list[str] = field(default_factory=list)
    key_pages: int = 0


def _pack_for_print(
    pieces: list[PieceMarkings],
    max_width: Optional[float],
    gap: float = DEFAULT_PIECE_GAP,
    allow_rotate_90: bool = False,
) -> tuple[list[SheetPiece], np.ndarray, np.ndarray]:
    """Deterministic shelf packing of printable pieces into a clean sheet rectangle."""
    if not pieces:
        return [], np.zeros(2), np.zeros(2)

    items = []
    for m in pieces:
        lo, hi = m.bounds
        w, h = float(hi[0] - lo[0]), float(hi[1] - lo[1])
        rot = 0.0
        if allow_rotate_90 and max_width is not None and w > max_width and h <= max_width:
            rot = math.pi / 2.0
            w, h = h, w
        items.append((m, w, h, rot))

    # Sort tallest first, then widest, for clean rows.
    items.sort(key=lambda it: (-it[2], -it[1], it[0].name))

    if max_width is None:
        total_area = sum((w + gap) * (h + gap) for _, w, h, _ in items)
        widest = max(w for _, w, _, _ in items)
        target_w = max(widest, math.sqrt(total_area * 1.15))
    else:
        target_w = max(max_width, max(w for _, w, _, _ in items))

    placed: list[SheetPiece] = []
    # Shelf entries: [y_bottom, row_height, x_cursor]
    shelves: list[list[float]] = []

    for m, w, h, rot in items:
        chosen_shelf = None
        for shelf in shelves:
            if shelf[2] + w <= target_w + 1e-9 and h <= shelf[1] + 1e-9:
                chosen_shelf = shelf
                break
        if chosen_shelf is None:
            y_base = (shelves[-1][0] + shelves[-1][1] + gap) if shelves else 0.0
            chosen_shelf = [y_base, h, 0.0]
            shelves.append(chosen_shelf)

        x_pos = chosen_shelf[2]
        y_pos = chosen_shelf[0]
        chosen_shelf[2] += w + gap

        # Compute offset so transformed bounds min corner lands at (x_pos, y_pos).
        lo, hi = m.bounds
        corners = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
        if abs(rot) > 1e-9:
            ca, sa = math.cos(rot), math.sin(rot)
            corners = corners @ np.array([[ca, -sa], [sa, ca]]).T
        min_c = corners.min(axis=0)
        offset = np.array([x_pos - min_c[0], y_pos - min_c[1]], dtype=float)
        placed.append(SheetPiece(markings=m, offset=offset, rotation=rot))

    boxes = [sp.world_box() for sp in placed]
    sheet_lo = np.min([b[0] for b in boxes], axis=0)
    sheet_hi = np.max([b[1] for b in boxes], axis=0)
    return placed, sheet_lo, sheet_hi


def _poly_intersects_rect(poly: np.ndarray, r_lo: np.ndarray, r_hi: np.ndarray) -> bool:
    """Exact check whether closed polygon `poly` overlaps axis-aligned rectangle `[r_lo, r_hi]`."""
    p_lo, p_hi = poly.min(axis=0), poly.max(axis=0)
    if p_hi[0] < r_lo[0] or p_lo[0] > r_hi[0] or p_hi[1] < r_lo[1] or p_lo[1] > r_hi[1]:
        return False
    # Any vertex of poly inside rect?
    in_rect = (
        (poly[:, 0] >= r_lo[0]) & (poly[:, 0] <= r_hi[0])
        & (poly[:, 1] >= r_lo[1]) & (poly[:, 1] <= r_hi[1])
    )
    if in_rect.any():
        return True
    # Any corner of rect inside poly?
    rect_pts = np.array([
        [r_lo[0], r_lo[1]], [r_hi[0], r_lo[1]], [r_hi[0], r_hi[1]], [r_lo[0], r_hi[1]], [r_lo[0], r_lo[1]],
    ])
    if polylines.contains(poly, rect_pts[:4]).any():
        return True
    # Any edge crossing?
    return polylines.collide(poly, rect_pts, margin=0.0)


def _tile_has_content(sheet_pieces: list[SheetPiece], r_lo: np.ndarray, r_hi: np.ndarray) -> bool:
    """True when any piece outline or callout label intersects the tile trim box."""
    for sp in sheet_pieces:
        p_lo, p_hi = sp.world_box()
        if p_hi[0] < r_lo[0] or p_lo[0] > r_hi[0] or p_hi[1] < r_lo[1] or p_lo[1] > r_hi[1]:
            continue
        outlines = [m.cut_polygon for _, m in sp.markings.nested] or [sp.markings.cut_polygon]
        if any(_poly_intersects_rect(sp.transform_points(poly), r_lo, r_hi) for poly in outlines):
            return True
        # Also include outside callout labels.
        for lbl in sp.markings.labels:
            lb = lbl.box
            corners = np.array([[lb[0], lb[1]], [lb[2], lb[1]], [lb[2], lb[3]], [lb[0], lb[3]]])
            w = sp.transform_points(corners)
            l_lo, l_hi = w.min(axis=0), w.max(axis=0)
            if not (l_hi[0] < r_lo[0] or l_lo[0] > r_hi[0] or l_hi[1] < r_lo[1] or l_lo[1] > r_hi[1]):
                return True
    return False


def _build_tiles(
    sheet_pieces: list[SheetPiece],
    sheet_lo: np.ndarray,
    sheet_hi: np.ndarray,
    page_w: float,
    page_h: float,
    margin: float,
    overlap: float,
) -> tuple[int, int, list[Tile]]:
    step_x = page_w - 2.0 * margin - overlap
    step_y = page_h - 2.0 * margin - overlap - TILE_HEADER
    if step_x < 0.02 or step_y < 0.02:
        raise PrintError("Margin and overlap leave too little printable space on the page")

    pat_w = max(float(sheet_hi[0] - sheet_lo[0]), 1e-6)
    pat_h = max(float(sheet_hi[1] - sheet_lo[1]), 1e-6)
    cols = max(1, math.ceil((pat_w - 1e-7) / step_x))
    rows = max(1, math.ceil((pat_h - 1e-7) / step_y))

    # Center the pattern inside the grid to avoid razor-thin edge slivers.
    grid_w = cols * step_x
    grid_h = rows * step_y
    origin_x = float(sheet_lo[0]) - 0.5 * (grid_w - pat_w)
    top_y = float(sheet_hi[1]) + 0.5 * (grid_h - pat_h)

    tiles: list[Tile] = []
    for r in range(rows):
        y1 = top_y - r * step_y
        y0 = y1 - step_y
        for c in range(cols):
            x0 = origin_x + c * step_x
            x1 = x0 + step_x
            r_lo = np.array([x0, y0], dtype=float)
            r_hi = np.array([x1, y1], dtype=float)
            if _tile_has_content(sheet_pieces, r_lo, r_hi):
                tiles.append(Tile(row=r, col=c, label=f"{alpha_label(c)}{r + 1}", trim_lo=r_lo, trim_hi=r_hi))
    if not tiles:
        tiles.append(
            Tile(
                row=0,
                col=0,
                label="A1",
                trim_lo=np.array([origin_x, top_y - step_y]),
                trim_hi=np.array([origin_x + step_x, top_y]),
            )
        )
    return rows, cols, tiles


def _plan_print(
    garment: document.Garment,
    *,
    page_size: str = "A4",
    roll_width: float = DEFAULT_ROLL_WIDTH,
    margin: float = DEFAULT_MARGIN,
    overlap: float = DEFAULT_OVERLAP,
    on_fold: bool = False,
    seam_letters: bool = True,
    piece_ids: Optional[set[str]] = None,
    unit: str = "CM",
    text_outlines: Optional[TextOutlinesFn] = None,
    all_sizes: bool = False,
) -> PrintPlan:
    """Plan pages, orientation, and non-blank tiles without rendering PDF bytes."""
    if page_size not in PAGE_SIZE_CHOICES:
        raise PrintError(f"Unknown page size: {page_size}")
    if not math.isfinite(margin) or margin < 0:
        raise PrintError("Printer margin must be zero or positive")
    if not math.isfinite(overlap) or overlap < 0:
        raise PrintError("Tape overlap must be zero or positive")

    if all_sizes and len(garment.sizes) > 1:
        from . import print_sizes
        markings_list = print_sizes._prepare(garment, piece_ids, on_fold, text_outlines)
    else:
        markings_list = prepare_printable_pieces(
            garment, piece_ids=piece_ids, on_fold=on_fold,
            seam_letters=seam_letters, text_outlines=text_outlines)
    warnings: list[str] = []

    test_sq = 4.0 * 0.0254 if unit == "IN" else 0.10
    header_band = test_sq + 0.026  # room for title + 10 cm / 4 in test square on single-page output

    if page_size == "ROLL":
        if not math.isfinite(roll_width) or roll_width < 2.0 * margin + test_sq + 0.002:
            raise PrintError("Roll width must fit the test square and printer margins")
        if roll_width * PT_PER_METER > MAX_PAGE_PT:
            raise PrintError("Roll width exceeds PDF page limit (5.08 m)")
        usable_w = roll_width - 2.0 * margin
        sheet_pieces, sheet_lo, sheet_hi = _pack_for_print(markings_list, usable_w, allow_rotate_90=True)
        pat_w = float(sheet_hi[0] - sheet_lo[0])
        pat_h = float(sheet_hi[1] - sheet_lo[1])
        if pat_w <= usable_w + 1e-6 and pat_h + header_band + 2.0 * margin <= MAX_ROLL_SEGMENT:
            page_h = max(0.30, pat_h + header_band + 2.0 * margin)
            tile = Tile(
                row=0,
                col=0,
                label="A1",
                trim_lo=sheet_lo.copy(),
                trim_hi=sheet_hi.copy(),
            )
            return PrintPlan(
                garment_name=garment.name,
                page_size="ROLL",
                orientation="roll",
                page_width=roll_width,
                page_height=page_h,
                margin=margin,
                overlap=0.0,
                is_tiled=False,
                rows=1,
                cols=1,
                tiles=[tile],
                page_count=1,
                sheet_pieces=sheet_pieces,
                sheet_lo=sheet_lo,
                sheet_hi=sheet_hi,
                unit=unit,
                warnings=warnings,
            )
        # Very wide or very long roll: tile across roll width and/or max PDF segment height.
        seg_h = min(MAX_ROLL_SEGMENT, max(1.0, pat_h + 2.0 * margin + overlap))
        rows, cols, tiles = _build_tiles(sheet_pieces, sheet_lo, sheet_hi, roll_width, seg_h, margin, overlap)
        is_tiled = len(tiles) > 1 or rows > 1 or cols > 1
        return PrintPlan(
            garment_name=garment.name,
            page_size="ROLL",
            orientation="roll",
            page_width=roll_width,
            page_height=seg_h,
            margin=margin,
            overlap=overlap,
            is_tiled=is_tiled,
            rows=rows,
            cols=cols,
            tiles=tiles,
            page_count=(1 + len(tiles)) if is_tiled else 1,
            sheet_pieces=sheet_pieces,
            sheet_lo=sheet_lo,
            sheet_hi=sheet_hi,
            unit=unit,
            warnings=warnings,
        )

    base_w, base_h = PAGE_SIZES[page_size]
    # Try compact packing and check single-page fit first (in both portrait & landscape).
    # Also test packing targeted to portrait and landscape widths to minimize sheet count!
    candidates = []
    orientations = [("portrait", base_w, base_h), ("landscape", base_h, base_w)]

    for orient, pw, ph in orientations:
        print_w = pw - 2.0 * margin
        print_h = ph - 2.0 * margin
        if print_w < 0.04 or print_h < 0.04:
            raise PrintError("Printer margin is too large for this page size")
        step_x = print_w - overlap
        step_y = print_h - overlap - TILE_HEADER
        if step_x < 0.02 or step_y < 0.02:
            raise PrintError("Margin and overlap leave too little printable space on the page")

        # Try fitting everything onto 1 page (including the test square header band).
        sp_single, lo_s, hi_s = _pack_for_print(markings_list, print_w, allow_rotate_90=True)
        w_s, h_s = float(hi_s[0] - lo_s[0]), float(hi_s[1] - lo_s[1])
        # Check if pieces + test square fit either vertically (header above) or side-by-side.
        fits_vert = (w_s <= print_w + 1e-6) and (h_s + header_band <= print_h + 1e-6)
        fits_side = (w_s + test_sq + 0.020 <= print_w + 1e-6) and (max(h_s, test_sq + 0.018) + TILE_HEADER <= print_h + 1e-6)
        if fits_vert or fits_side:
            tile = Tile(0, 0, "A1", lo_s.copy(), hi_s.copy())
            candidates.append(
                (
                    1,
                    0 if orient == "portrait" else 1,
                    pw * ph,
                    PrintPlan(
                        garment_name=garment.name,
                        page_size=page_size,
                        orientation=orient,
                        page_width=pw,
                        page_height=ph,
                        margin=margin,
                        overlap=overlap,
                        is_tiled=False,
                        rows=1,
                        cols=1,
                        tiles=[tile],
                        page_count=1,
                        sheet_pieces=sp_single,
                        sheet_lo=lo_s,
                        sheet_hi=hi_s,
                        unit=unit,
                        warnings=warnings,
                    ),
                )
            )
            continue

        # Multi-sheet tiled candidates: try a couple of target sheet widths (multiples of step_x).
        total_area = sum(
            (float(m.bounds[1][0] - m.bounds[0][0]) + DEFAULT_PIECE_GAP)
            * (float(m.bounds[1][1] - m.bounds[0][1]) + DEFAULT_PIECE_GAP)
            for m in markings_list
        )
        ideal_w = math.sqrt(total_area * 1.15)
        widest = max(float(m.bounds[1][0] - m.bounds[0][0]) for m in markings_list)
        width_options = {None}
        for k_cols in range(1, 7):
            cand_w = k_cols * step_x - 0.002
            if cand_w >= widest * 0.95 and cand_w <= max(widest, ideal_w * 2.5) + step_x:
                width_options.add(cand_w)

        for target_w in sorted(width_options, key=lambda v: -1.0 if v is None else v):
            sp, lo, hi = _pack_for_print(markings_list, target_w, allow_rotate_90=False)
            rows, cols, tiles = _build_tiles(sp, lo, hi, pw, ph, margin, overlap)
            page_count = 1 + len(tiles)
            candidates.append(
                (
                    page_count,
                    0 if orient == "portrait" else 1,
                    rows * cols,
                    PrintPlan(
                        garment_name=garment.name,
                        page_size=page_size,
                        orientation=orient,
                        page_width=pw,
                        page_height=ph,
                        margin=margin,
                        overlap=overlap,
                        is_tiled=True,
                        rows=rows,
                        cols=cols,
                        tiles=tiles,
                        page_count=page_count,
                        sheet_pieces=sp,
                        sheet_lo=lo,
                        sheet_hi=hi,
                        unit=unit,
                        warnings=warnings,
                    ),
                )
            )

    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    return candidates[0][3]


def plan_print(
    garment: document.Garment,
    *,
    page_size: str = "A4",
    roll_width: float = DEFAULT_ROLL_WIDTH,
    margin: float = DEFAULT_MARGIN,
    overlap: float = DEFAULT_OVERLAP,
    on_fold: bool = False,
    seam_letters: bool = True,
    piece_ids: Optional[set[str]] = None,
    unit: str = "CM",
    text_outlines: Optional[TextOutlinesFn] = None,
    all_sizes: bool = False,
) -> PrintPlan:
    """Plan the current size or nested sizes without changing the source."""
    plan = _plan_print(garment, page_size=page_size, roll_width=roll_width, margin=margin,
                       overlap=overlap, on_fold=on_fold, seam_letters=seam_letters,
                       piece_ids=piece_ids, unit=unit, text_outlines=text_outlines, all_sizes=all_sizes)
    if all_sizes and len(garment.sizes) > 1:
        from . import print_sizes
        plan.size_names = [s.name for s in garment.sizes]
        plan.key_pages = len(print_sizes._key_rows(plan, text_outlines))
        plan.page_count += plan.key_pages
    return plan


# --- Drawing helpers (all meters -> PDF points via map_pt) --------------------


def draw_piece_markings(
    page: PDFPage,
    markings: PieceMarkings,
    map_pts,
    *,
    scale_pt_per_m: float = PT_PER_METER,
    rotation: float = 0.0,
    line_scale: float = 1.0,
    text_scale: float = 1.0,
) -> None:
    """Render one piece's complete curves and markings onto `page`.

    `map_pts(arr)` maps `(..., 2)` piece-local meters to `(..., 2)` PDF points.
    """
    if markings.nested:
        from . import print_sizes
        print_sizes._draw(page, markings, map_pts, scale_pt_per_m, rotation, line_scale, text_scale)
        return
    lw = max(0.25, line_scale)

    def m_curves(curve_list):
        return [map_pts(c) for c in curve_list]

    # 1. Cut line (outermost solid dark vector path — thin enough to cut along).
    page.save()
    page.set_stroke_color(*_COLOR_CUT)
    page.set_line_width(0.65 * lw)
    page.set_line_cap(1)
    page.set_line_join(1)
    page.set_dash()
    page.draw_curves(m_curves(markings.cut_curves), closed=True, stroke=True, fill=False)
    page.restore()

    # 2. Sewing line (dashed, when seam allowance is present).
    if markings.sew_curves:
        page.save()
        page.set_stroke_color(*_COLOR_SEW)
        page.set_line_width(0.45 * lw)
        page.set_dash((4.0 * lw, 2.5 * lw))
        page.draw_curves(m_curves(markings.sew_curves), closed=True, stroke=True, fill=False)
        page.restore()

    # 3. Internal lines, fold lines, holes, and diamond darts.
    for lm in markings.internal_lines:
        page.save()
        if lm.hole:
            page.set_stroke_color(*_COLOR_HOLE)
            page.set_line_width(0.60 * lw)
            page.set_dash()
        elif lm.is_diamond_dart:
            page.set_stroke_color(*_COLOR_SEW)
            page.set_line_width(0.45 * lw)
            page.set_dash((3.5 * lw, 2.0 * lw))
        elif lm.fold_angle > 1e-4:
            page.set_stroke_color(*_COLOR_FOLD)
            page.set_line_width(0.55 * lw)
            if lm.fold_direction == "mountain":
                page.set_dash((7.0 * lw, 2.5 * lw))
            else:
                page.set_dash((6.0 * lw, 2.0 * lw, 1.5 * lw, 2.0 * lw, 1.5 * lw, 2.0 * lw))
        else:
            page.set_stroke_color(*_COLOR_INTERNAL)
            page.set_line_width(0.45 * lw)
            page.set_dash((5.0 * lw, 2.5 * lw, 1.5 * lw, 2.5 * lw))
        page.draw_curves(m_curves(lm.curves), closed=lm.closed, stroke=True, fill=False)
        page.restore()

    # 4. Darts: tip punch circles + centerlines.
    for dart in markings.darts:
        page.save()
        page.set_stroke_color(*_COLOR_SEW)
        page.set_line_width(0.40 * lw)
        page.set_dash((2.0 * lw, 2.0 * lw))
        p_tip = map_pts(dart.tip)
        p_end = map_pts(dart.other_tip if dart.other_tip is not None else dart.opening_mid)
        page.draw_line(p_tip[0], p_tip[1], p_end[0], p_end[1])
        page.set_dash()
        r = max(1.8, 0.0018 * scale_pt_per_m)
        for tip_local in ([dart.tip, dart.other_tip] if dart.other_tip is not None else [dart.tip]):
            pt = map_pts(tip_local)
            page.draw_circle(pt[0], pt[1], r, stroke=True, fill=False)
            page.draw_line(pt[0] - r * 1.4, pt[1], pt[0] + r * 1.4, pt[1])
            page.draw_line(pt[0], pt[1] - r * 1.4, pt[0], pt[1] + r * 1.4)
        page.restore()

    # 5. Pleat directional arrows.
    for pleat in markings.pleats:
        p0 = map_pts(pleat.start)
        p1 = map_pts(pleat.end)
        vec = p1 - p0
        length = float(np.linalg.norm(vec))
        if length < 2.0:
            continue
        u = vec / length
        n = np.array([-u[1], u[0]])
        head = min(4.5 * lw, length * 0.35)
        page.save()
        page.set_stroke_color(*_COLOR_FOLD)
        page.set_line_width(0.55 * lw)
        page.draw_line(p0[0], p0[1], p1[0], p1[1])
        page.draw_polyline(
            [p1 - u * head + n * head * 0.45, p1, p1 - u * head - n * head * 0.45],
            closed=False,
            stroke=True,
        )
        page.restore()

    # 6. Notches reaching the cut line.
    for notch in markings.notches:
        p_sew = map_pts(notch.sew_point)
        p_cut = map_pts(notch.cut_point)
        p_out = map_pts(notch.cut_point + notch.outward * 0.004) - p_cut
        out_len = float(np.linalg.norm(p_out))
        out_u = p_out / out_len if out_len > 1e-9 else np.array([1.0, 0.0])
        tang = np.array([-out_u[1], out_u[0]])
        tick_len = max(2.5, 0.004 * scale_pt_per_m)
        page.save()
        page.set_stroke_color(*_COLOR_NOTCH)
        page.set_line_width(0.60 * lw)
        if np.linalg.norm(p_cut - p_sew) > 0.8:
            # Line reaching from sew line all the way to cut line + small V-notch at cut line.
            page.draw_line(p_sew[0], p_sew[1], p_cut[0], p_cut[1])
            v_depth = min(tick_len, 0.75 * float(np.linalg.norm(p_cut - p_sew)))
            v_half = v_depth * 0.45
            base = p_cut - out_u * v_depth
            page.draw_polyline([p_cut + tang * v_half, base, p_cut - tang * v_half], closed=False, stroke=True)
        elif notch.on_outline:
            # Zero allowance on this edge: draw crisp inward tick from the cut/sew line.
            page.draw_line(p_cut[0], p_cut[1], p_cut[0] - out_u[0] * tick_len, p_cut[1] - out_u[1] * tick_len)
        else:
            # Internal line notch: centered perpendicular tick.
            page.draw_line(
                p_sew[0] - out_u[0] * tick_len * 0.6,
                p_sew[1] - out_u[1] * tick_len * 0.6,
                p_sew[0] + out_u[0] * tick_len * 0.6,
                p_sew[1] + out_u[1] * tick_len * 0.6,
            )
        page.restore()

    # 7. Buttons and buttonholes.
    if markings.buttons or markings.buttonholes:
        page.save()
        page.set_stroke_color(*_COLOR_HARDWARE)
        page.set_line_width(0.50 * lw)
        for btn in markings.buttons:
            c = map_pts(btn.center)
            r = max(1.5, btn.radius * scale_pt_per_m)
            page.draw_circle(c[0], c[1], r, stroke=True, fill=False)
            x_r = r * 0.45
            page.draw_line(c[0] - x_r, c[1] - x_r, c[0] + x_r, c[1] + x_r)
            page.draw_line(c[0] - x_r, c[1] + x_r, c[0] + x_r, c[1] - x_r)
        for bh in markings.buttonholes:
            p0 = map_pts(bh.start)
            p1 = map_pts(bh.end)
            vec = p1 - p0
            l_pt = float(np.linalg.norm(vec))
            if l_pt > 0.5:
                u = vec / l_pt
                n = np.array([-u[1], u[0]])
                bar = max(1.8, 0.0022 * scale_pt_per_m)
                page.draw_line(p0[0], p0[1], p1[0], p1[1])
                page.draw_line(p0[0] - n[0] * bar, p0[1] - n[1] * bar, p0[0] + n[0] * bar, p0[1] + n[1] * bar)
                page.draw_line(p1[0] - n[0] * bar, p1[1] - n[1] * bar, p1[0] + n[0] * bar, p1[1] + n[1] * bar)
        page.restore()

    # 8. Edge finishes and fold bracket.
    for em in markings.edge_marks:
        if em.kind == "hardware":
            center = em.points[0]
            page.save()
            page.set_stroke_color(*_COLOR_HARDWARE)
            page.set_line_width(0.50 * lw)
            for delta in (np.array([0.002, 0.002]), np.array([0.002, -0.002])):
                a, b = map_pts(center - delta), map_pts(center + delta)
                page.draw_line(a[0], a[1], b[0], b[1])
            page.restore()
        elif em.kind == "fold_edge" and markings.fold_bracket is not None:
            fs, fe, fn = markings.fold_bracket
            p0, p1 = map_pts(fs), map_pts(fe)
            inw = map_pts(fs + fn * 0.01) - p0
            inw_len = float(np.linalg.norm(inw))
            if inw_len > 1e-9:
                inw_u = inw / inw_len
                f_vec = p1 - p0
                f_len = float(np.linalg.norm(f_vec))
                if f_len > 10.0:
                    f_u = f_vec / f_len
                    margin_f = min(f_len * 0.18, 22.0)
                    arm = min(14.0, f_len * 0.12)
                    a0 = p0 + f_u * margin_f
                    a1 = p1 - f_u * margin_f
                    b0 = a0 + inw_u * arm
                    b1 = a1 + inw_u * arm
                    page.save()
                    page.set_stroke_color(*_COLOR_FOLD)
                    page.set_line_width(0.75 * lw)
                    page.draw_polyline([a0, b0, b1, a1], closed=False, stroke=True)
                    head = min(4.5 * lw, arm * 0.45)
                    for tip in (a0, a1):
                        page.draw_polyline(
                            [tip + inw_u * head + f_u * head * 0.45, tip, tip + inw_u * head - f_u * head * 0.45],
                            closed=False,
                            stroke=True,
                        )
                    page.restore()

        elif em.kind == "zipper" and em.points is not None and len(em.points) >= 2:
            pts = map_pts(em.points)
            seg_lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
            cum = np.r_[0.0, np.cumsum(seg_lens)]
            total = float(cum[-1])
            if total > 2.0:
                pitch = max(3.5, 0.004 * scale_pt_per_m)
                tooth = max(2.2, 0.0028 * scale_pt_per_m)
                ds = np.arange(pitch * 0.5, total, pitch)
                page.save()
                page.set_stroke_color(*_COLOR_ZIPPER)
                page.set_line_width(0.55 * lw)
                for s in ds:
                    idx = min(int(np.searchsorted(cum, s, side="right")) - 1, len(pts) - 2)
                    frac = (s - cum[idx]) / max(seg_lens[idx], 1e-12)
                    p = pts[idx] + frac * (pts[idx + 1] - pts[idx])
                    d = pts[idx + 1] - pts[idx]
                    dn = float(np.linalg.norm(d))
                    if dn > 1e-9:
                        n = np.array([-d[1], d[0]]) / dn * tooth
                        page.draw_line(p[0] - n[0], p[1] - n[1], p[0] + n[0], p[1] + n[1])
                # Stop bars at ends.
                for idx in (0, len(pts) - 1):
                    d = pts[1] - pts[0] if idx == 0 else pts[-1] - pts[-2]
                    dn = float(np.linalg.norm(d))
                    if dn > 1e-9:
                        n = np.array([-d[1], d[0]]) / dn * (tooth * 1.5)
                        page.draw_line(pts[idx, 0] - n[0], pts[idx, 1] - n[1], pts[idx, 0] + n[0], pts[idx, 1] + n[1])
                page.restore()

        elif em.kind in ("piping", "binding"):
            page.save()
            page.set_stroke_color(*_COLOR_TRIM)
            page.set_line_width(1.1 * lw)
            page.set_dash((2.0*lw, 1.5*lw) if em.kind == "piping" else (7.0*lw, 2.0*lw, 1.5*lw, 2.0*lw))
            page.draw_curves(m_curves(em.curves))
            page.restore()

        elif em.kind == "elastic" and em.points is not None and len(em.points) >= 2:
            pts = map_pts(em.points)
            seg_lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
            cum = np.r_[0.0, np.cumsum(seg_lens)]
            total = float(cum[-1])
            if total > 2.0:
                step = max(3.0, 0.0035 * scale_pt_per_m)
                amp = max(2.0, 0.0022 * scale_pt_per_m)
                ds = np.arange(0.0, total + 1e-6, step)
                zigzag = []
                for k, s in enumerate(ds):
                    idx = min(int(np.searchsorted(cum, s, side="right")) - 1, len(pts) - 2)
                    frac = (s - cum[idx]) / max(seg_lens[idx], 1e-12)
                    p = pts[idx] + frac * (pts[idx + 1] - pts[idx])
                    d = pts[idx + 1] - pts[idx]
                    dn = float(np.linalg.norm(d))
                    n = np.array([-d[1], d[0]]) / dn if dn > 1e-9 else np.zeros(2)
                    zigzag.append(p + n * (amp if k % 2 == 0 else -amp))
                page.save()
                page.set_stroke_color(*_COLOR_ELASTIC)
                page.set_line_width(0.55 * lw)
                page.draw_polyline(zigzag, closed=False, stroke=True)
                page.restore()

    # 9. Grain arrow (double-headed).
    if markings.grain_start is not None and markings.grain_end is not None:
        g0 = map_pts(markings.grain_start)
        g1 = map_pts(markings.grain_end)
        vec = g1 - g0
        length = float(np.linalg.norm(vec))
        if length >= 4.0:
            u = vec / length
            n = np.array([-u[1], u[0]])
            head = min(6.0 * lw, length * 0.25)
            page.save()
            page.set_stroke_color(*_COLOR_GRAIN)
            page.set_line_width(0.55 * lw)
            page.draw_line(g0[0], g0[1], g1[0], g1[1])
            page.draw_polyline([g1 - u * head + n * head * 0.4, g1, g1 - u * head - n * head * 0.4])
            page.draw_polyline([g0 + u * head + n * head * 0.4, g0, g0 + u * head - n * head * 0.4])
            page.restore()

    # 10. Labels (and callout leader lines on small pieces).
    for lbl in markings.labels:
        font_size = max(3.2, lbl.size_pt * text_scale)
        if lbl.leader is not None:
            l0, l1 = map_pts(lbl.leader[0]), map_pts(lbl.leader[1])
            page.save()
            page.set_stroke_color(*_COLOR_MUTED)
            page.set_line_width(0.35 * lw)
            page.draw_line(l0[0], l0[1], l1[0], l1[1])
            page.restore()
        pos = map_pts(lbl.position)
        # Keep rendered text upright (angle in (-pi/2, pi/2]) even when a piece turns 180 deg.
        angle = math.remainder(lbl.angle + rotation, math.tau)
        if angle > math.pi / 2.0 + 1e-6:
            angle -= math.pi
        elif angle <= -math.pi / 2.0 + 1e-6:
            angle += math.pi
        n_lines = len(lbl.lines)
        line_step = font_size * 1.28
        ca, sa = math.cos(angle), math.sin(angle)
        down = np.array([sa, -ca], dtype=float)
        for i, line_text in enumerate(lbl.lines):
            offset = (i - 0.5 * (n_lines - 1)) * line_step
            lp = pos + down * offset
            page.draw_text(
                lp[0],
                lp[1],
                line_text,
                font_size,
                bold=(lbl.bold_first and i == 0),
                align="center",
                baseline="middle",
                angle=angle,
                color=lbl.color,
            )


# --- Test square, overview sheet map, and tile chrome -------------------------


def draw_test_square(page: PDFPage, x_pt: float, y_pt: float, unit: str) -> None:
    """Draw an exact 1:1 test square (10 cm, or 4 in when unit == 'IN') at `(x_pt, y_pt)`."""
    if unit == "IN":
        side_m = 4.0 * 0.0254
        side_pt = 4.0 * PT_PER_INCH  # exact 288.0 pt
        title = "4 in x 4 in"
        sub = "(10.16 cm)"
        ticks = 4
        tick_step = PT_PER_INCH
    else:
        side_m = 0.10
        side_pt = side_m * PT_PER_METER
        title = "100 mm x 100 mm" if unit == "MM" else "10 cm x 10 cm"
        sub = "Test square (1:1)"
        ticks = 10
        tick_step = 0.01 * PT_PER_METER

    page.save()
    page.set_stroke_color(0.05, 0.05, 0.05)
    page.set_line_width(0.8)
    page.draw_rect(x_pt, y_pt, side_pt, side_pt, stroke=True, fill=False)

    # Inner half-square for quick check.
    page.set_stroke_color(0.55, 0.55, 0.55)
    page.set_line_width(0.4)
    page.set_dash((3.0, 2.0))
    page.draw_rect(x_pt, y_pt, side_pt * 0.5, side_pt * 0.5, stroke=True, fill=False)
    page.set_dash()

    # Ruler ticks along bottom and left edges.
    page.set_stroke_color(0.25, 0.25, 0.25)
    page.set_line_width(0.45)
    for k in range(1, ticks):
        off = k * tick_step
        tlen = 6.0 if k % 5 == 0 else 3.5
        page.draw_line(x_pt + off, y_pt, x_pt + off, y_pt + tlen)
        page.draw_line(x_pt, y_pt + off, x_pt + tlen, y_pt + off)

    # Label centered inside + dimension beside the square.
    cx, cy = x_pt + side_pt * 0.5, y_pt + side_pt * 0.5
    page.draw_text(cx, cy + 7.0, title, 10.0, bold=True, align="center", baseline="middle", color=_COLOR_TEXT)
    page.draw_text(cx, cy - 7.0, sub, 7.5, align="center", baseline="middle", color=_COLOR_MUTED)
    page.draw_text(x_pt + side_pt * 0.5, y_pt - 10.0, title, 8.0, bold=True, align="center", baseline="middle", color=_COLOR_TEXT)
    page.restore()


def _draw_overview_page(page: PDFPage, plan: PrintPlan) -> None:
    """Page 1 of a tiled PDF: title, exact 1:1 test square, sheet assembly map, piece list."""
    pw, ph = page.width_pt, page.height_pt
    m = max(plan.margin * PT_PER_METER, 18.0)

    # Header bar.
    page.draw_text(m, ph - m - 14.0, plan.garment_name, 14.0, bold=True, color=_COLOR_TEXT)
    info_line = (
        f"True-size pattern (1:1) - {plan.page_size} {plan.orientation} - "
        f"{len(plan.tiles)} pattern sheets ({plan.rows} rows x {plan.cols} cols, blank sheets skipped)"
    )
    page.draw_text(m, ph - m - 29.0, info_line, 8.5, color=_COLOR_MUTED)
    page.draw_text(pw - m, ph - m - 14.0, f"Page {1 + plan.key_pages} / {plan.page_count}", 9.0, align="right", color=_COLOR_MUTED)
    page.draw_text(
        m,
        ph - m - 42.0,
        "Print at 100% (Actual Size). Check the test square with a ruler before printing remaining pages.",
        8.0,
        italic=True,
        color=_COLOR_TEXT,
    )

    top_cursor = ph - m - 64.0
    test_side_pt = (4.0 * PT_PER_INCH) if plan.unit == "IN" else (0.10 * PT_PER_METER)

    # Place test square at top-left, sheet map beside it (or below on narrow pages).
    sq_x = m + 2.0
    sq_y = top_cursor - test_side_pt
    draw_test_square(page, sq_x, sq_y, plan.unit)

    # Sheet map region.
    avail_right = pw - m - (sq_x + test_side_pt + 22.0)
    if avail_right >= 160.0:
        map_x = sq_x + test_side_pt + 22.0
        map_w = avail_right
        map_h = max(140.0, top_cursor - m - 96.0)
        map_y = top_cursor - 14.0 - map_h
    else:
        map_x = m
        map_w = pw - 2.0 * m
        map_h = max(110.0, sq_y - m - 85.0)
        map_y = sq_y - 30.0 - map_h

    # Draw sheet map.
    step_x = plan.page_width - 2.0 * plan.margin - plan.overlap
    step_y = plan.page_height - 2.0 * plan.margin - plan.overlap - TILE_HEADER
    grid_w = plan.cols * step_x
    grid_h = plan.rows * step_y
    pat_w = max(float(plan.sheet_hi[0] - plan.sheet_lo[0]), 1e-6)
    pat_h = max(float(plan.sheet_hi[1] - plan.sheet_lo[1]), 1e-6)
    origin_x = float(plan.sheet_lo[0]) - 0.5 * (grid_w - pat_w)
    top_y = float(plan.sheet_hi[1]) + 0.5 * (grid_h - pat_h)
    bot_y = top_y - grid_h

    scale = min((map_w - 8.0) / max(grid_w, 1e-6), (map_h - 8.0) / max(grid_h, 1e-6))
    ox = map_x + 0.5 * (map_w - grid_w * scale)
    oy = map_y + 0.5 * (map_h - grid_h * scale)
    page.draw_text(ox, oy + grid_h * scale + 8.0, "Sheet Map", 9.5, bold=True, color=_COLOR_TEXT)

    def map_mini(pts: np.ndarray) -> np.ndarray:
        arr = np.asarray(pts, dtype=float)
        return np.column_stack([(arr[..., 0] - origin_x) * scale + ox, (arr[..., 1] - bot_y) * scale + oy])

    tile_lookup = {(t.row, t.col): (idx + 2, t) for idx, t in enumerate(plan.tiles)}

    # Fill skipped blank cells light gray, printed cells white.
    for r in range(plan.rows):
        y_cell = oy + (plan.rows - 1 - r) * step_y * scale
        for c in range(plan.cols):
            x_cell = ox + c * step_x * scale
            cw, ch = step_x * scale, step_y * scale
            page.save()
            if (r, c) in tile_lookup:
                page.set_fill_color(1.0, 1.0, 1.0)
            else:
                page.set_fill_color(0.92, 0.92, 0.92)
            page.set_stroke_color(0.60, 0.60, 0.60)
            page.set_line_width(0.4)
            page.draw_rect(x_cell, y_cell, cw, ch, stroke=True, fill=True)
            page.restore()

    # Draw piece cut outlines on top of grid cells.
    page.save()
    page.set_stroke_color(0.18, 0.34, 0.52)
    page.set_line_width(0.6)
    for sp in plan.sheet_pieces:
        cut_w = sp.transform_points(sp.markings.cut_polygon)
        page.draw_polyline(map_mini(cut_w), closed=True, stroke=True, fill=False)
    page.restore()

    # Tile labels on printed cells.
    label_font = min(8.0, max(4.0, min(step_x, step_y) * scale * 0.28))
    for (r, c), (pnum, t) in tile_lookup.items():
        x_cell = ox + (c + 0.5) * step_x * scale
        y_cell = oy + (plan.rows - 1 - r + 0.5) * step_y * scale
        page.draw_text(x_cell, y_cell, t.label, label_font, bold=True, align="center", baseline="middle", color=_COLOR_TEXT)

    # Piece list near bottom.
    list_top = min(sq_y - 24.0, map_y - 16.0)
    if list_top > m + 20.0:
        page.draw_text(m, list_top, "Pieces", 9.0, bold=True, color=_COLOR_TEXT)
        y_row = list_top - 13.0
        for sp in plan.sheet_pieces:
            if y_row < m + 6.0:
                page.draw_text(m, y_row, "...", 7.5, color=_COLOR_MUTED)
                break
            mk = sp.markings
            line = f"- {mk.name}  ({mk.cut_text}, {mk.fabric_name})"
            rows = wrap_text(line, pw - 2*m - 8, 7.5, text_outlines=page.doc.text_outlines)
            if y_row - 10.5*len(rows) < m + 6:
                page.draw_text(m + 4, y_row, "See full names on the pattern sheets.", 7.5, color=_COLOR_MUTED)
                break
            for row in rows:
                page.draw_text(m + 4.0, y_row, row, 7.5, color=_COLOR_TEXT)
                y_row -= 10.5


def _draw_tile_page(page: PDFPage, plan: PrintPlan, tile: Tile, page_num: int, tile_grid: dict[tuple[int, int], Tile]) -> None:
    """Render one tiled sheet at exact 1:1 scale with trim marks and matching join marks."""
    pw, ph = page.width_pt, page.height_pt
    margin_pt = plan.margin * PT_PER_METER
    overlap_pt = plan.overlap * PT_PER_METER
    half_ov = 0.5 * overlap_pt

    trim_x0 = margin_pt + half_ov
    trim_y0 = margin_pt + half_ov
    trim_x1 = pw - margin_pt - half_ov
    trim_y1 = ph - margin_pt - half_ov - TILE_HEADER*PT_PER_METER
    trim_w = trim_x1 - trim_x0
    trim_h = trim_y1 - trim_y0

    # Pattern coordinate -> page points (exact 1:1).
    def sheet_to_page(pts: np.ndarray) -> np.ndarray:
        arr = np.asarray(pts, dtype=float)
        return np.stack(
            [
                trim_x0 + (arr[..., 0] - tile.trim_lo[0]) * PT_PER_METER,
                trim_y0 + (arr[..., 1] - tile.trim_lo[1]) * PT_PER_METER,
            ],
            axis=-1,
        )

    # Clip pattern drawing to printable area (includes overlap/2 outside trim line on all 4 sides).
    page.save()
    page.clip_rect(margin_pt, margin_pt, pw - 2.0 * margin_pt,
                   ph - 2.0 * margin_pt - TILE_HEADER*PT_PER_METER)
    clip_lo = tile.trim_lo - 0.5 * plan.overlap - 0.01
    clip_hi = tile.trim_hi + 0.5 * plan.overlap + 0.01
    for sp in plan.sheet_pieces:
        b_lo, b_hi = sp.world_box()
        if b_hi[0] < clip_lo[0] or b_lo[0] > clip_hi[0] or b_hi[1] < clip_lo[1] or b_lo[1] > clip_hi[1]:
            continue
        draw_piece_markings(
            page,
            sp.markings,
            lambda pts, _sp=sp: sheet_to_page(_sp.transform_points(pts)),
            scale_pt_per_m=PT_PER_METER,
            rotation=sp.rotation,
        )
    page.restore()

    # Light dashed trim frame.
    page.save()
    page.set_stroke_color(*_COLOR_TILE_BORDER)
    page.set_line_width(0.40)
    page.set_dash((4.0, 4.0))
    page.draw_rect(trim_x0, trim_y0, trim_w, trim_h, stroke=True, fill=False)
    page.set_dash()

    # Corner trim & alignment crosshairs right on the 4 corners of the trim frame.
    page.set_stroke_color(*_COLOR_TILE_MARK)
    page.set_line_width(0.60)
    arm = 7.0
    for cx, cy in ((trim_x0, trim_y0), (trim_x1, trim_y0), (trim_x1, trim_y1), (trim_x0, trim_y1)):
        page.draw_line(cx - arm, cy, cx + arm, cy)
        page.draw_line(cx, cy - arm, cx, cy + arm)
        page.draw_circle(cx, cy, 3.0, stroke=True, fill=False)

    # Matching join marks on shared edges with adjacent non-blank tiles.
    def draw_join_mark(x: float, y: float, tag: str, dx_lbl: float, dy_lbl: float, align: str) -> None:
        label_w = text_width_pt(tag, 6.5, bold=True)
        label_x = x + dx_lbl - (label_w/2 if align == "center" else label_w if align == "right" else 0)
        page.set_fill_color(1, 1, 1)
        page.draw_rect(label_x - 1.5, y + dy_lbl - 4.5, label_w + 3, 9, stroke=False, fill=True)
        page.draw_circle(x, y, 4.2, stroke=True, fill=False)
        page.draw_line(x - 6.5, y, x + 6.5, y)
        page.draw_line(x, y - 6.5, x, y + 6.5)
        page.draw_text(x + dx_lbl, y + dy_lbl, tag, 6.5, bold=True, align=align, baseline="middle", color=_COLOR_TILE_MARK)

    neighbors = [
        ((tile.row, tile.col - 1), "left"),
        ((tile.row, tile.col + 1), "right"),
        ((tile.row - 1, tile.col), "top"),
        ((tile.row + 1, tile.col), "bottom"),
    ]
    for key, side in neighbors:
        nb = tile_grid.get(key)
        if nb is None:
            continue
        pair_tag = f"{nb.label}-{tile.label}" if side in ("left", "top") else f"{tile.label}-{nb.label}"
        for frac in (0.25, 0.75):
            if side == "left":
                draw_join_mark(trim_x0, trim_y0 + frac * trim_h, pair_tag, 8.0, 0.0, "left")
            elif side == "right":
                draw_join_mark(trim_x1, trim_y0 + frac * trim_h, pair_tag, -8.0, 0.0, "right")
            elif side == "top":
                draw_join_mark(trim_x0 + frac * trim_w, trim_y1, pair_tag, 0.0, -9.0, "center")
            elif side == "bottom":
                draw_join_mark(trim_x0 + frac * trim_w, trim_y0, pair_tag, 0.0, 9.0, "center")
    page.restore()

    # Header / badge: garment name, row & col label, page number.
    y_hdr = ph - margin_pt - 12.0
    title_lines = wrap_text(plan.garment_name, trim_w * 0.30 - text_width_pt("...", 8), 8,
                            text_outlines=page.doc.text_outlines)
    title = title_lines[0] + ("..." if len(title_lines) > 1 else "")
    page.draw_text(trim_x0, y_hdr, title, 8.0, align="left", baseline="middle", color=_COLOR_MUTED)
    page.draw_text(
        trim_x0 + 0.5 * trim_w,
        y_hdr,
        f"{tile.label}  (Row {tile.row + 1}, Col {alpha_label(tile.col)})",
        9.0,
        bold=True,
        align="center",
        baseline="middle",
        color=_COLOR_TEXT,
    )
    page.draw_text(
        trim_x1 - 8.0,
        y_hdr,
        f"Page {page_num} / {plan.page_count}",
        8.0,
        align="right",
        baseline="middle",
        color=_COLOR_MUTED,
    )


def _draw_single_page(page: PDFPage, plan: PrintPlan) -> None:
    """Render a non-tiled 1:1 sheet with title, exact test square, and all pattern pieces."""
    pw, ph = page.width_pt, page.height_pt
    margin_pt = plan.margin * PT_PER_METER
    print_w = pw - 2.0 * margin_pt
    print_h = ph - 2.0 * margin_pt

    test_side_pt = (4.0 * PT_PER_INCH) if plan.unit == "IN" else (0.10 * PT_PER_METER)
    header_h = test_side_pt + 26.0 * (PT_PER_MM)

    pat_w_pt = float(plan.sheet_hi[0] - plan.sheet_lo[0]) * PT_PER_METER
    pat_h_pt = float(plan.sheet_hi[1] - plan.sheet_lo[1]) * PT_PER_METER

    # Title at top.
    page.draw_text(margin_pt, ph - margin_pt - 11.0, plan.garment_name, 11.0, bold=True, color=_COLOR_TEXT)
    page.draw_text(
        pw - margin_pt,
        ph - margin_pt - 11.0,
        f"Scale 1:1 - {plan.page_size} - Page {1 + plan.key_pages} / {plan.page_count}",
        8.0,
        align="right",
        color=_COLOR_MUTED,
    )

    fits_vert = (pat_w_pt <= print_w + 1e-3) and (pat_h_pt + header_h <= print_h + 1e-3)
    if fits_vert:
        # Test square top-left below title; pattern centered in remaining area below.
        sq_x = margin_pt + 2.0
        sq_y = ph - margin_pt - 24.0 - test_side_pt
        draw_test_square(page, sq_x, sq_y, plan.unit)
        avail_h = sq_y - 16.0 - margin_pt
        ox = margin_pt + 0.5 * (print_w - pat_w_pt)
        oy = margin_pt + 0.5 * (avail_h - pat_h_pt)
    else:
        # Side-by-side: pattern on left, test square on right.
        sq_x = pw - margin_pt - test_side_pt - 2.0
        sq_y = ph - margin_pt - 24.0 - test_side_pt
        draw_test_square(page, sq_x, sq_y, plan.unit)
        avail_w = sq_x - 14.0 - margin_pt
        ox = margin_pt + 0.5 * (avail_w - pat_w_pt)
        oy = margin_pt + 0.5 * (print_h - TILE_HEADER*PT_PER_METER - pat_h_pt)

    def sheet_to_page(pts: np.ndarray) -> np.ndarray:
        arr = np.asarray(pts, dtype=float)
        return np.stack(
            [
                ox + (arr[..., 0] - plan.sheet_lo[0]) * PT_PER_METER,
                oy + (arr[..., 1] - plan.sheet_lo[1]) * PT_PER_METER,
            ],
            axis=-1,
        )

    for sp in plan.sheet_pieces:
        draw_piece_markings(
            page,
            sp.markings,
            lambda pts, _sp=sp: sheet_to_page(_sp.transform_points(pts)),
            scale_pt_per_m=PT_PER_METER,
            rotation=sp.rotation,
        )


def export_pattern_pdf(
    garment: document.Garment,
    *,
    page_size: str = "A4",
    roll_width: float = DEFAULT_ROLL_WIDTH,
    margin: float = DEFAULT_MARGIN,
    overlap: float = DEFAULT_OVERLAP,
    on_fold: bool = False,
    seam_letters: bool = True,
    piece_ids: Optional[set[str]] = None,
    unit: str = "CM",
    text_outlines: Optional[TextOutlinesFn] = None,
    compress: bool = True,
    all_sizes: bool = False,
) -> tuple[bytes, PrintPlan]:
    """Build a true-size 1:1 PDF of the garment pattern and return `(pdf_bytes, plan)`."""
    plan = plan_print(
        garment,
        page_size=page_size,
        roll_width=roll_width,
        margin=margin,
        overlap=overlap,
        on_fold=on_fold,
        seam_letters=seam_letters,
        piece_ids=piece_ids,
        unit=unit,
        text_outlines=text_outlines,
        all_sizes=all_sizes,
    )
    doc = PDFDocument(title=garment.name, text_outlines=text_outlines)
    pw_pt = plan.page_width * PT_PER_METER
    ph_pt = plan.page_height * PT_PER_METER

    if plan.key_pages:
        from . import print_sizes
        print_sizes._draw_key(doc, plan)

    if not plan.is_tiled:
        page = doc.add_page(pw_pt, ph_pt)
        _draw_single_page(page, plan)
    else:
        overview = doc.add_page(pw_pt, ph_pt)
        _draw_overview_page(overview, plan)
        tile_grid = {(t.row, t.col): t for t in plan.tiles}
        for idx, tile in enumerate(plan.tiles, start=2 + plan.key_pages):
            page = doc.add_page(pw_pt, ph_pt)
            _draw_tile_page(page, plan, tile, idx, tile_grid)

    pdf_bytes = doc.to_bytes(compress=compress)
    if doc.warnings:
        plan.warnings.extend(doc.warnings)
    return pdf_bytes, plan
