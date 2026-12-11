# SPDX-License-Identifier: Apache-2.0
"""Fabric cutting layout and true-outline nesting.

Pure core code (numpy and standard library only). All internal lengths are in
meters. The bolt runs along +X (warp/selvage) and across +Y (weft, 0 to width).
Laying out never mutates the garment document or piece table positions.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from . import document, editing, pattern_files, pattern_svg, polylines, shaping
from .pdf import (
    MAX_PAGE_PT,
    PDFDocument,
    PDFPage,
    PT_PER_INCH,
    PT_PER_METER,
    PT_PER_MM,
    TextOutlinesFn,
)
from .print_pattern import (
    DEFAULT_MARGIN,
    MAX_ROLL_SEGMENT,
    PieceMarkings,
    PrintError,
    _detect_darts_and_seam_letters,
    _pair_display_name,
    collect_piece_markings,
    draw_piece_markings,
    draw_test_square,
    halve_symmetric_piece,
)

DEFAULT_FABRIC_WIDTH = 1.40  # m (140 cm, common apparel bolt)
DEFAULT_GAP = 0.005          # m (5 mm between cut lines)
MAX_TILT_DEGREES = 15.0

_SVG_NS = "http://www.w3.org/2000/svg"


# --- Data structures ----------------------------------------------------------


@dataclass
class LayoutPlacement:
    """One placed cut piece on a fabric bolt (never mutates Piece.layout)."""

    piece_id: str
    partner_id: Optional[str]
    name: str
    markings: PieceMarkings
    position: np.ndarray     # (2,) shift applied AFTER rotation, in bolt meters
    rotation: float          # CCW radians from piece local frame to bolt frame
    cut_polygon: np.ndarray  # (N, 2) closed cut outline in bolt meters
    on_fold: bool = False
    layers: int = 1          # 2 for a mirror pair cut on folded cloth
    cut_area: float = 0.0    # single-layer piece cut area (m^2)

    def transform_points(self, pts: np.ndarray) -> np.ndarray:
        arr = np.asarray(pts, dtype=float)
        ca, sa = math.cos(self.rotation), math.sin(self.rotation)
        rot = np.array([[ca, -sa], [sa, ca]])
        return arr @ rot.T + self.position


@dataclass
class UnplacedPiece:
    piece_id: str
    name: str
    reason: str


@dataclass
class FabricLayout:
    """Nesting result for one fabric."""

    fabric_id: str
    fabric_name: str
    fabric_width: Optional[float]  # full cloth width in meters, or None
    effective_width: float         # fabric_width / 2 when folded, else fabric_width
    folded: bool
    one_way: bool
    tilt_tolerance: float          # degrees
    gap: float                     # meters
    used_length: float             # exact nested length in meters
    buy_length: float              # sensibly rounded-up length in meters
    total_cut_area: float          # true cloth area of all placed pieces (m^2)
    share_used: float              # total_cut_area / (used_length * fabric_width)
    area_lower_bound: float        # total_cut_area / fabric_width
    row_pack_length: float         # simple bounding-box row packing length (m)
    placements: list[LayoutPlacement] = field(default_factory=list)
    unplaced: list[UnplacedPiece] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    error: Optional[str] = None    # e.g. missing fabric width


# --- Sensible length rounding & formatting ------------------------------------


def round_buy_length(used_length: float, unit: str = "CM") -> float:
    """Round required cloth length up sensibly for buying cloth."""
    if used_length <= 0.0:
        return 0.0
    if unit == "IN":
        step = 0.0254 if used_length < 0.3048 else 2.0 * 0.0254  # 1 in (< 1 ft), else 2 in
    else:
        step = 0.01 if used_length < 0.15 else 0.05              # 1 cm (< 15 cm), else 5 cm
    return math.ceil((used_length - 1e-9) / step) * step


def format_cloth_length(meters: float, unit: str = "CM") -> str:
    if unit == "IN":
        inches = meters / 0.0254
        return f"{inches:.1f} in"
    if unit == "MM":
        return f"{meters * 1000:.0f} mm"
    if meters >= 1.0:
        return f"{meters:.2f} m"
    return f"{meters * 100:.1f} cm"


# --- Geometry & collision primitives ------------------------------------------


def _polygon_area(poly: np.ndarray) -> float:
    p = poly[:-1] if np.linalg.norm(poly[0] - poly[-1]) < 1e-12 else poly
    if len(p) < 3:
        return 0.0
    return 0.5 * abs(float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])))


def _rotate_poly(poly: np.ndarray, angle: float) -> np.ndarray:
    ca, sa = math.cos(angle), math.sin(angle)
    rot = np.array([[ca, -sa], [sa, ca]])
    return poly @ rot.T


def _simplify_closed_poly(poly: np.ndarray, max_points: int = 96) -> np.ndarray:
    """Decimate densely sampled curved polygons for faster collision while staying accurate."""
    pts = poly[:-1] if np.linalg.norm(poly[0] - poly[-1]) < 1e-12 else poly
    if len(pts) <= max_points:
        return np.vstack([pts, pts[0:1]])
    # Keep sharp corners + evenly spaced points along smooth arcs.
    prev_v = pts - np.roll(pts, 1, axis=0)
    next_v = np.roll(pts, -1, axis=0) - pts
    n1 = np.maximum(np.linalg.norm(prev_v, axis=1), 1e-12)
    n2 = np.maximum(np.linalg.norm(next_v, axis=1), 1e-12)
    cos_ang = np.sum(prev_v * next_v, axis=1) / (n1 * n2)
    corners = set(np.flatnonzero(cos_ang < 0.96).tolist())
    step = max(1, len(pts) // max(max_points - len(corners), 24))
    keep = sorted(corners | set(range(0, len(pts), step)))
    out = pts[keep]
    return np.vstack([out, out[0:1]])


def polygons_overlap(poly_a: np.ndarray, poly_b: np.ndarray, gap: float) -> bool:
    """Exact check whether two closed polygons overlap or come closer than `gap`."""
    tol = max(0.0, gap - 1e-6)
    a_lo, a_hi = poly_a.min(axis=0), poly_a.max(axis=0)
    b_lo, b_hi = poly_b.min(axis=0), poly_b.max(axis=0)
    if a_hi[0] + tol < b_lo[0] or b_hi[0] + tol < a_lo[0] or a_hi[1] + tol < b_lo[1] or b_hi[1] + tol < a_lo[1]:
        return False
    if polylines.collide(poly_a, poly_b, margin=tol):
        return True
    # Catch full containment (no edge crossings).
    if polylines.contains(poly_a, poly_b[0:1])[0] or polylines.contains(poly_b, poly_a[0:1])[0]:
        return True
    return False


# --- Fast NumPy rasterization + FFT bottom-left-fill nesting ------------------


def _next_fft_size(n: int) -> int:
    """Smallest 5-smooth number >= n for fast NumPy FFT."""
    if n <= 16:
        return 16
    best = 1 << (n - 1).bit_length()
    p5 = 1
    while p5 < best:
        p3 = p5
        while p3 < best:
            p2 = p3
            while p2 < n:
                p2 *= 2
            if p2 < best:
                best = p2
            p3 *= 3
        p5 *= 5
    return best


def _rasterize_polygon(poly_shifted: np.ndarray, ds: float) -> np.ndarray:
    """Rasterize a closed polygon (shifted so min corner is (0, 0)) into a tight uint8 mask `(mh, mw)`."""
    hi = poly_shifted.max(axis=0)
    mw = max(1, int(math.ceil(hi[0] / ds)))
    mh = max(1, int(math.ceil(hi[1] / ds)))
    xs = (np.arange(mw, dtype=float) + 0.5) * ds
    ys = (np.arange(mh, dtype=float) + 0.5) * ds
    gx, gy = np.meshgrid(xs, ys)
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    mask = polylines.contains(poly_shifted, pts).reshape(mh, mw)

    # Also burn every boundary edge so thin spikes and corners are never dropped.
    a, b = poly_shifted[:-1], poly_shifted[1:]
    segs = b - a
    lens = np.linalg.norm(segs, axis=1)
    for p0, d, seg_len in zip(a, segs, lens):
        steps = max(1, int(math.ceil(seg_len / (ds * 0.45))))
        ts = np.linspace(0.0, 1.0, steps + 1)
        ep = p0 + ts[:, None] * d
        ix = np.clip((ep[:, 0] / ds).astype(int), 0, mw - 1)
        iy = np.clip((ep[:, 1] / ds).astype(int), 0, mh - 1)
        mask[iy, ix] = True
    return mask


def _disk_offsets(radius_px: int) -> list[tuple[int, int]]:
    offsets = []
    r2 = radius_px * radius_px
    for dy in range(-radius_px, radius_px + 1):
        for dx in range(-radius_px, radius_px + 1):
            if dy * dy + dx * dx <= r2:
                offsets.append((dy, dx))
    return offsets


def _stamp_dilated(canvas: np.ndarray, mask: np.ndarray, iy0: int, ix0: int, offsets: list[tuple[int, int]]) -> None:
    """Stamp `mask` onto `canvas` at `(iy0, ix0)` dilated by `offsets`."""
    h, w = canvas.shape
    mh, mw = mask.shape
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return
    base_y = ys + iy0
    base_x = xs + ix0
    for dy, dx in offsets:
        ny = base_y + dy
        nx = base_x + dx
        ok = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
        canvas[ny[ok], nx[ok]] = 1.0


@dataclass
class _NestItem:
    piece_id: str
    partner_id: Optional[str]
    name: str
    markings: PieceMarkings
    on_fold: bool
    layers: int
    cut_area: float
    # Precomputed per-orientation variants: (angle, poly_shifted, exact_poly_shifted, w_len, h_width, mask, shift_from_rot)
    variants: list[tuple[float, np.ndarray, np.ndarray, float, float, np.ndarray, np.ndarray]]


def _build_nest_item(
    piece_id: str,
    partner_id: Optional[str],
    name: str,
    markings: PieceMarkings,
    grain: float,
    *,
    on_fold: bool,
    layers: int,
    one_way: bool,
    tilt_tolerance: float,
    effective_width: float,
    ds: float,
    markings_alt: Optional[PieceMarkings] = None,
) -> tuple[Optional[_NestItem], Optional[str]]:
    """Precompute valid grain-aligned orientations and raster masks for one item."""
    exact_cut = markings.cut_polygon
    simp_cut = _simplify_closed_poly(exact_cut)
    area = _polygon_area(exact_cut)

    if on_fold:
        # Fold edge in local coords is along x = 0.
        # keep_sign = -1 (x <= 0) rotated by -pi/2 puts warp (+Y) along +X and cloth in y >= 0.
        # keep_sign = +1 (x >= 0) rotated by +pi/2 puts warp (+Y) along -X and cloth in y >= 0.
        base_angles = [(-math.pi / 2.0, markings)]
        if not one_way and markings_alt is not None:
            base_angles.append((math.pi / 2.0, markings_alt))
        variants = []
        min_height = math.inf
        for angle, mk in base_angles:
            ec = mk.cut_polygon
            sc = _simplify_closed_poly(ec)
            rot_exact = _rotate_poly(ec, angle)
            rot_simp = _rotate_poly(sc, angle)
            lo = rot_exact.min(axis=0)
            hi = rot_exact.max(axis=0)
            w_len = float(hi[0] - lo[0])
            h_wid = float(hi[1] - lo[1])
            min_height = min(min_height, h_wid)
            if h_wid <= effective_width + 1e-6:
                shift = np.array([-lo[0], -lo[1]], dtype=float)
                shifted_s = rot_simp + shift
                shifted_e = rot_exact + shift
                mask = _rasterize_polygon(shifted_s, ds)
                variants.append((angle, shifted_s, shifted_e, w_len, h_wid, mask, shift, mk))
        if not variants:
            return None, f"{name} is wider than the folded cloth ({min_height * 100:.1f} cm > {effective_width * 100:.1f} cm)"
        # Store markings per variant cleanly via a small wrapper below; if 180 alt chosen we update markings.
        # Keep tuple shape uniform: (angle, simp, exact, w_len, h_wid, mask, shift, mk)
        return _NestItem(piece_id, partner_id, name, markings, True, layers, area, variants), None

    # Standard grain alignment: warp (-sin(grain), cos(grain)) along +X requires rotation -(grain + pi/2).
    base = -(grain + math.pi / 2.0)
    angles = [base] if one_way else [base, base + math.pi]
    tol_rad = math.radians(max(0.0, min(tilt_tolerance, MAX_TILT_DEGREES)))
    if tol_rad > 1e-6:
        tilts = (-tol_rad, -0.5 * tol_rad, 0.0, 0.5 * tol_rad, tol_rad)
        angles = [a + dt for a in angles for dt in tilts]

    variants = []
    min_height = math.inf
    for angle in angles:
        rot_exact = _rotate_poly(exact_cut, angle)
        rot_simp = _rotate_poly(simp_cut, angle)
        lo = rot_exact.min(axis=0)
        hi = rot_exact.max(axis=0)
        w_len = float(hi[0] - lo[0])
        h_wid = float(hi[1] - lo[1])
        min_height = min(min_height, h_wid)
        if h_wid <= effective_width + 1e-6:
            shift = np.array([-lo[0], -lo[1]], dtype=float)
            shifted_s = rot_simp + shift
            shifted_e = rot_exact + shift
            mask = _rasterize_polygon(shifted_s, ds)
            variants.append((angle, shifted_s, shifted_e, w_len, h_wid, mask, shift, markings))

    if not variants:
        return None, f"{name} is wider than the cloth ({min_height * 100:.1f} cm > {effective_width * 100:.1f} cm)"

    return _NestItem(piece_id, partner_id, name, markings, False, layers, area, variants), None


def _exact_collision_any(
    poly: np.ndarray,
    placed_polys: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    gap: float,
) -> bool:
    """Check if `poly` violates `gap` against any `(p, lo, hi)` in `placed_polys`."""
    tol = max(0.0, gap - 1e-6)
    p_lo, p_hi = poly.min(axis=0), poly.max(axis=0)
    for other, o_lo, o_hi in placed_polys:
        if p_hi[0] + tol < o_lo[0] or o_hi[0] + tol < p_lo[0] or p_hi[1] + tol < o_lo[1] or o_hi[1] + tol < p_lo[1]:
            continue
        if polygons_overlap(poly, other, gap):
            return True
    return False


def _slide_tight(
    simp_zero: np.ndarray,
    exact_zero: np.ndarray,
    x0: float,
    y0: float,
    h_wid: float,
    effective_width: float,
    placed_simp: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    placed_exact: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    gap: float,
    ds: float,
    on_fold: bool,
    hug_top: bool = False,
) -> tuple[float, float]:
    """Pull a valid placement `(x0, y0)` tightly left (-X) and to nearest edge to exact `gap`."""
    x = max(0.0, x0)
    max_y = max(0.0, effective_width - h_wid)
    y = 0.0 if on_fold else float(np.clip(y0, 0.0, max_y))

    # Simplified polygons approximate curves within ~0.3 mm; pad slightly during search, verify exact at end.
    simp_gap = gap + 0.0005

    def valid_fast(cx: float, cy: float) -> bool:
        if cx < -1e-9 or cy < -1e-9 or cy + h_wid > effective_width + 1e-6:
            return False
        return not _exact_collision_any(simp_zero + np.array([cx, cy]), placed_simp, simp_gap)

    def valid_exact(cx: float, cy: float) -> bool:
        if cx < -1e-9 or cy < -1e-9 or cy + h_wid > effective_width + 1e-6:
            return False
        return not _exact_collision_any(exact_zero + np.array([cx, cy]), placed_exact, gap)

    if not valid_fast(x, y):
        for step_k in range(1, 16):
            if valid_fast(x + step_k * ds * 0.5, y):
                x += step_k * ds * 0.5
                break
        else:
            max_x = max((o_hi[0] for _, _, o_hi in placed_exact), default=0.0)
            x = max_x + gap + 0.001

    def binary_slide(axis: int, direction: float, max_move: float, check_fn) -> None:
        nonlocal x, y
        if max_move <= 1e-4:
            return
        tx = x + (direction * max_move if axis == 0 else 0.0)
        ty = y + (direction * max_move if axis == 1 else 0.0)
        if check_fn(tx, ty):
            x, y = tx, ty
            return
        lo_m, hi_m = 0.0, max_move
        for _ in range(8):
            mid = 0.5 * (lo_m + hi_m)
            cx = x + (direction * mid if axis == 0 else 0.0)
            cy = y + (direction * mid if axis == 1 else 0.0)
            if check_fn(cx, cy):
                lo_m = mid
            else:
                hi_m = mid
        if axis == 0:
            x += direction * lo_m
        else:
            y += direction * lo_m

    y_dir = 1.0 if hug_top else -1.0
    y_room = (max_y - y) if hug_top else y

    binary_slide(0, -1.0, min(x, 3.0 * ds + gap), valid_fast)
    if not on_fold:
        binary_slide(1, y_dir, min(y_room, 2.5 * ds + gap), valid_fast)
        binary_slide(0, -1.0, min(x, 2.0 * ds + gap), valid_fast)

    # Final exact check on full cut-line polygons (nudge out only if simplified curve grazed exact).
    if not valid_exact(x, y):
        for step_k in range(1, 20):
            if valid_exact(x + step_k * 0.001, y):
                x += step_k * 0.001
                break
        else:
            max_x = max((o_hi[0] for _, _, o_hi in placed_exact), default=0.0)
            x = max_x + gap + 0.001
    else:
        # Final tiny exact pull-left for sub-millimeter tightness.
        binary_slide(0, -1.0, min(x, 0.002), valid_exact)

    return max(0.0, x), (0.0 if on_fold else max(0.0, min(y, max_y)))


def _run_fft_pack(
    ordered_items: list[_NestItem],
    effective_width: float,
    gap: float,
    ds: float,
    max_length_est: float,
    *,
    alternate_y: bool = False,
) -> tuple[float, list[LayoutPlacement]]:
    """Pack `ordered_items` using 2D FFT bottom-left-fill + exact polygon slide-in."""
    h_grid = max(1, int(math.floor((effective_width + 1e-9) / ds)))
    w_grid = max(32, int(math.ceil((max_length_est + 0.25) / ds)))
    h_fft = _next_fft_size(h_grid)
    w_fft = _next_fft_size(w_grid)

    canvas = np.zeros((h_fft, w_fft), dtype=np.float32)
    dilate_r = max(1, int(math.ceil((gap + ds * 0.35) / ds)))
    offsets = _disk_offsets(dilate_r)

    placed_simp: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    placed_exact: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    placements: list[LayoutPlacement] = []
    cur_max_x = 0.0

    for idx_item, item in enumerate(ordered_items):
        hug_top = alternate_y and (not item.on_fold) and (idx_item % 2 == 1)
        max_var_len = max(v[3] for v in item.variants)
        needed_w = int(math.ceil((cur_max_x + max_var_len + gap + 0.15) / ds))
        if needed_w >= w_grid:
            new_w_grid = max(needed_w + 32, int(w_grid * 1.6))
            new_w_fft = _next_fft_size(new_w_grid)
            new_canvas = np.zeros((h_fft, new_w_fft), dtype=np.float32)
            new_canvas[:, :w_fft] = canvas
            canvas = new_canvas
            w_grid, w_fft = new_w_grid, new_w_fft

        fft_canvas = np.fft.rfft2(canvas) if placed_exact else None

        best_choice = None  # (score, new_len, x, y, var_idx)
        for v_idx, (angle, simp_zero, exact_zero, w_len, h_wid, mask, shift, mk) in enumerate(item.variants):
            mh, mw = mask.shape
            max_iy = h_grid - mh
            max_ix = w_grid - mw
            if max_iy < 0 or max_ix < 0:
                continue

            if not placed_exact:
                cand_iy = max_iy if hug_top else 0
                cand_ix = 0
            else:
                pad_m = np.zeros((h_fft, w_fft), dtype=np.float32)
                pad_m[:mh, :mw] = mask
                corr = np.fft.irfft2(fft_canvas * np.conj(np.fft.rfft2(pad_m)), s=(h_fft, w_fft))
                if item.on_fold:
                    row0 = corr[0, :max_ix + 1]
                    free_xs = np.flatnonzero(row0 < 0.5)
                    if not len(free_xs):
                        cand_iy = 0
                        cand_ix = min(max_ix, int(math.ceil((cur_max_x + gap) / ds)) + 1)
                    else:
                        cand_iy, cand_ix = 0, int(free_xs[0])
                else:
                    sub = corr[:max_iy + 1, :max_ix + 1]
                    free = sub < 0.5
                    any_in_col = np.any(free, axis=0)
                    free_cols = np.flatnonzero(any_in_col)
                    if not len(free_cols):
                        cand_iy = max_iy if hug_top else 0
                        cand_ix = min(max_ix, int(math.ceil((cur_max_x + gap) / ds)) + 1)
                    else:
                        cand_ix = int(free_cols[0])
                        ys_free = np.flatnonzero(free[:, cand_ix])
                        cand_iy = int(ys_free[-1] if hug_top else ys_free[0])

            cx = cand_ix * ds
            cy = 0.0 if item.on_fold else min(cand_iy * ds, max(0.0, effective_width - h_wid))
            sx, sy = _slide_tight(
                simp_zero, exact_zero, cx, cy, h_wid, effective_width,
                placed_simp, placed_exact, gap, ds, item.on_fold, hug_top=hug_top,
            )
            x_end = sx + w_len
            new_len = max(cur_max_x, x_end)
            y_pref = (effective_width - h_wid - sy) if hug_top else sy
            score = (round(new_len, 4), round(x_end, 4), round(sx, 4), round(y_pref, 4))
            if best_choice is None or score < best_choice[0]:
                best_choice = (score, new_len, sx, sy, v_idx)

        if best_choice is None:
            v_idx = 0
            angle, simp_zero, exact_zero, w_len, h_wid, mask, shift, mk = item.variants[v_idx]
            sx = cur_max_x + (gap if placed_exact else 0.0)
            sy = 0.0
            new_len = sx + w_len
        else:
            _, new_len, sx, sy, v_idx = best_choice
            angle, simp_zero, exact_zero, w_len, h_wid, mask, shift, mk = item.variants[v_idx]

        final_simp = simp_zero + np.array([sx, sy], dtype=float)
        final_exact = exact_zero + np.array([sx, sy], dtype=float)
        placed_simp.append((final_simp, final_simp.min(axis=0), final_simp.max(axis=0)))
        placed_exact.append((final_exact, final_exact.min(axis=0), final_exact.max(axis=0)))
        cur_max_x = max(cur_max_x, float(final_exact[:, 0].max()))

        ix_stamp = int(round(sx / ds))
        iy_stamp = int(round(sy / ds))
        _stamp_dilated(canvas, mask, iy_stamp, ix_stamp, offsets)

        placements.append(
            LayoutPlacement(
                piece_id=item.piece_id,
                partner_id=item.partner_id,
                name=item.name,
                markings=mk,
                position=shift + np.array([sx, sy], dtype=float),
                rotation=angle,
                cut_polygon=final_exact,
                on_fold=item.on_fold,
                layers=item.layers,
                cut_area=item.cut_area,
            )
        )

    return cur_max_x, placements


def _simple_row_pack_length(items: list[_NestItem], effective_width: float, gap: float) -> float:
    """Baseline bounding-box row/column packer along the bolt for comparison."""
    if not items:
        return 0.0
    # Columns along X, stacking pieces vertically along Y (width).
    ordered = sorted(items, key=lambda it: (-it.variants[0][3], -it.variants[0][4], it.name))
    cols: list[list[float]] = []  # [x_start, col_len, y_cursor]
    for it in ordered:
        w_len, h_wid = it.variants[0][3], it.variants[0][4]
        placed = False
        for col in cols:
            if col[2] + h_wid <= effective_width + 1e-9 and w_len <= col[1] + 1e-9:
                col[2] += h_wid + gap
                placed = True
                break
        if not placed:
            x_start = (cols[-1][0] + cols[-1][1] + gap) if cols else 0.0
            cols.append([x_start, w_len, h_wid + gap])
    return cols[-1][0] + cols[-1][1]


# --- Public layout entry point ------------------------------------------------


def layout_garment(
    garment: document.Garment,
    *,
    fabric_width: Optional[float] = DEFAULT_FABRIC_WIDTH,
    fabric_widths: Optional[dict[str, Optional[float]]] = None,
    gap: float = DEFAULT_GAP,
    folded: bool = False,
    one_way: bool = False,
    tilt_tolerance: float = 0.0,
    piece_ids: Optional[set[str]] = None,
    unit: str = "CM",
    text_outlines: Optional[TextOutlinesFn] = None,
) -> list[FabricLayout]:
    """Compute one non-overlapping cutting layout per used fabric.

    Does not modify `garment` or any `Piece.layout`.
    """
    pieces = pattern_files.chosen(garment, piece_ids)
    if not math.isfinite(gap) or gap < 0:
        raise PrintError("Gap between pieces must be zero or positive")
    if not math.isfinite(tilt_tolerance) or not 0.0 <= tilt_tolerance <= MAX_TILT_DEGREES:
        raise PrintError(f"Tilt tolerance must be between 0 and {MAX_TILT_DEGREES:g} degrees")

    chosen_ids = {p.id for p in pieces}
    dart_info = _detect_darts_and_seam_letters(garment)

    # Group pieces by fabric ID, preserving garment.fabrics order.
    by_fabric: dict[str, list[document.Piece]] = {}
    for p in pieces:
        fid = p.fabric or garment.default_fabric
        by_fabric.setdefault(fid, []).append(p)

    # Lookup shape-linked mirror pairs within the same fabric.
    pair_by_piece: dict[str, document.Pair] = {}
    for pair in garment.pairs:
        if pair.shape and pair.a in chosen_ids and pair.b in chosen_ids:
            pa, pb = garment.piece(pair.a), garment.piece(pair.b)
            if (pa.fabric or garment.default_fabric) == (pb.fabric or garment.default_fabric):
                pair_by_piece[pair.a] = pair
                pair_by_piece[pair.b] = pair

    layouts: list[FabricLayout] = []
    for fab in garment.fabrics:
        fab_pieces = by_fabric.get(fab.id)
        if not fab_pieces:
            continue

        width = fabric_widths.get(fab.id, fabric_width) if fabric_widths is not None else fabric_width
        if width is None or not math.isfinite(width) or width <= 0.0:
            layouts.append(
                FabricLayout(
                    fabric_id=fab.id,
                    fabric_name=fab.name,
                    fabric_width=None,
                    effective_width=0.0,
                    folded=folded,
                    one_way=one_way,
                    tilt_tolerance=tilt_tolerance,
                    gap=gap,
                    used_length=0.0,
                    buy_length=0.0,
                    total_cut_area=0.0,
                    share_used=0.0,
                    area_lower_bound=0.0,
                    row_pack_length=0.0,
                    error=f"{fab.name}: no fabric width is set",
                    warnings=[f"{fab.name}: set a fabric width to compute a layout"],
                )
            )
            continue

        eff_width = 0.5 * width if folded else width
        # Adaptive grid resolution (~5 mm on 1.4 m cloth, finer on narrow cloth).
        ds = max(0.002, min(0.006, eff_width / 160.0))

        nest_items: list[_NestItem] = []
        unplaced: list[UnplacedPiece] = []
        warnings: list[str] = []
        skipped: set[str] = set()

        for piece in fab_pieces:
            if piece.id in skipped:
                continue

            # Folded cloth: shape-linked mirror pairs are cut together through 2 layers.
            if folded and piece.id in pair_by_piece:
                pair = pair_by_piece[piece.id]
                partner_id = pair.b if pair.a == piece.id else pair.a
                partner = garment.piece(partner_id)
                skipped.add(partner_id)
                partner_to_piece = (
                    {b: a for a, b in pair.match.items()} if pair.a == piece.id else dict(pair.match)
                )
                name = _pair_display_name(piece.name, partner.name)
                mk = collect_piece_markings(
                    garment,
                    piece,
                    cut_count=2,
                    is_pair=True,
                    pair_partner=partner,
                    pair_match=partner_to_piece,
                    display_name=name,
                    on_fold=False,
                    seam_letters=False,
                    dart_info=dart_info,
                    text_outlines=text_outlines,
                )
                item, err = _build_nest_item(
                    piece.id, partner.id, name, mk, piece.grain,
                    on_fold=False, layers=2, one_way=one_way,
                    tilt_tolerance=tilt_tolerance, effective_width=eff_width, ds=ds,
                )
                if err:
                    unplaced.append(UnplacedPiece(piece.id, name, err + " (try unfolding or wider cloth)"))
                    warnings.append(err + " (try unfolding or wider cloth)")
                else:
                    nest_items.append(item)
                continue

            # Folded cloth: symmetric piece whose grain matches symmetry axis sits on the fold!
            can_sit_on_fold = (
                folded
                and piece.symmetry is not None
                and abs(math.sin(piece.grain)) <= math.sin(math.radians(tilt_tolerance)) + 1e-4
                and halve_symmetric_piece(piece, keep_sign=-1.0) is not None
            )
            if can_sit_on_fold:
                mk_neg = collect_piece_markings(
                    garment,
                    piece,
                    cut_count=1,
                    is_pair=False,
                    on_fold=True,
                    seam_letters=False,
                    dart_info=dart_info,
                    text_outlines=text_outlines,
                    keep_sign=-1.0,
                )
                mk_pos = None if one_way else collect_piece_markings(
                    garment,
                    piece,
                    cut_count=1,
                    is_pair=False,
                    on_fold=True,
                    seam_letters=False,
                    dart_info=dart_info,
                    text_outlines=text_outlines,
                    keep_sign=1.0,
                )
                item, err = _build_nest_item(
                    piece.id, None, piece.name, mk_neg, piece.grain,
                    on_fold=True, layers=2, one_way=one_way,
                    tilt_tolerance=0.0, effective_width=eff_width, ds=ds,
                    markings_alt=mk_pos,
                )
                if err:
                    unplaced.append(UnplacedPiece(piece.id, piece.name, err))
                    warnings.append(err)
                else:
                    nest_items.append(item)
                continue

            # Regular single piece (on open cloth, or single-layer on folded cloth).
            mk = collect_piece_markings(
                garment,
                piece,
                cut_count=1,
                is_pair=False,
                on_fold=False,
                seam_letters=False,
                dart_info=dart_info,
                text_outlines=text_outlines,
            )
            item, err = _build_nest_item(
                piece.id, None, piece.name, mk, piece.grain,
                on_fold=False, layers=1, one_way=one_way,
                tilt_tolerance=tilt_tolerance, effective_width=eff_width, ds=ds,
            )
            if err:
                hint = " (try unfolding or wider cloth)" if folded else ""
                unplaced.append(UnplacedPiece(piece.id, piece.name, err + hint))
                warnings.append(err + hint)
            else:
                nest_items.append(item)

        if not nest_items:
            layouts.append(
                FabricLayout(
                    fabric_id=fab.id,
                    fabric_name=fab.name,
                    fabric_width=width,
                    effective_width=eff_width,
                    folded=folded,
                    one_way=one_way,
                    tilt_tolerance=tilt_tolerance,
                    gap=gap,
                    used_length=0.0,
                    buy_length=0.0,
                    total_cut_area=0.0,
                    share_used=0.0,
                    area_lower_bound=0.0,
                    row_pack_length=0.0,
                    placements=[],
                    unplaced=unplaced,
                    warnings=warnings,
                )
            )
            continue

        row_len = _simple_row_pack_length(nest_items, eff_width, gap)
        # Try multiple deterministic orderings (fold-pinned items always first) and keep the shortest.
        fold_items = [it for it in nest_items if it.on_fold]
        free_items = [it for it in nest_items if not it.on_fold]
        fold_sorted = sorted(fold_items, key=lambda it: (-it.cut_area, -it.variants[0][3], it.name))

        orderings = [
            fold_sorted + sorted(free_items, key=lambda it: (-it.cut_area, -it.variants[0][4], it.name)),
            fold_sorted + sorted(free_items, key=lambda it: (-it.variants[0][4], -it.variants[0][3], it.name)),
            fold_sorted + sorted(free_items, key=lambda it: (-it.variants[0][3], -it.variants[0][4], it.name)),
            fold_sorted + sorted(free_items, key=lambda it: (-(it.variants[0][3] * it.variants[0][4]), it.name)),
        ]
        # Deduplicate identical orderings to save time on small piece counts.
        seen_orders: set[tuple[str, ...]] = set()
        unique_orders = []
        for order in orderings:
            sig = tuple(it.piece_id for it in order)
            if sig not in seen_orders:
                seen_orders.add(sig)
                unique_orders.append(order)

        best_len = math.inf
        best_placements: list[LayoutPlacement] = []
        for idx_o, order in enumerate(unique_orders):
            for alt_y in ((False, True) if (idx_o == 0 and free_items) else (False,)):
                used_l, places = _run_fft_pack(order, eff_width, gap, ds, max(row_len, 0.5), alternate_y=alt_y)
                if used_l < best_len - 1e-6:
                    best_len = used_l
                    best_placements = places

        total_cut_area = sum(p.cut_area * p.layers for p in best_placements)
        buy_len = round_buy_length(best_len, unit)
        bolt_area = best_len * width
        share_used = (total_cut_area / bolt_area) if bolt_area > 1e-12 else 0.0
        area_lb = total_cut_area / width

        layouts.append(
            FabricLayout(
                fabric_id=fab.id,
                fabric_name=fab.name,
                fabric_width=width,
                effective_width=eff_width,
                folded=folded,
                one_way=one_way,
                tilt_tolerance=tilt_tolerance,
                gap=gap,
                used_length=best_len,
                buy_length=buy_len,
                total_cut_area=total_cut_area,
                share_used=share_used,
                area_lower_bound=area_lb,
                row_pack_length=row_len,
                placements=best_placements,
                unplaced=unplaced,
                warnings=warnings,
            )
        )

    return layouts


# --- PDF export (scaled 1-page overview AND 1:1 on roll width) ----------------


def _draw_scaled_layout_page(page: PDFPage, garment_name: str, lay: FabricLayout, unit: str, idx: int, total: int) -> None:
    pw, ph = page.width_pt, page.height_pt
    m = 32.0

    # Header.
    page.draw_text(m, ph - m - 12.0, f"{garment_name} - Fabric Layout: {lay.fabric_name}", 13.0, bold=True)
    page.draw_text(pw - m, ph - m - 12.0, f"Page {idx} / {total}", 9.0, align="right", color=(0.4, 0.4, 0.4))

    if lay.error:
        page.draw_text(m, ph - m - 42.0, lay.error, 11.0, bold=True, color=(0.65, 0.15, 0.15))
        return

    w_str = format_cloth_length(lay.fabric_width, unit)
    used_str = format_cloth_length(lay.used_length, unit)
    buy_str = format_cloth_length(lay.buy_length, unit)
    mode_bits = []
    if lay.folded:
        mode_bits.append(f"Folded ({format_cloth_length(lay.effective_width, unit)} wide)")
    if lay.one_way:
        mode_bits.append("One-way / nap")
    if lay.tilt_tolerance > 0:
        mode_bits.append(f"Tilt +/-{lay.tilt_tolerance:g} deg")
    mode_text = " | ".join(mode_bits) if mode_bits else "Open cloth, 0/180 deg grain"

    summary = (
        f"Cloth width: {w_str}   |   Buy: {buy_str} (exact {used_str})   |   "
        f"Used: {lay.share_used * 100:.1f}%   |   {mode_text}"
    )
    page.draw_text(m, ph - m - 29.0, summary, 8.8, color=(0.15, 0.15, 0.15))

    footer_h = 26.0 + 11.0 * min(len(lay.warnings), 4)
    box_x = m + 18.0
    box_y = m + footer_h + 14.0
    box_w = pw - 2.0 * m - 24.0
    box_h = ph - m - 52.0 - box_y

    if lay.used_length <= 0.0 or lay.effective_width <= 0.0:
        page.draw_text(m, ph * 0.5, "No pieces fit on this cloth width.", 11.0, color=(0.6, 0.15, 0.15))
    else:
        bolt_len = max(lay.buy_length, lay.used_length)
        scale = min(box_w / bolt_len, box_h / lay.effective_width)
        draw_w = bolt_len * scale
        draw_h = lay.effective_width * scale
        ox = box_x + 0.5 * (box_w - draw_w)
        oy = box_y + 0.5 * (box_h - draw_h)

        # Fabric rectangle fill (buy length) + exact used length divider.
        page.save()
        page.set_fill_color(0.96, 0.96, 0.94)
        page.set_stroke_color(0.25, 0.25, 0.25)
        page.set_line_width(0.8)
        page.draw_rect(ox, oy, draw_w, draw_h, stroke=True, fill=True)

        # Used length dashed cut-off line.
        used_x = ox + lay.used_length * scale
        if lay.buy_length > lay.used_length + 1e-4:
            page.set_stroke_color(0.45, 0.45, 0.45)
            page.set_line_width(0.6)
            page.set_dash((4.0, 3.0))
            page.draw_line(used_x, oy, used_x, oy + draw_h)
            page.set_dash()

        # Fold line at bottom (y = 0) when folded, selvages at top.
        if lay.folded:
            page.set_stroke_color(0.10, 0.45, 0.42)
            page.set_line_width(1.2)
            page.set_dash((8.0, 3.0, 2.0, 3.0))
            page.draw_line(ox, oy, ox + draw_w, oy)
            page.set_dash()
            page.draw_text(ox + 0.5 * draw_w, oy - 10.0, "FOLD LINE", 7.5, bold=True, align="center", color=(0.10, 0.45, 0.42))
            page.draw_text(ox + 0.5 * draw_w, oy + draw_h + 7.0, "SELVAGES", 7.0, align="center", color=(0.4, 0.4, 0.4))
        else:
            page.draw_text(ox + 0.5 * draw_w, oy - 10.0, f"Length: {used_str} (buy {buy_str})", 8.0, align="center")
            page.draw_text(ox + 0.5 * draw_w, oy + draw_h + 7.0, "SELVAGE  --->  WARP / GRAIN", 7.0, align="center", color=(0.4, 0.4, 0.4))

        # Width dimension label on left edge.
        width_label = format_cloth_length(lay.effective_width, unit) + (" (folded)" if lay.folded else "")
        page.draw_text(ox - 10.0, oy + 0.5 * draw_h, width_label, 8.0, align="center", angle=math.pi / 2.0)
        page.restore()

        # Draw each placed piece with true Bezier cut/sew outlines.
        rel_scale = scale / PT_PER_METER
        for pl in lay.placements:
            def map_pts(pts, _pl=pl):
                w = _pl.transform_points(pts)
                return np.stack([ox + w[..., 0] * scale, oy + w[..., 1] * scale], axis=-1)

            # Light piece fill for readability.
            page.save()
            page.set_fill_color(1.0, 1.0, 1.0)
            page.draw_polyline(map_pts(pl.markings.cut_polygon), closed=True, stroke=False, fill=True)
            page.restore()

            draw_piece_markings(
                page,
                pl.markings,
                map_pts,
                scale_pt_per_m=scale,
                rotation=pl.rotation,
                line_scale=max(0.45, min(1.0, rel_scale * 2.5)),
                text_scale=max(0.32, min(1.0, rel_scale * 2.2)),
            )

    # Warnings / unplaced notes at bottom.
    y_w = m + footer_h - 6.0
    for warn in lay.warnings[:4]:
        page.draw_text(m, y_w, f"Note: {warn}", 8.0, color=(0.65, 0.15, 0.15))
        y_w -= 11.0


def export_layout_pdf(
    garment_name: str,
    layouts: list[FabricLayout],
    *,
    mode: str = "SCALED",
    roll_width: Optional[float] = None,
    margin: float = DEFAULT_MARGIN,
    unit: str = "CM",
    text_outlines: Optional[TextOutlinesFn] = None,
    compress: bool = True,
) -> tuple[bytes, list[str]]:
    """Export fabric layout(s) as PDF (`mode='SCALED'` 1 page/fabric, or `'ROLL'` 1:1 true size)."""
    if not layouts:
        raise PrintError("No fabric layouts to export")
    if mode not in ("SCALED", "ROLL"):
        raise PrintError(f"Unknown layout PDF mode: {mode}")

    doc = PDFDocument(title=f"{garment_name} - Fabric Layout", text_outlines=text_outlines)

    if mode == "SCALED":
        # Landscape A4 or Letter depending on unit.
        if unit == "IN":
            pw_pt, ph_pt = 11.0 * PT_PER_INCH, 8.5 * PT_PER_INCH
        else:
            pw_pt, ph_pt = 0.297 * PT_PER_METER, 0.210 * PT_PER_METER
        for idx, lay in enumerate(layouts, start=1):
            page = doc.add_page(pw_pt, ph_pt)
            _draw_scaled_layout_page(page, garment_name, lay, unit, idx, len(layouts))
        return doc.to_bytes(compress=compress), list(doc.warnings)

    # 1:1 true-size ROLL mode: cloth width across page X, cloth length down page Y.
    test_sq = 4.0 * 0.0254 if unit == "IN" else 0.10
    header_m = test_sq + 0.035

    first_page = True
    for lay in layouts:
        if lay.error or not lay.placements:
            # Plain message page so user isn't left with empty output.
            page = doc.add_page(0.297 * PT_PER_METER, 0.210 * PT_PER_METER)
            _draw_scaled_layout_page(page, garment_name, lay, unit, 1, max(1, len(layouts)))
            continue

        page_w = roll_width if (roll_width is not None and roll_width > 0) else (lay.effective_width + 2.0 * margin)
        if page_w < lay.effective_width + 2.0 * margin - 1e-6:
            raise PrintError(
                f"Roll width ({format_cloth_length(page_w, unit)}) is narrower than {lay.fabric_name} "
                f"({format_cloth_length(lay.effective_width, unit)}) plus margins"
            )
        if page_w * PT_PER_METER > MAX_PAGE_PT:
            raise PrintError("Fabric/roll width exceeds PDF 1.4 limit (5.08 m)")

        total_len = lay.used_length
        # Split into vertical segments if longer than MAX_ROLL_SEGMENT (~4.9 m).
        seg_body = MAX_ROLL_SEGMENT - 2.0 * margin - header_m
        n_segs = max(1, int(math.ceil(total_len / seg_body)))
        for seg_i in range(n_segs):
            x_start = seg_i * seg_body
            x_end = min(total_len, (seg_i + 1) * seg_body)
            seg_len = max(0.20, x_end - x_start)
            extra_top = header_m if (seg_i == 0 and first_page) else 0.025
            page_h = seg_len + 2.0 * margin + extra_top
            page = doc.add_page(page_w * PT_PER_METER, page_h * PT_PER_METER)

            m_pt = margin * PT_PER_METER
            pw_pt, ph_pt = page.width_pt, page.height_pt

            # Header + 1:1 test square on first sheet.
            page.draw_text(
                m_pt,
                ph_pt - m_pt - 12.0,
                f"{garment_name} - {lay.fabric_name} (1:1 cutting layout, buy {format_cloth_length(lay.buy_length, unit)})",
                10.5,
                bold=True,
            )
            if seg_i == 0 and first_page:
                sq_pt = test_sq * PT_PER_METER
                draw_test_square(page, m_pt + 2.0, ph_pt - m_pt - 24.0 - sq_pt, unit)
                first_page = False

            # Map bolt (x_bolt along length, y_bolt across width) -> page (X across width, Y down length).
            bolt_x0_pt = m_pt + 0.5 * ((page_w - 2.0 * margin) - lay.effective_width) * PT_PER_METER
            bolt_y_top_pt = ph_pt - (margin + extra_top) * PT_PER_METER
            bolt_y_bot_pt = bolt_y_top_pt - seg_len * PT_PER_METER

            page.save()
            page.set_stroke_color(0.35, 0.35, 0.35)
            page.set_line_width(0.6)
            page.draw_rect(bolt_x0_pt, bolt_y_bot_pt, lay.effective_width * PT_PER_METER, seg_len * PT_PER_METER)
            if lay.folded:
                page.set_stroke_color(0.10, 0.45, 0.42)
                page.set_line_width(1.0)
                page.set_dash((8.0, 3.0, 2.0, 3.0))
                page.draw_line(bolt_x0_pt, bolt_y_bot_pt, bolt_x0_pt, bolt_y_top_pt)
                page.set_dash()
            page.clip_rect(bolt_x0_pt - 2.0, bolt_y_bot_pt - 2.0, lay.effective_width * PT_PER_METER + 4.0, seg_len * PT_PER_METER + 4.0)

            for pl in lay.placements:
                p_lo = pl.cut_polygon[:, 0].min()
                p_hi = pl.cut_polygon[:, 0].max()
                if p_hi < x_start - 0.01 or p_lo > x_end + 0.01:
                    continue

                def map_roll(pts, _pl=pl, _xs=x_start):
                    w = _pl.transform_points(pts)
                    # Rotate -90 deg: (x_bolt, y_bolt) -> (y_bolt, -(x_bolt - x_start))
                    px = bolt_x0_pt + w[..., 1] * PT_PER_METER
                    py = bolt_y_top_pt - (w[..., 0] - _xs) * PT_PER_METER
                    return np.stack([px, py], axis=-1)

                draw_piece_markings(
                    page,
                    pl.markings,
                    map_roll,
                    scale_pt_per_m=PT_PER_METER,
                    rotation=pl.rotation - math.pi / 2.0,
                )
            page.restore()

    return doc.to_bytes(compress=compress), list(doc.warnings)


# --- SVG export (true-size mm, reusing pattern_svg conventions) ---------------


def export_layout_svg(garment_name: str, layouts: list[FabricLayout], *, unit: str = "CM") -> str:
    """Return a true-size millimeter SVG of the fabric cutting layout(s)."""
    if not layouts:
        raise PrintError("No fabric layouts to export")
    ET.register_namespace("", _SVG_NS)

    def fmt(v: float) -> str:
        return format(float(v), ".15g")

    def el(parent, tag, **attrs):
        return ET.SubElement(parent, f"{{{_SVG_NS}}}{tag}", {k.replace("_", "-"): str(v) for k, v in attrs.items()})

    def curves_d(curve_list, tx, ty, rot_angle, closed=False):
        ca, sa = math.cos(rot_angle), math.sin(rot_angle)
        rot = np.array([[ca, -sa], [sa, ca]])
        cmds = []
        for i, c in enumerate(curve_list):
            w = np.asarray(c, dtype=float) @ rot.T + [tx, ty]
            # SVG Y runs downward; flip Y within bolt.
            pts = np.column_stack([w[:, 0] * 1000.0, w[:, 1] * 1000.0])
            if i == 0:
                cmds.append("M" + " ".join(map(fmt, pts[0])))
            cmds.append(("L" if len(pts) == 2 else "C") + " ".join(fmt(v) for v in pts[1:].ravel()))
        if closed:
            cmds.append("Z")
        return " ".join(cmds)

    valid = [l for l in layouts if not l.error and l.effective_width > 0]
    pad_mm = 25.0
    gap_y_mm = 40.0
    max_w_mm = max((max(l.buy_length, l.used_length, 0.3) * 1000.0 for l in valid), default=300.0)
    total_h_mm = sum((l.effective_width * 1000.0 + gap_y_mm) for l in valid) + pad_mm * 2.0

    root = ET.Element(
        f"{{{_SVG_NS}}}svg",
        {
            "version": "1.1",
            "width": fmt(max_w_mm + 2 * pad_mm) + "mm",
            "height": fmt(max(total_h_mm, 100.0)) + "mm",
            "viewBox": f"0 0 {fmt(max_w_mm + 2 * pad_mm)} {fmt(max(total_h_mm, 100.0))}",
        },
    )

    y_cursor_mm = pad_mm + 16.0
    for lay in valid:
        bolt_len_mm = max(lay.buy_length, lay.used_length, 0.1) * 1000.0
        bolt_w_mm = lay.effective_width * 1000.0
        g = el(root, "g", data_fabric=lay.fabric_name)

        # Header text.
        title = (
            f"{garment_name} - {lay.fabric_name}: width {format_cloth_length(lay.fabric_width, unit)}, "
            f"buy {format_cloth_length(lay.buy_length, unit)} (used {lay.share_used * 100:.1f}%)"
        )
        t = el(g, "text", x=fmt(pad_mm), y=fmt(y_cursor_mm - 5.0), font_family="Helvetica, sans-serif", font_size="8", fill="#222")
        t.text = title

        # Bolt rectangle.
        el(
            g,
            "rect",
            x=fmt(pad_mm),
            y=fmt(y_cursor_mm),
            width=fmt(bolt_len_mm),
            height=fmt(bolt_w_mm),
            fill="#f7f7f4",
            stroke="#444",
            stroke_width="0.8",
        )
        if lay.folded:
            el(
                g,
                "line",
                x1=fmt(pad_mm),
                y1=fmt(y_cursor_mm + bolt_w_mm),
                x2=fmt(pad_mm + bolt_len_mm),
                y2=fmt(y_cursor_mm + bolt_w_mm),
                stroke="#1a7068",
                stroke_width="1.2",
                stroke_dasharray="8,3,2,3",
            )

        # Transform bolt (x_m, y_m) -> SVG mm with y=0 at bottom of bolt rect.
        y_base_m = (y_cursor_mm + bolt_w_mm) / 1000.0
        x_base_m = pad_mm / 1000.0

        def map_curves_svg(curve_list, pl: LayoutPlacement, closed=False):
            cmds = []
            for i, c in enumerate(curve_list):
                w = pl.transform_points(c)
                pts = np.column_stack([(w[:, 0] + x_base_m) * 1000.0, (y_base_m - w[:, 1]) * 1000.0])
                if i == 0:
                    cmds.append("M" + " ".join(map(fmt, pts[0])))
                cmds.append(("L" if len(pts) == 2 else "C") + " ".join(fmt(v) for v in pts[1:].ravel()))
            if closed:
                cmds.append("Z")
            return " ".join(cmds)

        for pl in lay.placements:
            pg = el(g, "g", data_pattern_piece="1", data_name=pl.name)
            mk = pl.markings
            el(pg, "path", d=map_curves_svg(mk.cut_curves, pl, True), fill="#ffffff", stroke="#111", stroke_width="0.5")
            if mk.sew_curves:
                el(pg, "path", d=map_curves_svg(mk.sew_curves, pl, True), fill="none", stroke="#3987a8", stroke_width="0.35", stroke_dasharray="4,2")
            for lm in mk.internal_lines:
                el(pg, "path", d=map_curves_svg(lm.curves, pl, lm.closed), fill="none", stroke="#ce4b59" if lm.hole else "#3987a8", stroke_width="0.35")
            if mk.grain_start is not None and mk.grain_end is not None:
                gs = pl.transform_points(np.array([mk.grain_start, mk.grain_end]))
                el(
                    pg,
                    "line",
                    x1=fmt((gs[0, 0] + x_base_m) * 1000.0),
                    y1=fmt((y_base_m - gs[0, 1]) * 1000.0),
                    x2=fmt((gs[1, 0] + x_base_m) * 1000.0),
                    y2=fmt((y_base_m - gs[1, 1]) * 1000.0),
                    stroke="#69915a",
                    stroke_width="0.45",
                )
            center = pl.cut_polygon.mean(axis=0)
            lt = el(
                pg,
                "text",
                x=fmt((center[0] + x_base_m) * 1000.0),
                y=fmt((y_base_m - center[1]) * 1000.0),
                text_anchor="middle",
                font_family="Helvetica, sans-serif",
                font_size="7",
                fill="#111",
            )
            lt.text = f"{pl.name} ({mk.cut_text})"

        y_cursor_mm += bolt_w_mm + gap_y_mm

    return ET.tostring(root, encoding="unicode", xml_declaration=True)
