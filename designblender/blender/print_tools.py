# SPDX-License-Identifier: Apache-2.0
"""True-size pattern PDF and fabric layout tools, panel, and preview."""

import json
import textwrap
import time
from pathlib import Path

import blf
import bpy
import gpu
import numpy as np
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, EnumProperty, FloatProperty, PointerProperty, StringProperty
from bpy.types import Operator, Panel, PropertyGroup, SpaceNodeEditor
from bpy_extras.io_utils import ExportHelper
from gpu_extras.batch import batch_for_shader

from ..core import document, fabric_layout, picking, print_pattern
from ..core.pattern_files import PatternError
from ..core.print_pattern import PrintError
from . import fabric_panels, pattern_editor, state, store

_FABRIC_WIDTHS_PROP = "designblender_fabric_widths"

_PAGE_ITEMS = (
    ("A4", "A4 (210 × 297 mm)", "ISO A4 sheet"),
    ("LETTER", "US Letter (8.5 × 11 in)", "US Letter sheet"),
    ("A3", "A3 (297 × 420 mm)", "ISO A3 sheet"),
    ("A0", "A0 (841 × 1189 mm)", "Large copy-shop A0 sheet"),
    ("ROLL", "Roll Width", "Continuous plotter roll of custom width"),
)

_LAYOUT_PDF_MODES = (
    ("SCALED", "Scaled Overview", "One overview per fabric, plus any note sheets"),
    ("ROLL", "True Size (1:1 roll)", "Full-scale cutting layout on roll width"),
)

_plan_cache = None    # (key, PrintPlan | None, error | None)
_layout_cache = None  # (key, list[FabricLayout] | None, error | None)
_pending = None      # (plan key, layout key)
_summary_scene = None
_changed_at = 0.0
_summary_seconds = {}  # measured seconds for the latest plan and layout
_DEBOUNCE = 0.35
_registered = False
_font_outline_cache: dict[tuple[str, float, bool], tuple[float, list[list[np.ndarray]]]] = {}
_draw_handlers: list = []


@persistent
def _clear_caches(*_):
    global _plan_cache, _layout_cache, _pending, _summary_scene
    if bpy.app.timers.is_registered(_update_summaries):
        bpy.app.timers.unregister(_update_summaries)
    _plan_cache = None
    _layout_cache = None
    _pending = None
    _summary_scene = None


def _invalidate_summaries():
    global _changed_at
    _changed_at = time.monotonic()


@persistent
def _check_summary_root(*_):
    if _summary_scene is None:
        return
    try:
        root = _summary_scene.designblender.garment
        key = _pending[0] if _pending else (_plan_cache or _layout_cache)[0]
        if root is not None and store.is_root(root) and root.session_uid == key[1] and root.name in _summary_scene.objects:
            return
    except (ReferenceError, AttributeError, TypeError):
        pass
    _clear_caches()


# --- Blender font outline fallback for non-WinAnsi scripts --------------------


def blender_text_outlines(text: str, size_pt: float, bold: bool = False):
    """Convert non-WinAnsi text to cubic Bezier contours using Blender's bundled font."""
    key = (text, round(float(size_pt), 2), bool(bold))
    cached = _font_outline_cache.get(key)
    if cached is not None:
        return cached
    if not text or bpy.context is None or bpy.context.scene is None:
        return None

    cu = None
    obj = None
    ev = None
    try:
        cu = bpy.data.curves.new("_db_pdf_text", "FONT")
        cu.body = text
        cu.size = float(size_pt)
        cu.resolution_u = 4
        cu.fill_mode = "NONE"
        obj = bpy.data.objects.new("_db_pdf_text", cu)
        bpy.context.scene.collection.objects.link(obj)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        depsgraph.update()
        ev = obj.evaluated_get(depsgraph)
        c2 = ev.to_curve(depsgraph)
        contours: list[list[np.ndarray]] = []
        min_x = float("inf")
        max_x = float("-inf")
        for spline in c2.splines:
            if spline.type == "BEZIER" and len(spline.bezier_points) >= 2:
                bpts = spline.bezier_points
                n = len(bpts)
                segs: list[np.ndarray] = []
                count = n if spline.use_cyclic_u else n - 1
                for i in range(count):
                    a = bpts[i]
                    b = bpts[(i + 1) % n]
                    p0 = np.array([a.co.x, a.co.y], dtype=float)
                    c1 = np.array([a.handle_right.x, a.handle_right.y], dtype=float)
                    c2_pt = np.array([b.handle_left.x, b.handle_left.y], dtype=float)
                    p3 = np.array([b.co.x, b.co.y], dtype=float)
                    for pt in (p0, c1, c2_pt, p3):
                        if pt[0] < min_x:
                            min_x = float(pt[0])
                        if pt[0] > max_x:
                            max_x = float(pt[0])
                    segs.append(np.array([p0, c1, c2_pt, p3], dtype=float))
                if segs:
                    contours.append(segs)
            elif len(spline.points) >= 2:
                pts = np.array([[p.co.x, p.co.y] for p in spline.points], dtype=float)
                min_x = min(min_x, float(pts[:, 0].min()))
                max_x = max(max_x, float(pts[:, 0].max()))
                count = len(pts) if spline.use_cyclic_u else len(pts) - 1
                segs = [np.array([pts[i], pts[(i + 1) % len(pts)]], dtype=float) for i in range(count)]
                if segs:
                    contours.append(segs)
        if not contours or not np.isfinite(min_x):
            result = (0.0, [])
        else:
            # Shift left edge to x = 0 so alignment is exact.
            shift = np.array([-min_x, 0.0], dtype=float)
            shifted = [[seg + shift for seg in contour] for contour in contours]
            width = max(0.0, max_x - min_x)
            result = (width, shifted)
        _font_outline_cache[key] = result
        return result
    except Exception:
        return None
    finally:
        if ev is not None:
            try:
                ev.to_curve_clear()
            except Exception:
                pass
        if obj is not None:
            try:
                bpy.data.objects.remove(obj, do_unlink=True)
            except Exception:
                pass
        if cu is not None:
            try:
                bpy.data.curves.remove(cu)
            except Exception:
                pass


# --- Per-fabric width storage on garment Empty --------------------------------


def read_fabric_widths(root) -> dict[str, float]:
    """Read per-fabric width overrides (meters) stored as JSON on the garment Empty."""
    if root is None or _FABRIC_WIDTHS_PROP not in root:
        return {}
    try:
        data = json.loads(root[_FABRIC_WIDTHS_PROP])
        if isinstance(data, dict):
            return {str(k): float(v) for k, v in data.items() if isinstance(v, (int, float))}
    except (TypeError, ValueError):
        pass
    return {}


def write_fabric_widths(root, widths: dict[str, float]) -> None:
    if root is None:
        return
    if widths:
        root[_FABRIC_WIDTHS_PROP] = json.dumps(widths, sort_keys=True)
    elif _FABRIC_WIDTHS_PROP in root:
        del root[_FABRIC_WIDTHS_PROP]


def resolved_fabric_widths(context, garment, settings) -> dict[str, float | None]:
    """Return `{fabric_id: width_m_or_None}` combining Empty overrides and scene default."""
    root = state.root(context)
    overrides = read_fabric_widths(root)
    default_w = settings.fabric_width_m if settings.fabric_width_m > 0.0 else None
    result: dict[str, float | None] = {}
    for fab in garment.fabrics:
        if fab.id in overrides:
            val = overrides[fab.id]
            result[fab.id] = val if val > 0.0 else None
        else:
            result[fab.id] = default_w
    return result


# --- Unit-aware property helpers ----------------------------------------------


def _unit_scale(context) -> tuple[str, float]:
    name, meters, _ = state._UNITS[context.scene.designblender.unit]
    return name, meters


def _unit_prop(backing: str, name: str, description: str, *, min_val: float = 0.0, max_val: float = 5000.0):
    def getter(self):
        _, scale = _unit_scale(bpy.context)
        return getattr(self, backing) / scale

    def setter(self, value):
        _, scale = _unit_scale(bpy.context)
        setattr(self, backing, max(0.0, float(value) * scale))
        _invalidate_summaries()
        state.redraw(bpy.context)

    return FloatProperty(
        name=name,
        description=description,
        get=getter,
        set=setter,
        min=min_val,
        soft_max=max_val,
        precision=2,
        step=50,
    )


def _get_active_fabric_width(self):
    context = bpy.context
    garment = state.garment(context)
    _, scale = _unit_scale(context)
    if garment is None:
        return self.fabric_width_m / scale
    active = fabric_panels.active_fabric(context, garment)
    overrides = read_fabric_widths(state.root(context))
    val = overrides.get(active.id, self.fabric_width_m)
    return val / scale


def _set_active_fabric_width(self, value):
    context = bpy.context
    root = state.root(context)
    garment = state.garment(context)
    _, scale = _unit_scale(context)
    meters = max(0.0, float(value) * scale)
    if root is None or garment is None:
        self.fabric_width_m = meters
    elif len(garment.fabrics) <= 1:
        self.fabric_width_m = meters
        overrides = read_fabric_widths(root)
        if garment.fabrics and garment.fabrics[0].id in overrides:
            overrides.pop(garment.fabrics[0].id, None)
            write_fabric_widths(root, overrides)
    else:
        active = fabric_panels.active_fabric(context, garment)
        overrides = read_fabric_widths(root)
        overrides[active.id] = meters
        write_fabric_widths(root, overrides)
    _invalidate_summaries()
    state.redraw(context)


def _mm_prop(backing: str, name: str, description: str, *, max_mm: float = 50.0):
    def getter(self):
        return getattr(self, backing) * 1000.0

    def setter(self, value):
        setattr(self, backing, max(0.0, float(value) / 1000.0))
        _invalidate_summaries()
        if bpy.context is not None:
            state.redraw(bpy.context)

    return FloatProperty(
        name=name,
        description=description,
        get=getter,
        set=setter,
        min=0.0,
        max=max_mm,
        precision=1,
        step=100,
    )


def _on_setting_update(self, context):
    _invalidate_summaries()
    if context is not None:
        state.redraw(context)


class PrintSettings(PropertyGroup):
    """Scene settings for true-size PDF printing and fabric layout."""

    print_sizes: EnumProperty(
        name="Sizes", items=(("CURRENT", "Current Size", "Print the current size"),
                             ("ALL", "All Sizes Nested", "Nest every named size on each piece")),
        default="CURRENT", update=_on_setting_update,
    )
    layout_sizes: EnumProperty(
        name="Sizes", items=(("CURRENT", "Current Size", "Lay out the current size"),
                             ("ALL", "All Sizes Separately", "Make a separate layout for each named size")),
        default="CURRENT", update=_on_setting_update,
    )

    page_size: EnumProperty(
        name="Page Size",
        description="Sheet size for true-size 1:1 pattern export",
        items=_PAGE_ITEMS,
        default="A4",
        update=_on_setting_update,
    )
    roll_width_m: FloatProperty(
        name="Roll Width (m)",
        default=print_pattern.DEFAULT_ROLL_WIDTH,
        min=0.15,
        max=5.0,
        update=_on_setting_update,
    )
    margin_m: FloatProperty(
        name="Margin (m)",
        default=print_pattern.DEFAULT_MARGIN,
        min=0.0,
        max=0.05,
        update=_on_setting_update,
    )
    overlap_m: FloatProperty(
        name="Overlap (m)",
        default=print_pattern.DEFAULT_OVERLAP,
        min=0.0,
        max=0.06,
        update=_on_setting_update,
    )
    seam_letters: BoolProperty(
        name="Seam Letters",
        description="Print matching letters on both sides of each seam",
        default=True,
        update=_on_setting_update,
    )
    on_fold: BoolProperty(
        name="Symmetric Pieces on Fold",
        description="Print symmetric pieces as half patterns marked on the fold",
        default=False,
        update=_on_setting_update,
    )
    selected_only: BoolProperty(
        name="Selected Pieces Only",
        description="Include only the selected pieces",
        default=False,
        update=_on_setting_update,
    )

    # Fabric layout settings.
    fabric_width_m: FloatProperty(
        name="Fabric Width (m)",
        default=fabric_layout.DEFAULT_FABRIC_WIDTH,
        min=0.0,
        max=5.0,
        update=_on_setting_update,
    )
    gap_m: FloatProperty(
        name="Gap (m)",
        default=fabric_layout.DEFAULT_GAP,
        min=0.0,
        max=0.05,
        update=_on_setting_update,
    )
    folded: BoolProperty(
        name="Folded Cloth",
        description="Fold cloth in half lengthwise: cut pairs together and place symmetric pieces on the fold",
        default=False,
        update=_on_setting_update,
    )
    one_way: BoolProperty(
        name="One-Way / Nap",
        description="Keep all pieces facing the same way along the grain (no 180° turns)",
        default=False,
        update=_on_setting_update,
    )
    tilt_tolerance: FloatProperty(
        name="Tilt (°)",
        description="Optional small tilt from grain in degrees",
        default=0.0,
        min=0.0,
        max=fabric_layout.MAX_TILT_DEGREES,
        precision=1,
        step=50,
        update=_on_setting_update,
    )
    show_layout_preview: BoolProperty(
        name="Preview Layout",
        description="Show the fabric layout beside the pattern table without moving pieces",
        default=False,
        update=_on_setting_update,
    )
    layout_pdf_mode: EnumProperty(
        name="Layout PDF",
        description="Export scaled overview pages or a 1:1 full-size roll",
        items=_LAYOUT_PDF_MODES,
        default="SCALED",
        update=_on_setting_update,
    )

    # Display properties in the garment's chosen unit (or mm for margin/overlap/gap).
    roll_width: _unit_prop("roll_width_m", "Roll Width", "Width of the plotter roll in the garment unit", min_val=0.0)
    fabric_width: FloatProperty(
        name="Cloth Width",
        description="Cloth width in the garment unit (0 means no width set)",
        get=_get_active_fabric_width,
        set=_set_active_fabric_width,
        min=0.0,
        soft_max=500.0,
        precision=1,
        step=100,
    )
    margin_mm: _mm_prop("margin_m", "Margin (mm)", "Unprinted border around each sheet in millimeters", max_mm=50.0)
    overlap_mm: _mm_prop("overlap_m", "Overlap (mm)", "Shared overlap strip between taped sheets in millimeters", max_mm=60.0)
    gap_mm: _mm_prop("gap_m", "Gap (mm)", "Minimum gap between cut lines in millimeters", max_mm=50.0)


# --- Cached summary helpers for panel & preview -------------------------------


def _chosen_ids(garment, selected_only: bool):
    if not selected_only:
        return None
    piece_ids = {p.id for p in garment.pieces}
    return state.selection & piece_ids


def _summary_inputs(context):
    garment = state.garment(context)
    root = state.root(context)
    if garment is None or root is None:
        return None
    s = context.scene.designblender_print
    ids = _chosen_ids(garment, s.selected_only)
    unit = context.scene.designblender.unit
    widths = resolved_fabric_widths(context, garment, s)
    common = (context.scene.session_uid, root.session_uid, state.revision(),
              frozenset(ids) if ids is not None else None, unit)
    plan_args = dict(page_size=s.page_size, roll_width=s.roll_width_m, margin=s.margin_m,
                     overlap=s.overlap_m, on_fold=s.on_fold, seam_letters=s.seam_letters,
                     piece_ids=ids, unit=unit, all_sizes=s.print_sizes == "ALL")
    layout_args = dict(fabric_widths=widths, gap=s.gap_m, folded=s.folded, one_way=s.one_way,
                       tilt_tolerance=s.tilt_tolerance, piece_ids=ids, unit=unit, all_sizes=s.layout_sizes == "ALL")
    plan_key = common + (s.page_size, s.roll_width_m, s.margin_m, s.overlap_m, s.on_fold, s.seam_letters, s.print_sizes)
    layout_key = common + (tuple(sorted(widths.items())), s.gap_m, s.folded, s.one_way, s.tilt_tolerance, s.layout_sizes)
    return garment, plan_key, layout_key, plan_args, layout_args


def _request_summaries(context):
    """Drawing only checks keys and schedules work after editing pauses."""
    global _pending, _summary_scene, _changed_at
    inputs = _summary_inputs(context)
    if inputs is None:
        _clear_caches()
        return None
    keys = inputs[1:3]
    if (_plan_cache is not None and _plan_cache[0] == keys[0]
            and _layout_cache is not None and _layout_cache[0] == keys[1]):
        return keys
    if _pending != keys:
        _pending = keys
        _summary_scene = context.scene
        _changed_at = time.monotonic()
    if _registered and not bpy.app.timers.is_registered(_update_summaries):
        bpy.app.timers.register(_update_summaries, first_interval=_DEBOUNCE)
    return keys


def _cached_summary(context, index):
    keys = _request_summaries(context)
    cache = _plan_cache if index == 0 else _layout_cache
    # A stale result is useful only for the same garment in the same scene.
    if keys is None or cache is None or cache[0][:2] != keys[index][:2]:
        return None, None
    return cache[1], cache[2]


def summary_is_stale(context, index):
    keys = _request_summaries(context)
    cache = _plan_cache if index == 0 else _layout_cache
    return keys is not None and (cache is None or cache[0] != keys[index])


def cached_print_plan(context):
    """Return the last page plan immediately; request a fresh one when needed."""
    return _cached_summary(context, 0)


def cached_fabric_layouts(context):
    """Return the last fabric layouts immediately; request fresh ones when needed."""
    return _cached_summary(context, 1)


def _update_summaries():
    global _plan_cache, _layout_cache, _pending, _changed_at
    if not _registered or _pending is None:
        return None
    _check_summary_root()
    if _pending is None:
        return None
    delay = _DEBOUNCE - (time.monotonic() - _changed_at)
    if delay > 0:
        return delay
    with bpy.context.temp_override(scene=_summary_scene):
        inputs = _summary_inputs(bpy.context)
        if inputs is None:
            _clear_caches()
            return None
        garment, plan_key, layout_key, plan_args, layout_args = inputs
        keys = (plan_key, layout_key)
        if keys != _pending:
            _pending = keys
            _changed_at = time.monotonic()
            return _DEBOUNCE
        # One calculation per tick lets Blender draw the completed page summary first.
        for index, (key, cache, compute, args) in enumerate((
                (plan_key, _plan_cache, print_pattern.plan_print, plan_args),
                (layout_key, _layout_cache, fabric_layout.layout_garment, layout_args))):
            if cache is not None and cache[0] == key:
                continue
            start = time.perf_counter()
            try:
                result = (key, compute(garment, **args), None)
            except (PrintError, PatternError, document.DocumentError) as error:
                result = (key, None, str(error))
            _summary_seconds[index] = time.perf_counter() - start
            if index == 0:
                _plan_cache = result
            else:
                _layout_cache = result
            state.redraw(bpy.context)
            return 0.01
    _pending = None
    return None


# --- Operators ----------------------------------------------------------------


class DESIGNBLENDER_OT_export_pdf_pattern(Operator, ExportHelper):
    """Export a true-size 1:1 printable PDF pattern with tiling marks and test square"""

    bl_idname = "designblender.export_pdf_pattern"
    bl_label = "Export PDF Pattern"
    filename_ext = ".pdf"
    filter_glob: StringProperty(default="*.pdf", options={"HIDDEN"})

    selected: BoolProperty(name="Selected Pieces Only", default=False)

    @classmethod
    def poll(cls, context):
        return state.root(context) is not None

    def invoke(self, context, event):
        self.selected = context.scene.designblender_print.selected_only
        self.filepath = bpy.path.clean_name(state.garment(context).name) + ".pdf"
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        root = state.root(context)
        if root is None:
            self.report({"ERROR"}, "Choose a garment to export")
            return {"CANCELLED"}
        garment = store.load(root)
        s = context.scene.designblender_print
        ids = _chosen_ids(garment, self.selected)
        unit = context.scene.designblender.unit
        try:
            pdf_bytes, plan = print_pattern.export_pattern_pdf(
                garment,
                page_size=s.page_size,
                roll_width=s.roll_width_m,
                margin=s.margin_m,
                overlap=s.overlap_m,
                on_fold=s.on_fold,
                seam_letters=s.seam_letters,
                piece_ids=ids,
                unit=unit,
                text_outlines=blender_text_outlines,
                all_sizes=s.print_sizes == "ALL",
            )
            Path(self.filepath).write_bytes(pdf_bytes)
        except (PrintError, PatternError, document.DocumentError, OSError, ValueError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        msg = f"Exported {plan.page_count} page{'s' if plan.page_count != 1 else ''} ({plan.page_size} {plan.orientation})"
        if plan.warnings:
            msg += "; " + "; ".join(plan.warnings)
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class DESIGNBLENDER_OT_export_fabric_layout_pdf(Operator, ExportHelper):
    """Export a scaled fabric overview or 1:1 roll PDF, with layout notes"""

    bl_idname = "designblender.export_fabric_layout_pdf"
    bl_label = "Export Fabric Layout PDF"
    filename_ext = ".pdf"
    filter_glob: StringProperty(default="*.pdf", options={"HIDDEN"})

    mode: EnumProperty(name="Scale", items=_LAYOUT_PDF_MODES, default="SCALED")
    selected: BoolProperty(name="Selected Pieces Only", default=False)

    @classmethod
    def poll(cls, context):
        return state.root(context) is not None

    def invoke(self, context, event):
        s = context.scene.designblender_print
        self.mode = s.layout_pdf_mode
        self.selected = s.selected_only
        self.filepath = bpy.path.clean_name(state.garment(context).name) + "_layout.pdf"
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        root = state.root(context)
        if root is None:
            self.report({"ERROR"}, "Choose a garment to export")
            return {"CANCELLED"}
        garment = store.load(root)
        s = context.scene.designblender_print
        ids = _chosen_ids(garment, self.selected)
        widths = resolved_fabric_widths(context, garment, s)
        unit = context.scene.designblender.unit
        try:
            layouts = fabric_layout.layout_garment(
                garment,
                fabric_widths=widths,
                gap=s.gap_m,
                folded=s.folded,
                one_way=s.one_way,
                tilt_tolerance=s.tilt_tolerance,
                piece_ids=ids,
                unit=unit,
                text_outlines=blender_text_outlines,
                all_sizes=s.layout_sizes == "ALL",
            )
            pdf_bytes, warnings = fabric_layout.export_layout_pdf(
                garment.name,
                layouts,
                mode=self.mode,
                margin=s.margin_m,
                unit=unit,
                text_outlines=blender_text_outlines,
            )
            Path(self.filepath).write_bytes(pdf_bytes)
        except (PrintError, PatternError, document.DocumentError, OSError, ValueError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        notes = [w for l in layouts for w in l.warnings] + warnings
        noun = 'layout' if any(l.size_name for l in layouts) else 'fabric'
        msg = f"Exported fabric layout PDF ({len(layouts)} {noun}{'s' if len(layouts) != 1 else ''})"
        if notes:
            msg += "; " + "; ".join(notes[:3])
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class DESIGNBLENDER_OT_export_fabric_layout_svg(Operator, ExportHelper):
    """Export the fabric cutting layout as a true-size SVG"""

    bl_idname = "designblender.export_fabric_layout_svg"
    bl_label = "Export Fabric Layout SVG"
    filename_ext = ".svg"
    filter_glob: StringProperty(default="*.svg", options={"HIDDEN"})

    selected: BoolProperty(name="Selected Pieces Only", default=False)

    @classmethod
    def poll(cls, context):
        return state.root(context) is not None

    def invoke(self, context, event):
        self.selected = context.scene.designblender_print.selected_only
        self.filepath = bpy.path.clean_name(state.garment(context).name) + "_layout.svg"
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        root = state.root(context)
        if root is None:
            self.report({"ERROR"}, "Choose a garment to export")
            return {"CANCELLED"}
        garment = store.load(root)
        s = context.scene.designblender_print
        ids = _chosen_ids(garment, self.selected)
        widths = resolved_fabric_widths(context, garment, s)
        unit = context.scene.designblender.unit
        try:
            layouts = fabric_layout.layout_garment(
                garment,
                fabric_widths=widths,
                gap=s.gap_m,
                folded=s.folded,
                one_way=s.one_way,
                tilt_tolerance=s.tilt_tolerance,
                piece_ids=ids,
                unit=unit,
                all_sizes=s.layout_sizes == "ALL",
            )
            files = fabric_layout.export_layout_svgs(garment.name, layouts, unit=unit)
            path = Path(self.filepath)
            for suffix, svg_text in files.items():
                stem = path.stem.encode('utf-8')[:240-len(suffix.encode('utf-8'))-4].decode('utf-8', errors='ignore')
                target = path.with_name(stem + suffix + '.svg') if suffix else path
                target.write_text(svg_text, encoding="utf-8", newline="\n")
        except (PrintError, PatternError, document.DocumentError, OSError, ValueError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.report({"INFO"}, "Exported fabric layout SVG")
        return {"FINISHED"}


# --- Pattern Editor non-destructive fabric layout preview ---------------------


def _preview_origin(garment):
    box = picking.garment_bounds(garment)
    if box is None:
        return np.array([0.0, 0.0])
    return np.array([float(box[1][0]) + 0.20, float(box[0][1])], dtype=float)


def _preview_headings(lay, unit, stale=False):
    heading = f"{lay.fabric_name}: {fabric_layout.length_summary(lay, unit)}"
    if lay.size_name:
        heading = f"Size {lay.size_name} - " + heading
    if stale:
        heading = "Out of date - " + heading
    notes = fabric_layout.layout_notes(lay)
    return [line for text in [heading, *notes] for line in textwrap.wrap(text, width=85)]


def _preview_step(lay, unit):
    return lay.effective_width + 0.25 + 0.025*len(_preview_headings(lay, unit))


def preview_bounds(context):
    """Return `(lo, hi)` of the active fabric layout preview in table meters, or None."""
    s = getattr(context.scene, "designblender_print", None)
    if s is None or not s.show_layout_preview:
        return None
    garment = state.garment(context)
    if garment is None:
        return None
    layouts, _ = cached_fabric_layouts(context)
    if not layouts:
        return None
    origin = _preview_origin(garment)
    x0 = float(origin[0])
    y_cursor = float(origin[1])
    max_x = x0
    any_box = False
    for lay in layouts:
        if lay.error or lay.effective_width <= 0:
            max_x = max(max_x, x0 + 0.3)
            y_cursor += _preview_step(lay, context.scene.designblender.unit)
            any_box = True
            continue
        bolt_len = max(lay.buy_length, lay.used_length, 0.1)
        max_x = max(max_x, x0 + bolt_len)
        y_cursor += _preview_step(lay, context.scene.designblender.unit)
        any_box = True
    if not any_box:
        return None
    return np.array([x0, float(origin[1])], dtype=float), np.array([max_x, y_cursor - 0.15], dtype=float)


def _draw_preview_view():
    context = bpy.context
    if not pattern_editor.is_pattern_editor(context):
        return
    s = context.scene.designblender_print
    if not s.show_layout_preview:
        return
    garment = state.garment(context)
    if garment is None:
        return
    layouts, _ = cached_fabric_layouts(context)
    if not layouts:
        return

    origin = _preview_origin(garment)
    line_shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    fill_shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    scale = context.preferences.system.ui_scale
    viewport = gpu.state.viewport_get()[2:]
    units = pattern_editor.UNITS

    def draw_poly(pts, color, width=1.5, closed=False):
        arr = np.asarray(pts, dtype=float)
        if len(arr) < 2:
            return
        if closed:
            arr = np.vstack([arr, arr[0:1]])
        flat = np.zeros((len(arr), 3), dtype=np.float32)
        flat[:, :2] = arr * units
        batch = batch_for_shader(line_shader, "LINE_STRIP", {"pos": flat})
        line_shader.bind()
        line_shader.uniform_float("color", color)
        line_shader.uniform_float("viewportSize", viewport)
        line_shader.uniform_float("lineWidth", width * scale)
        batch.draw(line_shader)

    def draw_rect_fill(x0, y0, w, h, color):
        verts = np.array([
            [x0, y0, 0.0], [x0 + w, y0, 0.0], [x0 + w, y0 + h, 0.0],
            [x0, y0, 0.0], [x0 + w, y0 + h, 0.0], [x0, y0 + h, 0.0],
        ], dtype=np.float32)
        verts[:, :2] *= units
        batch = batch_for_shader(fill_shader, "TRIS", {"pos": verts})
        fill_shader.bind()
        fill_shader.uniform_float("color", color)
        batch.draw(fill_shader)

    gpu.state.blend_set("ALPHA")
    y_cursor = origin[1]
    for lay in layouts:
        if lay.error or lay.effective_width <= 0:
            y_cursor += _preview_step(lay, context.scene.designblender.unit)
            continue
        bolt_len = max(lay.buy_length, lay.used_length, 0.1)
        x0, y0 = origin[0], y_cursor
        draw_rect_fill(x0, y0, bolt_len, lay.effective_width, (0.20, 0.24, 0.28, 0.35))
        draw_poly(
            [[x0, y0], [x0 + bolt_len, y0], [x0 + bolt_len, y0 + lay.effective_width], [x0, y0 + lay.effective_width]],
            (0.65, 0.72, 0.80, 0.9),
            width=1.5,
            closed=True,
        )
        if lay.used_length > 0 and lay.buy_length > lay.used_length + 1e-4:
            draw_poly(
                [[x0 + lay.used_length, y0], [x0 + lay.used_length, y0 + lay.effective_width]],
                (0.55, 0.65, 0.75, 0.6),
                width=1.0,
            )
        if lay.folded:
            draw_poly([[x0, y0], [x0 + bolt_len, y0]], (0.25, 0.85, 0.78, 1.0), width=2.5)

        for pl in lay.placements:
            cut_pts = pl.cut_polygon + np.array([x0, y0])
            draw_poly(cut_pts, (0.95, 0.96, 0.98, 0.95), width=1.6, closed=False)
            if pl.markings.sew_curves:
                sew_pts = pl.transform_points(pl.markings.sew_polygon) + np.array([x0, y0])
                draw_poly(sew_pts, (0.45, 0.72, 0.88, 0.85), width=1.0, closed=False)
            if pl.markings.grain_start is not None and pl.markings.grain_end is not None:
                g_pts = pl.transform_points(np.array([pl.markings.grain_start, pl.markings.grain_end])) + np.array([x0, y0])
                draw_poly(g_pts, (0.55, 0.82, 0.55, 0.75), width=1.0)
        y_cursor += _preview_step(lay, context.scene.designblender.unit)
    gpu.state.blend_set("NONE")


def _draw_preview_labels():
    context = bpy.context
    if not pattern_editor.is_pattern_editor(context):
        return
    s = context.scene.designblender_print
    if not s.show_layout_preview:
        return
    garment = state.garment(context)
    if garment is None:
        return
    layouts, _ = cached_fabric_layouts(context)
    if not layouts:
        return

    unit = context.scene.designblender.unit
    origin = _preview_origin(garment)
    blf.size(0, 12 * context.preferences.system.ui_scale)
    blf.color(0, 0.92, 0.96, 1.0, 0.95)
    blf.enable(0, blf.SHADOW)
    blf.shadow(0, 3, 0.0, 0.0, 0.0, 0.8)

    y_cursor = origin[1]
    stale = summary_is_stale(context, 1)
    _, _, clear_right, _ = pattern_editor._clear_rect(context.area, context.region, 12)
    for lay in layouts:
        x0, y0 = origin[0], y_cursor
        rx, ry = pattern_editor.to_region(context.region, (x0, y0 + lay.effective_width + 0.03))
        available = max(40.0, clear_right - rx)
        headings = []
        for text in _preview_headings(lay, unit, stale):
            while text:
                count = min(len(text), max(1, int(available / (6*context.preferences.system.ui_scale))))
                while count > 1 and blf.dimensions(0, text[:count])[0] > available:
                    count -= 1
                if count < len(text):
                    space = text.rfind(" ", 0, count + 1)
                    if space > 0:
                        count = space
                headings.append(text[:count].rstrip())
                text = text[count:].lstrip()
        for i, line in enumerate(headings):
            blf.position(0, rx, ry + (len(headings)-1-i)*15*context.preferences.system.ui_scale, 0)
            blf.draw(0, line)
        for pl in lay.placements:
            center = pl.cut_polygon.mean(axis=0) + np.array([x0, y0])
            px, py = pattern_editor.to_region(context.region, center)
            blf.position(0, px - blf.dimensions(0, pl.name)[0] / 2.0, py, 0)
            blf.draw(0, pl.name)
        y_cursor += _preview_step(lay, unit)
    blf.disable(0, blf.SHADOW)


# --- Sidebar Panel ------------------------------------------------------------


def _note(layout, text, width, icon):
    """Wrapped text with the icon on its first line only."""
    for index, line in enumerate(textwrap.wrap(text, width=width)):
        layout.label(text=line, icon=icon if index == 0 else "BLANK1")


class DESIGNBLENDER_PT_print(Panel):
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = "Paper Patterns"
    bl_label = "Print & Fabric Layout"

    @classmethod
    def poll(cls, context):
        return pattern_editor.is_pattern_editor(context) and state.garment(context) is not None

    def draw(self, context):
        layout = self.layout
        s = context.scene.designblender_print
        garment = state.garment(context)
        unit_name, _ = _unit_scale(context)
        unit = context.scene.designblender.unit
        wrap_w = max(16, int((context.region.width - 64) / 7))

        # --- True-Size PDF section ---
        pdf_box = layout.box()
        pdf_box.label(text="True-Size PDF (1:1)")
        if len(garment.sizes) > 1:
            pdf_box.prop(s, "print_sizes", text="Sizes")
        pdf_box.prop(s, "page_size", text="Page")
        if s.page_size == "ROLL":
            pdf_box.prop(s, "roll_width", text=f"Roll Width ({unit_name})")
        row = pdf_box.row(align=True)
        row.prop(s, "margin_mm", text="Margin (mm)")
        row.prop(s, "overlap_mm", text="Overlap (mm)")
        pdf_box.prop(s, "seam_letters")
        pdf_box.prop(s, "on_fold")
        pdf_box.prop(s, "selected_only")

        plan, plan_err = cached_print_plan(context)
        if summary_is_stale(context, 0):
            _note(pdf_box, "Out of date - updating after edits pause", wrap_w, "TIME")
        if plan_err:
            _note(pdf_box, plan_err, wrap_w, "INFO")
        elif plan is not None:
            key_text = f"{plan.key_pages} key + " if plan.key_pages else ""
            if plan.is_tiled:
                summary = f"{plan.page_count} sheets ({plan.page_size} {plan.orientation}, {key_text}1 map + {len(plan.tiles)} tiled)"
            elif plan.key_pages:
                summary = f"{plan.page_count} sheets ({plan.page_size} {plan.orientation}, {key_text}1 pattern)"
            else:
                summary = f"1 sheet ({plan.page_size} {plan.orientation})"
            _note(pdf_box, summary, wrap_w, "FILE_TEXT")

        pdf_box.operator(DESIGNBLENDER_OT_export_pdf_pattern.bl_idname, icon="EXPORT")

        # --- Fabric Layout section ---
        lay_box = layout.box()
        lay_box.label(text="Fabric Layout")
        if len(garment.sizes) > 1:
            lay_box.prop(s, "layout_sizes", text="Sizes")
        if len(garment.fabrics) > 1:
            active = fabric_panels.active_fabric(context, garment)
            lay_box.prop(s, "fabric_width", text=f"{active.name} Width ({unit_name})")
        else:
            lay_box.prop(s, "fabric_width", text=f"Cloth Width ({unit_name})")
        row = lay_box.row(align=True)
        row.prop(s, "gap_mm", text="Gap (mm)")
        row.prop(s, "tilt_tolerance", text="Tilt (°)")
        row = lay_box.row(align=True)
        row.prop(s, "folded", toggle=True)
        row.prop(s, "one_way", toggle=True)

        layouts, lay_err = cached_fabric_layouts(context)
        if summary_is_stale(context, 1):
            _note(lay_box, "Out of date - updating after edits pause", wrap_w, "TIME")
        if lay_err:
            _note(lay_box, lay_err, wrap_w, "INFO")
        elif layouts:
            for lay in layouts:
                if lay.size_name:
                    _note(lay_box, f"Size {lay.size_name}", wrap_w, "FILE_TEXT")
                if lay.error:
                    _note(lay_box, fabric_layout.length_summary(lay, unit), wrap_w, "ERROR")
                else:
                    used_str = fabric_layout.format_cloth_length(lay.used_length, unit)
                    prefix = f"{lay.fabric_name}: " if len(layouts) > 1 else ""
                    summary = f"{prefix}{fabric_layout.length_summary(lay, unit)} (used {used_str}, {lay.share_used * 100:.0f}%)"
                    _note(lay_box, summary, wrap_w, "MOD_CLOTH")
                    if lay.open_buy_length is not None:
                        length = fabric_layout.format_cloth_length(lay.open_buy_length, unit)
                        _note(lay_box, f"Open cloth can fit in {length} using simple rows.", wrap_w, "INFO")
                for note in fabric_layout.layout_notes(lay):
                    _note(lay_box, note, wrap_w, "INFO")

        lay_box.prop(s, "show_layout_preview", toggle=True, icon="HIDE_OFF" if s.show_layout_preview else "HIDE_ON")
        lay_box.prop(s, "layout_pdf_mode", text="PDF")
        row = lay_box.row(align=True)
        row.operator(DESIGNBLENDER_OT_export_fabric_layout_pdf.bl_idname, text="Export PDF", icon="EXPORT")
        row.operator(DESIGNBLENDER_OT_export_fabric_layout_svg.bl_idname, text="Export SVG", icon="EXPORT")


# --- Menu hooks (alongside DXF and SVG export) --------------------------------


def _print_menu_items(self, context):
    self.layout.separator()
    self.layout.operator(DESIGNBLENDER_OT_export_pdf_pattern.bl_idname)
    self.layout.operator(DESIGNBLENDER_OT_export_fabric_layout_pdf.bl_idname)
    self.layout.operator(DESIGNBLENDER_OT_export_fabric_layout_svg.bl_idname)


_CLASSES = (
    PrintSettings,
    DESIGNBLENDER_OT_export_pdf_pattern,
    DESIGNBLENDER_OT_export_fabric_layout_pdf,
    DESIGNBLENDER_OT_export_fabric_layout_svg,
    DESIGNBLENDER_PT_print,
)
_HANDLERS = (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre)


def register():
    global _registered
    _registered = True
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.designblender_print = PointerProperty(type=PrintSettings)
    bpy.types.DESIGNBLENDER_MT_pattern_files.append(_print_menu_items)
    bpy.types.TOPBAR_MT_file_export.append(_print_menu_items)
    for h in _HANDLERS:
        h.append(_clear_caches)
    bpy.app.handlers.depsgraph_update_post.append(_check_summary_root)
    _draw_handlers.append(SpaceNodeEditor.draw_handler_add(_draw_preview_view, (), "WINDOW", "POST_VIEW"))
    _draw_handlers.append(SpaceNodeEditor.draw_handler_add(_draw_preview_labels, (), "WINDOW", "POST_PIXEL"))


def unregister():
    global _registered
    _registered = False
    _clear_caches()
    _font_outline_cache.clear()
    while _draw_handlers:
        SpaceNodeEditor.draw_handler_remove(_draw_handlers.pop(), "WINDOW")
    for h in _HANDLERS:
        h.remove(_clear_caches)
    bpy.app.handlers.depsgraph_update_post.remove(_check_summary_root)
    bpy.types.TOPBAR_MT_file_export.remove(_print_menu_items)
    bpy.types.DESIGNBLENDER_MT_pattern_files.remove(_print_menu_items)
    del bpy.types.Scene.designblender_print
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
