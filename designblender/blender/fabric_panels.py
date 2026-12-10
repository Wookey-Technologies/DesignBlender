# SPDX-License-Identifier: Apache-2.0
"""Piece and Fabric panels in the Pattern Editor sidebar."""

import bpy
import numpy as np
from bpy.app.handlers import persistent
from bpy.props import EnumProperty, FloatProperty, FloatVectorProperty, PointerProperty, StringProperty
from bpy.types import Menu, Operator, Panel, PropertyGroup

from ..core import editing, fabrics
from . import pattern_editor, state, store

_BEND_SCALE = 1e6  # N m -> uN m
_THICKNESS_SCALE = 1e3  # m -> mm

_STATE_ITEMS = (
    ("active", "Active", "Simulated cloth"),
    ("frozen", "Frozen", "Held fixed during simulation"),
    ("off", "Off", "Excluded from meshing and simulation"),
)

_piece_fabric_items_cache = []
_active_fabric = None  # (root.session_uid, fabric_id)
_field_edit = None  # (key, orig_value, orig_text, stamp)


# --- Helpers ------------------------------------------------------------------


def _selected_pieces(garment):
    if garment is None:
        return []
    return [p for p in garment.pieces if p.id in state.selection]


def active_fabric(context, garment):
    """The fabric shown in the Fabric panel, falling back to the garment's default."""
    root = state.root(context)
    if _active_fabric is not None and root is not None and _active_fabric[0] == root.session_uid:
        for fab in garment.fabrics:
            if fab.id == _active_fabric[1]:
                return fab
    return fabrics.find_fabric(garment, garment.default_fabric)


def _set_active_fabric(context, fabric_id):
    global _active_fabric
    root = state.root(context)
    _active_fabric = None if (root is None or fabric_id is None) else (root.session_uid, fabric_id)


def _report_error(message):
    try:
        bpy.ops.designblender._fabric_report("EXEC_DEFAULT", message=message)
    except RuntimeError:
        pass


@persistent
def _forget_field_edit(*_):
    global _field_edit
    _field_edit = None


def _norm(value):
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        return float(np.float32(value))
    return tuple(float(np.float32(c)) for c in value)


def _edit_field(context, key, current, value, already_matches, mutate):
    """Apply a panel field edit with exact Esc restoration and single-step slider undo."""
    global _field_edit
    root = state.root(context)
    if root is None:
        return
    stamp = (root.session_uid, root[store.PROPERTY])
    full_key = (root.session_uid, *key)
    norm_value = _norm(value)
    norm_current = _norm(current)
    if _field_edit is not None and (_field_edit[0] != full_key or _field_edit[3] != stamp):
        _forget_field_edit()
    if _field_edit is not None and norm_value == _field_edit[1]:
        root[store.PROPERTY] = _field_edit[2]
        _forget_field_edit()
        state.garment(context)
        state.redraw(context)
        return
    garment = store.load(root)
    if _field_edit is None and already_matches(garment):
        return
    orig_text = root[store.PROPERTY] if _field_edit is None else _field_edit[2]
    orig_value = norm_current if _field_edit is None else _field_edit[1]
    try:
        mutate(garment)
    except editing.EditError as error:
        _report_error(str(error))
        return
    store.save(root, garment)
    _field_edit = (full_key, orig_value, orig_text, (root.session_uid, root[store.PROPERTY]))
    state.garment(context)
    state.redraw(context)


# --- Garment property callbacks -----------------------------------------------


def _get_garment_pd(self):
    garment = state.garment(bpy.context)
    return garment.particle_distance if garment is not None else 0.01


def _set_garment_pd(self, value):
    context = bpy.context
    garment = state.garment(context)
    if garment is None:
        return
    current = garment.particle_distance
    _edit_field(
        context,
        ("garment", "particle_distance"),
        current,
        value,
        lambda g: _norm(g.particle_distance) == _norm(value),
        lambda g: fabrics.set_garment_particle_distance(g, value),
    )


# --- Piece property callbacks -------------------------------------------------


def _get_piece_name(self):
    pieces = _selected_pieces(state.garment(bpy.context))
    return pieces[0].name if len(pieces) == 1 else ""


def _set_piece_name(self, value):
    context = bpy.context
    pieces = _selected_pieces(state.garment(context))
    if len(pieces) != 1:
        return
    pid = pieces[0].id
    _edit_field(
        context,
        ("piece", pid, "name"),
        pieces[0].name,
        value,
        lambda g: g.piece(pid).name == value,
        lambda g: fabrics.set_piece(g, [pid], name=value),
    )


def _piece_fabric_items(self, context):
    garment = state.garment(context) if context else None
    if garment is None:
        _piece_fabric_items_cache[:] = [("DEFAULT", "Default", "", 0)]
        return _piece_fabric_items_cache
    default = fabrics.find_fabric(garment, garment.default_fabric)
    items = [("DEFAULT", f"Default ({default.name})", "Use the garment's default fabric", 0)]
    items += [(fab.id, fab.name, "", i) for i, fab in enumerate(garment.fabrics, 1)]
    _piece_fabric_items_cache[:] = items
    return _piece_fabric_items_cache


def _get_piece_fabric(self):
    context = bpy.context
    _piece_fabric_items(self, context)
    pieces = _selected_pieces(state.garment(context))
    if not pieces or pieces[0].fabric is None:
        return 0
    for item in _piece_fabric_items_cache:
        if item[0] == pieces[0].fabric:
            return item[3]
    return 0


def _set_piece_fabric(self, value):
    context = bpy.context
    _piece_fabric_items(self, context)
    pieces = _selected_pieces(state.garment(context))
    if not pieces:
        return
    chosen = next((item[0] for item in _piece_fabric_items_cache if item[3] == value), "DEFAULT")
    target = None if chosen == "DEFAULT" else chosen
    ids = tuple(p.id for p in pieces)
    current = pieces[0].fabric or "DEFAULT"
    _edit_field(
        context,
        ("piece", ids, "fabric"),
        current,
        chosen,
        lambda g: all(g.piece(pid).fabric == target for pid in ids),
        lambda g: fabrics.set_piece(g, ids, fabric=target),
    )


def _get_piece_grain(self):
    pieces = _selected_pieces(state.garment(bpy.context))
    return pieces[0].grain if pieces else 0.0


def _set_piece_grain(self, value):
    context = bpy.context
    pieces = _selected_pieces(state.garment(context))
    if not pieces:
        return
    ids = tuple(p.id for p in pieces)
    _edit_field(
        context,
        ("piece", ids, "grain"),
        pieces[0].grain,
        value,
        lambda g: all(_norm(g.piece(pid).grain) == _norm(value) for pid in ids),
        lambda g: fabrics.set_piece(g, ids, grain=value),
    )


def _get_piece_pd(self):
    garment = state.garment(bpy.context)
    pieces = _selected_pieces(garment)
    if not pieces:
        return garment.particle_distance if garment is not None else 0.01
    return pieces[0].particle_distance if pieces[0].particle_distance is not None else garment.particle_distance


def _set_piece_pd(self, value):
    context = bpy.context
    garment = state.garment(context)
    pieces = _selected_pieces(garment)
    if not pieces:
        return
    ids = tuple(p.id for p in pieces)
    current = pieces[0].particle_distance if pieces[0].particle_distance is not None else garment.particle_distance

    def matches(g):
        return all(_norm(g.piece(pid).particle_distance if g.piece(pid).particle_distance is not None
                         else g.particle_distance) == _norm(value) for pid in ids)

    _edit_field(
        context,
        ("piece", ids, "particle_distance"),
        current,
        value,
        matches,
        lambda g: fabrics.set_piece(g, ids, particle_distance=value),
    )


def _get_piece_state(self):
    pieces = _selected_pieces(state.garment(bpy.context))
    if not pieces:
        return 0
    return next((i for i, item in enumerate(_STATE_ITEMS) if item[0] == pieces[0].state), 0)


def _set_piece_state(self, value):
    context = bpy.context
    pieces = _selected_pieces(state.garment(context))
    if not pieces:
        return
    chosen = _STATE_ITEMS[value][0]
    ids = tuple(p.id for p in pieces)
    _edit_field(
        context,
        ("piece", ids, "state"),
        pieces[0].state,
        chosen,
        lambda g: all(g.piece(pid).state == chosen for pid in ids),
        lambda g: fabrics.set_piece(g, ids, state=chosen),
    )


# --- Fabric property callbacks ------------------------------------------------


def _get_fabric_name(self):
    garment = state.garment(bpy.context)
    return active_fabric(bpy.context, garment).name if garment is not None else ""


def _set_fabric_name(self, value):
    context = bpy.context
    garment = state.garment(context)
    if garment is None:
        return
    fab = active_fabric(context, garment)
    fid = fab.id
    _edit_field(
        context,
        ("fabric", fid, "name"),
        fab.name,
        value,
        lambda g: fabrics.find_fabric(g, fid).name == value,
        lambda g: fabrics.set_fabric(g, fid, name=value),
    )


def _get_fabric_color(self):
    garment = state.garment(bpy.context)
    return active_fabric(bpy.context, garment).color if garment is not None else (0.8, 0.8, 0.8)


def _set_fabric_color(self, value):
    context = bpy.context
    garment = state.garment(context)
    if garment is None:
        return
    fab = active_fabric(context, garment)
    fid = fab.id
    rgb = tuple(float(c) for c in value)
    _edit_field(
        context,
        ("fabric", fid, "color"),
        fab.color,
        rgb,
        lambda g: _norm(fabrics.find_fabric(g, fid).color) == _norm(rgb),
        lambda g: fabrics.set_fabric(g, fid, color=rgb),
    )


def _fabric_float_callbacks(field, scale=1.0):
    def getter(self):
        garment = state.garment(bpy.context)
        if garment is None:
            return 0.0
        return getattr(active_fabric(bpy.context, garment), field) * scale

    def setter(self, value):
        context = bpy.context
        garment = state.garment(context)
        if garment is None:
            return
        fab = active_fabric(context, garment)
        fid = fab.id
        current = getattr(fab, field) * scale
        _edit_field(
            context,
            ("fabric", fid, field),
            current,
            value,
            lambda g: _norm(getattr(fabrics.find_fabric(g, fid), field) * scale) == _norm(value),
            lambda g: fabrics.set_fabric(g, fid, **{field: float(value) / scale}),
        )

    return getter, setter


_get_density, _set_density = _fabric_float_callbacks("density")
_get_stretch_warp, _set_stretch_warp = _fabric_float_callbacks("stretch_warp")
_get_stretch_weft, _set_stretch_weft = _fabric_float_callbacks("stretch_weft")
_get_shear, _set_shear = _fabric_float_callbacks("shear")
_get_bend_warp, _set_bend_warp = _fabric_float_callbacks("bend_warp", _BEND_SCALE)
_get_bend_weft, _set_bend_weft = _fabric_float_callbacks("bend_weft", _BEND_SCALE)
_get_friction, _set_friction = _fabric_float_callbacks("friction")
_get_thickness, _set_thickness = _fabric_float_callbacks("thickness", _THICKNESS_SCALE)


class FabricSettings(PropertyGroup):
    garment_particle_distance: FloatProperty(
        name="Particle Distance",
        description="Default mesh spacing for pieces in this garment",
        subtype="DISTANCE",
        unit="LENGTH",
        min=1e-4,
        soft_min=0.002,
        soft_max=0.05,
        step=0.1,
        precision=4,
        get=_get_garment_pd,
        set=_set_garment_pd,
    )
    piece_name: StringProperty(
        name="Name",
        description="Name of the selected piece",
        get=_get_piece_name,
        set=_set_piece_name,
    )
    piece_fabric: EnumProperty(
        name="Fabric",
        description="Fabric assigned to the selected pieces",
        items=_piece_fabric_items,
        get=_get_piece_fabric,
        set=_set_piece_fabric,
    )
    piece_grain: FloatProperty(
        name="Grain",
        description="Warp direction, counterclockwise from up on the piece",
        subtype="ANGLE",
        unit="ROTATION",
        step=100,
        precision=1,
        get=_get_piece_grain,
        set=_set_piece_grain,
    )
    piece_particle_distance: FloatProperty(
        name="Particle Distance",
        description="Mesh spacing for the selected pieces",
        subtype="DISTANCE",
        unit="LENGTH",
        min=1e-4,
        soft_min=0.002,
        soft_max=0.05,
        step=0.1,
        precision=4,
        get=_get_piece_pd,
        set=_set_piece_pd,
    )
    piece_state: EnumProperty(
        name="State",
        description="Whether the selected pieces simulate, stay frozen, or are turned off",
        items=_STATE_ITEMS,
        get=_get_piece_state,
        set=_set_piece_state,
    )
    fabric_name: StringProperty(
        name="Name",
        description="Name of the chosen fabric",
        get=_get_fabric_name,
        set=_set_fabric_name,
    )
    fabric_color: FloatVectorProperty(
        name="Color",
        description="Display color of the chosen fabric (linear RGB)",
        subtype="COLOR",
        size=3,
        min=0.0,
        max=1.0,
        get=_get_fabric_color,
        set=_set_fabric_color,
    )
    fabric_density: FloatProperty(
        name="Density (kg/m²)",
        description="Mass per unit area in kilograms per square meter",
        min=1e-4,
        soft_min=0.02,
        soft_max=1.5,
        step=1,
        precision=3,
        get=_get_density,
        set=_set_density,
    )
    fabric_stretch_warp: FloatProperty(
        name="Warp Stretch (N/m)",
        description="Stretch stiffness along the warp (grain) direction in N/m",
        min=1e-2,
        soft_min=100.0,
        soft_max=10000.0,
        step=5000,
        precision=0,
        get=_get_stretch_warp,
        set=_set_stretch_warp,
    )
    fabric_stretch_weft: FloatProperty(
        name="Weft Stretch (N/m)",
        description="Stretch stiffness across the grain (weft) in N/m",
        min=1e-2,
        soft_min=100.0,
        soft_max=10000.0,
        step=5000,
        precision=0,
        get=_get_stretch_weft,
        set=_set_stretch_weft,
    )
    fabric_shear: FloatProperty(
        name="Shear (N/m)",
        description="In-plane shear stiffness in N/m",
        min=1e-3,
        soft_min=1.0,
        soft_max=2500.0,
        step=100,
        precision=1,
        get=_get_shear,
        set=_set_shear,
    )
    fabric_bend_warp: FloatProperty(
        name="Warp Bend (µN·m)",
        description="Bending stiffness along the warp in micronewton-meters (1e-6 N m)",
        min=0.0,
        soft_min=0.0,
        soft_max=200.0,
        step=50,
        precision=1,
        get=_get_bend_warp,
        set=_set_bend_warp,
    )
    fabric_bend_weft: FloatProperty(
        name="Weft Bend (µN·m)",
        description="Bending stiffness across the warp in micronewton-meters (1e-6 N m)",
        min=0.0,
        soft_min=0.0,
        soft_max=200.0,
        step=50,
        precision=1,
        get=_get_bend_weft,
        set=_set_bend_weft,
    )
    fabric_friction: FloatProperty(
        name="Friction",
        description="Surface friction coefficient",
        min=0.0,
        soft_min=0.0,
        soft_max=1.0,
        step=1,
        precision=2,
        get=_get_friction,
        set=_set_friction,
    )
    fabric_thickness: FloatProperty(
        name="Thickness (mm)",
        description="Cloth thickness in millimeters",
        min=1e-3,
        soft_min=0.1,
        soft_max=3.0,
        step=5,
        precision=2,
        get=_get_thickness,
        set=_set_thickness,
    )


# --- Operators and menus ------------------------------------------------------


class DESIGNBLENDER_OT_fabric_report(Operator):
    """Report a fabric or piece property error without raising a traceback"""

    bl_idname = "designblender._fabric_report"
    bl_label = "Fabric Report"
    bl_options = {"INTERNAL"}

    message: StringProperty()

    def execute(self, context):
        self.report({"WARNING"}, self.message)
        return {"CANCELLED"}


class DESIGNBLENDER_OT_select_fabric(Operator):
    """Choose a fabric in the Fabric panel to view and edit it"""

    bl_idname = "designblender.select_fabric"
    bl_label = "Select Fabric"
    bl_options = {"INTERNAL"}

    fabric_id: StringProperty()

    @classmethod
    def poll(cls, context):
        return state.garment(context) is not None

    def execute(self, context):
        _set_active_fabric(context, self.fabric_id)
        _forget_field_edit()
        state.redraw(context)
        return {"CANCELLED"}


class _GarmentCommand:
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return state.root(context) is not None

    def execute(self, context):
        root = state.root(context)
        garment = store.load(root)
        try:
            self.change(context, garment)
        except editing.EditError as error:
            self.report({"WARNING"}, str(error))
            return {"CANCELLED"}
        _forget_field_edit()
        store.save(root, garment)
        state.garment(context)
        state.redraw(context)
        return {"FINISHED"}


class DESIGNBLENDER_OT_add_fabric(_GarmentCommand, Operator):
    """Add a new fabric from a preset"""

    bl_idname = "designblender.add_fabric"
    bl_label = "Add Fabric"

    preset: StringProperty(default="Cotton Poplin")

    def change(self, context, garment):
        fab = fabrics.add_fabric(garment, self.preset)
        _set_active_fabric(context, fab.id)


class DESIGNBLENDER_OT_duplicate_fabric(_GarmentCommand, Operator):
    """Duplicate the chosen fabric"""

    bl_idname = "designblender.duplicate_fabric"
    bl_label = "Duplicate Fabric"

    def change(self, context, garment):
        fab = active_fabric(context, garment)
        copy_fab = fabrics.duplicate_fabric(garment, fab.id)
        _set_active_fabric(context, copy_fab.id)


class DESIGNBLENDER_OT_apply_fabric_preset(_GarmentCommand, Operator):
    """Apply a preset's values and color to the chosen fabric"""

    bl_idname = "designblender.apply_fabric_preset"
    bl_label = "Apply Fabric Preset"

    preset: StringProperty(default="Cotton Poplin")

    def change(self, context, garment):
        fab = active_fabric(context, garment)
        fabrics.apply_preset(garment, fab.id, self.preset)


class DESIGNBLENDER_OT_delete_fabric(_GarmentCommand, Operator):
    """Delete the chosen fabric; pieces using it return to the default fabric"""

    bl_idname = "designblender.delete_fabric"
    bl_label = "Delete Fabric"

    @classmethod
    def poll(cls, context):
        garment = state.garment(context)
        if garment is None:
            return False
        if active_fabric(context, garment).id == garment.default_fabric:
            cls.poll_message_set("Cannot delete the default fabric")
            return False
        return True

    def change(self, context, garment):
        fab = active_fabric(context, garment)
        fabrics.delete_fabric(garment, fab.id)
        _set_active_fabric(context, garment.default_fabric)


class DESIGNBLENDER_OT_make_default_fabric(_GarmentCommand, Operator):
    """Make the chosen fabric the garment's default fabric"""

    bl_idname = "designblender.make_default_fabric"
    bl_label = "Make Default Fabric"

    @classmethod
    def poll(cls, context):
        garment = state.garment(context)
        if garment is None:
            return False
        if active_fabric(context, garment).id == garment.default_fabric:
            cls.poll_message_set("Already the default fabric")
            return False
        return True

    def change(self, context, garment):
        fab = active_fabric(context, garment)
        fabrics.set_default_fabric(garment, fab.id)


class DESIGNBLENDER_OT_reset_piece_particle_distance(_GarmentCommand, Operator):
    """Return the selected pieces to the garment's default particle distance"""

    bl_idname = "designblender.reset_piece_particle_distance"
    bl_label = "Use Garment Default"

    @classmethod
    def poll(cls, context):
        pieces = _selected_pieces(state.garment(context))
        return any(p.particle_distance is not None for p in pieces)

    def change(self, context, garment):
        ids = [p.id for p in _selected_pieces(garment)]
        if not ids:
            raise editing.EditError("Select a piece first")
        fabrics.set_piece(garment, ids, particle_distance=None)


class DESIGNBLENDER_MT_add_fabric_preset(Menu):
    bl_idname = "DESIGNBLENDER_MT_add_fabric_preset"
    bl_label = "Add Fabric from Preset"

    def draw(self, context):
        layout = self.layout
        for name in fabrics.PRESETS:
            op = layout.operator(DESIGNBLENDER_OT_add_fabric.bl_idname, text=name)
            op.preset = name


class DESIGNBLENDER_MT_apply_fabric_preset(Menu):
    bl_idname = "DESIGNBLENDER_MT_apply_fabric_preset"
    bl_label = "Apply Preset"

    def draw(self, context):
        layout = self.layout
        for name in fabrics.PRESETS:
            op = layout.operator(DESIGNBLENDER_OT_apply_fabric_preset.bl_idname, text=name)
            op.preset = name


# --- Panels -------------------------------------------------------------------


class DESIGNBLENDER_PT_piece(Panel):
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = "Pattern"
    bl_label = "Piece"

    @classmethod
    def poll(cls, context):
        garment = state.garment(context) if pattern_editor.is_pattern_editor(context) else None
        return garment is not None and bool(_selected_pieces(garment))

    def draw(self, context):
        layout = self.layout
        settings = context.scene.designblender_fabric
        garment = state.garment(context)
        pieces = _selected_pieces(garment)

        if len(pieces) == 1:
            layout.prop(settings, "piece_name", text="Name")
        else:
            layout.label(text=f"{len(pieces)} pieces selected")

        layout.prop(settings, "piece_fabric", text="Fabric")
        layout.prop(settings, "piece_grain", text="Grain")

        row = layout.row(align=True)
        row.prop(settings, "piece_particle_distance", text="Particle Distance")
        sub = row.row(align=True)
        sub.enabled = any(p.particle_distance is not None for p in pieces)
        sub.operator(DESIGNBLENDER_OT_reset_piece_particle_distance.bl_idname, text="", icon="LOOP_BACK")
        default_text = state.format_length(context, garment.particle_distance)
        if all(p.particle_distance is None for p in pieces):
            layout.label(text=f"Using default ({default_text})")
        else:
            layout.label(text=f"Default: {default_text}")

        row = layout.row(align=True)
        row.prop(settings, "piece_state", expand=True)


class DESIGNBLENDER_PT_fabric(Panel):
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = "Pattern"
    bl_label = "Fabric"

    @classmethod
    def poll(cls, context):
        return pattern_editor.is_pattern_editor(context) and state.garment(context) is not None

    def draw(self, context):
        layout = self.layout
        settings = context.scene.designblender_fabric
        garment = state.garment(context)

        dominant, mixed = fabrics.simulated_fabric(garment)
        if mixed:
            warn = layout.box()
            col = warn.column(align=True)
            col.label(text=f"Simulated as {dominant.name}", icon="ERROR")
            col.label(text="Mixed fabrics are not supported yet")

        active = active_fabric(context, garment)
        box = layout.box()
        col = box.column(align=True)
        for fab in garment.fabrics:
            is_default = fab.id == garment.default_fabric
            label = f"{fab.name} (Default)" if is_default and fab.name.lower() != "default" else fab.name
            op = col.operator(
                DESIGNBLENDER_OT_select_fabric.bl_idname,
                text=label,
                icon="SOLO_ON" if is_default else "BLANK1",
                depress=fab.id == active.id,
            )
            op.fabric_id = fab.id

        row = layout.row(align=True)
        row.menu(DESIGNBLENDER_MT_add_fabric_preset.bl_idname, text="Add Preset", icon="ADD")
        row.operator(DESIGNBLENDER_OT_duplicate_fabric.bl_idname, text="", icon="DUPLICATE")
        row.operator(DESIGNBLENDER_OT_delete_fabric.bl_idname, text="", icon="TRASH")

        row = layout.row(align=True)
        row.menu(DESIGNBLENDER_MT_apply_fabric_preset.bl_idname, text="Apply Preset", icon="PRESET")
        row.operator(DESIGNBLENDER_OT_make_default_fabric.bl_idname, text="Make Default", icon="SOLO_ON")

        layout.prop(settings, "fabric_name", text="Name")
        layout.prop(settings, "fabric_color", text="Color")

        col = layout.column(align=True)
        col.prop(settings, "fabric_density")
        col.prop(settings, "fabric_stretch_warp")
        col.prop(settings, "fabric_stretch_weft")
        col.prop(settings, "fabric_shear")
        col.prop(settings, "fabric_bend_warp")
        col.prop(settings, "fabric_bend_weft")
        col.prop(settings, "fabric_friction")
        col.prop(settings, "fabric_thickness")


# --- Registration -------------------------------------------------------------


_CLASSES = (
    FabricSettings,
    DESIGNBLENDER_OT_fabric_report,
    DESIGNBLENDER_OT_select_fabric,
    DESIGNBLENDER_OT_add_fabric,
    DESIGNBLENDER_OT_duplicate_fabric,
    DESIGNBLENDER_OT_apply_fabric_preset,
    DESIGNBLENDER_OT_delete_fabric,
    DESIGNBLENDER_OT_make_default_fabric,
    DESIGNBLENDER_OT_reset_piece_particle_distance,
    DESIGNBLENDER_MT_add_fabric_preset,
    DESIGNBLENDER_MT_apply_fabric_preset,
    DESIGNBLENDER_PT_piece,
    DESIGNBLENDER_PT_fabric,
)
_HANDLERS = (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.designblender_fabric = PointerProperty(type=FabricSettings)
    for handlers in _HANDLERS:
        handlers.append(_forget_field_edit)


def unregister():
    global _active_fabric
    _active_fabric = None
    _forget_field_edit()
    for handlers in _HANDLERS:
        handlers.remove(_forget_field_edit)
    del bpy.types.Scene.designblender_fabric
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
