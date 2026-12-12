# SPDX-License-Identifier: Apache-2.0
"""What the user is working on: the current garment, selection and preview.

Only the choice of garment is saved in the .blend file. Selection is kept in
memory and is not part of undo.
"""

import bpy
from bpy.props import EnumProperty, PointerProperty
from bpy.types import Object, PropertyGroup

from ..core import cloth_scale
from ..core.document import piece_edges
from . import store

selection: set[str] = set()  # IDs of pieces, points, edges, lines, notches, seams and attachments
hover = None  # picking.Hit under the pointer, or None
overlay = None  # pattern_editor.Drawing that a running tool shows on top

_preview = None  # garment shown while a tool is dragging
preview_print = None  # piece ID if only its print is changing
_loaded = None  # (JSON text, garment) last read from a root object
_owner = None  # session_uid of the garment the selection belongs to
_revision = 0


def root(context):
    """The current garment's root object, or None."""
    obj = context.scene.designblender.garment
    if store.is_root(obj) and context.scene.objects.get(obj.name) == obj:
        return obj
    return None


def garment(context):
    """The garment to show: a tool's preview, or the saved document.

    The result is shared, so treat it as read-only. Use store.load() for a
    copy to edit. Returns None if there is no garment.
    """
    global _loaded, _revision
    if _preview is not None:
        return _preview
    obj = root(context)
    if obj is None:
        return None
    text = obj[store.PROPERTY]
    if _loaded is None or _loaded[0] != text:
        _loaded = text, store.load(obj)
        _revision += 1
        selection.intersection_update(_ids(_loaded[1]))
    return _loaded[1]


def revision():
    """A number that changes whenever garment() may return something else."""
    return _revision


def set_preview(value, *, print_piece=None):
    """Show an unsaved garment, or the saved one again if None.

    Call this again after changing the preview, so that views redraw it.
    """
    global _preview, _revision, preview_print
    _preview = value
    preview_print = print_piece
    _revision += 1


def set_overlay(drawing):
    global overlay
    overlay = drawing


def garment_changed(*_):
    """Forget the selection of another garment, whose pieces have the same IDs."""
    global _owner
    obj = root(bpy.context)
    uid = obj.session_uid if obj is not None else None
    if uid != _owner:
        _owner = uid
        selection.clear()


def format_length(context, meters):
    """A length in the chosen unit, such as "12.5 cm"."""
    name, size, digits = length_unit(context)
    return f"{meters / size:.{digits}f} {name}"


def length_unit(context):
    """Display name, meters per unit, and precision for garment measurements."""
    return _UNITS[context.scene.designblender.unit]


def length_label(context, name):
    return f"{name} ({length_unit(context)[0]})"


def format_gap(meters):
    """Seam gaps always match the millimeter sewing and export reports."""
    return f"{cloth_scale.mm(meters)} mm"


def parse_length(context, text):
    """Meters from typed text, or None. A bare number is in the chosen unit."""
    if text.strip() in {'', '+', '-'}:
        return None
    name, _, _ = _UNITS[context.scene.designblender.unit]
    system = "IMPERIAL" if name == "in" else "METRIC"
    try:
        return bpy.utils.units.to_value(system, "LENGTH", text, str_ref_unit=name)
    except ValueError:
        return None


def _ids(garment):
    result = {seam.id for seam in garment.seams}
    result |= {attachment.id for attachment in garment.attachments}
    result |= {stitch.id for stitch in garment.stitches}
    result |= {trim.id for trim in garment.trims}
    for piece in garment.pieces:
        result |= {piece.id, *piece.points}
        result |= {edge.id for edge in piece_edges(piece)}
        result |= {g.id for g in piece.graphics}
        result |= {x.id for x in piece.buttons + piece.buttonholes + piece.hardware}
        result |= {line.id for line in piece.lines} | {notch.id for notch in piece.notches}
    return result


_UNITS = {  # name, meters, decimals
    "MM": ("mm", 0.001, 0),
    "CM": ("cm", 0.01, 1),
    "IN": ("in", 0.0254, 2),
}


def redraw(context):
    """Redraw every view that shows the garment."""
    for window in context.window_manager.windows:
        for area in window.screen.areas:
            if area.type in {"NODE_EDITOR", "VIEW_3D"}:
                area.tag_redraw()


def checks_changed(self, context):
    from . import check_tools, seam_view
    check_tools.invalidate()
    seam_view.invalidate_run(self.id_data if isinstance(self.id_data, Object) else None)


class SceneSettings(PropertyGroup):
    garment: PointerProperty(
        name="Garment",
        description="The garment being edited",
        type=Object,
        poll=lambda self, obj: store.is_root(obj),
        update=lambda self, context: garment_changed(),
    )
    body: PointerProperty(
        name="Body",
        description="The avatar or form the garment is draped on",
        type=Object,
        poll=lambda self, obj: obj.type == "MESH" and (self.garment is None or obj.parent != self.garment),
        update=checks_changed,
    )
    unit: EnumProperty(
        name="Unit",
        description="Unit for lengths on the pattern",
        items=(("MM", "Millimeters", ""), ("CM", "Centimeters", ""), ("IN", "Inches", "")),
        default="CM",
    )


def register():
    bpy.utils.register_class(SceneSettings)
    bpy.types.Scene.designblender = PointerProperty(type=SceneSettings)


def unregister():
    global _loaded
    set_preview(None)
    set_overlay(None)
    _loaded = None
    selection.clear()
    del bpy.types.Scene.designblender
    bpy.utils.unregister_class(SceneSettings)
