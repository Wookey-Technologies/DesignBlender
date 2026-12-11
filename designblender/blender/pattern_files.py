# SPDX-License-Identifier: Apache-2.0
"""Import and export flat garment patterns."""

from pathlib import Path

import bpy
from bpy.props import BoolProperty, FloatProperty, StringProperty
from bpy.types import Menu, Operator
from bpy_extras.io_utils import ExportHelper, ImportHelper

from ..core import document, pattern_dxf, pattern_svg, starters
from ..core.pattern_files import MAX_TEXT, PatternError, append_pieces
from . import pattern_editor, state, store


def _decode(data):
    """DXF text. Older files use a Windows code page for names."""
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", "replace")


def import_file(context, filepath, codec, unit=.001, pixel_size=.0254 / 96):
    """Read and validate everything before changing the current garment."""
    try:
        with open(filepath, "rb") as stream:
            data = stream.read(MAX_TEXT + 1)
        if len(data) > MAX_TEXT:
            raise PatternError("The pattern file exceeds 8 MB")
        text = _decode(data) if codec is pattern_dxf else data.decode("utf-8-sig")
    except (OSError, UnicodeError) as error:
        raise PatternError(f"Could not read pattern: {error}") from error
    result = codec.loads(text, **({"unit": unit} if codec is pattern_dxf else {"pixel_size": pixel_size}))
    root = state.root(context)
    garment = store.load(root) if root else document.new_garment(Path(filepath).stem[:256] or "Pattern")
    if result.garment is not None:
        if root:
            ids, _ = starters.merge_garment(garment, result.garment)
            pieces = [garment.piece(i) for i in ids]
        else:
            garment = result.garment
            pieces = garment.pieces
    else:
        pieces = append_pieces(garment, result.pieces)
    document.validate(garment)
    if root:
        store.save(root, garment)
    else:
        root = store.create(context, garment)
        context.scene.designblender.garment = root
    state.selection.clear()
    state.selection.update(p.id for p in pieces)
    state.redraw(context)
    return result.message()


def export_file(context, filepath, codec, selected=False, all_sizes=False):
    """Write pattern text. Nothing is written if the garment can't be exported."""
    root = state.root(context)
    if root is None:
        raise PatternError("Choose a garment to export")
    garment = store.load(root)
    ids = state.selection if selected else None
    text = codec.dumps(garment, ids, all_sizes=all_sizes)
    try:
        Path(filepath).write_text(text, encoding="utf-8", newline="\n")
    except OSError as error:
        raise PatternError(f"Could not write pattern: {error}") from error


class _Import:
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        try:
            message = import_file(context, self.filepath, self.codec,
                                  getattr(self, "unit", .001), getattr(self, "pixel_size", .0254 / 96))
        except (PatternError, document.DocumentError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.report({"INFO"}, message)
        return {"FINISHED"}


class DESIGNBLENDER_OT_import_dxf_pattern(_Import, Operator, ImportHelper):
    """Add pieces from a DXF pattern file to the current garment"""

    bl_idname = "designblender.import_dxf_pattern"
    bl_label = "Import DXF Pattern"
    filename_ext = ".dxf"
    filter_glob: StringProperty(default="*.dxf", options={"HIDDEN"})
    codec = pattern_dxf
    unit: FloatProperty(name="Fallback Unit (m)", description="Meters per drawing unit when the file has no units",
                        default=.001, min=.000000001, max=1000, precision=6)


class DESIGNBLENDER_OT_import_svg_pattern(_Import, Operator, ImportHelper):
    """Add pieces from an SVG pattern file to the current garment"""

    bl_idname = "designblender.import_svg_pattern"
    bl_label = "Import SVG Pattern"
    filename_ext = ".svg"
    filter_glob: StringProperty(default="*.svg", options={"HIDDEN"})
    codec = pattern_svg
    pixel_size: FloatProperty(name="Pixel Size (m)", description="Meters per pixel; default is 1/96 inch",
                              default=.0254 / 96, min=.000000001, max=1, precision=8)


class _Export:
    @classmethod
    def poll(cls, context):
        return state.root(context) is not None

    def invoke(self, context, event):
        self.filepath = bpy.path.clean_name(state.garment(context).name) + self.filename_ext
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        try:
            export_file(context, self.filepath, self.codec, self.selected, self.all_sizes)
        except (PatternError, document.DocumentError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        if state.garment(context).trims:
            self.report({"WARNING"}, "Pattern files leave out piping and binding; save the garment to keep them")
        names = [item.name for piece in state.garment(context).pieces for item in piece.hardware]
        if names:
            self.report({'WARNING'}, 'Pattern files leave out hardware: '+', '.join(names))
        self.report({"INFO"}, "Exported pattern")
        return {"FINISHED"}


class DESIGNBLENDER_OT_export_dxf_pattern(_Export, Operator, ExportHelper):
    """Export flat patterns; seams, fabrics, 3D placement, mirror pairs and symmetry are lost"""

    bl_idname = "designblender.export_dxf_pattern"
    bl_label = "Export DXF Pattern"
    filename_ext = ".dxf"
    filter_glob: StringProperty(default="*.dxf", options={"HIDDEN"})
    selected: BoolProperty(name="Selected Pieces Only", default=False)
    all_sizes: BoolProperty(name="All Sizes", default=False)
    codec = pattern_dxf


class DESIGNBLENDER_OT_export_svg_pattern(_Export, Operator, ExportHelper):
    """Export flat patterns; seams, fabrics, 3D placement, mirror pairs and symmetry are lost"""

    bl_idname = "designblender.export_svg_pattern"
    bl_label = "Export SVG Pattern"
    filename_ext = ".svg"
    filter_glob: StringProperty(default="*.svg", options={"HIDDEN"})
    selected: BoolProperty(name="Selected Pieces Only", default=False)
    all_sizes: BoolProperty(name="All Sizes", default=False)
    codec = pattern_svg


class DESIGNBLENDER_MT_pattern_files(Menu):
    bl_label = "Pattern Files"

    def draw(self, context):
        for cls in _IMPORTS + _EXPORTS:
            self.layout.operator(cls.bl_idname)


def _pattern_header(self, context):
    if pattern_editor.is_pattern_editor(context):
        self.layout.menu(DESIGNBLENDER_MT_pattern_files.__name__)


_IMPORTS = (DESIGNBLENDER_OT_import_dxf_pattern, DESIGNBLENDER_OT_import_svg_pattern)
_EXPORTS = (DESIGNBLENDER_OT_export_dxf_pattern, DESIGNBLENDER_OT_export_svg_pattern)
_CLASSES = _IMPORTS + _EXPORTS + (DESIGNBLENDER_MT_pattern_files,)


def _import_menu(self, context):
    for cls in _IMPORTS:
        self.layout.operator(cls.bl_idname)


def _export_menu(self, context):
    for cls in _EXPORTS:
        self.layout.operator(cls.bl_idname)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.NODE_HT_header.append(_pattern_header)
    bpy.types.TOPBAR_MT_file_import.append(_import_menu)
    bpy.types.TOPBAR_MT_file_export.append(_export_menu)


def unregister():
    bpy.types.NODE_HT_header.remove(_pattern_header)
    bpy.types.TOPBAR_MT_file_export.remove(_export_menu)
    bpy.types.TOPBAR_MT_file_import.remove(_import_menu)
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
