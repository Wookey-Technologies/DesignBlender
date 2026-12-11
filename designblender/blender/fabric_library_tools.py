# SPDX-License-Identifier: Apache-2.0
"""Fabric Library popover: choose a fabric by picture, and keep your own."""

import re
from pathlib import Path

import bpy
import bpy.utils.previews
from bpy.props import BoolProperty, EnumProperty, PointerProperty, StringProperty
from bpy.types import Operator, Panel, PropertyGroup

from ..core.fabric_presets import GROUPS
from . import fabric_library, fabric_panels, pattern_editor, state

PICTURES = Path(__file__).parent / "fabric_pictures"
_ALL, _SAVED = "ALL", "SAVED"
_GROUP_ITEMS = [(_ALL, "All Fabrics", "", 0)] + [
    (name, name, "", i) for i, name in enumerate(GROUPS, 1)
] + [(_SAVED, "My Fabrics", "Fabrics you saved", len(GROUPS) + 1)]
_icons = None
_listed = (None, [], {})  # what was listed, enum items, {item key: (built-in name, saved path)}
_chosen = ""  # item key; kept while a search hides it


def picture_file(name):
    """The file name of a built-in fabric's picture."""
    return re.sub(r"\W+", "_", name.lower()) + ".jpg"


def _icon(path):
    key = str(path)
    if key not in _icons:
        if not path.is_file():
            return 0
        try:
            _icons.load(key, key, "IMAGE")
        except RuntimeError:
            return 0
    return _icons[key].icon_id


def _items(self=None, context=None):
    """Fabrics matching the group and search. Rebuilt only when either changes."""
    global _listed
    settings = bpy.context.window_manager.designblender_fabric_library
    words = tuple(settings.search.casefold().split())
    key = settings.group, words, fabric_library.version()
    if _listed[0] == key:
        return _listed[1]
    found, details = [], {}

    def add(item, name, group, description, picture, *detail):
        if settings.group in (_ALL, group[0]) and all(
                word in f"{name} {group[1]}".casefold() for word in words):
            found.append((item, name, description, _icon(picture) if picture else 0, len(found)))
            details[item] = detail

    for group, names in GROUPS.items():
        for name in names:
            add("preset:" + name, name, (group, group), group, PICTURES / picture_file(name), name, None)
    for name, path in fabric_library.saved():
        add("saved:" + path.stem, name, (_SAVED, "My Fabrics"), "My Fabrics",
            fabric_library.picture(path), None, path)
    _listed = key, found, details
    return found


def _index(_self=None):
    """The chosen fabric's place in the list, or the first match of a search."""
    return next((item[4] for item in _items() if item[0] == _chosen), 0)


def _choose(_self, index):
    global _chosen
    items = _items()
    if index < len(items):
        _chosen = items[index][0]


def chosen():
    """(name, built-in name or None, saved path or None), or None when nothing matches."""
    items = _items()
    if not items:
        return None
    item = items[_index()]
    return item[1], *_listed[2][item[0]]


class FabricLibrarySettings(PropertyGroup):
    group: EnumProperty(name="Group", description="Kind of fabric to show", items=_GROUP_ITEMS)
    search: StringProperty(name="Search", description="Show fabrics whose name or group has these words",
                           options={"TEXTEDIT_UPDATE"})
    choice: EnumProperty(name="Fabric", description="Click to see all pictures",
                         items=_items, get=_index, set=_choose)


def _redraw(context):
    state.redraw(context)


class DESIGNBLENDER_OT_save_fabric(Operator):
    bl_idname = "designblender.save_fabric"
    bl_label = "Save to My Fabrics"
    bl_description = "Save the chosen fabric with its color, images and material, to use in any file"
    bl_options = {"REGISTER"}

    name: StringProperty(name="Name", description="Name in My Fabrics")
    replace: BoolProperty(name="Replace Saved Fabric", options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return state.garment(context) is not None

    def invoke(self, context, event):
        self.name = fabric_panels.active_fabric(context, state.garment(context)).name
        return context.window_manager.invoke_props_dialog(self, confirm_text="Save")

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "name")
        try:
            exists = fabric_library.path_for(self.name).exists()
        except fabric_library.FabricFileError:
            exists = False
        if exists:
            layout.label(text="You already saved a fabric with this name.", icon="ERROR")
            layout.prop(self, "replace")

    def execute(self, context):
        garment = state.garment(context)
        fabric = fabric_panels.active_fabric(context, garment)
        context.window.cursor_set("WAIT")  # the picture takes a few seconds
        try:
            path, warnings = fabric_library.save(
                state.root(context), garment, fabric, self.name, self.replace)
        except FileExistsError as error:
            self.report({"ERROR"}, f"{error}. Turn on Replace Saved Fabric, or use another name")
            return {"CANCELLED"}
        except fabric_library.FabricFileError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        finally:
            context.window.cursor_set("DEFAULT")
        _show(context, path)
        message = f"Saved '{self.name.strip()}' to My Fabrics"
        self.report({"WARNING"} if warnings else {"INFO"},
                    "; ".join([message, *warnings]))
        return {"FINISHED"}


def _show(context, path):
    global _chosen
    settings = context.window_manager.designblender_fabric_library
    settings.group, settings.search = _SAVED, ""
    _chosen = "saved:" + path.stem
    _redraw(context)


class _SavedCommand:
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        pick = chosen()
        if pick is None or pick[2] is None:
            cls.poll_message_set("Choose one of My Fabrics first")
            return False
        return True


class DESIGNBLENDER_OT_rename_saved_fabric(_SavedCommand, Operator):
    bl_idname = "designblender.rename_saved_fabric"
    bl_label = "Rename Saved Fabric"
    bl_description = "Rename this fabric in My Fabrics. Garments keep their own fabric names"

    name: StringProperty(name="Name")
    target: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def invoke(self, context, event):
        name, _, path = chosen()
        self.name, self.target = name, str(path)
        return context.window_manager.invoke_props_dialog(self, confirm_text="Rename")

    def execute(self, context):
        try:
            path = fabric_library.rename(self.target or chosen()[2], self.name)
        except fabric_library.FabricFileError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        _show(context, path)
        return {"FINISHED"}


class DESIGNBLENDER_OT_delete_saved_fabric(_SavedCommand, Operator):
    bl_idname = "designblender.delete_saved_fabric"
    bl_label = "Delete Saved Fabric"
    bl_description = "Delete this fabric from My Fabrics. Garments that use it keep it"

    target: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def invoke(self, context, event):
        name, _, path = chosen()
        self.target = str(path)
        return context.window_manager.invoke_confirm(
            self, event, message=f"Delete '{name}' from My Fabrics? This cannot be undone.",
            confirm_text="Delete")

    def execute(self, context):
        try:
            fabric_library.delete(self.target or chosen()[2])
        except fabric_library.FabricFileError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        _redraw(context)
        return {"FINISHED"}


class DESIGNBLENDER_PT_fabric_library(Panel):
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "WINDOW"
    bl_options = {"INSTANCED"}  # shown only from the Fabric panel's button
    bl_label = "Fabric Library"
    bl_description = "Choose a fabric by its picture, or save your own"
    bl_ui_units_x = 13

    @classmethod
    def poll(cls, context):
        return pattern_editor.is_pattern_editor(context) and state.garment(context) is not None

    def draw(self, context):
        layout = self.layout
        settings = context.window_manager.designblender_fabric_library
        col = layout.column(align=True)
        col.prop(settings, "search", text="", icon="VIEWZOOM")
        col.prop(settings, "group", text="")
        pick = chosen()
        if pick is None:
            empty = settings.group == _SAVED and not settings.search
            layout.label(text="Nothing saved yet" if empty else "No fabric matches", icon="INFO")
        else:
            name, preset, path = pick
            layout.template_icon_view(settings, "choice", show_labels=True, scale=8, scale_popup=5)
            row = layout.row(align=True)
            row.label(text=name)
            if path:
                row.operator("designblender.rename_saved_fabric", text="", icon="GREASEPENCIL")
                row.operator("designblender.delete_saved_fabric", text="", icon="TRASH")
            row = layout.row(align=True)
            for command, text, icon in (("add_fabric", "Add", "ADD"),
                                        ("apply_fabric_preset", "Replace", "FILE_REFRESH")):
                op = row.operator("designblender." + command, text=text, icon=icon)
                op.preset, op.saved = preset or "", str(path or "")
        active = fabric_panels.active_fabric(context, state.garment(context))
        layout.operator("designblender.save_fabric", text=f"Save '{active.name}'", icon="FILE_TICK")


_CLASSES = (
    FabricLibrarySettings,
    DESIGNBLENDER_OT_save_fabric,
    DESIGNBLENDER_OT_rename_saved_fabric,
    DESIGNBLENDER_OT_delete_saved_fabric,
    DESIGNBLENDER_PT_fabric_library,
)


def register():
    global _icons
    _icons = bpy.utils.previews.new()
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.designblender_fabric_library = PointerProperty(type=FabricLibrarySettings)


def unregister():
    global _listed, _icons
    del bpy.types.WindowManager.designblender_fabric_library
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
    bpy.utils.previews.remove(_icons)
    _icons, _listed = None, (None, [], {})
