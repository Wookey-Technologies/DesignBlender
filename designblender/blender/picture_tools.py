# SPDX-License-Identifier: Apache-2.0
"""Adding, sizing and straightening reference pictures in the Pattern Editor."""

import math

import bpy
import numpy as np
from bpy.props import EnumProperty, StringProperty
from bpy.types import Operator, Panel, UIList, WorkSpaceTool

from ..core import document, drafting
from ..core import pictures as core
from . import edit_tools, pattern_editor, pictures, state, store
from .pattern_tool import PatternTool

_FRAME = (1.0, 0.55, 0.1, 1.0)
_LOCKED = (0.6, 0.6, 0.6, 1.0)
_MARK = (1.0, 0.85, 0.2, 1.0)

# Only until its real size is set. Large, so there is room to zoom in on it.
_NEW_SIZE = 1.0


def _problem(context):
    """Why the chosen picture can't be changed, or None."""
    item = pictures.active(state.root(context))
    if item is None:
        return "Add a picture first"
    if not pictures.loaded(item):
        return "The picture's image is missing"
    if not item.visible:
        return "Show the picture first"
    if item.locked:
        return "Unlock the picture first"
    return None


class _ChangesPicture:
    """Mix into an operator that changes the chosen picture."""

    @classmethod
    def poll(cls, context):
        if not pattern_editor.is_pattern_editor(context):
            return False
        problem = _problem(context)
        if problem:
            cls.poll_message_set(problem)
        return problem is None


class DESIGNBLENDER_OT_add_picture(Operator):
    """Show a scan, photo or sketch behind the pattern, to draw over"""

    bl_idname = "designblender.add_picture"
    bl_label = "Add Picture"
    bl_options = {"REGISTER", "UNDO"}

    filepath: StringProperty(subtype="FILE_PATH")
    filter_glob: StringProperty(
        default="*.png;*.jpg;*.jpeg;*.tif;*.tiff;*.tga;*.exr;*.bmp;*.webp", options={"HIDDEN"})

    @classmethod
    def poll(cls, context):
        return pattern_editor.is_pattern_editor(context)

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        known = set(bpy.data.images)
        try:
            image = bpy.data.images.load(self.filepath, check_existing=True)
        except RuntimeError as error:
            self.report({"WARNING"}, str(error))
            return {"CANCELLED"}
        if not all(image.size):
            if image not in known:
                bpy.data.images.remove(image)
            self.report({"WARNING"}, "Blender can't read this picture. Save it as PNG or JPEG")
            return {"CANCELLED"}
        if image not in known and bpy.data.is_saved and context.preferences.filepaths.use_relative_paths:
            try:
                image.filepath = bpy.path.relpath(image.filepath)
            except ValueError:
                pass  # on another drive
        root = state.root(context)
        if root is None:
            root = context.scene.designblender.garment = store.create(context, document.new_garment("Garment"))
        item = root.designblender_pictures.add()
        root.designblender_active_picture = len(root.designblender_pictures) - 1
        item.image, item.name = image, image.name
        region = next(r for r in context.area.regions if r.type == "WINDOW")
        item.position = pattern_editor.to_table(region, region.width / 2.0, region.height / 2.0)
        item.width = _NEW_SIZE * min(1.0, image.size[0] / image.size[1])
        _frame(context, item)
        state.redraw(context)
        return {"FINISHED"}


def _frame(context, item):
    outline = core.outline(pictures.placement(item))
    pattern_editor.frame(context, [(outline.min(axis=0), outline.max(axis=0))])


class DESIGNBLENDER_OT_remove_picture(Operator):
    """Remove the chosen picture from the garment"""

    bl_idname = "designblender.remove_picture"
    bl_label = "Remove Picture"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        item = pictures.active(state.root(context))
        if item is not None and item.locked:
            cls.poll_message_set("Unlock the picture first")
        return pattern_editor.is_pattern_editor(context) and item is not None and not item.locked

    def execute(self, context):
        root = state.root(context)
        index = root.designblender_active_picture
        root.designblender_pictures.remove(index)
        root.designblender_active_picture = max(0, min(index, len(root.designblender_pictures) - 1))
        state.redraw(context)
        return {"FINISHED"}


# --- Marking places on a picture ----------------------------------------------


class _MarkTool(_ChangesPicture, PatternTool):
    """Click `count` places on the picture, adjust them, then press Enter."""

    count = 2
    closed = False

    def begin(self, context):
        self.marks, self.held, self.zoomed_at = [], None, None

    def modal(self, context, event):
        over_panel = any(r.type != "WINDOW" and r.x <= event.mouse_x < r.x + r.width
                         and r.y <= event.mouse_y < r.y + r.height for r in context.area.regions)
        if event.type in {"WHEELUPMOUSE", "WHEELDOWNMOUSE"} and not self._waiting_for_canvas and not over_panel:
            return self._guard(context, self.zoom, event)
        if self.navigating(event) and not event.type.startswith("TIMER"):
            self.zoomed_at = None  # the view moves under the pointer
        return super().modal(context, event)

    def zoom(self, context, event):
        """Zoom on the pointer, whatever the user's setting, to get close to a mark quickly."""
        self._read(context, event)
        # Panning goes by whole pixels. Keep the first place, so that errors don't add up.
        mouse = event.mouse_x, event.mouse_y
        if self.zoomed_at is None or self.zoomed_at[0] != mouse:
            self.zoomed_at = mouse, self.pointer
        with context.temp_override(region=self._region):
            (bpy.ops.view2d.zoom_in if event.type == "WHEELUPMOUSE" else bpy.ops.view2d.zoom_out)()
            self._read(context, event)
            x, y = (self.zoomed_at[1] - self.pointer) / pattern_editor.pixel_size(self._region)
            bpy.ops.view2d.pan(deltax=round(x), deltay=round(y))
        self._read(context, event)

    def label(self, context, drawing, where, text):
        """Add a label above a place, or at the edge of the view if that is out of sight."""
        scale, region = context.preferences.system.ui_scale, self._region
        x, y = pattern_editor.to_region(region, where)
        x = min(max(x, 160.0 * scale), region.width - 160.0 * scale)
        y = min(max(y + 24.0 * scale, 40.0 * scale), region.height - 60.0 * scale)
        drawing.labels.append((pattern_editor.to_table(region, x, y), text))

    def press(self, context):
        if len(self.marks) < self.count:
            self.marks.append(self.pointer)
            self.held = len(self.marks) - 1
        else:
            self.held = int(np.argmin([math.dist(mark, self.pointer) for mark in self.marks]))
            self.marks[self.held] = self.pointer

    def move(self, context):
        if self.held is not None:
            self.marks[self.held] = self.pointer

    def release(self, context):
        self.held = None

    def back(self, context):
        if not self.marks:
            return self.cancelled(context)
        self.marks.pop()
        self.held = None
        return None

    def confirm(self, context):
        if len(self.marks) < self.count:
            self.report({"WARNING"}, f"Mark {self.count} places first")
            return None
        root = state.root(context)
        item = pictures.active(root)
        try:
            pictures.place(item, self.change(context, pictures.placement(item)))
        except core.PictureError as error:
            self.report({"WARNING"}, str(error))
            return None
        self.after(context, item)
        return self.finish(context)

    def change(self, context, placement):
        """Return the picture's new Placement. May raise PictureError."""
        raise NotImplementedError

    def after(self, context, item):
        """The change was saved."""

    def describe(self, context, drawing):
        """Add labels once every mark is placed."""

    def preview(self, context):
        drawing = pattern_editor.Drawing()
        pixel = self.reach / 10.0
        for mark in self.marks:
            # An open middle, so the place itself stays visible.
            for step in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                drawing.lines.append((mark + np.outer([4.0, 16.0], step) * pixel, 1.5, _MARK))
        complete = len(self.marks) == self.count
        if self.held is None and not complete:
            self.label(context, drawing, self.pointer, f"{self.hint} ({len(self.marks) + 1} of {self.count})")
        try:
            around = core.rectangle(self.marks) if self.closed and complete else np.array(self.marks)
        except core.PictureError:
            around = np.array(self.marks)
        if self.closed and complete:
            around = np.concatenate((around, around[:1]))
        if len(around) > 1:
            drawing.lines.append((around, 1.0, _MARK))
        if complete:
            self.describe(context, drawing)
        return drawing


class DESIGNBLENDER_OT_size_picture(_MarkTool, Operator):
    """Mark two places and type the real distance between them"""

    bl_idname = "designblender.size_picture"
    bl_label = "Set Real Size"
    bl_options = {"UNDO"}

    hint = "Click one end of a length you know"
    status = ("Click: the two ends    Click again: move the nearer mark    Wheel: zoom in    "
              "Type: real distance    Enter: resize    Backspace: take back    Esc: cancel")

    def change(self, context, placement):
        length = self.typed_length(context)
        if length is None:
            raise core.PictureError("Type the real distance between the marks")
        return core.sized(placement, *self.marks, length)

    def after(self, context, item):
        _frame(context, item)

    def describe(self, context, drawing):
        now = state.format_length(context, math.dist(*self.marks))
        unit = now.split()[-1]
        text = f"{self.typed}   Enter: resize" if self.typed else f"Now {now}. Type the real length in {unit}"
        self.label(context, drawing, np.mean(self.marks, axis=0), text)


class DESIGNBLENDER_OT_straighten_picture(_MarkTool, Operator):
    """Turn the picture so that a line you mark is level or upright"""

    bl_idname = "designblender.straighten_picture"
    bl_label = "Straighten"
    bl_options = {"UNDO"}

    hint = "Click one end of a straight line"
    status = ("Click: the two ends    Click again: move the nearer mark    Wheel: zoom in    "
              "X: level    Y: upright    Enter: turn    Backspace: take back    Esc: cancel")

    def begin(self, context):
        super().begin(context)
        self.axis = None

    def key(self, context, event):
        if event.type in {"X", "Y"}:
            self.axis = "XY".index(event.type)

    def change(self, context, placement):
        return core.straightened(placement, *self.marks, self.axis)

    def describe(self, context, drawing):
        try:
            angle, axis = core.slant(*self.marks, self.axis)
        except core.PictureError:
            return
        text = f"{abs(math.degrees(angle)):.1f}° from {('level', 'upright')[axis]}   Enter: turn"
        self.label(context, drawing, np.mean(self.marks, axis=0), text)


class DESIGNBLENDER_OT_flatten_picture(_MarkTool, Operator):
    """Correct a photo taken at an angle. Mark the corners of a flat rectangle and type its size"""

    bl_idname = "designblender.flatten_picture"
    bl_label = "Correct Perspective"
    bl_options = {"UNDO"}

    count = 4
    closed = True
    typed_extra = "x"
    hint = "Click a corner of a rectangle you know"
    status = ("Click: the four corners    Click again: move the nearest mark    Wheel: zoom in    "
              "Type: width x height    Enter: correct    Backspace: take back    Esc: cancel")

    def sides(self, context):
        width, _, height = self.typed.partition("x")
        return [state.parse_length(context, text) for text in (width, height)]

    def change(self, context, placement):
        width, height = self.sides(context)
        if width is None or height is None:
            raise core.PictureError("Type the rectangle's real width x height, such as 21x29.7")
        return core.flattened(placement, self.marks, width, height)

    def after(self, context, item):
        _frame(context, item)

    def describe(self, context, drawing):
        try:
            corners = core.rectangle(self.marks)
        except core.PictureError as error:
            self.label(context, drawing, np.mean(self.marks, axis=0), str(error))
            return
        width, _, height = self.typed.partition("x")
        drawing.labels.append(((corners[0] + corners[1]) / 2.0, width or "width"))
        drawing.labels.append(((corners[1] + corners[2]) / 2.0, height or "height"))
        # Says it all when zoomed in on one corner, away from the sides' own labels.
        self.label(context, drawing, np.mean(corners, axis=0),
                   f"{self.typed}   Enter: correct" if width and height else "Type the real width x height")


# --- Moving by hand -----------------------------------------------------------


def _handle(context, region, corners):
    """Where the turning handle is, above the middle of the top side."""
    top = (corners[2] + corners[3]) / 2.0
    arm = top - corners.mean(axis=0)
    length = 2.5 * pattern_editor.snap_distance(context, region)
    return top, top + arm / np.hypot(*arm) * length


def handles(context):
    """The frame of the chosen picture while the Pictures tool is in use."""
    drawing = pattern_editor.Drawing()
    root = state.root(context)
    tool = context.workspace.tools.from_space_node()
    if tool is None or tool.idname != PicturesTool.bl_idname:
        return drawing
    shown = dict(pictures.visible(root)).get(root.designblender_active_picture)
    if shown is None:
        return drawing
    corners = core.box(shown)
    locked = pictures.active(root).locked
    drawing.lines.append((np.concatenate((corners, corners[:1])), 1.5, _LOCKED if locked else _FRAME))
    if not locked:
        top, handle = _handle(context, context.region, corners)
        drawing.lines.append((np.array([top, handle]), 1.5, _FRAME))
        drawing.points += [(corners, 9.0, _FRAME), (np.array([handle]), 10.0, _FRAME)]
    return drawing


class DESIGNBLENDER_OT_edit_picture(PatternTool, Operator):
    """Move, turn or resize a reference picture"""

    bl_idname = "designblender.edit_picture"
    bl_label = "Move Picture"
    bl_options = {"UNDO"}

    mode: EnumProperty(items=(("DRAG", "Drag", ""), ("MOVE", "Move", ""), ("ROTATE", "Rotate", ""),
                              ("SCALE", "Scale", "")))

    status = ("Drag: move    Corners: resize    Round handle: turn    X, Y: one axis    "
              "Type: distance, degrees or factor    Shift: 15° steps    Ctrl: resize from the middle    Esc: cancel")

    def begin(self, context):
        self.change = None
        if self.mode == "DRAG":
            return None
        problem = _problem(context)
        if problem:
            self.report({"INFO"}, problem)
            return self.cancelled(context)
        self.grab(context, self.mode)
        return None

    def grab(self, context, mode, corner=None):
        root = state.root(context)
        self.index, self.start, self.change = root.designblender_active_picture, self.pointer, mode
        self.axis = None
        self.base = pictures.placement(root.designblender_pictures[self.index])
        self.middle = core.box(self.base).mean(axis=0)
        self.fixed = None if corner is None else core.box(self.base)[(corner + 2) % 4]
        self.centered = corner is None and math.dist(self.start, self.middle) < self.reach

    def move(self, context):
        # At the middle there is no direction or distance to compare with. Start from where the pointer leaves it.
        if self.change in {"ROTATE", "SCALE"} and self.centered:
            self.start = self.pointer
            self.centered = math.dist(self.start, self.middle) < self.reach

    def press(self, context):
        if self.mode != "DRAG":
            return self.confirm(context)
        if self.change is not None:
            return None
        root = state.root(context)
        if root is None:
            return self.cancelled(context)
        if _problem(context) is None:
            corners = core.box(pictures.placement(pictures.active(root)))
            away = np.hypot(*(corners - self.pointer).T)
            if away.min() <= self.reach:
                self.grab(context, "SCALE", int(away.argmin()))
                return None
            if math.dist(_handle(context, self._region, corners)[1], self.pointer) <= self.reach:
                self.grab(context, "ROTATE")
                return None
        found = [index for index, shown in pictures.visible(root) if core.contains(shown, self.pointer)]
        free = [index for index in found if not root.designblender_pictures[index].locked]
        if not free:
            if found:
                self.report({"INFO"}, "The picture is locked")
            return self.cancelled(context)
        root.designblender_active_picture = free[-1]
        state.selection.clear()
        self.grab(context, "MOVE")
        return None

    def release(self, context):
        if self.mode != "DRAG":
            return None
        # Choosing a picture, like any selection, is not an undo step.
        return self.confirm(context) if self.dragged else self.cancelled(context)

    def confirm(self, context):
        if self.change is None:
            return self.cancelled(context)
        pictures.place(state.root(context).designblender_pictures[self.index], self.placement(context))
        return self.finish(context)

    def key(self, context, event):
        if event.type in {"X", "Y"} and self.change == "MOVE":
            axis = "XY".index(event.type)
            self.axis = None if self.axis == axis else axis

    def placement(self, context):
        try:
            number = float(self.typed)
        except ValueError:
            number = None
        if self.change == "MOVE":
            offset = self.pointer - self.start
            length = self.typed_length(context)
            if self.axis is not None:
                offset[1 - self.axis] = 0.0
                if length is not None:
                    offset[self.axis] = math.copysign(length, offset[self.axis])
            else:
                if self.shift:
                    offset = drafting.snap_direction(np.zeros(2), offset)
                if length is not None:
                    offset = drafting.at_distance(np.zeros(2), offset, length)
            return core.moved(self.base, offset)
        pivot = self.middle if self.fixed is None or self.ctrl else self.fixed
        before, after = self.start - pivot, self.pointer - pivot
        if self.change == "ROTATE":
            angle = 0.0 if self.centered else math.remainder(
                math.atan2(*after[::-1]) - math.atan2(*before[::-1]), math.tau)
            if number is not None:
                angle = math.copysign(math.radians(number), angle)
            elif self.shift:
                goal = round((self.base.rotation + angle) / drafting.ANGLE_STEP) * drafting.ANGLE_STEP
                angle = goal - self.base.rotation
            return core.turned(self.base, angle, pivot)
        if number:
            factor = number
        elif self.fixed is not None:
            factor = float(np.dot(after, before) / max(np.dot(before, before), 1e-12))
        else:
            factor = 1.0 if self.centered else np.hypot(*after) / np.hypot(*before)
        return core.resized(self.base, max(factor, 0.01), pivot)

    def preview(self, context):
        if self.change is None:
            return None
        pictures.set_preview(state.root(context), self.index, self.placement(context))
        if not self.typed:
            return None
        return pattern_editor.Drawing(labels=[(self.pointer + (0.0, self.reach * 2), self.typed)])

    def _clean_up(self, context):
        pictures.set_preview(None)
        super()._clean_up(context)


class DESIGNBLENDER_OT_delete_picture(Operator):
    """Remove the chosen picture, if it is not locked"""

    bl_idname = "designblender.delete_picture"
    bl_label = "Delete Picture"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return pattern_editor.is_pattern_editor(context)

    def execute(self, context):
        # Always take the key, or it would delete the selected piece instead.
        if bpy.ops.designblender.remove_picture.poll():
            return bpy.ops.designblender.remove_picture("EXEC_DEFAULT", True)
        self.report({"INFO"}, _problem(context))
        return {"CANCELLED"}


class PicturesTool(edit_tools.PatternWorkSpaceTool, WorkSpaceTool):
    bl_idname = "designblender.pictures_tool"
    bl_label = "Pictures"
    bl_description = ("Drag to move a reference picture, its corners to resize it.\n"
                      "G: move, R: rotate, S: scale, X: remove")
    bl_icon = "ops.transform.transform"
    bl_keymap = (
        (DESIGNBLENDER_OT_edit_picture.bl_idname, {"type": "LEFTMOUSE", "value": "PRESS", "any": True},
         {"properties": [("mode", "DRAG")]}),
        *((DESIGNBLENDER_OT_edit_picture.bl_idname, {"type": key, "value": "PRESS"}, {"properties": [("mode", mode)]})
          for key, mode in (("G", "MOVE"), ("R", "ROTATE"), ("S", "SCALE"))),
        *((DESIGNBLENDER_OT_delete_picture.bl_idname, {"type": key, "value": "PRESS"}, None) for key in ("X", "DEL")),
    )


# --- Panel --------------------------------------------------------------------


class DESIGNBLENDER_UL_pictures(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_property, index):
        found = pictures.loaded(item)
        layout.prop(item, "name", text="", emboss=False, icon="IMAGE_DATA" if found else "ERROR")
        row = layout.row(align=True)
        row.prop(item, "visible", text="", emboss=False, icon="HIDE_OFF" if item.visible else "HIDE_ON")
        row.prop(item, "locked", text="", emboss=False, icon="LOCKED" if item.locked else "UNLOCKED")


class DESIGNBLENDER_PT_pictures(Panel):
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = "Pattern"
    bl_label = "Reference Pictures"
    bl_order = 800
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return pattern_editor.is_pattern_editor(context)

    def draw(self, context):
        layout = self.layout
        root = state.root(context)
        if root is None or not root.designblender_pictures:
            layout.operator(DESIGNBLENDER_OT_add_picture.bl_idname, icon="FILE_FOLDER")
            return
        row = layout.row()
        row.template_list("DESIGNBLENDER_UL_pictures", "", root, "designblender_pictures",
                          root, "designblender_active_picture", rows=3)
        column = row.column(align=True)
        column.operator(DESIGNBLENDER_OT_add_picture.bl_idname, text="", icon="ADD")
        column.operator(DESIGNBLENDER_OT_remove_picture.bl_idname, text="", icon="REMOVE")
        item = pictures.active(root)
        if item is None:
            return
        layout.template_ID(item, "image", open="image.open")
        if not pictures.loaded(item):
            layout.label(text="Picture file not found", icon="ERROR")
            if item.image is not None:
                layout.prop(item.image, "filepath", text="")
            return
        layout.prop(item, "opacity", slider=True)
        column = layout.column(align=True)
        column.operator(DESIGNBLENDER_OT_size_picture.bl_idname, icon="DRIVER_DISTANCE")
        column.operator(DESIGNBLENDER_OT_straighten_picture.bl_idname, icon="DRIVER_ROTATIONAL_DIFFERENCE")
        column.operator(DESIGNBLENDER_OT_flatten_picture.bl_idname, icon="VIEW_PERSPECTIVE")
        column = layout.column(align=True)
        column.enabled = not item.locked
        column.prop(item, "shown_width")
        column.prop(item, "shown_rotation")


_CLASSES = (
    DESIGNBLENDER_OT_add_picture, DESIGNBLENDER_OT_remove_picture, DESIGNBLENDER_OT_size_picture,
    DESIGNBLENDER_OT_straighten_picture, DESIGNBLENDER_OT_flatten_picture, DESIGNBLENDER_OT_edit_picture,
    DESIGNBLENDER_OT_delete_picture, DESIGNBLENDER_UL_pictures, DESIGNBLENDER_PT_pictures,
)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.utils.register_tool(PicturesTool, separator=True)


def unregister():
    bpy.utils.unregister_tool(PicturesTool)
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
