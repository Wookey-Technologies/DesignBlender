# SPDX-License-Identifier: Apache-2.0
"""Base for tools that follow the mouse in the Pattern Editor."""

from . import pattern_editor, state

DRAG_PIXELS = 4

_NAVIGATION = {
    "MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE", "WHEELLEFTMOUSE", "WHEELRIGHTMOUSE",
    "TRACKPADPAN", "TRACKPADZOOM", "MOUSEROTATE", "MOUSESMARTZOOM", "NDOF_MOTION", "HOME",
}


class MouseTool:
    """Navigation, drag threshold and cleanup shared by modal mouse tools."""

    @staticmethod
    def navigating(event):
        return event.type in _NAVIGATION or event.type.startswith("TIMER")

    def read_drag(self, context, event):
        if self._pressed_at is not None:
            moved = max(abs(event.mouse_x - self._pressed_at[0]), abs(event.mouse_y - self._pressed_at[1]))
            self.dragged |= moved > DRAG_PIXELS * context.preferences.system.ui_scale

    def finish(self, context):
        self._clean_up(context)
        return {"FINISHED"}

    def cancelled(self, context):
        self._clean_up(context)
        return {"CANCELLED"}

    def cancel(self, context):
        """Blender is closing the tool, for example when loading a file."""
        self._clean_up(context)

    def _clean_up(self, context):
        state.set_overlay(None)
        state.set_preview(None)
        context.workspace.status_text_set(None)
        state.redraw(context)


class PatternTool(MouseTool):
    """Mix into an Operator and define the steps the tool needs.

    The steps return None to keep going, or the result of finish() or
    cancelled(). While a step runs, these describe the input:

    pointer           mouse position in table meters
    reach             snapping distance in table meters
    shift, ctrl, alt  modifier keys
    typed             text typed so far, such as "12.5" or "3cm + 5mm"
    dragged           whether the mouse moved since the button went down
    """

    status = ""
    typed_extra = ""  # more characters to accept while typing, after a digit

    def begin(self, context):
        """Set up. If a mouse button started the tool, press() follows."""

    def press(self, context):
        """The left mouse button went down."""

    def release(self, context):
        """The left mouse button went up."""

    def confirm(self, context):
        """Enter was pressed."""

    def back(self, context):
        """Backspace was pressed with nothing typed."""

    def move(self, context):
        """The mouse moved."""

    def key(self, context, event):
        """Any other key went down."""

    def preview(self, context):
        """Return a pattern_editor.Drawing to show on top, or None."""

    # --- For the steps to use ---

    def typed_length(self, context):
        """The typed text in meters, or None if it is empty or not a length."""
        return state.parse_length(context, self.typed)

    # --- Operator methods ---

    @classmethod
    def poll(cls, context):
        return pattern_editor.is_pattern_editor(context)

    def invoke(self, context, event):
        over_ui = any(r.type != "WINDOW" and r.x <= event.mouse_x < r.x + r.width
                      and r.y <= event.mouse_y < r.y + r.height for r in context.area.regions)
        # Only a canvas keymap's mouse press should fall through to an overlapping panel.
        if (context.region and context.region.type == "WINDOW" and over_ui
                and event.type == "LEFTMOUSE" and event.value == "PRESS"):
            return {"PASS_THROUGH"}
        self._region = next(r for r in context.area.regions if r.type == "WINDOW")
        self._waiting_for_canvas = over_ui
        state.hover = None
        self.typed, self.dragged, self._pressed_at = "", False, None
        self._read(context, event)
        context.workspace.status_text_set(self.status)
        if self._waiting_for_canvas:
            context.window_manager.modal_handler_add(self)
            return {"RUNNING_MODAL"}
        result = self._guard(context, self._start, event)
        if result == {"RUNNING_MODAL"}:
            context.window_manager.modal_handler_add(self)
        return result

    def modal(self, context, event):
        if self.navigating(event):
            return {"PASS_THROUGH"}
        self._read(context, event)
        if self._waiting_for_canvas:
            if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
                self._clean_up(context)
                return {"CANCELLED"}
            over_ui = any(r.type != "WINDOW" and r.x <= event.mouse_x < r.x + r.width
                          and r.y <= event.mouse_y < r.y + r.height for r in context.area.regions)
            r = self._region
            inside = r.x <= event.mouse_x < r.x + r.width and r.y <= event.mouse_y < r.y + r.height
            if over_ui or not inside or event.type not in {"MOUSEMOVE", "LEFTMOUSE"}:
                return {"RUNNING_MODAL"}
            result = self._guard(context, self._start, event)
            if result == {"CANCELLED"}:
                context.workspace.status_text_set(self.status)
                return {"RUNNING_MODAL"}
            self._waiting_for_canvas = False
            return result
        return self._guard(context, self._handle, event)

    def _start(self, context, event):
        result = self.begin(context)
        if result or event.type != "LEFTMOUSE" or event.value == "RELEASE":
            return result
        self._pressed_at = event.mouse_x, event.mouse_y
        return self.press(context)

    def _guard(self, context, step, event):
        """Run a step. If it fails, do not leave the preview on screen."""
        try:
            result = step(context, event)
            if result:
                return result
            state.set_overlay(self.preview(context))
        except Exception:
            self._clean_up(context)
            raise
        state.redraw(context)
        return {"RUNNING_MODAL"}

    def _read(self, context, event):
        self.shift, self.ctrl, self.alt = event.shift, event.ctrl, event.alt
        x, y = event.mouse_x - self._region.x, event.mouse_y - self._region.y
        self.pointer = pattern_editor.to_table(self._region, x, y)
        self.reach = pattern_editor.snap_distance(context, self._region)

    def _handle(self, context, event):
        if event.type in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE"}:
            self.read_drag(context, event)
            return self.move(context)
        if event.type == "LEFTMOUSE":
            if event.value in {"PRESS", "DOUBLE_CLICK"}:
                self.dragged, self._pressed_at = False, (event.mouse_x, event.mouse_y)
                return self.press(context)
            if event.value == "RELEASE":
                result = self.release(context)
                self._pressed_at = None
                return result
            return None
        if event.value != "PRESS":
            return None
        if event.type in {"ESC", "RIGHTMOUSE"}:
            return self.cancelled(context)
        if event.type in {"RET", "NUMPAD_ENTER"}:
            return self.confirm(context)
        if event.type == "BACK_SPACE":
            if self.typed:
                self.typed = self.typed[:-1]
                return None
            return self.back(context)
        # Letters only count as typing after a digit, so they stay free as keys.
        allowed = "0123456789." + ("+-*/() cmin" + self.typed_extra if self.typed else "")
        if event.unicode and event.unicode in allowed:
            self.typed += event.unicode
            return None
        return self.key(context, event)
