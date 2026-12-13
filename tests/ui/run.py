# SPDX-License-Identifier: Apache-2.0
"""Runs tests/ui in a real Blender window. Started by scripts/test_ui.sh.

A UI test is a generator function named test_*, taking a UI. It sends mouse
and key events and yields whenever Blender should process them.
"""
import importlib
import os
import sys
import traceback

import bpy

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests"), os.path.join(ROOT, "tests", "ui")]

import designblender
from designblender.blender import pattern_editor, state, store
from designblender.core import document, editing

_KEYS = {**dict(zip("0123456789", "ZERO ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE".split())),
         ".": "PERIOD", ",": "COMMA", " ": "SPACE", "+": "PLUS", "-": "MINUS"}


class UI:
    """Drives the Pattern Editor. Positions are table meters."""

    def __init__(self, window, area):
        self.window, self.area = window, area
        self.at = (0, 0)

    @property
    def region(self):  # looked up each time: switching editors replaces it
        return next(r for r in self.area.regions if r.type == "WINDOW")

    def context(self):
        return bpy.context.temp_override(window=self.window, area=self.area, region=self.region)

    def garment(self):
        return state.garment(bpy.context)

    def tool(self, name):
        with self.context():
            bpy.ops.wm.tool_set_by_id(name=f"designblender.{name}_tool")

    def send(self, kind, value, **options):
        self.window.event_simulate(kind, value, x=self.at[0], y=self.at[1], **options)

    def move(self, position, **modifiers):
        x, y = pattern_editor.to_region(self.region, position)
        self.at = round(self.region.x + x), round(self.region.y + y)
        self.send("MOUSEMOVE", "NOTHING", **modifiers)

    def click(self, position, **modifiers):
        self.move(position, **modifiers)
        yield
        self.send("LEFTMOUSE", "PRESS", **modifiers)
        yield
        self.send("LEFTMOUSE", "RELEASE", **modifiers)
        yield

    def drag(self, start, end, **modifiers):
        self.move(start, **modifiers)
        yield
        self.send("LEFTMOUSE", "PRESS", **modifiers)
        yield
        middle = [(a + b) / 2 for a, b in zip(start, end)]
        for position in (middle, end):
            self.move(position, **modifiers)
            yield
        self.send("LEFTMOUSE", "RELEASE", **modifiers)
        yield

    def key(self, kind, **modifiers):
        self.send(kind, "PRESS", **modifiers)
        yield
        self.send(kind, "RELEASE", **modifiers)
        yield

    def type(self, text):
        for character in text:
            kind = _KEYS.get(character, character.upper())
            self.window.event_simulate(kind, "PRESS", unicode=character, x=self.at[0], y=self.at[1])
            yield
            self.send(kind, "RELEASE")
            yield

    def create(self, *rectangles):
        """Start with a garment made of rectangles, each given by two corners."""
        garment = document.new_garment("Garment")
        for number, (corner, opposite) in enumerate(rectangles, 1):
            editing.add_rectangle(garment, f"Piece {number}", corner, opposite)
        bpy.context.scene.designblender.garment = store.create(bpy.context, garment)
        with self.context():
            bpy.ops.ed.undo_push(message="create")
        return self.garment()

    def screenshot(self, name):
        """Draw the view, and save it if DESIGNBLENDER_SHOTS names a folder."""
        folder = os.environ.get("DESIGNBLENDER_SHOTS")
        with self.context():
            # Overlay checks also need a current draw when no pictures are saved.
            bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=4)
            if folder:
                bpy.ops.screen.screenshot(filepath=os.path.join(folder, name + ".png"))


def find_tests():
    folder = os.path.join(ROOT, "tests", "ui")
    wanted = os.environ.get("DESIGNBLENDER_UI_TEST", "")
    for file in sorted(os.listdir(folder)):
        if file.startswith("test_") and file.endswith(".py"):
            module = importlib.import_module(file[:-3])
            for name, value in vars(module).items():
                if name.startswith("test_") and callable(value) and wanted in name:
                    yield name, value


def run_all():
    """Run every test as one long generator."""
    results = []
    view_center = None
    for name, test in find_tests():
        window = bpy.context.window_manager.windows[0]
        area = max(window.screen.areas, key=lambda a: a.width * a.height)
        area.ui_type = pattern_editor.TREE_TYPE
        area.spaces.active.show_region_toolbar = True
        area.spaces.active.show_region_ui = False
        bpy.context.scene.designblender.garment = None
        # The scene's collision body survives removal of the previous garment.
        bpy.context.scene.designblender.body = None
        for root in store.roots(bpy.context.scene):
            for obj in list(root.children_recursive):
                bpy.data.objects.remove(obj, do_unlink=True)
            bpy.data.objects.remove(root, do_unlink=True)
        state.selection.clear()
        yield
        ui = UI(window, area)
        with ui.context():
            # Each test starts with the same view; navigation and 3D tests change it.
            bpy.ops.view2d.reset()
            # Reset retains a pan after switching editors. Restore the first
            # canvas's center so later events stay in the same view.
            if view_center is None:
                view_center = pattern_editor.to_table(ui.region, ui.region.width / 2, ui.region.height / 2)
            else:
                x, y = pattern_editor.to_region(ui.region, view_center)
                bpy.ops.view2d.pan(deltax=round(x - ui.region.width / 2),
                                   deltay=round(y - ui.region.height / 2))
            bpy.ops.ed.undo_push(message=name)
        yield
        try:
            yield from test(ui)
            print(f"{name} ... ok")
            results.append(True)
        except Exception:
            print(f"{name} ... FAILED")
            traceback.print_exc()
            results.append(False)
            yield from ui.key("ESC")
            # Leave Edit Mode, or every later test fails as well.
            if bpy.context.object is not None and bpy.context.object.mode != "OBJECT":
                with ui.context():
                    bpy.ops.object.mode_set(mode="OBJECT")
        sys.stdout.flush()
    passed = bool(results) and all(results)
    print("UI TESTS PASSED" if passed else "UI TESTS FAILED")


def step(tests=run_all()):
    try:
        next(tests)
        return 0.03
    except StopIteration:
        pass
    except Exception:
        traceback.print_exc()
    sys.stdout.flush()
    designblender.unregister()
    bpy.ops.wm.quit_blender()
    return None


bpy.context.preferences.view.show_splash = False
bpy.context.preferences.view.smooth_view = 0
designblender.register()
bpy.app.timers.register(step, first_interval=1.0, persistent=True)
