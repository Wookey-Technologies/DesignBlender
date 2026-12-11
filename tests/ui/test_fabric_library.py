# SPDX-License-Identifier: Apache-2.0
import tempfile

import bpy

from designblender.blender import fabric_library as library, fabric_library_tools as tools, fabric_look, fabric_panels, state

LEFT = ((-0.25, -0.15), (-0.05, 0.15))
RIGHT = ((0.05, -0.15), (0.25, 0.15))
# Places in the popover, in pixels from where the pointer was when it opened.
SEARCH, PICTURE, ADD, REPLACE = (0, 0), (0, -110), (-60, -235), (70, -235)


def _active(ui):
    return fabric_panels.active_fabric(bpy.context, ui.garment())


def _open(ui):
    """Open the library as its button does, with the pointer at a known place."""
    region = ui.region
    ui.at = (region.x + 380, region.y + region.height - 200)
    ui.send("MOUSEMOVE", "NOTHING")
    yield
    with ui.context():
        bpy.ops.wm.call_panel("INVOKE_DEFAULT", name="DESIGNBLENDER_PT_fabric_library")
    for _ in range(20):
        yield  # let Blender's picture loader finish before taking a screenshot
    return ui.at


def _click(ui, start, offset):
    ui.at = start[0] + offset[0], start[1] + offset[1]
    ui.send("MOUSEMOVE", "NOTHING")
    yield
    ui.send("LEFTMOUSE", "PRESS")
    yield
    ui.send("LEFTMOUSE", "RELEASE")
    yield
    yield


def test_fabric_library_choose_by_picture_search_and_save(ui):
    ui.create(LEFT, RIGHT)
    ui.area.spaces.active.show_region_ui = True
    yield
    next(r for r in ui.area.regions if r.type == "UI").active_panel_category = "Pattern"
    yield
    yield
    settings = bpy.context.window_manager.designblender_fabric_library
    with tempfile.TemporaryDirectory() as folder:
        library._custom_folder = folder
        try:
            settings.group, settings.search, tools._chosen = "ALL", "", ""
            start = yield from _open(ui)
            ui.screenshot("fabric_library")

            # All pictures open in one click, and a second click chooses.
            yield from _click(ui, start, PICTURE)
            for _ in range(20):
                yield
            ui.screenshot("fabric_library_pictures")
            yield from _click(ui, ui.at, (30, -140))  # second tile in the first row
            first = tools.chosen()[0]
            assert first == "Cotton Voile", f"Clicking Cotton Voile chose {first}"
            ui.screenshot("fabric_library_chosen")

            # Add makes one new fabric in one undo step.
            before = len(ui.garment().fabrics)
            yield from _click(ui, start, ADD)
            assert len(ui.garment().fabrics) == before + 1 and _active(ui).name == first
            yield from ui.key("ESC")
            with ui.context():
                bpy.ops.ed.undo()
            yield
            assert len(ui.garment().fabrics) == before

            # Typing finds a fabric, and Replace turns the chosen one into it.
            start = yield from _open(ui)
            yield from _click(ui, start, SEARCH)
            yield from ui.type("velvet")
            assert tools.chosen()[0] == "Velvet"
            yield from ui.key("RET")
            ui.screenshot("fabric_library_search")
            yield from _click(ui, start, REPLACE)
            assert (_active(ui).name, _active(ui).density) == ("Default", .30)
            yield from ui.key("ESC")

            # Save the changed fabric, with a real picture of it.
            bpy.context.scene.designblender_fabric.fabric_color = (.02, .12, .30)
            with ui.context():
                assert bpy.ops.designblender.save_fabric(name="Night velvet") == {"FINISHED"}
            yield
            (name, path), = library.saved()
            assert name == "Night velvet" and library.picture(path).stat().st_size > 1000
            yield from _open(ui)
            ui.screenshot("fabric_library_saved")
            yield from ui.key("ESC")
            mat = fabric_look.material(state.root(bpy.context), _active(ui).id)
            assert abs(fabric_look.node(mat, fabric_look.SURFACE).inputs["Roughness"].default_value - .7) < 1e-6

            # The name field offers to replace a saved fabric.
            bpy.context.scene.designblender_fabric.fabric_name = "Night velvet"
            ui.at = (ui.region.x + 380, ui.region.y + ui.region.height - 200)
            ui.send("MOUSEMOVE", "NOTHING")
            yield
            with ui.context():
                bpy.ops.designblender.save_fabric("INVOKE_DEFAULT")
            yield
            yield
            ui.screenshot("fabric_library_save_dialog")
            yield from ui.key("ESC")
        finally:
            library._custom_folder = None
            settings.group, settings.search = "ALL", ""
            ui.area.spaces.active.show_region_ui = False
