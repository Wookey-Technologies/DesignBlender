# SPDX-License-Identifier: Apache-2.0
"""Click the surface pattern button and undo the whole garment creation."""
import bpy
from mathutils import Euler, Vector

from designblender.blender import pattern_editor, shape_object, state, store
from blender.test_surface_pattern import cylinder, select_faces
from test_mirror_tools import panel_click


def test_surface_pattern_sidebar_button_undo_redo_and_shape(ui):
    if bpy.context.object is not None and bpy.context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    for obj in list(bpy.context.scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    obj = cylinder(segments=32)
    select_faces(obj)
    ui.area.ui_type = "VIEW_3D"
    ui.area.spaces.active.show_region_ui = True
    yield
    sidebar = next(r for r in ui.area.regions if r.type == "UI")
    sidebar.active_panel_category = "DesignBlender"
    view = ui.region.data
    view.view_location = Vector((0, 0, 1))
    view.view_distance = 1.8
    view.view_rotation = Euler((1.2, 0, .5)).to_quaternion()
    yield
    yield
    ui.screenshot("surface_selected_faces")
    with ui.context():
        bpy.ops.ed.undo_push(message="Selected surface")
    # An earlier test may have left the sidebar scrolled down.
    ui.at = sidebar.x + 80, sidebar.y + 80
    for _ in range(35):
        ui.send("WHEELUPMOUSE", "PRESS")
        yield
    yield
    # The surface panel is first in this tab: heading, hint, then button.
    yield from panel_click(ui, sidebar, 120, 65)
    yield
    root = state.root(bpy.context)
    assert root is not None, "The Pattern from Faces sidebar button did not make a garment"
    text = root[store.PROPERTY]
    assert len(store.load(root).pieces) == 1
    assert shape_object.find(root) is not None
    ui.screenshot("surface_fitted_cloth")
    ui.at = ui.region.x + 100, ui.region.y + 200
    ui.send("MOUSEMOVE", "NOTHING")
    yield
    yield from ui.key("Z", oskey=True)
    yield
    assert not store.roots(bpy.context.scene), "One undo must remove the complete generated garment"
    yield from ui.key("Z", oskey=True, shift=True)
    yield
    root = state.root(bpy.context)
    assert root is not None and root[store.PROPERTY] == text
    assert shape_object.find(root) is not None
    with ui.context():
        bpy.ops.object.mode_set(mode="OBJECT")
    ui.area.ui_type = pattern_editor.TREE_TYPE
    yield
    with ui.context():
        bpy.ops.designblender.frame_pattern(everything=True)
    yield
    ui.screenshot("surface_pattern_table")
