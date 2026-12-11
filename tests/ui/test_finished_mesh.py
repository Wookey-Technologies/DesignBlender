# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import tempfile

import bpy
import numpy as np
from mathutils import Euler, Vector

from designblender.blender import drape_record, fabric_look, finished_mesh, shape_object, simulate, state, store
from designblender.core import fabrics
from blender.test_check_tools import _make_draped_tube
from test_fabric_look import _image
from test_simulate import until


def _view(ui):
    ui.area.ui_type = "VIEW_3D"
    yield
    space = ui.area.spaces.active
    space.show_region_toolbar = False
    space.show_region_ui = True
    space.overlay.show_overlays = False
    yield
    sidebar = next(r for r in ui.area.regions if r.type == "UI")
    sidebar.active_panel_category = "DesignBlender"
    for obj in bpy.context.scene.objects:
        if obj.name in {"Cube", "Camera", "Light"}:
            obj.hide_set(True)
    ui.region.data.view_rotation = Euler((1.15, 0, 0.8), "XYZ").to_quaternion()
    ui.region.data.view_perspective = "ORTHO"
    ui.region.data.view_location = Vector((0, 0, 0.5))
    ui.region.data.view_distance = 1.0
    yield
    yield
    ui.at = (sidebar.x + sidebar.width // 2, sidebar.y + sidebar.height // 2)
    ui.send("MOUSEMOVE", "NOTHING")
    yield
    for _ in range(40):
        ui.send("WHEELDOWNMOUSE", "PRESS")
        yield
    yield


def test_finished_mesh_panel_undo_redo_update_and_simulation(ui):
    root, cloth, _ = _make_draped_tube()
    root_name, cloth_name = root.name, cloth.name
    yield from _view(ui)
    ui.screenshot("finished_panel_before")
    with ui.context():
        bpy.ops.ed.undo_push(message="Before finished mesh")
    sidebar = next(r for r in ui.area.regions if r.type == "UI")
    yield from _click(ui, sidebar.x + sidebar.width // 2, sidebar.y + 48)
    obj = finished_mesh.find(state.root(bpy.context))
    assert obj is not None
    name = obj.name
    with ui.context():
        bpy.ops.ed.undo()
    yield
    root = bpy.data.objects[root_name]
    assert finished_mesh.find(root) is None
    assert not shape_object.find(root).hide_viewport
    with ui.context():
        bpy.ops.ed.redo()
    yield
    root, cloth = bpy.data.objects[root_name], bpy.data.objects[cloth_name]
    obj = finished_mesh.find(root)
    assert obj.name == name
    assert root.designblender_finish.show == "FINISHED"
    # Density, thickness, Update and Show are driven through the actual panel.
    yield from _click(ui, sidebar.x + sidebar.width - 42, sidebar.y + 74)
    yield from _click(ui, sidebar.x + 20, sidebar.y + 100)
    yield from _click(ui, sidebar.x + sidebar.width // 2, sidebar.y + 48)
    assert finished_mesh.find(root) == obj
    assert root.designblender_finish.density == 2
    assert not obj.modifiers[1].show_viewport
    yield from _click(ui, sidebar.x + 20, sidebar.y + 100)
    yield from _click(ui, sidebar.x + sidebar.width // 4, sidebar.y + 23)
    assert root.designblender_finish.show == "SIMULATED"
    assert not cloth.hide_viewport and obj.hide_viewport
    yield from _click(ui, sidebar.x + 3 * sidebar.width // 4, sidebar.y + 23)
    assert root.designblender_finish.show == "FINISHED"
    ui.screenshot("finished_panel_after")
    # The normal simulation entry point must reveal cloth before it starts.
    bpy.context.scene.designblender_simulation.gravity = False
    with ui.context():
        assert bpy.ops.designblender.simulate("INVOKE_DEFAULT") == {"RUNNING_MODAL"}
    yield
    assert root.designblender_finish.show == "SIMULATED"
    assert not cloth.hide_viewport and obj.hide_viewport
    if simulate.running():
        with ui.context():
            bpy.ops.designblender.stop_simulation()
        yield from until(lambda: not simulate.running(), "stopping finished mesh test simulation")
    bpy.context.scene.designblender_simulation.gravity = True


def test_finished_mesh_two_fabrics_print_and_hem_screenshots(ui):
    root, cloth, _ = _make_draped_tube(radius=0.16, front_h=0.5, back_h=0.5)
    g = store.load(root)
    denim = fabrics.add_fabric(g, "Denim")
    denim.color = (0.025, 0.12, 0.32)
    g.pieces[1].fabric = denim.id
    g.fabrics[0].color = (0.92, 0.72, 0.45)
    store.save(root, g)
    with tempfile.TemporaryDirectory(dir=".") as folder:
        path = Path(folder, "print.png").resolve()
        _image(path)
        image = bpy.data.images.load(str(path))
        image.pack()
    mat = fabric_look.material(root, g.default_fabric)
    fabric_look.set_image(mat, image)
    fabric_look.set_width(mat, 0.14)
    drape_record.restore(cloth.data, {"finished-ui": 1})
    record = drape_record.read(cloth.data)
    root.designblender_finish.density = 2
    yield from _view(ui)
    with ui.context():
        assert bpy.ops.designblender.create_finished_mesh("EXEC_DEFAULT", True) == {"FINISHED"}
    yield
    obj = finished_mesh.find(root)
    for other in bpy.context.scene.objects:
        if other not in {obj, root, cloth}:
            other.hide_set(True)
    space = ui.area.spaces.active
    space.show_region_ui = False
    space.shading.type = "MATERIAL"
    space.shading.studiolight_rotate_z = 0.4
    ui.region.data.view_location = Vector((0, 0, 0.5))
    ui.region.data.view_rotation = Euler((1.2, 0, 1.25), "XYZ").to_quaternion()
    ui.region.data.view_distance = 0.85
    for _ in range(60):
        yield
    ui.screenshot("finished_garment_material_preview")
    # Look upward at the lower hem beside the seam between the two fabrics.
    ui.region.data.view_location = Vector((0.1585, 0, 0.25))
    ui.region.data.view_rotation = Euler((2.65, 0, 1.4), "XYZ").to_quaternion()
    ui.region.data.view_distance = 0.016
    for _ in range(30):
        yield
    ui.screenshot("finished_hem_rim")
    assert drape_record.read(cloth.data) == record
    assert list(obj.data.materials) == list(cloth.data.materials)
    assert not finished_mesh.stale(root)
    space.shading.type = "SOLID"
    space.overlay.show_overlays = True


def _click(ui, x, y):
    ui.at = x, y
    ui.send("MOUSEMOVE", "NOTHING")
    yield
    ui.send("LEFTMOUSE", "PRESS")
    yield
    ui.send("LEFTMOUSE", "RELEASE")
    yield


def test_finished_mesh_body_clearance_panel_undo(ui):
    from blender.test_finish_clearance import ring, cylinder, create, surface, tree
    from designblender.blender import body, finish_clearance
    target = cylinder()
    collision = body.read(bpy.context, target)
    sample = ring()
    obj = create(sample)
    root = sample[0]
    for other in bpy.context.scene.objects:
        if other not in {root, sample[1], obj, target}:
            other.hide_set(True)
    root_name, name = root.name, obj.name
    before = finish_clearance._positions(obj.data)
    yield from _view(ui)
    with ui.context():
        bpy.ops.ed.undo_push(message='Before finished clearance setting')
    sidebar = next(r for r in ui.area.regions if r.type == 'UI')
    yield from _click(ui, sidebar.x + sidebar.width - 42, sidebar.y + 74)
    assert root.designblender_finish.density == 2
    p, t = surface(obj)
    assert not tree(p, t).overlap(tree(collision.positions, collision.triangles))
    after = finish_clearance._positions(obj.data)
    assert np.max(abs(after-before)) > 1e-6
    with ui.context():
        bpy.ops.ed.undo()
    yield
    root, obj = bpy.data.objects[root_name], bpy.data.objects[name]
    assert root.designblender_finish.density == 1
    np.testing.assert_array_equal(finish_clearance._positions(obj.data), before)
    with ui.context():
        bpy.ops.ed.redo()
    yield
    root, obj = bpy.data.objects[root_name], bpy.data.objects[name]
    assert root.designblender_finish.density == 2
    np.testing.assert_array_equal(finish_clearance._positions(obj.data), after)
    yield from _click(ui, sidebar.x + 20, sidebar.y + 100)
    assert not root.designblender_finish.thickness
    p, t = surface(obj)
    assert not tree(p, t).overlap(tree(collision.positions, collision.triangles))
    ui.screenshot('finished_clearance_after_panel_change')
