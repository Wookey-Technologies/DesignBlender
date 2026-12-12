# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import tempfile

import bpy
import numpy as np
from mathutils import Euler, Vector

from designblender.blender import check_tools, drape_record, fabric_look, finished_mesh, shape_object, simulate, state, store
from designblender.core import fabrics
from blender.test_check_tools import _make_draped_tube
from test_fabric_look import _image
from test_simulate import until
from panel_helpers import find_property, sidebar_width


def test_finished_mesh_partial_warning_persists_until_closed_update(ui):
    from unittest.mock import patch
    from blender.test_finished_mesh import flat_panels
    from status_helpers import panel_content

    check_tools.clear_state()
    g, root, cloth = flat_panels()
    p = shape_object.read(cloth).positions
    p[shape_object.read(cloth).vertex_piece == 1, 2] += .006
    shape_object.move(cloth, p)
    with ui.context():
        assert bpy.ops.designblender.create_finished_mesh('EXEC_DEFAULT', True) == {'FINISHED'}
    yield from _view(ui)
    ui.region.data.view_location = Vector((.1, 0, 0))
    for _ in range(8):
        ui.send('WHEELDOWNMOUSE', 'PRESS')
        yield
    with patch.object(finished_mesh.finish, 'build', side_effect=AssertionError('finish built in draw')), \
         patch.object(shape_object, 'read', side_effect=AssertionError('geometry read in draw')):
        content = panel_content(finished_mesh.DESIGNBLENDER_PT_finished_mesh, ui)
    assert any(text == 'Partial finish' for text, _, _ in content.labels)
    assert any(text == '1 open seam left unwelded' for text, _, _ in content.labels)
    assert any(op == 'designblender.check_garment' for op, _, _ in content.operators)
    ui.screenshot('13-after-partial-finish')
    # Rebuild from the closed cloth; the stored qualification must clear.
    p[shape_object.read(cloth).vertex_piece == 1, 2] -= .006
    shape_object.move(cloth, p)
    with ui.context():
        assert bpy.ops.designblender.create_finished_mesh('EXEC_DEFAULT', True) == {'FINISHED'}
    yield
    content = panel_content(finished_mesh.DESIGNBLENDER_PT_finished_mesh, ui)
    assert not any(text == 'Partial finish' for text, _, _ in content.labels)
    ui.screenshot('13-after-closed-finish')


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
    drawn = []
    def seen(self, context):
        drawn.append(True)
    finished_mesh.DESIGNBLENDER_PT_finished_mesh.append(seen)
    try:
        state.redraw(bpy.context)
        yield
        yield
        if not drawn:
            # Game Asset appears below Finished Mesh once a finish exists.
            offset = 27 if finished_mesh.find(state.root(bpy.context)) else 0
            yield from _click(ui, sidebar.x + 25, sidebar.y + 150 + offset)
            assert drawn, 'Finished Mesh did not open'
        ui.at = sidebar.x + 80, sidebar.y + 80
        for _ in range(20):
            ui.send('WHEELDOWNMOUSE', 'PRESS')
            yield
    finally:
        finished_mesh.DESIGNBLENDER_PT_finished_mesh.remove(seen)


def test_finished_mesh_narrow_panel_keeps_explanation_and_choices(ui):
    root, _, _ = _make_draped_tube()
    text = root[store.PROPERTY]
    yield from _view(ui)
    sidebar = next(r for r in ui.area.regions if r.type == 'UI')
    yield from sidebar_width(ui, sidebar, 190)
    assert 160 <= sidebar.width < 240, sidebar.width
    ui.at = sidebar.x + 80, sidebar.y + 80
    for _ in range(30):
        ui.send('WHEELDOWNMOUSE', 'PRESS')
        yield
    yield from find_property(ui, sidebar, 'topology')
    ui.screenshot('finished_panel_narrow')
    assert root[store.PROPERTY] == text
    yield from sidebar_width(ui, sidebar, 275)


def test_finished_mesh_panel_undo_redo_update_and_simulation(ui):
    root, cloth, _ = _make_draped_tube()
    root_name, cloth_name = root.name, cloth.name
    yield from _view(ui)
    ui.screenshot("finished_panel_before")
    with ui.context():
        bpy.ops.ed.undo_push(message="Before finished mesh")
    sidebar = next(r for r in ui.area.regions if r.type == "UI")
    yield from _click(ui, *(yield from find_property(ui, sidebar, 'create_finished_mesh()')))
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
    _, y = yield from find_property(ui, sidebar, 'density')
    yield from _click(ui, sidebar.x + sidebar.width - 42, y)
    yield from _click(ui, *(yield from find_property(ui, sidebar, 'thickness')))
    yield from _click(ui, *(yield from find_property(ui, sidebar, 'create_finished_mesh()')))
    assert finished_mesh.find(root) == obj
    assert root.designblender_finish.density == 2
    assert not obj.modifiers[1].show_viewport
    yield from _click(ui, *(yield from find_property(ui, sidebar, 'thickness')))
    _, y = yield from find_property(ui, sidebar, 'show')
    yield from _click(ui, sidebar.x + sidebar.width // 4, y)
    assert root.designblender_finish.show == "SIMULATED"
    assert not cloth.hide_viewport and obj.hide_viewport
    yield from _click(ui, sidebar.x + 3 * sidebar.width // 4, y)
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


def test_finished_mesh_hand_edits_keys_backup_and_update_undo(ui):
    from blender.test_finish_edits import sculpt, keys
    from designblender.blender import finish_clearance, finish_edits
    root, cloth, _ = _make_draped_tube()
    with ui.context():
        bpy.ops.designblender.create_finished_mesh('EXEC_DEFAULT', True)
    obj = finished_mesh.find(root)
    sculpt(obj)
    keys(obj)
    name, root_name = obj.name, root.name
    before = finish_clearance.shape(obj.data).copy()
    shape_object.move(cloth, shape_object.read(cloth).positions + (0, 0, .025))
    yield from _view(ui)
    with ui.context():
        bpy.ops.ed.undo_push(message='Before updating hand edits')
        assert bpy.ops.designblender.create_finished_mesh('EXEC_DEFAULT', True) == {'FINISHED'}
    yield
    copy = finish_edits.copy(root)
    assert copy is not None and copy.hide_viewport and copy.hide_render
    np.testing.assert_array_equal(finish_clearance.shape(copy.data), before)
    assert len(obj.data.shape_keys.key_blocks) == 3
    assert len(obj.data.shape_keys.animation_data.drivers) == 1
    after = finish_clearance.shape(obj.data).copy()
    assert np.max(abs(after - before)) > .02
    for _ in range(12):
        ui.send('WHEELDOWNMOUSE', 'PRESS')
        yield
    ui.screenshot('finished_hand_edits_with_backup')
    with ui.context():
        bpy.ops.ed.undo()
    yield
    root, obj = bpy.data.objects[root_name], bpy.data.objects[name]
    assert finish_edits.copy(root) is None
    np.testing.assert_array_equal(finish_clearance.shape(obj.data), before)
    assert len(obj.data.shape_keys.key_blocks) == 3
    with ui.context():
        bpy.ops.ed.redo()
    yield
    root, obj = bpy.data.objects[root_name], bpy.data.objects[name]
    assert finish_edits.copy(root) is not None
    np.testing.assert_array_equal(finish_clearance.shape(obj.data), after)
    bpy.data.objects['Cuff Control'].location.x = .45
    bpy.context.view_layer.update()
    assert abs(obj.data.shape_keys.key_blocks['Driven cuff'].value - .45) < 1e-6
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    ui.screenshot('finished_hand_edits_after_redo')
    obj.data.attributes['crease_edge'].data[0].value = .4
    root.designblender_finish.topology = 'QUADS'
    root.designblender_finish.quad_size = .04
    with ui.context():
        assert bpy.ops.designblender.create_finished_mesh('EXEC_DEFAULT', True) == {'FINISHED'}
    assert obj.get(finish_edits.NOTES)
    for _ in range(12):
        ui.send('WHEELDOWNMOUSE', 'PRESS')
        yield
    ui.screenshot('finished_hand_edits_transfer_warning')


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
    _, y = yield from find_property(ui, sidebar, 'density')
    yield from _click(ui, sidebar.x + sidebar.width - 42, y)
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
    yield from _click(ui, *(yield from find_property(ui, sidebar, 'thickness')))
    assert not root.designblender_finish.thickness
    p, t = surface(obj)
    assert not tree(p, t).overlap(tree(collision.positions, collision.triangles))
    ui.screenshot('finished_clearance_after_panel_change')


def test_finished_mesh_rebuild_for_chosen_body_click_confirmation_undo_and_pose(ui):
    from blender.test_finish_armature import rigged_tubes
    from blender.test_finish_rebuild import evaluated
    from designblender.blender import finish_armature, finish_rebuild
    root, cloth, _ = _make_draped_tube(radius=.12)
    first_rig, first = rigged_tubes(rings=9, sides=24)
    first_rig_name = first_rig.name
    with ui.context():
        bpy.ops.designblender.create_finished_mesh()
        bpy.ops.designblender.attach_finished_mesh()
    root_name = root.name
    old = finished_mesh.find(root)
    old_name = old.name
    for obj in bpy.context.scene.objects:
        if obj not in {root, cloth, old, first, first_rig}:
            obj.hide_set(True)
    first_rig.hide_set(True)
    yield from _view(ui)
    ui.screenshot('rebuild_first_body')
    next_rig, target = rigged_tubes(rings=9, sides=24)
    next_rig_name = next_rig.name
    target.name = 'Second wider body'
    for vertex in target.data.vertices:
        vertex.co.x *= 1.4
        vertex.co.y *= 1.4
    next_rig.hide_set(True)
    first.hide_set(True)
    # A new drape is already fitted around the second body.
    positions = shape_object.read(cloth).positions
    positions[:, :2] *= 1.4
    shape_object.move(cloth, positions)
    finished_mesh.show(root, True)
    yield from _view(ui)
    with ui.context():
        bpy.ops.ed.undo_push(message='Before body rebuild')
    sidebar = next(r for r in ui.area.regions if r.type == 'UI')
    # The same panel row now offers Rebuild for Chosen Body instead of Update.
    yield from _click(ui, *(yield from find_property(ui, sidebar, 'rebuild_for_body()')))
    yield
    ui.screenshot('rebuild_confirmation')
    assert finished_mesh.find(root) == old
    # Cancel must keep the old finish and its rig.
    yield from ui.key('ESC')
    assert finished_mesh.find(root) == old
    assert old[finish_armature._RIG] == first_rig
    yield from _click(ui, *(yield from find_property(ui, sidebar, 'rebuild_for_body()')))
    yield
    yield from ui.key('RET')
    yield
    replacement = finished_mesh.find(root)
    assert replacement != old
    assert replacement.name == old_name
    assert replacement[finish_armature._RIG] == next_rig
    assert old[finish_rebuild.BACKUP]
    ui.screenshot('rebuild_second_body')
    with ui.context():
        bpy.ops.ed.undo()
    yield
    root = bpy.data.objects[root_name]
    old = finished_mesh.find(root)
    assert old.name == old_name
    assert old[finish_armature._RIG].name == first_rig_name
    assert not any(obj.get(finish_rebuild.BACKUP) for obj in root.children)
    with ui.context():
        bpy.ops.ed.redo()
    yield
    root = bpy.data.objects[root_name]
    replacement = finished_mesh.find(root)
    next_rig = replacement[finish_armature._RIG]
    assert next_rig.name == next_rig_name
    target = replacement[finished_mesh._BODY]
    next_rig.hide_set(False)
    for obj in bpy.context.scene.objects:
        if obj not in {root, shape_object.find(root), replacement, target, next_rig}:
            obj.hide_viewport = True
    target.hide_viewport = False
    target.hide_set(False)
    replacement.hide_viewport = False
    replacement.hide_set(False)
    yield
    before = evaluated(replacement)
    body_before = evaluated(target)
    next_rig.pose.bones[1].rotation_mode = 'XYZ'
    next_rig.pose.bones[1].rotation_euler.y = .65
    bpy.context.scene.frame_set(bpy.context.scene.frame_current)
    after = evaluated(replacement)
    body_after = evaluated(target)
    assert np.max(abs(after-before)) > .08
    assert np.max(abs(body_after-body_before)) > .08
    for _ in range(5):
        yield
    ui.screenshot('rebuild_second_body_posed')
    # Moving the first rig must not move this garment any more.
    first_rig = bpy.data.objects[first_rig_name]
    first_rig.pose.bones[0].location.y = .2
    np.testing.assert_array_equal(evaluated(replacement), after)


def test_finished_mesh_follow_animation_one_undo(ui):
    from unittest.mock import patch
    from animation_samples import garment, playback
    from designblender.blender import animation_cache, finish_animation
    from status_helpers import panel_content

    root, cloth = garment()
    name = root.name
    bpy.context.scene.designblender.body = None
    playback(root, cloth)
    bpy.context.scene.frame_set(2)
    yield from _view(ui)
    ui.region.data.view_location = Vector((.42, 0, 1))
    ui.region.data.view_distance = .8
    sidebar = next(r for r in ui.area.regions if r.type == 'UI')
    with ui.context():
        bpy.ops.ed.undo_push(message='Before Follow Animation')
    yield from _click(ui, *(yield from find_property(ui, sidebar, 'follow_animation()')))
    assert finish_animation.showing(root)
    with patch.object(animation_cache, 'verify', side_effect=AssertionError('cache opened in draw')), \
         patch.object(shape_object, 'read', side_effect=AssertionError('cloth read in draw')):
        content = panel_content(finished_mesh.DESIGNBLENDER_PT_finished_mesh, ui)
    assert any('Finished motion' in text for text, _, _ in content.labels)
    ui.screenshot('follow-animation')
    with ui.context():
        bpy.ops.ed.undo()
    yield
    root = bpy.data.objects[name]
    assert finished_mesh.find(root) is None
    assert animation_cache.enabled(shape_object.find(root))
    with ui.context():
        bpy.ops.ed.redo()
    yield
    root = bpy.data.objects[name]
    assert finish_animation.showing(root)
    assert animation_cache.enabled(finished_mesh.find(root))
    assert not finished_mesh.find(root).hide_viewport

    from test_fabric_panels import _drag_slider
    x, y = yield from find_property(ui, sidebar, 'density')
    value = root.designblender_finish.density
    yield from _drag_slider(ui, x, y, cancel=True)
    bpy.context.scene.frame_set(1)
    assert root.designblender_finish.density == value
    assert finish_animation.showing(root) and root not in animation_cache._staging
    yield from _drag_slider(ui, x, y)
    yield
    assert root.designblender_finish.density != value
    assert not finish_animation.active(root)
