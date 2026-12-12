# SPDX-License-Identifier: Apache-2.0
import math

import bmesh
import bpy
import numpy as np
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Euler, Vector

from designblender.blender import body, drape_record, placement_tools, shape_object, state, store
from designblender.core import document, editing, placement
from designblender.core.document import Pair
from blender.test_placement_tools import make_standing_body
from panel_helpers import find_property


def test_uistart_review_select_whole_garment_in_local_view(ui):
    _make_scene(ui)
    yield from _setup_3d_view(ui)
    root = state.root(bpy.context)
    cloth = shape_object.find(root)
    for obj in bpy.context.selected_objects:
        obj.select_set(False)
    cloth.select_set(True)
    bpy.context.view_layer.objects.active = cloth
    with ui.context():
        bpy.ops.view3d.localview(frame_selected=False)
    yield
    try:
        assert not root.visible_get(viewport=ui.area.spaces.active)
        with ui.context():
            root.hide_set(True)
            assert not bpy.ops.designblender.select_whole_garment.poll()
            assert bpy.context.view_layer.objects.active == cloth
            root.hide_set(False)
            assert bpy.ops.designblender.select_whole_garment() == {'FINISHED'}
        assert root.visible_get(viewport=ui.area.spaces.active)
        with ui.context():
            assert bpy.context.selected_objects == [root]
            assert bpy.context.view_layer.objects.active == root
        ui.at = ui.region.x + ui.region.width // 3, ui.region.y + ui.region.height // 2
        ui.send('MOUSEMOVE', 'NOTHING')
        yield
        yield from ui.key('G')
        yield from ui.key('X')
        yield from ui.type('0.2')
        yield from ui.key('RET')
        assert abs(root.location.x - .2) < 1e-6
        ui.screenshot('uistart_review_local_view_transform')
        yield from ui.key('Z', oskey=True)
        yield
        assert abs(state.root(bpy.context).location.x) < 1e-6
    finally:
        with ui.context():
            if ui.area.spaces.active.local_view:
                bpy.ops.view3d.localview(frame_selected=False)
        yield


def test_uistart_select_whole_garment_and_transform(ui):
    _make_scene(ui)
    yield from _setup_3d_view(ui)
    root = state.root(bpy.context)
    cloth = shape_object.find(root)
    for obj in bpy.context.selected_objects:
        obj.select_set(False)
    cloth.select_set(True)
    bpy.context.view_layer.objects.active = cloth
    ui.screenshot("uistart_whole_garment_target")
    with ui.context():
        assert bpy.ops.designblender.select_whole_garment() == {"FINISHED"}
    assert bpy.context.view_layer.objects.active == root
    assert bpy.context.selected_objects == [root]
    ui.at = ui.region.x + ui.region.width // 3, ui.region.y + ui.region.height // 2
    ui.send("MOUSEMOVE", "NOTHING")
    yield
    before = np.array(cloth.matrix_basis)
    yield from ui.key("G")
    yield from ui.key("X")
    yield from ui.type("0.2")
    yield from ui.key("RET")
    assert abs(root.location.x - .2) < 1e-6
    assert np.allclose(cloth.matrix_basis, before)
    yield from ui.key("R")
    yield from ui.key("Z")
    yield from ui.type("37")
    yield from ui.key("RET")
    yield from ui.key("S")
    yield from ui.type("0.75")
    yield from ui.key("RET")
    assert np.allclose(root.scale, (.75, .75, .75))
    assert abs(root.rotation_euler.z - math.radians(37)) < 1e-6
    ui.screenshot("uistart_whole_garment_transformed")
    yield from ui.key("Z", oskey=True)
    yield
    assert np.allclose(state.root(bpy.context).scale, (1, 1, 1))


def _setup_3d_view(ui, target=(0.0, 0.0, 1.15), distance=2.2):
    ui.area.ui_type = "VIEW_3D"
    ui.area.spaces.active.show_region_toolbar = True
    ui.area.spaces.active.show_region_ui = True
    yield
    sidebar = next(r for r in ui.area.regions if r.type == "UI")
    sidebar.active_panel_category = "DesignBlender"
    for obj in bpy.context.scene.objects:
        if obj.name in {"Cube", "Light", "Camera"}:
            obj.hide_set(True)
    rv3d = ui.region.data
    rv3d.view_perspective = "PERSP"
    rv3d.view_location = Vector(target)
    # Look from +Y toward -Y so a +Y-facing body faces the camera.
    rv3d.view_rotation = Euler((math.pi / 2.0, 0.0, math.pi), "XYZ").to_quaternion()
    rv3d.view_distance = distance
    yield
    yield


def _screen_of(ui, point3d):
    pt = location_3d_to_region_2d(ui.region, ui.region.data, Vector(point3d))
    assert pt is not None, f"Point {point3d} did not project into the 3D region"
    return round(ui.region.x + pt.x), round(ui.region.y + pt.y)


def _drag_pixels(ui, start_px, end_px, **modifiers):
    ui.at = start_px
    ui.send("MOUSEMOVE", "NOTHING", **modifiers)
    yield
    ui.send("LEFTMOUSE", "PRESS", **modifiers)
    yield
    for frac in (0.33, 0.67, 1.0):
        ui.at = (
            round(start_px[0] + (end_px[0] - start_px[0]) * frac),
            round(start_px[1] + (end_px[1] - start_px[1]) * frac),
        )
        ui.send("MOUSEMOVE", "NOTHING", **modifiers)
        yield
    ui.send("LEFTMOUSE", "RELEASE", **modifiers)
    yield


def _make_scene(ui, paired=False):
    for obj in list(bpy.context.scene.objects):
        if obj.name not in {"Cube", "Light", "Camera"}:
            bpy.data.objects.remove(obj, do_unlink=True)
    body_obj = make_standing_body("TestBody", facing_y=1)
    bpy.context.scene.designblender.body = body_obj
    bpy.context.scene.designblender_placement.facing = "AUTO"
    bpy.context.scene.designblender_placement.show_guides = True

    garment = document.new_garment("Garment")
    garment.particle_distance = 0.03
    if paired:
        first = editing.add_rectangle(garment, "Left", (-0.10, -0.15), (0.10, 0.15))
        second = editing.duplicate_pieces(garment, [first.id], (0.3, 0.0))[0]
        second.name = "Right"
        match = {a: b for a, b in zip(first.points, second.points)}
        for a, b in zip(first.points, second.points):
            x, y = first.points[a]
            second.points[b] = (-x, y)
        for ea, eb in zip(first.outline, second.outline):
            match[ea.id] = eb.id
        garment.pairs.append(Pair(garment.new_id("pair"), first.id, second.id, True, True, match))
    else:
        first = editing.add_rectangle(garment, "Front", (-0.15, -0.20), (0.15, 0.20))
        second = editing.add_rectangle(garment, "Back", (0.25, -0.20), (0.55, 0.20))

    root = store.create(bpy.context, garment)
    bpy.context.scene.designblender.garment = root
    state.selection.clear()

    with ui.context():
        assert bpy.ops.designblender.fit_guides() == {"FINISHED"}
    g = store.load(root)
    torso = next(guide for guide in g.guides if guide.name == "Torso")
    if paired:
        state.selection.add(first.id)
        with ui.context():
            assert bpy.ops.designblender.place_on_guide(guide_id=torso.id, side="FRONT") == {"FINISHED"}
        bpy.context.scene.designblender_placement.around = math.radians(60.0)
    else:
        state.selection.add(first.id)
        with ui.context():
            assert bpy.ops.designblender.place_on_guide(guide_id=torso.id, side="FRONT") == {"FINISHED"}
        state.selection.clear()
        state.selection.add(second.id)
        with ui.context():
            assert bpy.ops.designblender.place_on_guide(guide_id=torso.id, side="BACK") == {"FINISHED"}
        state.selection.clear()
        state.selection.add(first.id)
    with ui.context():
        bpy.ops.ed.undo_push(message="Ready")
    return root, first.id, second.id


def _shape():
    return shape_object.read(shape_object.find(state.root(bpy.context)))


def test_place_piece_drag_turn_escape_and_undo(ui):
    _, front_id, back_id = _make_scene(ui, paired=False)
    yield from _setup_3d_view(ui)
    with ui.context():
        bpy.ops.wm.tool_set_by_id(name="designblender.place_piece_tool")
    yield

    g0 = ui.garment()
    orig_around = g0.piece(front_id).placement.around
    orig_height = g0.piece(front_id).placement.height
    orig_tilt = g0.piece(front_id).placement.tilt
    orig_positions = _shape().positions.copy()
    obj = shape_object.find(state.root(bpy.context))
    snapshot = body.read(bpy.context, bpy.context.scene.designblender.body)
    drape_record.write(obj.data, snapshot, orig_positions, True)
    record = drape_record.read(obj.data)
    with ui.context():
        bpy.ops.ed.undo_push(message="Stored drape")
    front_center = placement.positions(g0, g0.piece(front_id), np.array([[0.0, 0.0]]))[0]
    start_px = _screen_of(ui, front_center)

    # 1. Slide piece over guide; back piece stays untouched.
    yield from _drag_pixels(ui, start_px, (start_px[0] + 70, start_px[1] + 55))
    g1 = ui.garment()
    assert state.selection == {front_id}, state.selection
    assert abs(g1.piece(front_id).placement.around - orig_around) > 0.1
    assert abs(g1.piece(front_id).placement.height - orig_height) > 0.03
    assert math.isclose(g1.piece(front_id).placement.tilt, orig_tilt, abs_tol=1e-6)
    shape1 = _shape()
    assert drape_record.read(shape_object.find(state.root(bpy.context)).data) is None
    back_mask = shape1.vertex_piece == shape1.pieces.index(back_id)
    assert np.allclose(shape1.positions[back_mask], orig_positions[back_mask], atol=1e-5)

    # 2. One undo step restores both document and 3D shape.
    with ui.context():
        bpy.ops.ed.undo()
    yield
    g_undo = ui.garment()
    assert math.isclose(g_undo.piece(front_id).placement.around, orig_around, abs_tol=1e-6)
    assert math.isclose(g_undo.piece(front_id).placement.height, orig_height, abs_tol=1e-6)
    assert np.allclose(_shape().positions, orig_positions, atol=1e-5)
    assert drape_record.read(shape_object.find(state.root(bpy.context)).data) == record

    # 3. ESC mid-drag restores both document and 3D shape.
    from animation_samples import playback
    from designblender.blender import animation_cache, finish_animation
    root = state.root(bpy.context)
    playback(root, shape_object.find(root))
    finish, _ = finish_animation.follow(root)
    yield
    ui.screenshot('place_before')
    ui.at = start_px
    ui.send("MOUSEMOVE", "NOTHING")
    yield
    ui.send("LEFTMOUSE", "PRESS")
    yield
    ui.at = (start_px[0] + 70, start_px[1] + 55)
    ui.send("MOUSEMOVE", "NOTHING")
    yield
    # Live preview updated the 3D mesh before cancelling.
    assert np.abs(_shape().positions - orig_positions).max() > 0.01
    ui.screenshot('place_preview')
    shape_object.find(state.root(bpy.context)).name = "Renamed during placement"
    yield from ui.key("ESC")
    g_esc = ui.garment()
    assert math.isclose(g_esc.piece(front_id).placement.around, orig_around, abs_tol=1e-6)
    assert math.isclose(g_esc.piece(front_id).placement.height, orig_height, abs_tol=1e-6)
    assert np.allclose(_shape().positions, orig_positions, atol=1e-5)
    assert drape_record.read(shape_object.find(state.root(bpy.context)).data) == record
    assert finish_animation.showing(root) and animation_cache.enabled(finish)
    ui.screenshot('place_escaped')

    # 4. Shift-drag turns (tilts) the piece; one undo step restores it.
    yield from _drag_pixels(ui, start_px, (start_px[0] + 50, start_px[1]), shift=True)
    g_turn = ui.garment()
    assert not finish_animation.active(root)
    assert abs(g_turn.piece(front_id).placement.tilt - orig_tilt) > 0.4
    assert math.isclose(g_turn.piece(front_id).placement.around, orig_around, abs_tol=1e-6)
    assert math.isclose(g_turn.piece(front_id).placement.height, orig_height, abs_tol=1e-6)
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert math.isclose(ui.garment().piece(front_id).placement.tilt, orig_tilt, abs_tol=1e-6)


def test_paired_piece_drag_mirrors_and_toggles_guides(ui):
    root, left_id, right_id = _make_scene(ui, paired=True)
    yield from _setup_3d_view(ui)
    with ui.context():
        bpy.ops.wm.tool_set_by_id(name="designblender.place_piece_tool")
    yield

    g0 = ui.garment()
    left_center = placement.positions(g0, g0.piece(left_id), np.array([[0.0, 0.0]]))[0]
    start_px = _screen_of(ui, left_center)

    yield from _drag_pixels(ui, start_px, (start_px[0] - 40, start_px[1] + 40))
    g1 = ui.garment()
    assert abs(g1.piece(left_id).placement.height - g0.piece(left_id).placement.height) > 0.02
    assert math.isclose(g1.piece(right_id).placement.height, g1.piece(left_id).placement.height, abs_tol=1e-6)
    # Mirror across X=0: partner's center has opposite X and same Y, Z.
    c_l = placement.positions(g1, g1.piece(left_id), np.array([[0.0, 0.0]]))[0]
    c_r = placement.positions(g1, g1.piece(right_id), np.array([[0.0, 0.0]]))[0]
    assert np.allclose(c_r, (-c_l[0], c_l[1], c_l[2]), atol=1e-5)

    # Toggle guide drawing off and back on without errors.
    bpy.context.scene.designblender_placement.show_guides = False
    yield
    bpy.context.scene.designblender_placement.show_guides = True
    yield
    ui.screenshot("placement_ui")


def test_panel_slider_drag_is_one_undo_step(ui):
    yield from _panel_slider_transaction(ui, guided=False)


def test_guided_panel_slider_drag_is_one_undo_step(ui):
    yield from _panel_slider_transaction(ui, guided=True)


def _panel_slider_transaction(ui, guided):
    _, front_id, _ = _make_scene(ui, paired=False)
    yield from _setup_3d_view(ui)
    sidebar = next(r for r in ui.area.regions if r.type == "UI")
    # Other panels leave this editor scrolled; the field search starts at the top.
    ui.at = (sidebar.x + 80, sidebar.y + 80)
    ui.send("MOUSEMOVE", "NOTHING")
    yield
    for _ in range(35):
        ui.send("WHEELUPMOUSE", "PRESS")
        yield
    if not guided:
        with ui.context():
            bpy.ops.designblender.place_free()
            bpy.ops.ed.undo_push(message='Free placement ready')
    yield
    orig_place = ui.garment().piece(front_id).placement
    assert (orig_place.guide is not None) == guided
    orig_positions = _shape().positions.copy()
    if guided:
        # Bring the optional guide section below the placement summary into view.
        for _ in range(4):
            ui.send('WHEELDOWNMOUSE', 'PRESS')
            yield
        _, y = yield from find_property(ui, sidebar, 'remove_placement()')
        ui.at = sidebar.x + 60, y - 77
        ui.send('MOUSEMOVE', 'NOTHING')
        yield
        yield
        yield from ui.key('LEFTMOUSE')
    ui.at = sidebar.x + 80, sidebar.y + 80
    for _ in range(30 if guided else 10):
        ui.send('WHEELDOWNMOUSE', 'PRESS')
        yield
    if guided:
        ui.screenshot('placement_guided_fields_ready')
    field = 'height' if guided else 'location'
    x_start, y = yield from find_property(ui, sidebar, field)
    yield from _drag_pixels(ui, (x_start, y), (x_start + 70, y))
    assert ui.garment().piece(front_id).placement != orig_place
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert ui.garment().piece(front_id).placement == orig_place, \
        "Dragging a placement field took more than one undo step"
    assert np.allclose(_shape().positions, orig_positions, atol=1e-5)
    ui.screenshot("placement_guided_slider_fields" if guided else "placement_slider_fields")

    root = state.root(bpy.context)
    obj = shape_object.find(root)
    shape_object.move(obj, _shape().positions + (0, 0, 0.5))
    original = _shape().positions.copy()
    text = root[store.PROPERTY]
    mesh = obj.data
    count = len(bpy.data.meshes)
    with ui.context():
        bpy.ops.ed.undo_push(message="Deformed cloth")
    yield
    ui.at = (x_start, y)
    ui.send("MOUSEMOVE", "NOTHING")
    yield
    ui.send("LEFTMOUSE", "PRESS")
    yield
    ui.at = (x_start + 35, y)
    ui.send("MOUSEMOVE", "NOTHING")
    yield
    ui.at = (x_start + 70, y)
    ui.send("MOUSEMOVE", "NOTHING")
    yield
    assert state.root(bpy.context)[store.PROPERTY] != text
    yield from ui.key("ESC")
    ui.send("LEFTMOUSE", "RELEASE")
    yield
    assert state.root(bpy.context)[store.PROPERTY] == text
    np.testing.assert_array_equal(_shape().positions, original)
    assert obj.data == mesh and len(bpy.data.meshes) == count
    ui.screenshot('placement_after_escape' if guided else 'free_after_escape')

    yield from _drag_pixels(ui, (x_start, y), (x_start + 70, y))
    committed = state.root(bpy.context)[store.PROPERTY]
    positions = _shape().positions.copy()
    assert committed != text
    assert len(bpy.data.meshes) == count
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert state.root(bpy.context)[store.PROPERTY] == text
    assert placement_tools._field_edit is None
    np.testing.assert_array_equal(_shape().positions, original)
    with ui.context():
        bpy.ops.ed.redo()
    yield
    assert state.root(bpy.context)[store.PROPERTY] == committed
    assert placement_tools._field_edit is None
    np.testing.assert_array_equal(_shape().positions, positions)
    assert len(bpy.data.meshes) == count


def test_choose_piece_does_not_insert_an_empty_undo_step(ui):
    _, front, _ = _make_scene(ui)
    yield from _setup_3d_view(ui)
    root = state.root(bpy.context)
    initial = store.load(root).name
    g = store.load(root)
    g.name = 'Edited garment'
    store.save(root, g, undo_message='Rename garment')
    state.selection.add(front)
    with ui.context():
        assert bpy.ops.designblender.choose_placement_piece('EXEC_DEFAULT', True) == {'FINISHED'}
    yield
    assert not state.selection
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert ui.garment().name == initial, 'Choose Piece inserted an empty undo step'


def test_placement_crossing_frames_leaves_the_other_panel_in_place(ui):
    root, front, back = _make_scene(ui)
    yield from _setup_3d_view(ui)
    scene = bpy.context.scene
    root.keyframe_insert(data_path='location', frame=1)
    root.location.x = .5
    root.keyframe_insert(data_path='location', frame=2)
    scene.frame_set(1)
    with ui.context():
        bpy.ops.wm.tool_set_by_id(name='designblender.place_piece_tool')
    yield
    cloth = shape_object.find(root)
    shape = _shape()
    other = shape.vertex_piece == shape.pieces.index(back)
    local = shape_object.local_positions(cloth)[other]
    g = store.load(root)
    center = placement.positions(g, g.piece(front), np.array([[0., 0.]]))[0]
    x, y = ui.at = _screen_of(ui, center)
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    ui.send('LEFTMOUSE', 'PRESS')
    yield
    for frame, dx in ((1, 20), (2, 40)):
        scene.frame_set(frame)
        ui.at = x + dx, y
        ui.send('MOUSEMOVE', 'NOTHING')
        yield
        assert state._preview
        np.testing.assert_array_equal(shape_object.local_positions(cloth)[other], local)
    ui.send('LEFTMOUSE', 'RELEASE')
    yield
    assert root.location.x == .5
    assert store.load(root).piece(front).placement != g.piece(front).placement
    scene.frame_set(1)
    np.testing.assert_array_equal(shape_object.local_positions(cloth)[other], local)


def test_placement_empty_click_after_delete_keeps_paint_and_adds_no_undo(ui):
    from designblender.core import sewing
    root, front, back = _make_scene(ui)
    yield from _setup_3d_view(ui)
    g = store.load(root)
    sewing.add_seam(g, [document.Span(g.piece(front).outline[1].id)],
                    [document.Span(g.piece(back).outline[3].id, 1, 0)])
    store.save(root, g)
    cloth = shape_object.sync(root, g)
    cloth.vertex_groups.new(name='Paint').add([0], .75, 'REPLACE')
    cloth.data.attributes.new('Brush', 'FLOAT', 'POINT').data[0].value = .5
    state.selection.clear()
    state.selection.add(back)
    with ui.context():
        bpy.ops.wm.tool_set_by_id(name='designblender.place_piece_tool')
        bpy.ops.ed.undo_push(message='Paint')
        assert bpy.ops.designblender.delete('EXEC_DEFAULT', True) == {'FINISHED'}
    yield
    mesh = cloth.data
    ui.at = ui.region.x + ui.region.width // 3, ui.region.y + 80
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    yield from ui.key('LEFTMOUSE')
    assert cloth.data == mesh and shape_object.piece_ids(root) == {front}
    assert cloth.vertex_groups['Paint'].weight(0) == .75
    assert mesh.attributes['Brush'].data[0].value == .5
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert shape_object.piece_ids(state.root(bpy.context)) == {front, back}


def test_placement_deleted_surface_is_removed_before_picking(ui):
    root, front, _ = _make_scene(ui)
    yield from _setup_3d_view(ui)
    g = store.load(root)
    start = _screen_of(ui, placement.positions(g, g.piece(front), np.array([[0, 0]]))[0])
    editing.delete_pieces(g, [front])
    store.save(root, g)
    with ui.context():
        bpy.ops.wm.tool_set_by_id(name="designblender.place_piece_tool")
    yield
    ui.at = start
    ui.send("MOUSEMOVE", "NOTHING")
    yield
    ui.send("LEFTMOUSE", "PRESS")
    yield
    ui.send("LEFTMOUSE", "RELEASE")
    yield
    assert front not in shape_object.piece_ids(root)
    assert front not in state.selection
    assert state._preview is None


def test_placement_can_drag_a_hand_edited_quad(ui):
    root, front, _ = _make_scene(ui)
    yield from _setup_3d_view(ui)
    bpy.context.scene.designblender_placement.wrap = 0
    obj = shape_object.find(root)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    # Choose two front-facing triangles near the center of the front piece.
    edge = min((e for e in bm.edges if len(e.link_faces) == 2
                and all(v.co.y > 0 for v in e.verts)),
               key=lambda e: sum(v.co.x ** 2 + (v.co.z - 1.15) ** 2 for v in e.verts))
    bmesh.ops.dissolve_edges(bm, edges=[edge], use_verts=False, use_face_split=False)
    bm.to_mesh(obj.data)
    bm.free()
    poly = next(p for p in obj.data.polygons if len(p.vertices) == 4)
    center = sum((obj.data.vertices[v].co for v in poly.vertices), Vector()) / 4
    start = _screen_of(ui, obj.matrix_world @ center)
    around = store.load(root).piece(front).placement.around
    with ui.context():
        bpy.ops.wm.tool_set_by_id(name="designblender.place_piece_tool")
    yield
    yield from _drag_pixels(ui, start, (start[0] + 50, start[1] + 30))
    assert abs(store.load(root).piece(front).placement.around - around) > 0.05
    assert any(len(p.vertices) == 4 for p in obj.data.polygons)


def test_placement_drag_refreshes_changed_pattern(ui):
    root, front, back = _make_scene(ui)
    yield from _setup_3d_view(ui)
    original = _shape()
    g = store.load(root)
    editing.scale_pieces(g, [front], (2, 1), (0, 0))
    store.save(root, g)
    start = _screen_of(ui, placement.positions(g, g.piece(front), np.array([[0, 0]]))[0])
    with ui.context():
        bpy.ops.wm.tool_set_by_id(name="designblender.place_piece_tool")
    yield
    yield from _drag_pixels(ui, start, (start[0] + 50, start[1] + 30))
    mesh, expected, _ = shape_object.starting_shape(root, store.load(root), reset=[front])
    actual = _shape()
    np.testing.assert_allclose(actual.rest, mesh.rest, atol=1e-7)
    own = actual.vertex_piece == actual.pieces.index(front)
    np.testing.assert_allclose(actual.positions[own], expected[own], atol=1e-6)
    np.testing.assert_array_equal(actual.positions[actual.vertex_piece == actual.pieces.index(back)],
                                  original.positions[original.vertex_piece == original.pieces.index(back)])


def test_placement_sansar_and_checks_panels_at_default_width(ui):
    from mathutils import Euler
    from designblender.core import stitches

    garment = document.new_garment("Garment")
    front = editing.add_rectangle(garment, "Front", (-0.25, -0.3), (0.25, 0.3))
    back = editing.add_rectangle(garment, "Back", (0.4, -0.3), (0.9, 0.3))
    front.placement = document.Placement(
        location=(0.0, -0.18, 1.23),
        rotation=tuple(Euler((math.radians(90), math.radians(12.5), math.radians(45.25))).to_quaternion()),
    )
    back.placement = document.Placement(location=(0.0, 0.18, 1.23))
    stitches.add_stitch(garment, [front.outline[0].id])
    root = store.create(bpy.context, garment)
    bpy.context.scene.designblender.garment = root
    shape_object.sync(root, garment)

    yield from _setup_3d_view(ui)
    sidebar = next(r for r in ui.area.regions if r.type == "UI")
    with ui.context():
        bpy.ops.designblender.check_garment()

    # None selected: shows Placing (none selected) + Piece list + 1.23 m position.
    state.selection.clear()
    yield
    yield
    ui.screenshot("placement_panel_none_selected")

    # Both selected: shows "Placing: Front, Back".
    state.selection.update([front.id, back.id])
    yield
    yield
    ui.screenshot("placement_panel_multi_selected")

    # Scroll down to Checks and Sansar Export at default sidebar width.
    ui.at = (sidebar.x + sidebar.width // 2, sidebar.y + sidebar.height // 2)
    for _ in range(25):
        ui.send("WHEELDOWNMOUSE", "PRESS")
        yield
    yield
    ui.screenshot("sansar_and_checks_panels")
    for _ in range(25):
        ui.send("WHEELUPMOUSE", "PRESS")
        yield
    ui.area.spaces.active.show_region_ui = False
    yield


def test_placement_target_switch_preserves_point_selection_and_whole_garment_transform(ui):
    root, front, back = _make_scene(ui, paired=False)
    yield from _setup_3d_view(ui)
    sidebar = next(r for r in ui.area.regions if r.type == 'UI')
    g = ui.garment()
    point = next(iter(g.piece(front).points))
    state.selection.clear()
    state.selection.update((front, back, point))
    bpy.context.scene.designblender_placement.piece = back
    yield
    yield
    ui.screenshot('placement_selected_target')
    ui.at = yield from find_property(ui, sidebar, 'choose_placement_piece()')
    yield from ui.key('LEFTMOUSE')
    assert state.selection == {point}, 'Choose Piece must only clear whole-piece selection'
    assert [p.id for p in placement_tools._target_pieces(bpy.context, ui.garment())] == [back]
    ui.screenshot('placement_chosen_target')
    before = root[store.PROPERTY]
    front_place = ui.garment().piece(front).placement
    ui.at = yield from find_property(ui, sidebar, 'place_free()')
    yield from ui.key('LEFTMOUSE')
    assert ui.garment().piece(back).placement.guide is None
    assert ui.garment().piece(front).placement == front_place
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert state.root(bpy.context)[store.PROPERTY] == before
    ui.at = yield from find_property(ui, sidebar, 'select_whole_garment()')
    yield from ui.key('LEFTMOUSE')
    root = state.root(bpy.context)
    assert bpy.context.view_layer.objects.active == root
    assert bpy.context.selected_objects == [root]
    ui.at = ui.region.x + 150, ui.region.y + 150
    yield from ui.key('G')
    yield from ui.key('Z')
    yield from ui.type('0.2')
    yield from ui.key('RET')
    assert abs(root.location.z - .2) < 1e-6
    ui.screenshot('placement_whole_garment')
