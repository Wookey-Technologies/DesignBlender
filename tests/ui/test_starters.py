# SPDX-License-Identifier: Apache-2.0
import math
import tempfile
from pathlib import Path

import bmesh
import bpy
import numpy as np
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Euler, Vector

from designblender.blender import shape_object, starter_tools, state, store
from designblender.core import document
from panel_helpers import click_property


class DESIGNBLENDER_PT_body_picker_test(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Body Test"
    bl_label = "Choose Body First"

    def draw(self, context):
        self.layout.prop(context.scene.designblender, "body")


def test_uistart_choose_body_before_garment(ui):
    _clear_extra_objects()
    avatar = _make_tapered_limb()
    bpy.utils.register_class(DESIGNBLENDER_PT_body_picker_test)
    try:
        yield from _setup_3d_view(ui)
        sidebar = next(r for r in ui.area.regions if r.type == "UI")
        sidebar.active_panel_category = "Body Test"
        yield
        yield
        ui.at = sidebar.x + 115, sidebar.y + sidebar.height - 42
        ui.send("MOUSEMOVE", "NOTHING")
        yield
        yield from ui.key("LEFTMOUSE")
        yield from ui.type("Limb")
        ui.screenshot("uistart_body_picker")
        yield from ui.key("RET")
        assert bpy.context.scene.designblender.body == avatar
        assert state.root(bpy.context) is None
    finally:
        bpy.utils.unregister_class(DESIGNBLENDER_PT_body_picker_test)


def test_starters_add_mannequin_button(ui):
    _clear_extra_objects()
    yield from _setup_3d_view(ui, target=(0, 0, .92), distance=4.5)
    sidebar = next(r for r in ui.area.regions if r.type == "UI")
    yield from click_property(ui, sidebar, "add_mannequin()", x_fraction=.82)
    body = bpy.context.scene.designblender.body
    ui.screenshot("starters_mannequin")
    assert body.name == "Female" and body.find_armature() == body.parent, body
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert bpy.context.scene.designblender.body is None


def test_starters_body_moves_to_simulation_with_an_active_garment(ui):
    from panel_helpers import find_property

    _clear_extra_objects()
    yield from _setup_3d_view(ui)
    sidebar = next(r for r in ui.area.regions if r.type == "UI")
    _, body_y = yield from find_property(ui, sidebar, "body")
    _, starter_y = yield from find_property(ui, sidebar, "starter")
    assert body_y > starter_y
    with ui.context():
        assert bpy.ops.designblender.add_starter(kind="tshirt") == {"FINISHED"}
    yield
    yield
    _, garment_y = yield from find_property(ui, sidebar, "garment")
    _, body_y = yield from find_property(ui, sidebar, "body")
    _, simulate_y = yield from find_property(ui, sidebar, "simulate()")
    assert garment_y > body_y > simulate_y
    ui.screenshot("starters_body_in_simulation")


def test_starters_move_to_body_and_undo(ui):
    from designblender import api

    _clear_extra_objects()
    yield from _setup_3d_view(ui, target=(.22, 0, .45), distance=1.8)
    sidebar = next(r for r in ui.area.regions if r.type == "UI")
    source, target = _make_tapered_limb(), _make_tapered_limb()
    target.location.x = .45
    with ui.context():
        assert api.use_body(source)["ok"]
        placed = api.new_garment("tube", placement={"mode": "around_body", "start": [0, -.1, .55]})
        assert placed["ok"], placed
        bpy.context.view_layer.objects.active = target
        bpy.ops.ed.undo_push(message="Two limbs")
    yield
    yield
    yield from click_property(ui, sidebar, "move_to_body()")
    yield
    ui.screenshot("starters_move_to_body")
    yield from ui.key("RET")
    yield
    assert bpy.context.scene.designblender.body == target
    assert shape_object.read(shape_object.find(state.root(bpy.context))).positions[:, 0].min() > .2
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert bpy.context.scene.designblender.body.name == "Limb"
    assert shape_object.read(shape_object.find(state.root(bpy.context))).positions[:, 0].max() < .2


def test_starters_issue211_measurements_use_garment_units(ui):
    previous_unit = bpy.context.scene.designblender.unit
    try:
        bpy.context.scene.designblender.unit = 'CM'
        with ui.context():
            bpy.ops.designblender.add_starter('EXEC_DEFAULT', True, kind='tube',
                                             start_girth=.36, end_girth=.36, length=.3, ease=.04)
        yield
        operator = bpy.context.window_manager.operators[-1]
        assert operator.bl_idname == 'DESIGNBLENDER_OT_add_starter'
        for unit, factor in (('MM', .001), ('CM', .01), ('IN', .0254)):
            bpy.context.scene.designblender.unit = unit
            assert abs(float(operator.start_girth_display) - .36 / factor) < 1e-4
            operator.length_display = '4'
            assert abs(operator.length - 4 * factor) < 1e-6
        bpy.context.scene.designblender.unit = 'CM'
        ui.move((0, 0))
        yield
        yield from ui.key('F9')
        yield
        ui.screenshot('21-starter-centimeter-measurements')
        yield from ui.key('ESC')
    finally:
        bpy.context.scene.designblender.unit = previous_unit


def test_starters_issue211_explicit_units_redo_and_undo(ui):
    previous_unit = bpy.context.scene.designblender.unit
    _clear_extra_objects()
    try:
        bpy.context.scene.designblender.unit = 'CM'
        with ui.context():
            bpy.ops.ed.undo_push(message='Before measured tube')
            bpy.ops.designblender.add_starter('EXEC_DEFAULT', True, kind='tube',
                                             start_girth=.36, end_girth=.36, length=.3, ease=.04)
        yield
        # Anchor F9 so the same Length field receives actual text events.
        ui.at = (450, 450)
        ui.send('MOUSEMOVE', 'NOTHING')
        yield
        yield from ui.key('F9')
        yield
        for text, meters, display in (('4', .04, '4'), ('5in', .127, '12.7'), ('25mm', .025, '2.5')):
            ui.at = (700, 335)
            ui.send('MOUSEMOVE', 'NOTHING')
            yield
            yield from ui.key('LEFTMOUSE')
            yield from ui.key('A', ctrl=True)
            yield from ui.type(text)
            yield from ui.key('RET')
            yield
            points = ui.garment().pieces[0].points.values()
            height = max(p[1] for p in points) - min(p[1] for p in points)
            assert abs(height - meters) < 1e-6, (text, height, meters)
            assert bpy.context.window_manager.operators[-1].length_display == display
            if text == '5in':
                ui.screenshot('21-starter-explicit-inches-in-centimeters')
        yield from ui.key('ESC')
        with ui.context():
            bpy.ops.ed.undo()
        yield
        assert state.root(bpy.context) is None
        with ui.context():
            bpy.ops.ed.redo()
        yield
        points = ui.garment().pieces[0].points.values()
        assert abs(max(p[1] for p in points) - min(p[1] for p in points) - .025) < 1e-6
    finally:
        bpy.context.scene.designblender.unit = previous_unit


def _setup_3d_view(ui, target=(0.0, 0.0, 0.45), distance=1.6):
    ui.area.ui_type = "VIEW_3D"
    ui.area.spaces.active.show_region_toolbar = False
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
    rv3d.view_rotation = Euler((math.pi / 2.0, 0.0, 0.0), "XYZ").to_quaternion()
    rv3d.view_distance = distance
    yield
    yield


def _screen_of(ui, point3d):
    pt = location_3d_to_region_2d(ui.region, ui.region.data, Vector(point3d))
    assert pt is not None, f"Point {point3d} did not project into the 3D region"
    return round(ui.region.x + pt.x), round(ui.region.y + pt.y)


def _clear_extra_objects():
    for obj in list(bpy.context.scene.objects):
        if obj.name not in {"Cube", "Light", "Camera"}:
            bpy.data.objects.remove(obj, do_unlink=True)
    bpy.context.scene.designblender.garment = None
    bpy.context.scene.designblender.body = None
    state.selection.clear()


def _make_tapered_limb():
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=True, segments=32, radius1=0.11, radius2=0.075, depth=0.65)
    mesh = bpy.data.meshes.new("Limb")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("Limb", mesh)
    obj.location = Vector((0.0, 0.0, 0.45))
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.update()
    return obj


def test_starters_panel_add_save_and_undo(ui):
    _clear_extra_objects()
    with tempfile.TemporaryDirectory() as tmp:
        starter_tools._custom_starters_dir = Path(tmp)
        try:
            yield from _setup_3d_view(ui, target=(0.0, 0.0, 0.4), distance=1.8)
            sidebar = next(r for r in ui.area.regions if r.type == "UI")
            # Body field is drawn at the top of the Starters panel.
            import inspect
            src = inspect.getsource(starter_tools.DESIGNBLENDER_PT_starters.draw)
            assert src.index('"body"') < src.index('"starter"'), "Body field must appear above Starter dropdown"
            bpy.context.scene.designblender_starters.starter = "poncho"
            yield
            ui.screenshot("starters_panel_before")

            with ui.context():
                bpy.ops.ed.undo_push(message="Before starter")
                assert bpy.ops.designblender.add_starter("INVOKE_DEFAULT", True, kind="poncho") == {"FINISHED"}
            yield
            root = state.root(bpy.context)
            assert root is not None
            assert bpy.context.scene.designblender.garment == root
            g = ui.garment()
            assert len(g.pieces) == 2 and len(g.seams) == 2
            assert shape_object.find(root) is not None
            ui.screenshot("starters_panel_added")

            # Save as a reusable starter and confirm it appears in saved list.
            with ui.context():
                assert bpy.ops.designblender.save_starter(name="Quick Poncho") == {"FINISHED"}
            yield
            saved = starter_tools.list_saved_starters()
            assert len(saved) == 1 and saved[0][0] == "Quick Poncho"

            # One undo step removes the added starter.
            with ui.context():
                bpy.ops.ed.undo()
            yield
            assert state.root(bpy.context) is None
        finally:
            starter_tools._custom_starters_dir = None
            ui.area.spaces.active.show_region_ui = False


def test_starters_around_body_click_drag_and_escape(ui):
    _clear_extra_objects()
    limb = _make_tapered_limb()
    bpy.context.scene.designblender.body = limb
    yield from _setup_3d_view(ui, target=(0.0, 0.0, 0.45), distance=1.5)
    ui.area.spaces.active.show_region_ui = False
    yield

    p_start = _screen_of(ui, (0.0, -0.098, 0.30))
    p_mid = _screen_of(ui, (0.0, -0.090, 0.45))
    p_end = _screen_of(ui, (0.0, -0.082, 0.60))

    # 1. Start Around Body Part, hover over limb, then ESC cancels cleanly.
    with ui.context():
        assert bpy.ops.designblender.starter_around_body("INVOKE_DEFAULT", kind="tube") == {"RUNNING_MODAL"}
    yield
    ui.at = p_start
    ui.send("MOUSEMOVE", "NOTHING")
    yield
    ui.screenshot("starters_around_hover")
    yield from ui.key("ESC")
    yield
    assert state.root(bpy.context) is None

    # 2. Click and drag along the tapered limb to create a tapered tube in one undo step.
    with ui.context():
        bpy.ops.ed.undo_push(message="Before around drag")
        assert bpy.ops.designblender.starter_around_body("INVOKE_DEFAULT", kind="tube") == {"RUNNING_MODAL"}
    yield
    ui.at = p_start
    ui.send("MOUSEMOVE", "NOTHING")
    yield
    ui.send("LEFTMOUSE", "PRESS")
    yield
    for pt in (p_mid, p_end):
        ui.at = pt
        ui.send("MOUSEMOVE", "NOTHING")
        yield
    ui.screenshot("starters_around_drag")
    ui.send("LEFTMOUSE", "RELEASE")
    yield
    yield

    root = state.root(bpy.context)
    assert root is not None, "Around Body Part did not create a starter garment"
    g = ui.garment()
    assert len(g.pieces) == 4 and len(g.seams) == 4
    shape = shape_object.read(shape_object.find(root))
    # Tube wraps around the limb between z ~ 0.30 and z ~ 0.60.
    assert shape.positions[:, 2].min() < 0.35 and shape.positions[:, 2].max() > 0.55
    ui.screenshot("starters_around_created")

    # One undo step removes the whole starter.
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert state.root(bpy.context) is None


def test_starters_around_body_needs_a_closed_loop_on_the_skin(ui):
    _clear_extra_objects()
    mesh = bpy.data.meshes.new("Open sheet")
    mesh.from_pydata([(-.2, 0, .2), (.2, 0, .2), (.2, 0, .7), (-.2, 0, .7)], [], [(0, 1, 2, 3)])
    sheet = bpy.data.objects.new("Open sheet", mesh)
    bpy.context.collection.objects.link(sheet)
    bpy.context.scene.designblender.body = sheet
    yield from _setup_3d_view(ui)
    objects = set(bpy.data.objects)
    with ui.context():
        assert bpy.ops.designblender.starter_around_body("INVOKE_DEFAULT", kind="tube") == {"RUNNING_MODAL"}
    yield
    ui.at = _screen_of(ui, (.05, 0., .45))
    ui.send("MOUSEMOVE", "NOTHING")
    yield
    ui.screenshot("starters_no_closed_loop")
    yield from ui.key("LEFTMOUSE")
    yield from ui.key("ESC")
    assert state.root(bpy.context) is None
    assert set(bpy.data.objects) == objects


def test_starters_around_body_tail_drag(ui):
    import odd_avatars

    _clear_extra_objects()
    avatar = odd_avatars.build("four legs")
    click, end = avatar.parts["tail"]
    yield from _setup_3d_view(ui, target=click, distance=.58)
    ui.area.spaces.active.show_region_ui = False
    ui.region.data.view_rotation = Vector((-.5, -.5, .8)).to_track_quat('Z', 'Y')
    yield
    with ui.context():
        assert bpy.ops.designblender.starter_around_body("INVOKE_DEFAULT", kind="tube") == {"RUNNING_MODAL"}
    yield
    ui.at = _screen_of(ui, click)
    ui.send("MOUSEMOVE", "NOTHING")
    yield
    ui.send("LEFTMOUSE", "PRESS")
    yield
    ui.at = _screen_of(ui, end)
    ui.send("MOUSEMOVE", "NOTHING")
    yield
    ui.screenshot("starters_tail_drag")
    ui.send("LEFTMOUSE", "RELEASE")
    yield
    root = state.root(bpy.context)
    assert root is not None
    axis = np.array(root.matrix_world)[:3, 2]
    assert axis @ Vector((-.23, 0., -.10)).normalized() > .97
    assert root.location.x < -.57
    # The start ring tilts away from the click. The cuff must still
    # end at the release, even after the flat panels move off the joint.
    positions = shape_object.read(shape_object.find(root)).positions
    assert abs(((positions - end) @ axis).max()) < .012
    ui.screenshot("starters_tail_created")


def test_starters_around_body_drag_past_the_tip(ui):
    _clear_extra_objects()
    bpy.context.scene.designblender.body = _make_tapered_limb()
    yield from _setup_3d_view(ui, distance=2.)
    ui.area.spaces.active.show_region_ui = False
    yield
    objects = set(bpy.data.objects)
    with ui.context():
        assert bpy.ops.designblender.starter_around_body("INVOKE_DEFAULT", kind="tube") == {"RUNNING_MODAL"}
    yield
    ui.at = _screen_of(ui, (0., -.098, .30))
    ui.send("LEFTMOUSE", "PRESS")
    yield
    # First find a valid end ring, then move beyond the tip before releasing.
    for z in (.55, .9):
        ui.at = _screen_of(ui, (0., -.08, z))
        ui.send("MOUSEMOVE", "NOTHING")
        yield
    ui.send("LEFTMOUSE", "RELEASE")
    yield
    assert state.root(bpy.context) is None
    assert set(bpy.data.objects) == objects


def test_starters_uncovered_body_mark_before_a_garment_exists(ui):
    import odd_avatars
    from designblender.blender import check_tools

    _clear_extra_objects()
    odd_avatars.build("six limbs")
    bpy.context.scene.designblender_starters.starter = "tshirt"
    yield from _setup_3d_view(ui, target=(.18, 0., .9), distance=3.3)
    with ui.context():
        try:
            bpy.ops.designblender.add_starter("INVOKE_DEFAULT", kind="tshirt")
        except RuntimeError as error:
            assert "arm guides" in str(error) and "opening" in str(error)
        else:
            raise AssertionError("Extra limbs need their own openings")
    yield
    yield
    assert state.root(bpy.context) is None
    assert check_tools.guide_miss(bpy.context) is not None
    ui.screenshot("starters_missing_opening")
    ui.at = _screen_of(ui, (0., 0., .9))
    yield from ui.key("ESC")
    assert check_tools.guide_miss(bpy.context) is None

    # The Manual at Cursor button must also work with the marks dismissed.
    sidebar = next(r for r in ui.area.regions if r.type == "UI")
    yield from click_property(ui, sidebar, lambda path: "manual_placement=True" in path)
    root = state.root(bpy.context)
    assert root is not None and not store.load(root).guides


def test_starters_manual_cursor_and_refusal_undo(ui):
    _clear_extra_objects()
    limb = _make_tapered_limb()
    bpy.context.scene.designblender.body = limb
    bpy.context.scene.designblender_starters.starter = "tshirt"
    bpy.context.scene.cursor.location = (0.7, 0, 0.4)
    yield from _setup_3d_view(ui, target=(0.4, 0, 0.4), distance=2.5)
    with ui.context():
        try:
            bpy.ops.designblender.add_starter("INVOKE_DEFAULT", kind="tshirt")
        except RuntimeError as error:
            assert "Manual at Cursor" in str(error) and "G/R/S" in str(error)
        else:
            raise AssertionError("An unsupported body must refuse automatic placement")
    yield
    assert state.root(bpy.context) is None
    with ui.context():
        bpy.ops.ed.undo_push(message="Before manual starter")
        assert bpy.ops.designblender.add_starter(
            "INVOKE_DEFAULT", True, kind="tshirt", manual_placement=True) == {"FINISHED"}
    yield
    root = state.root(bpy.context)
    assert root is not None
    assert np.allclose(root.location, (0.7, 0, 0.4))
    assert not store.load(root).guides
    ui.screenshot("starters_manual_cursor")
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert state.root(bpy.context) is None
    assert bpy.context.scene.designblender.body.name == "Limb"


def test_starters_fitted_trousers_and_undo(ui):
    from blender.test_placement_tools import make_remeshed_body

    _clear_extra_objects()
    yield from _setup_3d_view(ui, target=(0., 0., .65), distance=2.2)
    bpy.context.scene.designblender_starters.starter = 'trousers'
    with ui.context():
        make_remeshed_body(location=(0., 0., 0.))
        bpy.ops.ed.undo_push(message='Before trousers')
        assert bpy.ops.designblender.add_starter('INVOKE_DEFAULT', True, kind='trousers') == {'FINISHED'}
    yield
    g = ui.garment()
    assert len(g.pieces) == 4 and len(g.seams) == 6
    assert len(g.attachments) == 1 and g.attachments[0].region == 'waist'
    operator = bpy.context.window_manager.operators[-1]
    assert operator.thigh_girth > operator.hem_girth
    for field in ('waist_girth', 'hip_girth', 'outseam', 'inseam', 'hem_girth', 'ease'):
        value = float(getattr(operator, field + '_display'))
        assert math.isclose(value * state.length_unit(bpy.context)[1], getattr(operator, field), rel_tol=1e-6)
    ui.at = (95, 450)
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    yield from ui.key('F9')
    yield
    # Change Hem Girth without losing the fitted thigh measurement.
    thigh = operator.thigh_girth
    ui.at = (330, 313)
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    yield from ui.key('LEFTMOUSE')
    yield from ui.key('A', ctrl=True)
    yield from ui.type('42cm')
    yield from ui.key('RET')
    yield
    operator = bpy.context.window_manager.operators[-1]
    assert math.isclose(operator.hem_girth, .42, abs_tol=1e-6)
    assert math.isclose(operator.thigh_girth, thigh)
    assert len(ui.garment().attachments) == 1
    ui.screenshot('starters_trousers')
    yield from ui.key('ESC')
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert state.root(bpy.context) is None
    assert bpy.context.scene.designblender.body.name == 'Mannequin'


def test_starters_hooded_jacket_and_undo(ui):
    _clear_extra_objects()
    yield from _setup_3d_view(ui, target=(0.0, 0.0, 0.0), distance=2.4)
    bpy.context.scene.designblender_starters.starter = 'hooded_jacket'
    yield
    with ui.context():
        bpy.ops.ed.undo_push(message='Before jacket')
        assert bpy.ops.designblender.add_starter('INVOKE_DEFAULT', True, kind='hooded_jacket') == {'FINISHED'}
    yield
    g = ui.garment()
    assert len(g.pieces) == 11 and len(g.seams) == 21
    assert sum(s.zipper is not None for s in g.seams) == 1
    operator = bpy.context.window_manager.operators[-1]
    for field in starter_tools._JACKET_FIELDS:
        value = float(getattr(operator, field + "_display"))
        assert math.isclose(value * state.length_unit(bpy.context)[1], getattr(operator, field), rel_tol=1e-6)
    ui.screenshot('starters_hooded_jacket')
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert state.root(bpy.context) is None
    ui.area.spaces.active.show_region_ui = False


def test_starters_patch_pockets_and_undo(ui):
    _clear_extra_objects()
    settings = bpy.context.scene.designblender_starters
    settings.starter = 'hooded_jacket'
    yield from _setup_3d_view(ui, target=(0, 0, 0), distance=2.4)
    sidebar = next(r for r in ui.area.regions if r.type == 'UI')
    assert not settings.pockets
    ui.screenshot('starters_pockets_before')
    yield from click_property(ui, sidebar, 'pockets', x_fraction=.25)
    yield from click_property(ui, sidebar, 'add_starter()', x_fraction=.25)
    yield
    g = ui.garment()
    assert {p.name for p in g.pieces if p.name.endswith(' Pocket')} == {'Left Pocket', 'Right Pocket'}
    ui.screenshot('starters_patch_pockets')
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert state.root(bpy.context) is None
    bpy.context.scene.designblender_starters.pockets = False
    ui.area.spaces.active.show_region_ui = False


def test_starters_shirt_fold_and_undo(ui):
    _clear_extra_objects()
    bpy.context.scene.designblender_starters.starter = 'shirt'
    bpy.context.scene.cursor.location = (.3, -.1, .2)
    yield from _setup_3d_view(ui, target=(.3, -.1, 1.3), distance=2.1)
    with ui.context():
        bpy.ops.ed.undo_push(message='Before shirt')
        assert bpy.ops.designblender.add_starter('INVOKE_DEFAULT', True, kind='shirt') == {'FINISHED'}
    yield
    root = state.root(bpy.context)
    assert np.allclose(root.location, (.3, -.1, .2))
    g = ui.garment()
    assert len(g.pieces) == 11 and sum(b.fastened for p in g.pieces for b in p.buttons) == 7
    mesh, positions, _ = shape_object.starting_shape(root, g)
    collar = next(p for p in g.pieces if p.name == 'Collar')
    own = mesh.vertex_piece == mesh.pieces.index(collar.id)
    assert np.linalg.norm(positions[own, :2].mean(0) - (.3, -.1)) < .03
    assert np.ptp(positions[own, 2]) < .11
    operator = bpy.context.window_manager.operators[-1]
    for field in starter_tools._SHIRT_FIELDS:
        value = float(getattr(operator, field + "_display"))
        assert math.isclose(value * state.length_unit(bpy.context)[1], getattr(operator, field), rel_tol=1e-6)
    ui.screenshot('starters_shirt')
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert state.root(bpy.context) is None
    ui.area.spaces.active.show_region_ui = False


def test_starters_fitted_shirt_pocket_redo_and_undo(ui):
    import odd_avatars
    from designblender.core import curves, editing

    def intake(pocket):
        pieces = {p.name: p for p in ui.garment().pieces}
        assert ('Left Pocket' in pieces) == pocket
        front = pieces['Left Front']
        side = editing.edge_curve(front, front.outline[2])
        return side[[0, -1], 0].mean() - curves.evaluate(side, .5)[0]

    _clear_extra_objects()
    yield from _setup_3d_view(ui, target=(0., 0., 1.1), distance=2.1)
    with ui.context():
        bpy.context.scene.designblender.body = odd_avatars.narrow_waist(odd_avatars.person())
        bpy.context.view_layer.update()
        bpy.ops.ed.undo_push(message='Before fitted shirt')
        assert bpy.ops.designblender.add_starter('INVOKE_DEFAULT', True, kind='shirt') == {'FINISHED'}
    yield
    fitted = intake(False)
    assert fitted > .01
    ui.at = (95, 450)
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    yield from ui.key('F9')
    yield
    ui.screenshot('starters_shirt_redo')
    # Toggle Chest Pocket twice on the original Add.
    ui.at = (120, 402)
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    yield from ui.key('LEFTMOUSE')
    yield
    assert abs(intake(True)) < 1e-6
    yield from ui.key('LEFTMOUSE')
    yield
    assert math.isclose(intake(False), fitted, abs_tol=1e-6)
    yield from ui.key('ESC')
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert state.root(bpy.context) is None
    ui.area.spaces.active.show_region_ui = False


def test_starters_moved_shirt_guides_and_undo(ui):
    _clear_extra_objects()
    bpy.context.scene.cursor.location = (-.5, 0, 0)
    yield from _setup_3d_view(ui, target=(.5, 0, 1.2), distance=2.5)
    with ui.context():
        assert bpy.ops.designblender.add_starter(kind='shirt', manual_placement=True) == {'FINISHED'}
    yield
    bpy.context.scene.designblender_placement.show_guides = True
    root = state.root(bpy.context)
    before = shape_object.read(shape_object.find(root)).positions
    with ui.context():
        bpy.ops.ed.undo_push(message='Before moving the shirt')
        assert bpy.ops.transform.translate('EXEC_DEFAULT', True, value=(1, 0, 0)) == {'FINISHED'}
    yield
    root = state.root(bpy.context)
    for guide in ui.garment().guides:
        assert np.allclose(shape_object.manual_transform(root, guide.id).translation, (1, 0, 0))
    ui.screenshot('starters_moved_shirt_guides')
    with ui.context():
        bpy.ops.ed.undo()
    yield
    root = state.root(bpy.context)
    np.testing.assert_allclose(shape_object.read(shape_object.find(root)).positions, before, atol=1e-6)
    for guide in ui.garment().guides:
        assert np.allclose(shape_object.manual_transform(root, guide.id), np.eye(4))
    bpy.context.scene.designblender_placement.show_guides = False
    ui.area.spaces.active.show_region_ui = False
