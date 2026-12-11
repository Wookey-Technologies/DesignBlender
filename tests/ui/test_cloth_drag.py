# SPDX-License-Identifier: Apache-2.0
import bpy
import numpy as np
from bpy_extras import view3d_utils
from mathutils import Matrix, Vector

from designblender.blender import shape_object, simulate, store
from designblender.blender.delaunay import cdt
from designblender.core import meshing
from designblender.core.document import new_garment
from samples import add_rectangle
from test_simulate import start, until


def prepare(ui, perspective="ORTHO", body=False, frozen=False):
    for obj in bpy.context.scene.objects:
        obj.hide_set(True)
    g = new_garment("Drag")
    g.particle_distance = 0.01
    piece = add_rectangle(g, "Sheet", 0.4, 0.4)
    if frozen:
        piece.state = "frozen"
    root = store.create(bpy.context, g)
    bpy.context.scene.designblender.garment = root
    bpy.context.scene.designblender.body = None
    mesh = meshing.build(g, cdt)
    positions = np.column_stack([mesh.rest - 0.2, np.ones(len(mesh.rest))])
    obj = shape_object.show(root, mesh, positions)
    if body:
        bpy.ops.mesh.primitive_cube_add(size=0.12, location=(0, 0, 1.2))
        bpy.context.scene.designblender.body = bpy.context.object
    settings = bpy.context.scene.designblender_simulation
    settings.gravity, settings.floor, settings.stop_when_settled = False, False, False
    ui.area.ui_type = "VIEW_3D"
    ui.area.spaces.active.show_region_ui = True
    with ui.context():
        bpy.ops.wm.tool_set_by_id(name="builtin.select_box")
        bpy.ops.view3d.view_axis(type="TOP")
        view = bpy.context.region_data
        view.view_location = (0, 0, 1)
        view.view_distance = 1.2
        view.view_perspective = perspective
        if perspective == "PERSP":
            view.view_rotation = Vector((0.5, -0.7, 0.5)).to_track_quat("Z", "Y")
        bpy.ops.ed.undo_push(message="Cloth ready")
    return obj, mesh, positions


def move(ui, point, area=None, region=None, **modifiers):
    area = area or ui.area
    region = region or ui.region
    with bpy.context.temp_override(window=ui.window, area=area, region=region):
        position = view3d_utils.location_3d_to_region_2d(region, bpy.context.region_data, Vector(point))
    assert position is not None, "point is behind the view"
    ui.at = round(region.x + position.x), round(region.y + position.y)
    ui.send("MOUSEMOVE", "NOTHING", **modifiers)


def press(ui, point=(0, 0, 1), **options):
    move(ui, point, **options)
    yield
    ui.send("LEFTMOUSE", "PRESS")
    yield
    assert simulate._runner._held, "cloth was not picked"


def stop(ui):
    move(ui, (0, 0, 1))
    yield
    yield from ui.key("ESC")
    yield from until(lambda: not simulate.running(), "stopping", 200)
    settings = bpy.context.scene.designblender_simulation
    settings.gravity, settings.stop_when_settled = True, True


def record_grabs(runner):
    grabs = []
    original = runner.grab
    def record(vertices, targets):
        grabs.append((vertices.copy(), targets.copy()))
        original(vertices, targets)
    runner.grab = record
    return grabs


def test_cloth_drag_and_release_in_orthographic_and_perspective(ui):
    for perspective in ("ORTHO", "PERSP"):
        obj, mesh, before = prepare(ui, perspective)
        yield
        start(ui)
        runner = simulate._runner
        grabs = record_grabs(runner)
        yield from until(lambda: runner.state == "settled", "settling")
        yield from press(ui)
        assert runner.state == "running"
        with ui.context():
            normal = np.array(bpy.context.region_data.view_rotation @ Vector((0, 0, 1)))
        delta = np.array([0.06, 0.03, 0.0])
        delta[2] = -np.dot(delta, normal) / normal[2]
        for fraction in (1 / 3, 2 / 3, 1):
            move(ui, delta * fraction + (0, 0, 1))
            yield
        steps = runner.steps
        yield from until(lambda: runner.steps > steps + 240, "the drag")
        yield
        positions = shape_object.read(obj).positions
        patch = np.linalg.norm(mesh.rest - (0.2, 0.2), axis=1) < 0.015
        change = positions[patch] - before[patch]
        vertices, targets = grabs[-1]
        np.testing.assert_allclose(targets - before[vertices],
                                   np.tile(delta, (len(vertices), 1)), atol=0.003)
        assert change[:, 0].min() > 0.02 and change[:, 1].min() > 0.008, "cloth did not follow"
        assert np.abs(change @ normal).max() < 0.01, "drag left the view plane"
        assert runner.state == "running", "held cloth settled"
        ui.send("LEFTMOUSE", "RELEASE")
        yield
        assert not runner._held and simulate.running()
        yield from stop(ui)


def test_cloth_miss_and_body_in_front_keep_selection_working(ui):
    obj, _, _ = prepare(ui, body=True)
    target = bpy.context.scene.designblender.body
    yield
    start(ui)
    runner = simulate._runner
    yield from until(lambda: runner.state == "settled", "settling")
    obj.select_set(True)
    move(ui, (0.35, 0.3, 1))
    yield
    ui.send("LEFTMOUSE", "PRESS")
    yield
    ui.send("LEFTMOUSE", "RELEASE")
    yield
    assert not runner._held
    assert not obj.select_get(), "a miss did not pass through to selection"
    target.select_set(False)
    move(ui, (0, 0, 1.2))
    yield
    ui.send("LEFTMOUSE", "PRESS")
    yield
    ui.send("LEFTMOUSE", "RELEASE")
    yield
    assert not runner._held
    assert target.select_get(), "the body in front did not receive the click"
    yield from stop(ui)


def test_cloth_navigation_and_sidebar_pass_through(ui):
    obj, _, _ = prepare(ui)
    yield
    start(ui)
    runner = simulate._runner
    yield from until(lambda: runner.state == "settled", "settling")
    move(ui, (0, 0, 1))
    yield
    with ui.context():
        view = bpy.context.region_data
        rotation, distance = view.view_rotation.copy(), view.view_distance
    ui.send("MIDDLEMOUSE", "PRESS")
    yield
    ui.at = ui.at[0] + 80, ui.at[1] + 30
    ui.send("MOUSEMOVE", "NOTHING")
    yield
    ui.send("MIDDLEMOUSE", "RELEASE")
    yield
    assert rotation.rotation_difference(view.view_rotation).angle > 0.01, "orbit was swallowed"
    ui.send("WHEELUPMOUSE", "PRESS")
    yield
    assert abs(view.view_distance - distance) > 0.01, "zoom was swallowed"
    assert not runner._held
    obj.select_set(False)
    move(ui, (0, 0, 1), shift=True)
    yield
    ui.send("LEFTMOUSE", "PRESS", shift=True)
    yield
    ui.send("LEFTMOUSE", "RELEASE", shift=True)
    yield
    assert not runner._held and obj.select_get(), "Shift-click selection was swallowed"
    sidebar = next(r for r in ui.area.regions if r.type == "UI")
    ui.at = sidebar.x + 6, sidebar.y + 8  # beside the controls, whichever panel is here
    # Put cloth behind the sidebar, so its controls must win over picking.
    over = view3d_utils.region_2d_to_location_3d(
        ui.region, view, (ui.at[0] - ui.region.x, ui.at[1] - ui.region.y), Vector((0, 0, 1)))
    view.view_location += Vector((0, 0, 1)) - over
    yield
    ui.send("MOUSEMOVE", "NOTHING")
    yield
    ui.send("LEFTMOUSE", "PRESS")
    yield
    ui.send("LEFTMOUSE", "RELEASE")
    yield
    assert not runner._held and simulate.running()
    view.view_location = (0, 0, 1)
    yield
    move(ui, (0, 0, 1))
    yield
    yield from ui.key("N")
    yield from until(lambda: not ui.area.spaces.active.show_region_ui, "closing the sidebar", 60)
    yield from ui.key("N")
    yield from until(lambda: ui.area.spaces.active.show_region_ui, "opening the sidebar", 60)
    yield from stop(ui)


def test_cloth_escape_releases_then_stops(ui):
    prepare(ui)
    yield
    start(ui)
    runner = simulate._runner
    yield from until(lambda: runner.state == "settled", "settling")
    yield from press(ui)
    yield from ui.key("ESC")
    assert not runner._held and simulate.running() and runner.alive()
    ui.send("LEFTMOUSE", "RELEASE")
    yield
    yield from stop(ui)
    assert not runner.alive()


def test_cloth_navigation_while_held_still_releases(ui):
    prepare(ui)
    yield
    start(ui)
    runner = simulate._runner
    yield from until(lambda: runner.state == "settled", "settling")
    yield from press(ui)
    with ui.context():
        view = bpy.context.region_data
        rotation = view.view_rotation.copy()
    ui.send("MIDDLEMOUSE", "PRESS")
    yield
    ui.at = ui.at[0] + 80, ui.at[1] + 30
    ui.send("MOUSEMOVE", "NOTHING")
    yield
    ui.send("LEFTMOUSE", "RELEASE")
    yield
    assert not runner._held, "releasing during navigation left the cloth held"
    ui.send("MIDDLEMOUSE", "RELEASE")
    yield
    assert rotation.rotation_difference(view.view_rotation).angle > 0.01, "orbit was swallowed"
    yield from stop(ui)


def test_cloth_view_gizmo_receives_clicks(ui):
    prepare(ui)
    ui.area.spaces.active.show_region_ui = False
    yield
    with ui.context():
        view = bpy.context.region_data
        rotation = view.view_rotation.copy()
    ui.at = ui.region.x + ui.region.width - 18, ui.region.y + ui.region.height - 102
    over = view3d_utils.region_2d_to_location_3d(
        ui.region, view, (ui.at[0] - ui.region.x, ui.at[1] - ui.region.y), Vector((0, 0, 1)))
    view.view_location += Vector((0, 0, 1)) - over
    yield
    ui.send("MOUSEMOVE", "NOTHING")
    yield
    ui.send("LEFTMOUSE", "PRESS")
    yield
    ui.send("LEFTMOUSE", "RELEASE")
    yield
    assert rotation.rotation_difference(view.view_rotation).angle > 0.01, "test missed the view gizmo"
    with ui.context():
        bpy.ops.view3d.view_axis(type="TOP")
    yield
    start(ui)
    runner = simulate._runner
    yield from until(lambda: runner.state == "settled", "settling")
    ui.send("MOUSEMOVE", "NOTHING")
    yield
    ui.send("LEFTMOUSE", "PRESS")
    yield
    assert not runner._held, "view gizmo click picked the cloth behind it"
    ui.send("LEFTMOUSE", "RELEASE")
    yield
    assert not runner._held
    assert rotation.rotation_difference(view.view_rotation).angle > 0.01, "view gizmo click was swallowed"
    yield from stop(ui)


def test_cloth_lets_go_outside_on_focus_loss_undo_and_stop(ui):
    for action in ("outside", "leave", "focus", "undo", "stop", "change"):
        prepare(ui)
        yield
        start(ui)
        runner = simulate._runner
        yield from until(lambda: runner.state == "settled", "settling")
        yield from press(ui)
        if action in {"outside", "leave"}:
            ui.at = -10, -10
            if action == "outside":
                ui.send("LEFTMOUSE", "RELEASE")
            else:
                ui.send("MOUSEMOVE", "NOTHING")
        elif action == "focus":
            ui.send("WINDOW_DEACTIVATE", "NOTHING")
        elif action == "undo":
            with ui.context():
                bpy.ops.ed.undo()
        elif action == "stop":
            with ui.context():
                bpy.ops.designblender.simulate("INVOKE_DEFAULT")
        else:
            obj = bpy.context.scene.designblender.garment
            garment = store.load(obj)
            garment.pieces[0].name = "Changed"
            store.save(obj, garment)
        yield
        yield from until(lambda: not runner._held, "letting go", 200)
        ui.send("LEFTMOUSE", "RELEASE")
        yield
        if action in {"outside", "leave", "focus"}:
            assert simulate.running()
            yield from stop(ui)
        else:
            yield from until(lambda: not simulate.running(), "stopping", 200)
        assert not runner.alive()


def test_cloth_frozen_piece_passes_through(ui):
    obj, _, _ = prepare(ui, frozen=True)
    yield
    start(ui)
    runner = simulate._runner
    yield from until(lambda: runner.state == "settled", "settling")
    obj.select_set(False)
    move(ui, (0, 0, 1))
    yield
    ui.send("LEFTMOUSE", "PRESS")
    yield
    ui.send("LEFTMOUSE", "RELEASE")
    yield
    assert not runner._held and obj.select_get()
    yield from stop(ui)


def test_cloth_drag_uses_each_quad_view(ui):
    obj, _, positions = prepare(ui)
    rotation = np.array(Matrix.Rotation(0.6, 3, "Y") @ Matrix.Rotation(0.6, 3, "X"))
    positions = (positions - (0, 0, 1)) @ rotation.T + (0, 0, 1)
    shape_object.move(obj, positions)
    yield
    with ui.context():
        bpy.ops.screen.region_quadview()
    yield
    regions = [r for r in ui.area.regions if r.type == "WINDOW"]
    assert len(regions) == 4
    normals = ((0, 0, 1), (1, 0, 0), (0, 1, 0), (1, 1, 1))
    for region, normal in zip(regions, normals):
        with bpy.context.temp_override(window=ui.window, area=ui.area, region=region):
            view = bpy.context.region_data
            view.view_location = (0, 0, 1)
            view.view_rotation = Vector(normal).to_track_quat("Z", "Y")
            view.view_distance = 1.2
            view.view_perspective = "ORTHO"
    yield
    start(ui)
    runner = simulate._runner
    grabs = record_grabs(runner)
    yield from until(lambda: runner.state == "settled", "settling")
    for region, normal in zip(regions, normals):
        yield from press(ui, region=region)
        before = grabs[-1][1]
        ui.at = ui.at[0] + 8, ui.at[1] + 4
        ui.send("MOUSEMOVE", "NOTHING")
        yield
        delta = grabs[-1][1] - before
        assert np.linalg.norm(delta.mean(axis=0)) > 0.005, "quad-view drag did not move"
        # View rays start far away, so rounding alone moves this by up to 0.2 mm.
        assert np.abs(delta @ normal).max() < 1e-3, "drag used another quadrant's view"
        ui.send("LEFTMOUSE", "RELEASE")
        yield
        assert not runner._held
    yield from stop(ui)
    with ui.context():
        bpy.ops.screen.region_quadview()
    yield


def test_cloth_drag_works_in_another_3d_view(ui):
    prepare(ui)
    yield
    with ui.context():
        bpy.ops.screen.area_split(direction="VERTICAL", factor=0.5)
    yield
    areas = [a for a in ui.window.screen.areas if a.type == "VIEW_3D"]
    assert len(areas) == 2
    for area in areas:
        area.spaces.active.show_region_ui = False
        region = next(r for r in area.regions if r.type == "WINDOW")
        with bpy.context.temp_override(window=ui.window, area=area, region=region):
            bpy.ops.view3d.view_axis(type="TOP")
            view = bpy.context.region_data
            view.view_location, view.view_distance = (0, 0, 1), 1.2
    yield
    start(ui)
    runner = simulate._runner
    yield from until(lambda: runner.state == "settled", "settling")
    for area in areas:
        region = next(r for r in area.regions if r.type == "WINDOW")
        yield from press(ui, area=area, region=region)
        ui.at = ui.at[0] + 8, ui.at[1] + 4
        ui.send("MOUSEMOVE", "NOTHING")
        yield
        ui.send("LEFTMOUSE", "RELEASE")
        yield
        assert not runner._held
    yield from stop(ui)
    other = next(a for a in areas if a != ui.area)
    with ui.context():
        bpy.ops.screen.area_join(source_xy=(other.x + other.width // 2, other.y + other.height // 2),
                                 target_xy=(ui.area.x + ui.area.width // 2, ui.area.y + ui.area.height // 2))
    yield


def test_cloth_drag_releases_in_another_window(ui):
    prepare(ui)
    yield
    with ui.context():
        bpy.ops.wm.window_new()
    yield
    window = next(w for w in bpy.context.window_manager.windows if w != ui.window)
    area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
    other = type(ui)(window, area)
    try:
        start(ui)
        runner = simulate._runner
        yield from until(lambda: runner.state == "settled", "settling")
        yield from press(other)
        other.at = other.at[0] + 20, other.at[1] + 10
        other.send("MOUSEMOVE", "NOTHING")
        yield
        other.send("LEFTMOUSE", "RELEASE")
        yield
        assert not runner._held, "releasing in another window left the cloth held"
        yield from press(other)
        yield from other.key("ESC")
        assert not runner._held and simulate.running()
        other.send("LEFTMOUSE", "RELEASE")
        yield
        yield from other.key("ESC")
        yield from until(lambda: not simulate.running(), "stopping from another window", 60)
        yield from other.key("ESC")
        assert not simulate.running(), "Esc started another simulation"
        settings = bpy.context.scene.designblender_simulation
        settings.gravity, settings.stop_when_settled = True, True
    finally:
        with other.context():
            bpy.ops.wm.window_close()
    yield
