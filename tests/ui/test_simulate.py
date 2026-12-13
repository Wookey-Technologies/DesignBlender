# SPDX-License-Identifier: Apache-2.0
import math
import time

import bpy
import numpy as np

from designblender.blender import drape_record, shape_object, simulate, state, store
from designblender.blender.delaunay import cdt
from designblender.core import meshing
from samples import two_panels


class DESIGNBLENDER_PT_summary_test(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Run Test"
    bl_label = "Simulation"
    draw = simulate.DESIGNBLENDER_PT_simulate.draw


def test_uistart_run_summary_follows_its_garment(ui):
    set_up(distance=.06)
    root = state.root(bpy.context)
    settings = bpy.context.scene.designblender_simulation
    settings.gravity = False
    settings.stop_when_settled = False
    ui.area.ui_type = "VIEW_3D"
    ui.area.spaces.active.show_region_ui = True
    bpy.utils.register_class(DESIGNBLENDER_PT_summary_test)
    try:
        yield
        sidebar = next(r for r in ui.area.regions if r.type == "UI")
        sidebar.active_panel_category = "Run Test"
        start(ui)
        runner = simulate._runner
        bpy.context.window_manager.designblender_fit = 101
        while simulate.running() and (runner.steps < 3 or runner.shown_scale < 1.01 - 1e-8):
            yield
        assert simulate.running(), simulate._message
        with ui.context():
            bpy.ops.designblender.stop_simulation()
        while simulate.running():
            yield
        message = simulate._message
        assert "Pattern fitted to 101%" in message, message
        assert simulate.summary(bpy.context) == message
        ui.screenshot("uistart_summary_current")
        root.name = "Previous garment"
        assert simulate.summary(bpy.context) == message

        with ui.context():
            bpy.ops.designblender.new_garment()
        ui.screenshot("uistart_summary_new_garment")
        assert simulate.summary(bpy.context) == ""
        bpy.context.scene.designblender.garment = root
        assert simulate.summary(bpy.context) == message
        name = root.name
        uid = root.session_uid
        for child in list(root.children_recursive):
            bpy.data.objects.remove(child, do_unlink=True)
        bpy.data.objects.remove(root, do_unlink=True)
        from designblender.core import document
        replacement = store.create(bpy.context, document.new_garment(name))
        bpy.context.scene.designblender.garment = replacement
        assert replacement.session_uid != uid
        assert simulate.summary(bpy.context) == ""
        ui.screenshot("uistart_summary_recreated")
    finally:
        if simulate.running():
            with ui.context():
                bpy.ops.designblender.stop_simulation()
            while simulate.running():
                yield
        settings.gravity = True
        settings.stop_when_settled = True
        bpy.utils.unregister_class(DESIGNBLENDER_PT_summary_test)


def set_up(distance=0.02):
    """Two panels around an egg-shaped body it can rest on, with 6 cm open sides."""
    g = two_panels()
    g.particle_distance = distance
    root = store.create(bpy.context, g)
    bpy.context.scene.designblender.garment = root
    bpy.ops.mesh.primitive_uv_sphere_add(radius=1, location=(0, 0, 0.75), scale=(0.19, 0.16, 0.6))
    bpy.context.scene.designblender.body = bpy.context.object
    mesh = meshing.build(g, cdt)
    opening = 0.03 / 0.21
    angle = opening + mesh.rest[:, 0] / 0.5 * (math.pi - 2 * opening)
    angle = np.where(mesh.vertex_piece == 0, -angle, angle)
    positions = np.column_stack([-0.21 * np.cos(angle), 0.18 * np.sin(angle), 0.75 + mesh.rest[:, 1]])
    shape_object.show(root, mesh, positions)
    bpy.ops.ed.undo_push(message="Set up")
    return mesh


def shape():
    return shape_object.read(shape_object.find(state.root(bpy.context)))


def record():
    return drape_record.read(shape_object.find(state.root(bpy.context)).data)


def gap(mesh):
    p = shape().positions
    return max(np.linalg.norm(p[c.a] - p[c.b], axis=1).max() for c in mesh.chains)


def start(ui):
    with ui.context():
        assert bpy.ops.designblender.simulate("INVOKE_DEFAULT") == {"RUNNING_MODAL"}


def test_simulate_quality_is_one_undo_step(ui):
    from panel_helpers import click_property
    from test_placement_tools import _setup_3d_view
    set_up(distance=.06)
    yield from _setup_3d_view(ui)
    sidebar = next(r for r in ui.area.regions if r.type == 'UI')
    settings = bpy.context.scene.designblender_simulation
    settings.quality = 'NORMAL'
    with ui.context():
        bpy.ops.ed.undo_push(message="Before quality")
    yield from click_property(ui, sidebar, 'quality')
    yield from ui.key('HOME')
    yield from ui.key('RET')
    yield
    assert settings.quality == 'PREVIEW', settings.quality
    ui.screenshot('quality_preview')
    with ui.context():
        bpy.ops.ed.undo()
    yield
    settings = bpy.context.scene.designblender_simulation
    assert settings.quality == 'NORMAL', settings.quality


def test_simulate_stops_and_names_a_blocked_seam(ui):
    from designblender.core import document, sewing
    from samples import add_rectangle
    g = document.new_garment('Blocked sewing')
    g.particle_distance = .03
    a = add_rectangle(g, 'Front', .06, .06)
    b = add_rectangle(g, 'Back', .06, .09)
    for piece in g.pieces:
        piece.state = 'frozen'
    seam = sewing.add_seam(g, [document.Span(a.outline[1].id)], [document.Span(b.outline[3].id, 1., 0.)])
    root = store.create(bpy.context, g)
    bpy.context.scene.designblender.garment = root
    bpy.ops.mesh.primitive_cube_add(size=.01, location=(0, 0, -1))
    bpy.context.scene.designblender.body = bpy.context.object
    bpy.context.object.select_set(False)
    mesh = meshing.build(g, cdt)
    points = np.column_stack((mesh.rest, np.zeros(len(mesh.rest))))
    points[mesh.vertex_piece == 1, 0] += .12
    obj = shape_object.show(root, mesh, points)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.ed.undo_push(message='Blocked seam setup')
    start(ui)
    yield from until(lambda: not simulate.running(), 'a sewing failure')
    assert simulate._message.startswith('Failed: Front and Back'), simulate._message
    assert seam.id in simulate._message and 'different lengths' in simulate._message, simulate._message
    assert '6.0 cm' in simulate._message and '9.0 cm' in simulate._message, simulate._message
    assert record()['settled'] is False
    np.testing.assert_allclose(shape().positions, points, atol=1e-7)
    ui.area.ui_type = 'VIEW_3D'
    ui.area.spaces.active.show_region_ui = True
    yield
    sidebar = next(r for r in ui.area.regions if r.type == 'UI')
    sidebar.active_panel_category = 'DesignBlender'
    with ui.context():
        bpy.ops.view3d.view_axis(type='TOP')
        bpy.ops.view3d.view_selected()
    for _ in range(20):
        yield
    ui.screenshot('sewing_stopped')
    yield from ui.key('ESC')  # Close the seam report before Undo.
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert record() is None, 'The failed drape needs only one Undo'


def until(condition, what, seconds=900):
    """Wait in real time: a busy machine simulates fewer steps per window refresh."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return
        yield
    raise AssertionError("timed out waiting for " + what)


def test_simulate_settles_and_undoes_in_one_step(ui):
    mesh = set_up()
    before = shape().positions
    assert record() is None
    assert gap(mesh) > 0.04
    start(ui)
    yield from until(lambda: simulate._runner and simulate._runner.steps > 30, "the first steps")
    yield
    assert np.abs(shape().positions - before).max() > 0.001, "the view did not update"
    yield from until(lambda: not simulate.running(), "settling")
    assert simulate._message.startswith("Settled"), simulate._message
    saved = record()
    assert saved is not None and saved["settled"] is True, saved
    assert gap(mesh) < 1e-5
    height = shape().positions[:, 2]
    assert 0.65 < height.min() and height.max() < 1.3, "it is not resting on the body"
    ui.area.ui_type = "VIEW_3D"
    ui.area.spaces.active.show_region_ui = True
    yield
    sidebar = next(r for r in ui.area.regions if r.type == "UI")
    sidebar.active_panel_category = "DesignBlender"
    for obj in bpy.context.scene.objects:
        obj.hide_set(obj.name == "Cube")
    with ui.context():
        bpy.ops.view3d.view_axis(type="FRONT")
        bpy.ops.view3d.view_selected()  # the body
    for _ in range(20):  # the view moves smoothly
        yield
    ui.screenshot("simulate")
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert np.allclose(shape().positions, before, atol=1e-6)
    assert record() is None, "undo kept the drape's body"
    with ui.context():
        bpy.ops.ed.redo()
    yield
    assert record() == saved, "redo lost the drape's body"
    assert np.allclose(shape().positions[:, 2], height, atol=1e-6)


def test_escape_stops_and_gravity_changes_live(ui):
    set_up()
    start(ui)
    runner = simulate._runner
    yield from until(lambda: runner.steps > 5, "the first steps")
    bpy.context.scene.designblender_simulation.gravity = False
    yield
    yield
    yield from ui.key("ESC")
    yield from until(lambda: not simulate.running(), "stopping", 200)
    assert simulate._message.startswith("Stopped"), simulate._message
    assert record() is not None and record()["settled"] is False
    assert not runner.alive()
    bpy.context.scene.designblender_simulation.gravity = True


def test_simulate_stop_during_hang_keeps_the_last_checked_batch(ui):
    import threading
    from unittest.mock import patch
    from designblender.solver import sansar_clothfit

    mesh = set_up(distance=.04)
    ui.area.ui_type = 'VIEW_3D'
    ui.area.spaces.active.show_region_ui = True
    ready, resume = threading.Event(), threading.Event()
    latest = []
    solve = sansar_clothfit._Simulation.hang

    def batch(simulation, count):
        positions = solve(simulation, count)
        latest.append(positions)
        ready.set()
        resume.wait()
        return positions

    bpy.utils.register_class(DESIGNBLENDER_PT_summary_test)
    try:
        yield
        sidebar = next(r for r in ui.area.regions if r.type == 'UI')
        sidebar.active_panel_category = 'Run Test'
        with ui.context():
            bpy.ops.view3d.view_axis(type='FRONT')
            bpy.ops.view3d.view_selected()
        with patch.object(sansar_clothfit._Simulation, 'hang', batch):
            start(ui)
            yield from until(lambda: ready.is_set() or not simulate.running(), 'fabric hanging')
            assert ready.is_set() and simulate._runner.hanging, simulate._message
            yield
            ui.screenshot('hanging')
            with ui.context():
                bpy.ops.designblender.stop_simulation()
            resume.set()
            yield from until(lambda: not simulate.running(), 'stop after a batch')
        assert simulate._message.startswith('Stopped'), simulate._message
        assert gap(mesh) < 1e-5 and not record()['settled']
        np.testing.assert_allclose(shape().positions, latest[-1], atol=1e-6)
    finally:
        resume.set()
        bpy.utils.unregister_class(DESIGNBLENDER_PT_summary_test)


def test_editing_the_garment_stops_it(ui):
    set_up()
    start(ui)
    yield from until(lambda: simulate._runner.steps > 5, "the first steps")
    root = state.root(bpy.context)
    garment = store.load(root)
    garment.pieces[0].name = "Changed"
    store.save(root, garment)
    yield from until(lambda: not simulate.running(), "stopping", 200)
    assert "garment changed" in simulate._message, simulate._message


def test_undo_from_the_menu_stops_it_and_keeps_redo(ui):
    set_up()
    before = shape().positions
    bpy.context.scene.designblender.body.location.x = 5
    bpy.ops.ed.undo_push(message="Move body away")
    bpy.context.scene.designblender_simulation.floor = True
    start(ui)
    yield from until(lambda: simulate._runner.steps > 30, "the first steps")
    yield
    runner = simulate._runner
    with ui.context():
        bpy.ops.ed.undo()
    assert not simulate.running() and not runner.alive()
    for _ in range(5):
        yield
    assert np.allclose(shape().positions, before, atol=1e-6), "the solver overwrote the undo"
    with ui.context():
        bpy.ops.ed.redo()
    yield
    assert bpy.context.scene.designblender.body.location.x == 5, "stopping added an undo step"
    bpy.context.scene.designblender_simulation.floor = False


def test_moving_or_deleting_the_body_stops_it(ui):
    for change in ("move", "delete"):
        set_up()
        start(ui)
        yield from until(lambda: simulate._runner.steps > 5, "the first steps")
        target = bpy.context.scene.designblender.body
        if change == "move":
            target.location.x += 0.1
        else:
            target.users_collection[0].objects.unlink(target)
        yield from until(lambda: not simulate.running(), "stopping", 200)
        assert "body changed" in simulate._message, simulate._message


def test_unplaced_garment_is_refused(ui):
    g = two_panels()
    bpy.context.scene.designblender.garment = store.create(bpy.context, g)
    bpy.context.scene.designblender_simulation.floor = True
    with ui.context():
        try:
            bpy.ops.designblender.simulate("INVOKE_DEFAULT")
            raise AssertionError("it started")
        except RuntimeError as error:
            assert "Place at least one piece" in str(error), error
    bpy.context.scene.designblender_simulation.floor = False
    yield


def test_simulate_opens_a_small_overlap_beside_a_seam(ui):
    from designblender.core import checks, document, editing, sewing

    bpy.context.scene.designblender.body = None
    g = document.new_garment('Small overlap')
    g.particle_distance = .04
    a = editing.add_rectangle(g, 'Leg', (0, 0), (.1, .1))
    b = editing.add_rectangle(g, 'Band', (.2, 0), (.3, .1))
    sewing.add_seam(g, [sewing.edge_span(a.outline[1].id, 0)], [sewing.edge_span(b.outline[3].id, 1)])
    root = store.create(bpy.context, g)
    bpy.context.scene.designblender.garment = root
    g = store.load(root)
    mesh = meshing.build(g, cdt)
    positions = np.column_stack([mesh.rest, np.zeros(len(mesh.rest))])
    own = mesh.vertex_piece == 1
    positions[own, 0] += .0996  # each piece is centred on its own origin
    positions[own, 2] = positions[own, 0] - .0498
    assert checks.check_cloth_crossings(positions, mesh.triangles).count
    shape_object.show(root, mesh, positions)
    settings = bpy.context.scene.designblender_simulation
    settings.gravity = False
    saved = root[store.PROPERTY]
    start(ui)
    yield from until(lambda: not simulate.running() or simulate._runner.steps > 3, 'the first steps')
    assert simulate.running(), simulate._message
    yield from ui.key('ESC')
    yield from until(lambda: not simulate.running(), 'stopping', 200)
    assert 'Stopped' in simulate._message, simulate._message
    assert root[store.PROPERTY] == saved
    settings.gravity = True
    yield


def test_simulate_runtime_failure_checks_saved_cloth_and_undoes(ui):
    from unittest.mock import patch
    from mathutils import Euler
    from designblender import solver
    from designblender.blender import check_tools
    from blender.test_start_checks import crossing_garment
    from status_helpers import Layout, panel_picture
    from test_check_tools import _setup_3d_view

    check_tools.clear_state()
    bpy.context.scene.designblender.body = None
    root, _, mesh, crossed = crossing_garment()
    from blender.test_check_tools import _make_cylinder_object
    target = _make_cylinder_object('Distant form')
    target.location.x = 3
    bpy.context.scene.designblender.body = target
    initial = crossed.copy()
    initial[mesh.vertex_piece == 1] += (1, 0, 0)
    cloth = shape_object.show(root, mesh, initial)
    root_name = root.name
    yield from _setup_3d_view(ui, target=(0, 0, 0), distance=.7)
    ui.region.data.view_rotation = Euler((1.1, 0, .6), 'XYZ').to_quaternion()
    error = 'surface checkpoint refused: seed crossing faces 85626 / 85864'

    class FailedStep:
        count = 0

        def step(self, seconds):
            self.count += 1
            if self.count > 1:
                raise solver.SolverError(error)

        def positions(self):
            return crossed.copy()

        def release(self):
            pass

        close = release

    class Backend:
        def start(self, *args):
            return FailedStep()

    checked = []
    original = check_tools.checks.run_all

    def check_saved(*args, **kwargs):
        assert not simulate.running(), 'Checked the live solver instead of the saved result'
        assert record() is not None, 'Checked before saving the drape'
        np.testing.assert_allclose(shape().positions, crossed, atol=1e-7)
        np.testing.assert_array_equal(args[2], shape().positions)
        np.testing.assert_array_equal(args[1].triangles, shape().triangles)
        checked.append(True)
        return original(*args, **kwargs)

    with ui.context():
        bpy.ops.ed.undo_push(message='Before runtime failure')
    with patch.object(simulate.solver, 'backend', return_value=Backend()), \
         patch.object(check_tools.checks, 'run_all', side_effect=check_saved), \
         patch('builtins.print', wraps=print) as logged:
        start(ui)
        yield from until(lambda: not simulate.running(), 'the injected runtime failure')
    assert checked == [True], checked
    assert any(error in str(call) for call in logged.call_args_list), 'Technical detail was not logged'
    assert root_name in simulate._message and 'after 1 step' in simulate._message, simulate._message
    assert '85626' not in simulate._message and 'checkpoint' not in simulate._message, simulate._message
    crossing = next(f for f in check_tools._findings if f.kind == 'cloth_crossing')
    assert crossing.count > 0
    assert check_tools._marks is not None
    assert max(crossing.vertices) < len(cloth.data.vertices)
    assert check_tools.current(bpy.context, root)
    content = Layout()
    with ui.context():
        check_tools.recovery_panel(content, bpy.context)
        check_tools.jump_button(content, bpy.context)
    assert ('designblender.check_garment', 'Check Current Cloth', True) in content.operators
    assert any(text == 'Show Crossing' for _, text, _ in content.operators)
    assert 'Undo to restore before this run.' in ' '.join(text for text, _, _ in content.labels)
    yield from ui.key('ESC')  # Dismiss the error report before opening the panel.
    yield from panel_picture(ui, simulate.DESIGNBLENDER_PT_simulate, '10-after-runtime-failure')
    with ui.context():
        assert bpy.ops.designblender.check_garment() == {'FINISHED'}
        assert bpy.ops.designblender.select_check_finding('EXEC_DEFAULT', True, kind='cloth_crossing') == {'FINISHED'}
    yield
    assert bpy.context.mode == 'EDIT_MESH'
    ui.screenshot('10-after-runtime-crossing-selected')
    with ui.context():
        bpy.ops.ed.undo()  # selection
    yield
    np.testing.assert_allclose(shape().positions, crossed, atol=1e-7)
    with ui.context():
        bpy.ops.ed.undo()  # the failed run, including its saved drape
    yield
    np.testing.assert_allclose(shape().positions, initial, atol=1e-7)
    assert record() is None
    bpy.context.scene.designblender_simulation.gravity = True
