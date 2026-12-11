# SPDX-License-Identifier: Apache-2.0
import math
import time

import bpy
import numpy as np

from designblender.blender import drape_record, shape_object, simulate, state, store
from designblender.blender.delaunay import cdt
from designblender.core import meshing
from samples import two_panels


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


def until(condition, what, seconds=180):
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
