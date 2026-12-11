# SPDX-License-Identifier: Apache-2.0
import bpy
import gpu
import numpy as np
import time
from types import SimpleNamespace

from designblender.blender import fit_map, shape_object, simulate, state, store
from designblender.blender.delaunay import cdt
from designblender.core import meshing
from samples import two_panels
from test_placement_tools import _screen_of, _setup_3d_view
from test_simulate import set_up, start, until


def shown(ui):
    with ui.context():
        return fit_map.current(bpy.context)


def test_fit_map_tube_all_maps_pointer_fit_stop_edit_undo(ui):
    garment = two_panels()
    garment.name = 'Stretched tube'
    garment.particle_distance = .025
    for piece in garment.pieces:
        piece.state = 'frozen'
    root = store.create(bpy.context, garment)
    bpy.context.scene.designblender.garment = root
    mesh = meshing.build(garment, cdt)
    angle = mesh.rest[:, 0] / .5 * np.pi * np.where(mesh.vertex_piece == 0, 1, -1)
    radius = .16 + .025 * np.sin(mesh.rest[:, 1] / .6 * np.pi)
    positions = np.column_stack((radius * np.cos(angle), radius * np.sin(angle), .6 + mesh.rest[:, 1] * 1.2))
    obj = shape_object.show(root, mesh, positions)
    bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=.145, depth=1.1, location=(0, 0, .95))
    target = bpy.context.object
    target.name = 'Tube body'
    bpy.context.scene.designblender.body = target
    for other in bpy.context.scene.objects:
        other.hide_set(other not in {root, obj, target})
    bpy.context.scene.designblender_placement.show_guides = False
    settings = bpy.context.scene.designblender_simulation
    settings.gravity, settings.stop_when_settled = False, False
    maps = bpy.context.scene.designblender_fit_map
    maps.mode = 'STRETCH'
    yield from _setup_3d_view(ui, target=(0, 0, .95), distance=1.6)
    ui.area.spaces.active.overlay.show_overlays = True
    with ui.context():
        bpy.ops.ed.undo_push(message='Before tube fit map')
    start(ui)
    yield from until(lambda: shown(ui) is not None and shown(ui).batch is not None, 'stretch drawing')
    display = shown(ui)
    assert 20 < display.values.min() < display.values.max() < 22
    # A visible point on the +Y side, away from the seam and body caps.
    ui.at = _screen_of(ui, (0, .185, .96))
    ui.send('MOUSEMOVE', 'NOTHING')
    yield from until(lambda: display.hover is not None, 'fit under the pointer')
    assert 20 < display.hover[0] < 22, display.hover
    for mode in ('STRETCH', 'ALONG', 'ACROSS', 'DISTANCE'):
        maps.mode = mode
        yield from until(lambda: display.batch is not None, mode + ' drawing')
        with ui.context():
            bpy.ops.wm.redraw_timer(type='DRAW_WIN', iterations=1)
            before = gpu.state.depth_test_get(), gpu.state.depth_mask_get(), gpu.state.blend_get()
            fit_map.draw()
            assert before == (gpu.state.depth_test_get(), gpu.state.depth_mask_get(), gpu.state.blend_get())
        ui.send('MOUSEMOVE', 'NOTHING')
        yield from until(lambda: display.hover is not None, mode + ' pointer reading')
        assert ('mm' if mode == 'DISTANCE' else '%') in display.hover[1]
        if mode == 'DISTANCE':
            assert 39 < display.hover[0] < 41, display.hover
        ui.screenshot('fit-map-tube-' + mode.lower())
    maps.mode = 'STRETCH'
    for background, color in (('light', (1, 1, 1)), ('dark', (.01, .01, .01))):
        ui.area.spaces.active.shading.background_type = 'WORLD'
        bpy.context.scene.world.color = color
        yield
        ui.screenshot('fit-map-tube-' + background)
    bpy.context.window_manager.designblender_fit = 90
    yield from until(lambda: simulate._runner.shown_scale == .9, 'Fit 90%')
    yield from until(lambda: display.values is not None and display.values.min() > 33, 'tightness after Fit')
    ui.screenshot('fit-map-tube-fit')
    with ui.context():
        bpy.ops.designblender.stop_simulation()
    yield from until(lambda: not simulate.running(), 'stopped fit map')
    assert shown(ui) is display and display.stopped
    saved = display.values.copy()
    yield
    np.testing.assert_array_equal(display.values, saved)
    maps.mode = 'OFF'
    yield
    assert display.values is None and display.batch is None
    maps.mode = 'STRETCH'
    yield from until(lambda: display.batch is not None, 'stopped fit map restored')
    ui.screenshot('fit-map-tube-stopped')
    obj = shape_object.find(state.root(bpy.context))
    obj.data.vertices[0].co.x += .02
    obj.data.update()
    yield
    assert shown(ui) is None
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert fit_map._display is None
    maps = bpy.context.scene.designblender_fit_map
    maps.mode = 'OFF'
    settings = bpy.context.scene.designblender_simulation
    settings.gravity, settings.stop_when_settled = True, True


def test_fit_map_depth_occlusion_and_ten_thousand_point_frame_cost(ui):
    garment = two_panels()
    root = store.create(bpy.context, garment)
    bpy.context.scene.designblender.garment = root
    bpy.context.scene.designblender.body = None
    x, y = np.meshgrid(np.arange(50), np.arange(100))
    rest = np.column_stack((x.ravel(), y.ravel())) * .005
    a = (x[:-1, :-1] + y[:-1, :-1] * 50).ravel()
    triangles = np.concatenate((np.column_stack((a, a + 1, a + 51)),
                                np.column_stack((a, a + 51, a + 50))))
    points = np.column_stack(((rest[:, 0] - .1225) * 1.1, np.full(5000, .02), .6 + rest[:, 1] * 1.1))
    back = points.copy()
    back[:, 0] *= 1.2 / 1.1
    back[:, 1] = -.02
    back[:, 2] = .6 + rest[:, 1] * 1.2
    positions = np.concatenate((points, back))
    mesh = meshing.GarmentMesh([p.id for p in garment.pieces], np.tile(rest, (2, 1)),
        np.repeat((0, 1), 5000), np.concatenate((triangles, triangles + 5000)),
        np.repeat((0, 1), len(triangles)), [], {})
    obj = shape_object.show(root, mesh, positions)
    bpy.ops.mesh.primitive_cube_add(size=.08, location=(0, .1, .9))
    blocker = bpy.context.object
    for other in bpy.context.scene.objects:
        other.hide_set(other not in {root, obj, blocker})
    yield from _setup_3d_view(ui, target=(0, 0, .9), distance=1.3)
    ui.area.spaces.active.overlay.show_overlays = True
    fit_map.begin(root, obj, SimpleNamespace(metric=mesh.rest[mesh.triangles], triangles=mesh.triangles),
                  mesh, positions, [])
    maps = bpy.context.scene.designblender_fit_map
    maps.mode, maps.stretch = 'STRETCH', 20
    display = shown(ui)
    yield from until(lambda: display.batch is not None, '10,000 point map')
    samples = []

    def sample():
        if bpy.context.area == ui.area:
            fb = gpu.state.active_framebuffer_get()
            colors = []
            for point in ((.08, .02, .9), (0, .1, .9)):
                x, y = _screen_of(ui, point)
                colors.append(tuple(fb.read_color(x - ui.region.x, y - ui.region.y, 1, 1, 4, 0, 'FLOAT')[0][0]))
            samples.append(colors)

    handler = bpy.types.SpaceView3D.draw_handler_add(sample, (), 'WINDOW', 'POST_PIXEL')
    try:
        with ui.context():
            bpy.ops.wm.redraw_timer(type='DRAW_WIN', iterations=2)
        assert samples
        front, hidden = np.asarray(samples[-1])[:, :3]
        # The front is green/blue, while the back is yellow and must stay hidden.
        assert front[2] > front[0] + .1, front
        assert np.linalg.norm(front - hidden) > .15, (front, hidden)
        first = front.copy()
        with ui.context():
            bpy.ops.wm.redraw_timer(type='DRAW_WIN', iterations=4)
        for swatches in samples:
            np.testing.assert_allclose(swatches[0][:3], first, atol=.01)
        ui.screenshot('fit-map-depth')
    finally:
        bpy.types.SpaceView3D.draw_handler_remove(handler, 'WINDOW')
    # Include measurement, colors, batch upload and legend for each new frame.
    ui.at = (0, 0)
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    seconds = []
    with ui.context():
        for step in range(25):
            changed = positions + (0, 0, step * 1e-6)
            shape_object.move(obj, changed)
            started = time.perf_counter()
            display.update(obj, changed, 1)
            updated = time.perf_counter() - started
            bpy.context.view_layer.update()
            started = time.perf_counter()
            fit_map.draw()
            fit_map.draw_legend()
            seconds.append(updated + time.perf_counter() - started)
    median = np.median(seconds[5:])
    print(f'Fit map shown frame: 10,000 points, median {median * 1000:.2f} ms', flush=True)
    assert median < .005, median
    ui.at = _screen_of(ui, (.08, .02, .9))
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    seconds = []
    with ui.context():
        for step in range(25):
            changed = positions + (0, 0, step * 1e-6)
            shape_object.move(obj, changed)
            started = time.perf_counter()
            display.update(obj, changed, 1)
            updated = time.perf_counter() - started
            bpy.context.view_layer.update()
            started = time.perf_counter()
            fit_map.draw()
            fit_map.draw_legend()
            seconds.append(updated + time.perf_counter() - started)
    median = np.median(seconds[5:])
    print(f'Fit map with pointer: 10,000 points, median {median * 1000:.2f} ms', flush=True)
    assert median < .005, median
    maps.mode = 'OFF'
    fit_map.clear()


def test_fit_map_distance_follows_moving_cloth_frames(ui):
    set_up(distance=.05)
    root = state.root(bpy.context)
    obj = shape_object.find(root)
    body = bpy.context.scene.designblender.body
    for other in bpy.context.scene.objects:
        other.hide_set(other not in {root, obj, body})
    settings = bpy.context.scene.designblender_simulation
    settings.gravity, settings.floor, settings.stop_when_settled = True, False, False
    maps = bpy.context.scene.designblender_fit_map
    maps.mode = 'DISTANCE'
    yield from _setup_3d_view(ui, target=(0, 0, .9), distance=2)
    ui.area.spaces.active.overlay.show_overlays = True
    start(ui)
    revisions = set()

    def measured():
        if bpy.context.area != ui.area:
            return
        display = fit_map.current(bpy.context)
        if display is not None and display.batch is not None:
            np.testing.assert_array_equal(display.positions, simulate._operator.drag.positions)
            assert display.key == (display.revision, 'DISTANCE')
            revisions.add(display.revision)

    handler = bpy.types.SpaceView3D.draw_handler_add(measured, (), 'WINDOW', 'POST_PIXEL')
    try:
        yield from until(lambda: len(revisions) >= 3, 'distance on three moving cloth frames', seconds=30)
    finally:
        bpy.types.SpaceView3D.draw_handler_remove(handler, 'WINDOW')
    with ui.context():
        bpy.ops.designblender.stop_simulation()
    yield from until(lambda: not simulate.running(), 'stopping moving fit map')
    yield from until(lambda: shown(ui) is not None and shown(ui).batch is not None, 'stopped distance map')
    assert shown(ui).stopped
    maps.mode = 'OFF'
    settings.stop_when_settled = True
