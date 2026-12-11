# SPDX-License-Identifier: Apache-2.0
import bpy
import gpu
import numpy as np
import time
from gpu_extras.batch import batch_for_shader
from types import SimpleNamespace
from unittest.mock import patch

from designblender.blender import fit_map, shape_object, simulate, state, store
from designblender.blender.delaunay import cdt
from designblender.core import meshing
from samples import two_panels
from test_placement_tools import _screen_of, _setup_3d_view
from test_simulate import set_up, start, until


def shown(ui):
    with ui.context():
        return fit_map.current(bpy.context)


def pixels(ui, points, legend):
    samples = []

    def read():
        if bpy.context.area == ui.area:
            fb = gpu.state.active_framebuffer_get()
            coords = [(x - ui.region.x, y - ui.region.y) for x, y in
                      (_screen_of(ui, p) for p in points)] + legend
            samples.append(np.array([fb.read_color(x, y, 1, 1, 4, 0, 'FLOAT')[0][0][:3]
                                     for x, y in coords]))

    handler = bpy.types.SpaceView3D.draw_handler_add(read, (), 'WINDOW', 'POST_PIXEL')
    try:
        with ui.context():
            bpy.ops.wm.redraw_timer(type='DRAW_WIN', iterations=2)
        assert samples, 'No viewport pixels were read'
        return samples[-1]
    finally:
        bpy.types.SpaceView3D.draw_handler_remove(handler, 'WINDOW')


def test_fit_map_cloth_pixels_match_legend_and_folds_keep_shading(ui):
    garment = two_panels()
    root = store.create(bpy.context, garment)
    bpy.context.scene.designblender.garment = root
    rest, positions, triangles = [], [], []
    centers = []
    for i, extension in enumerate((0, .1, .2, .2)):
        x = (i - 1.5) * .21
        corners = np.array(((-.08, -.08), (.08, -.08), (.08, .08), (-.08, .08)))
        p = np.column_stack((corners[:, 0] + x, np.full(4, .14), corners[:, 1] + .9))
        if i == 3:
            p[:, 1] += corners[:, 0]
            corners[:, 0] *= np.sqrt(2)
        rest.extend(corners / (1 + extension))
        positions.extend(p)
        triangles.extend(((4 * i, 4 * i + 1, 4 * i + 2), (4 * i, 4 * i + 2, 4 * i + 3)))
        centers.append(p.mean(0))
    mesh = meshing.GarmentMesh([garment.pieces[0].id], np.array(rest), np.zeros(16, int),
                               np.array(triangles), np.zeros(8, int), [], {})
    obj = shape_object.show(root, mesh, np.array(positions))
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, -.4, .9))
    target = bpy.context.object
    bpy.context.scene.designblender.body = target
    for other in bpy.context.scene.objects:
        other.hide_set(other not in {root, obj, target})
    bpy.context.scene.designblender_placement.show_guides = False
    yield from _setup_3d_view(ui, target=(0, 0, .9), distance=1.8)
    ui.region.data.view_perspective = 'ORTHO'
    ui.area.spaces.active.overlay.show_overlays = True
    maps = bpy.context.scene.designblender_fit_map
    maps.mode = 'STRETCH'
    maps.stretch = maps.along = maps.across = 20
    for mode in ('STRETCH', 'ALONG', 'ACROSS'):
        maps.mode = mode
        yield from until(lambda: shown(ui).batch is not None, mode + ' pixel swatches')
        swatches = pixels(ui, centers, [(41, 105), (184, 105), (327, 105)])
        np.testing.assert_allclose(swatches[:3], swatches[4:], atol=.012)
        shade = .75 + .25 / np.sqrt(2)
        np.testing.assert_allclose(swatches[3], swatches[2] * shade, atol=.012)
        assert np.linalg.norm(swatches[3] - swatches[2]) > .04, swatches
    maps.mode = 'DISTANCE'
    maps.distance = 20
    yield from until(lambda: shown(ui).batch is not None, 'distance pixel swatches')
    display = shown(ui)
    np.testing.assert_allclose(display.values[:12], 40, atol=1e-4)
    swatches = pixels(ui, centers[:3], [(327, 105)])
    np.testing.assert_allclose(swatches[:3], np.repeat(swatches[3:], 3, axis=0), atol=.012)
    ui.screenshot('fit-map-legend-pixels')
    maps.mode = 'OFF'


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
    assert shown(ui) is not display
    with ui.context():
        bpy.ops.ed.undo()
    yield
    yield from until(lambda: shown(ui) is not None and shown(ui).batch is not None, 'fit map after Undo')
    maps = bpy.context.scene.designblender_fit_map
    maps.mode = 'OFF'
    settings = bpy.context.scene.designblender_simulation
    settings.gravity, settings.stop_when_settled = True, True


def cost(obj, display, positions, name, look=False):
    """How many times longer a map frame takes than a plain drawing of the same cloth.

    With look, the map finds the cloth under the pointer, and the plain work casts one ray.
    """
    triangles = display.mesh.triangles
    program = gpu.shader.from_builtin('SMOOTH_COLOR')

    def ours(points):
        started = time.perf_counter()
        display.update(obj, points, 1)
        updated = time.perf_counter() - started
        bpy.context.view_layer.update()
        if look:
            fit_map._spot = None
        started = time.perf_counter()
        fit_map.draw()
        fit_map.draw_legend()
        return updated + time.perf_counter() - started

    def plain(points):
        display.update(obj, points, 1)
        bpy.context.view_layer.update()
        depsgraph = bpy.context.evaluated_depsgraph_get()
        started = time.perf_counter()
        corners = points[triangles]
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        shades = np.ones((len(points), 4), np.float32)
        for k in range(3):
            shades[:, k] = np.bincount(triangles.ravel(), np.repeat(normals[:, k], 3), len(points))
        batch_for_shader(program, 'TRIS', {'pos': points.astype(np.float32), 'color': shades},
                         indices=triangles.astype(np.int32)).draw(program)
        if look:
            assert bpy.context.scene.ray_cast(depsgraph, (.08, -1, .9), (0, 1, 0))[0]
        return time.perf_counter() - started

    seconds = []
    for step in range(60):
        pair = []
        for work in (ours, plain):
            points = positions + (0, 0, (len(seconds) * 2 + len(pair)) * 1e-6)
            shape_object.move(obj, points)
            pair.append(work(points))
        seconds.append(pair)
    frames, drawings = np.array(seconds[5:]).T
    ratio = np.median(frames / drawings)
    print(f'Fit map {name}: 10,000 points, median {np.median(frames) * 1000:.2f} ms, '
          f'{ratio:.2f} times a plain drawing', flush=True)
    return ratio, float(np.median(frames))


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
    # Each changed frame measures and uploads the cloth once. Redrawing the
    # cloth and legend must reuse that work, with or without a pointer over it.
    for hover in (False, True):
        ui.at = _screen_of(ui, (.08, .02, .9)) if hover else (0, 0)
        ui.send('MOUSEMOVE', 'NOTHING')
        yield
        with ui.context(), patch.object(display.measure, 'measure', wraps=display.measure.measure) as measured, \
                patch.object(fit_map, 'batch_for_shader', wraps=fit_map.batch_for_shader) as batches:
            for step in range(1, 26):
                changed = positions + (0, 0, (step + 25 * hover) * 1e-6)
                shape_object.move(obj, changed)
                display.update(obj, changed, 1)
                bpy.context.view_layer.update()
                fit_map.draw()
                fit_map.draw_legend()
                values, batch = display.values, display.batch
                fit_map.draw()
                fit_map.draw_legend()
                assert display.values is values and display.batch is batch
                assert measured.call_count == step, measured.call_count
                uploads = [call for call in batches.call_args_list
                           if len(call.args[2]['pos']) == len(positions)]
                assert len(uploads) == step, len(uploads)
                assert (display.hover is not None) == hover
    # Include measurement, colors, batch upload and legend for each new frame. Time each
    # frame beside plain work on the same cloth, so a busy machine slows both.
    ui.at = (0, 0)
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    with ui.context():
        frame = cost(obj, display, positions, 'without pointer')
    ui.at = _screen_of(ui, (.08, .02, .9))
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    with ui.context():
        resting = cost(obj, display, positions, 'with resting pointer')
        assert fit_map._spot[2] is not None, 'the pointer missed the cloth'
        looking = cost(obj, display, positions, 'looking under the pointer', look=True)
    # These were about 1.6, 1.6 and 1.2 on a very busy machine.
    assert frame[0] < 2.4, frame
    assert resting[0] < 2.4, resting
    assert looking[0] < 1.6, looking
    # The ratios also need an absolute budget: both paths could slow together.
    assert frame[1] < .005, frame
    assert resting[1] < .005, resting
    maps.mode = 'OFF'
    fit_map.clear()


def test_fit_map_distance_follows_fast_frames_and_catches_up_on_stop(ui):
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
    revisions, stale = set(), set()
    original = fit_map.Distance.run

    def slow(worker, positions):
        time.sleep(.18)
        return original(worker, positions)

    def measured():
        if bpy.context.area != ui.area:
            return
        display = fit_map.current(bpy.context)
        if display is not None:
            if revisions:
                assert display.values is not None, 'Distance flickered'
            if display.batch is not None:
                np.testing.assert_array_equal(display.positions, simulate._operator.drag.positions)
                assert display.key[1] == 'DISTANCE' and display.key[0] <= display.revision
                revisions.add(display.revision)
                if display.key[0] < display.revision:
                    stale.add(display.revision)

    with patch.object(fit_map.Distance, 'run', slow):
        start(ui)
        handler = bpy.types.SpaceView3D.draw_handler_add(measured, (), 'WINDOW', 'POST_PIXEL')
        try:
            yield from until(lambda: len(stale) >= 4, 'retained Distance on four faster cloth frames', seconds=30)
        finally:
            bpy.types.SpaceView3D.draw_handler_remove(handler, 'WINDOW')
        with ui.context():
            bpy.ops.designblender.stop_simulation()
        yield from until(lambda: not simulate.running(), 'stopping moving fit map')
        yield from until(lambda: shown(ui) is not None and shown(ui).batch is not None
                         and shown(ui).key == (shown(ui).revision, 'DISTANCE'), 'final Distance catch-up')
    display = shown(ui)
    assert display.stopped
    np.testing.assert_array_equal(display.positions, shape_object.read(shape_object.find(root)).positions)
    expected, known, _ = original(display.distance, display.positions)
    np.testing.assert_array_equal(display.values, expected[display.measure.vertices])
    np.testing.assert_array_equal(display.known, known[display.measure.vertices])
    ui.screenshot('fit-map-final-distance')
    maps.mode = 'OFF'
    settings.stop_when_settled = True


def test_fit_map_real_sleeveless_top_all_maps_and_undo(ui):
    from blender.test_placement_tools import make_standing_body
    body = make_standing_body('Fit map mannequin', facing_y=1)
    bpy.ops.object.select_all(action='DESELECT')
    body.select_set(True)
    bpy.context.view_layer.objects.active = body
    body.data.remesh_voxel_size = .025
    bpy.ops.object.voxel_remesh()
    bpy.context.scene.designblender.body = body
    yield from _setup_3d_view(ui, target=(0, 0, 1.17), distance=1.9)
    sidebar = next(region for region in ui.area.regions if region.type == 'UI')
    ui.at = (sidebar.x + sidebar.width // 2, sidebar.y + sidebar.height // 2)
    ui.send('MOUSEMOVE', 'NOTHING')
    for _ in range(30):
        ui.send('WHEELUPMOUSE', 'PRESS')
        yield
    ui.area.spaces.active.overlay.show_overlays = True
    with ui.context():
        assert bpy.ops.designblender.add_starter(kind='sleeveless_top') == {'FINISHED'}
    root = state.root(bpy.context)
    garment = store.load(root)
    garment.particle_distance = .032
    store.save(root, garment)
    obj = shape_object.find(root)
    for other in bpy.context.scene.objects:
        other.hide_set(other not in {root, obj, body})
    bpy.context.scene.designblender_placement.show_guides = False
    settings = bpy.context.scene.designblender_simulation
    settings.gravity, settings.floor, settings.stop_when_settled = False, False, False
    maps = bpy.context.scene.designblender_fit_map
    maps.mode = 'OFF'
    start(ui)
    yield from until(lambda: simulate._runner and simulate._runner.steps >= 140, 'starter top sewing')
    steps = simulate._runner.steps
    settings.gravity = True
    yield from until(lambda: simulate._runner and simulate._runner.steps >= steps + 100, 'starter top drape')
    with ui.context():
        bpy.ops.designblender.stop_simulation()
    yield from until(lambda: not simulate.running(), 'stopped top')
    obj = shape_object.find(root)
    saved = shape_object.read(obj)
    assert len(garment.seams) == 4 and len(garment.pieces[0].outline) > 4
    # Select maps later, after discarding all in-memory simulation measurements.
    fit_map.clear()
    for mode in ('STRETCH', 'ALONG', 'ACROSS', 'DISTANCE'):
        maps.mode = mode
        yield from until(lambda: shown(ui) is not None and shown(ui).batch is not None, 'saved top ' + mode)
        display = shown(ui)
        assert display.stopped and np.isfinite(display.values).all()
        np.testing.assert_array_equal(display.positions, saved.positions)
        expected = (display.distance.run(saved.positions)[0][display.measure.vertices]
                    if mode == 'DISTANCE' else display.measure.measure(saved.positions, mode))
        np.testing.assert_allclose(display.values, expected, atol=1e-8)
        ui.screenshot('fit-map-top-' + mode.lower())
    with ui.context():
        bpy.ops.ed.undo_push(message='Saved top fit')
    obj.data.vertices[0].co.x += .02
    obj.data.update()
    with ui.context():
        bpy.ops.ed.undo_push(message='Edited top fit')
    yield
    with ui.context():
        bpy.ops.ed.undo()
    yield from until(lambda: shown(ui) is not None and shown(ui).batch is not None, 'saved top after Undo')
    display = shown(ui)
    np.testing.assert_array_equal(display.positions, saved.positions)
    assert display.stopped and not simulate.running()
    maps = bpy.context.scene.designblender_fit_map
    maps.mode = 'OFF'
    settings = bpy.context.scene.designblender_simulation
    settings.stop_when_settled = True


def test_fit_map_pointer_lets_the_next_key_through_when_it_ends(ui):
    ui.create(((0, 0), (.2, .2)))
    root = bpy.context.scene.designblender.garment
    saved = root[store.PROPERTY]
    with ui.context():
        bpy.ops.designblender.fit_map_pointer('INVOKE_DEFAULT')
        pointer = fit_map._pointer
        assert pointer is not None
        garment = ui.garment()
        garment.pieces[0].name = 'Renamed'
        store.save(root, garment)
        bpy.ops.ed.undo_push(message='rename')
    pointer.cancel(bpy.context)
    yield from ui.key('Z', ctrl=True)
    assert bpy.context.scene.designblender.garment[store.PROPERTY] == saved, 'the first undo was lost'
