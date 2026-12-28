# SPDX-License-Identifier: Apache-2.0
import time
import unittest
from pathlib import Path
import tempfile

import bpy
import numpy as np

import designblender
from designblender import solver
from designblender.blender import animation, animation_cache, body, finished_mesh, outfit, shape_object, state, store
from designblender.solver.moving import Binding, diagnostics
from held_bands import skirt


def advance(sim, bodies, matrix=None, seconds=1/24):
    steps = sim.begin_frame(bodies, np.eye(4) if matrix is None else matrix, seconds)
    for step in range(steps):
        sim.animation_step((step+1)/steps, seconds/steps)
    return sim.positions()


class MovingBodyTest(unittest.TestCase):
    def test_frozen_cloth_and_space_pins_follow_the_animated_empty(self):
        from test_pin_solver import sheet
        from designblender.core import pins
        for frozen in (True, False):
            g, piece, mesh, positions = sheet(.025)
            if frozen:
                piece.state = 'frozen'
            else:
                pins.add(g, piece.id, (.06, .125), radius=.03)
            data = solver.cloth_input(g, mesh, positions)[0]
            sim = solver.backend().start_animation(data, gravity=0)
            try:
                for frame in range(1, 25):
                    matrix = np.eye(4)
                    matrix[:3, 3] = (.06*frame/24, 0, .02*frame/24)
                    after = advance(sim, [], matrix)
                if frozen:
                    np.testing.assert_allclose(after, positions+(.06, 0, .02), atol=1e-12)
                else:
                    self.assertGreater(after[:, 0].mean()-positions[:, 0].mean(), .05)
            finally:
                sim.close()

    def test_animation_keeps_gravity_and_floor(self):
        from test_pin_solver import sheet
        g, _, mesh, positions = sheet(.04)
        data = solver.cloth_input(g, mesh, positions)[0]
        sim = solver.backend().start_animation(data, gravity=-9.81, floor=0)
        try:
            for _ in range(30):
                after = advance(sim, [], seconds=1/24)
            self.assertLess(after[:, 2].mean(), positions[:, 2].mean()-.4)
            self.assertGreaterEqual(after[:, 2].min(), -.000001)
        finally:
            sim.close()

    def test_buttons_elastic_shrinkage_and_saved_fit_keep_their_forces(self):
        from designblender.blender.delaunay import cdt
        from designblender.core import buttons, elastic, meshing, document
        from samples import add_rectangle
        g = document.new_garment('Treated panels')
        g.particle_distance = .03
        a, b = [add_rectangle(g, name, .12, .12) for name in ('Left', 'Right')]
        a.shrink_warp = 5
        elastic.set_edges(g, [a.outline[0].id], 80, 4)
        button = buttons.add(g, a.id, (.11, .06))
        hole = buttons.add(g, b.id, (.01, .06), buttonhole=True)
        buttons.fasten(g, [button.id], [hole.id])
        mesh = meshing.build(g, cdt)
        positions = np.column_stack((mesh.rest, np.ones(len(mesh.rest))))
        positions[:, 0] += np.where(mesh.vertex_piece == 0, -.12, .003)
        data = solver.cloth_input(g, mesh, positions)[0]
        self.assertTrue(data.buttons and data.elastics and data.metric_rest)
        sim = solver.backend().start_animation(data, gravity=0)
        try:
            gap_before = np.linalg.norm(data.buttons[0].a.center(positions)-data.buttons[0].b.center(positions))
            for _ in range(12):
                after = advance(sim, [])
            gap_after = np.linalg.norm(data.buttons[0].a.center(after)-data.buttons[0].b.center(after))
            self.assertLess(gap_after, gap_before*.75)
            self.assertTrue(np.isfinite(after).all())
        finally:
            sim.close()

    def test_animated_shell_cases_are_finite_and_release_the_pinch(self):
        from moving_body import blanket, jerk, pinch, run, tube, walking
        for case in (tube, walking, blanket, pinch, jerk):
            for fps in (24, 60):
                with self.subTest(case=case.__name__, fps=fps):
                    result, _ = run(case(), frames=18, fps=fps, recovery=round(.5*fps) if case in (jerk, pinch) else 0, transverse=True)
                    reports = result['frames']
                    self.assertEqual(reports[0]['inside'], 0)
                    self.assertEqual(reports[-1]['inside'], 0)
                    if case in (tube, walking):
                        self.assertFalse(any(r['inside'] or r['crossings'] for r in reports))
                    if case == pinch:
                        # The arm is pushed into the torso. Cloth caught between
                        # them may stay outside both, but the bodies must overlap.
                        _, arm = case()[2](.5)
                        x, y = arm.positions[:, 0], arm.positions[:, 1]
                        self.assertGreater(((x/.14)**2+(y/.12)**2 < .5).sum(), 10)
                    self.assertFalse(any(r['crossing_edges'] for r in reports))

    def test_articulated_surfaces_keep_cloth_clear(self):
        from moving_body import armature, fast_walking, run, trot
        cases = (('skirt', lambda: fast_walking(), 3),
                 ('trousers', lambda: fast_walking(trousers=True), 3),
                 ('trot', trot, 0), ('armature', armature, 3), ('bend', lambda: armature(bend=True), 0))
        for name, case, allowed in cases:
            with self.subTest(case=name):
                result, _ = run(case(), frames=36, fps=24, recovery=1,
                                gravity=-9.81, seconds=True, transverse=True)
                reports = result['frames']
                findings = [(r['frame'], r['inside'], r['crossing_edges']) for r in reports
                            if r['inside'] or r['crossing_edges']]
                self.assertFalse(any(r['crossing_edges'] for r in reports), findings)
                self.assertLessEqual(max(r['inside'] for r in reports), allowed, findings)
                for before, after in zip(reports, reports[1:]):
                    if before['inside']:
                        self.assertEqual(after['inside'], 0, findings)
                self.assertEqual(reports[-1]['inside'], 0, findings)

    def test_the_running_figure_keeps_cloth_outside_from_slightly_different_starts(self):
        # Starts that left cloth inside the body before the carry kept it out:
        # the closest body triangle had carried it into another limb.
        from moving_body import armature, run
        for fps, start in ((24, 7), (24, 8), (60, 4), (60, 6)):
            with self.subTest(fps=fps, start=start):
                result, _ = run(armature(.04), frames=round(1.5*fps), fps=fps, recovery=1 if fps == 24 else 0,
                                gravity=-9.81, seconds=True, transverse=True, start=start)
                reports = result['frames']
                findings = [(r['frame'], r['inside'], round(r['deepest_mm'], 2)) for r in reports if r['inside']]
                self.assertFalse(any(r['crossing_edges'] for r in reports), findings)
                longest = run_length = 0
                for r in reports:
                    run_length = run_length+1 if r['inside'] else 0
                    longest = max(longest, run_length)
                self.assertLessEqual(longest, 2, findings)
                self.assertEqual(reports[-1]['inside'], 0, findings)

    def test_pinch_relief_clears_the_finer_fold_within_half_a_second(self):
        from moving_body import pinch, run
        result, _ = run(pinch(.02), frames=24, fps=24, recovery=12, gravity=-9.81, transverse=True)
        self.assertEqual(result['frames'][-1]['inside'], 0)
        self.assertFalse(any(r['crossing_edges'] for r in result['frames']))

    def test_tube_follows_a_translating_body(self):
        from dataclasses import replace
        _, _, data, collider = skirt(distance=.04, height=.18, flare=0)
        drape = solver.backend().start(data, [collider], gravity=0)
        try:
            for _ in range(240):
                drape.step(1/120)
            data = replace(data, positions=drape.positions())
        finally:
            drape.close()
        sim = solver.backend().start_animation(data, [collider], gravity=0)
        try:
            before = sim.positions()
            for frame in range(1, 9):
                posed = solver.Body(collider.positions + (frame*.003, 0, 0), collider.triangles)
                after = advance(sim, [posed])
                report = diagnostics(data, [posed], after)
                self.assertEqual(report['inside'], 0)
                self.assertEqual(report['crossings'], 0)
            self.assertGreater(after[:, 0].mean() - before[:, 0].mean(), .01)
        finally:
            sim.close()

    def test_fast_body_carries_the_skirt_without_burial_or_refusals(self):
        from moving_body import fast_tube, run
        for fps in (24, 60):
            for kind, speed in (('sway', 4), ('walk', 3), ('turn', 1)):
                with self.subTest(fps=fps, kind=kind):
                    result, _ = run(fast_tube(.04, kind, speed), frames=fps, fps=fps,
                                    gravity=-9.81, seconds=True)
                    reports = result['frames']
                    self.assertFalse(any(r['inside'] or r['crossings'] for r in reports))
                    self.assertEqual(reports[-1]['limited'], 0)
                    self.assertLess(max(r.get('offset', 0) for r in reports), .05)
                    self.assertLessEqual(max(r.get('steps', 0) for r in reports), 5)

    def test_bounded_frame_relief_clears_the_coarse_running_figure(self):
        from moving_body import armature, run
        result, _ = run(armature(.04), frames=90, fps=60, seconds=True,
                        gravity=-9.81, transverse=True)
        self.assertFalse(any(r['inside'] or r['crossings'] or r['crossing_edges'] for r in result['frames']))
        self.assertEqual(result['frames'][-1]['limited'], 0)

    def test_a_loose_hem_keeps_inertia(self):
        # The body sways 0.5 m and back twice a second. A loose hem first lags
        # behind the band, then swings past it both ways. Measured over the whole
        # motion: one frame can catch the swing at zero. Without inertia the
        # hem follows the band within 2 mm and never swings back; without the
        # carried displacement taken out of the velocity it first runs ahead;
        # taken out twice, it lags 15 mm.
        from dataclasses import replace
        from moving_body import fast_tube
        data, bodies, pose = fast_tube()
        drape = solver.backend().start(data, bodies, gravity=0)
        try:
            for _ in range(240):
                drape.step(1/120)
            data = replace(data, positions=drape.positions())
        finally:
            drape.close()
        y = data.rest[:, 1]
        hem, band = y < np.quantile(y, .25), y > np.quantile(y, .75)
        sim = solver.backend().start_animation(data, bodies, gravity=-9.81)
        try:
            lag = []
            for frame in range(1, 25):
                points = advance(sim, pose(frame/24)) - data.positions
                lag.append(points[hem, 0].mean()-points[band, 0].mean())
        finally:
            sim.close()
        lag = 1000*np.array(lag)
        self.assertLess(lag[:4].min(), -8, lag)
        self.assertGreater(lag.max(), 8, lag)
        self.assertLess(np.abs(lag).max(), 13.5, lag)
        self.assertGreater(np.sqrt((lag**2).mean()), 6, lag)

    def test_layered_input_keeps_each_layers_authored_seam_information(self):
        from moving_body import layered
        from designblender.solver.sewing import Progress
        data, _, _ = layered()
        self.assertEqual(len(data.seam_info), len(data.seams))
        half = len(data.seams) // 2
        self.assertGreater(half, 0)
        for inner, outer in zip(data.seam_info[:half], data.seam_info[half:]):
            self.assertEqual(inner.lengths, outer.lengths)
            self.assertEqual(outer.id, '1/' + inner.id.removeprefix('0/'))
            self.assertTrue(inner.name.startswith('Inner: '))
            self.assertTrue(outer.name.startswith('Outer: '))
        self.assertEqual(len(Progress(data).measure.seams), len(data.seams))

    def test_layers_keep_their_order_on_a_moving_body(self):
        from moving_body import layered, layer_sides
        from dataclasses import replace
        data, bodies, pose = layered()
        drape = solver.backend().start(data, bodies, gravity=0)
        try:
            for _ in range(240):
                drape.step(1/120)
            data = replace(data, positions=drape.positions())
        finally:
            drape.close()
        sim = solver.backend().start_animation(data, bodies, gravity=0)
        try:
            for frame in range(1, 19):
                target = pose(frame/24)
                points = advance(sim, target)
                sides = layer_sides(data, points, target)
                self.assertGreater(len(sides), len(points)//4)
                self.assertGreater(sides.min(), -.0001)
                report = diagnostics(data, target, points)
                self.assertEqual(report['inside'], 0)
                from tangles import crossings
                unique, remap = np.unique(points, axis=0, return_inverse=True)
                self.assertEqual(crossings(unique, remap[data.triangles]), 0)
        finally:
            sim.close()

    def test_layer_order_counts_cloth_under_an_edge_and_skips_cloth_past_it(self):
        from moving_body import layered, layer_sides
        data, bodies, _ = layered()
        points = data.positions.copy()
        half = len(points)//2
        height = np.asarray(data.rest)[:, 1]
        outer = np.unique(data.triangles[np.asarray(data.layers) == 1])
        center = bodies[0].positions.mean(axis=0)

        def inward(i):
            radial = points[i]-center
            radial[2] = 0
            return -radial/np.linalg.norm(radial)

        report = {}
        self.assertGreater(layer_sides(data, points, bodies, report).min(), .007)
        self.assertEqual(report['past_edge'], 0)
        # Points half a millimeter under the lower layer, at its top edge,
        # its hem and the rows just above the hem, all count as reversed.
        rows = [outer[height[outer] == value][::7] for value in (height.max(), height.min())]
        rows.append(outer[(height[outer] > height.min()+.01) & (height[outer] < height.min()+.06)][::7])
        moved = np.concatenate(rows)
        under = points.copy()
        for i in moved:
            under[i] = points[i-half]+inward(i)*.0005
        report = {}
        sides = layer_sides(data, under, bodies, report)
        self.assertEqual(report['past_edge'], 0)
        self.assertEqual((sides < 0).sum(), len(moved))
        self.assertLess(abs(sides.min()+.0005), .00005)
        # A hem point hanging past the lower hem, slightly inside the line of
        # that hem, is not under the layer.
        hem = rows[1][0]
        past = points.copy()
        past[hem] = points[hem-half]-(0, 0, .0015)+inward(hem)*.0005
        report = {}
        sides = layer_sides(data, past, bodies, report)
        self.assertEqual(report['past_edge'], 1)
        self.assertGreater(sides.min(), .007)

    def test_surface_binding_follows_deformation_and_rotation_without_an_axis(self):
        _, _, _, collider = skirt(distance=.06)
        points = collider.positions[:8] + (0, 0, .03)
        binding = Binding(points, [collider])
        turn = np.array(((0, 0, 1), (0, 1, 0), (-1, 0, 0)))
        posed = solver.Body(collider.positions @ turn.T + (1, 2, 3), collider.triangles)
        np.testing.assert_allclose(binding.positions([posed]), points @ turn.T + (1, 2, 3), atol=1e-12)


class AnimationBodyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        designblender.register()

    @classmethod
    def tearDownClass(cls):
        designblender.unregister()

    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def job(self, start=3, end=5):
        garment, mesh, data, _ = skirt(distance=.06, height=.18, flare=0)
        root = store.create(bpy.context, garment)
        bpy.context.scene.designblender.garment = root
        shape_object.show(root, mesh, data.positions)
        for other in store.roots(bpy.context.scene):
            if other != root:
                outfit.choose(root, other, 'IGNORE')
        settings = bpy.context.scene.designblender_simulation
        settings.gravity = False
        settings.start_frame, settings.end_frame = start, end
        return animation.Job(bpy.context)

    def finish(self, job, stop_at=None):
        deadline = time.monotonic()+30
        while time.monotonic() < deadline:
            message = job.tick(bpy.context)
            if stop_at is not None and job.completed >= stop_at:
                job.runner.stop()
                return job.close('Stopped')
            if message:
                return job.close(message)
            time.sleep(.002)
        job.close('Timed out')
        self.fail('Animation timed out')

    def test_settled_surface_stitch_does_not_hold_up_a_recording(self):
        from designblender.blender import simulate
        from designblender.blender.delaunay import cdt
        from designblender.core import document, editing, lines, meshing, pins, sewing
        from designblender.solver.sewing import seam_gaps

        g = document.new_garment('Pocket')
        g.particle_distance = .04
        base = editing.add_rectangle(g, 'Support', (-.09, -.09), (.09, .09))
        lines.add_line(g, base.id, [(-.03, 0), (.03, 0)])
        patch = editing.add_rectangle(g, 'Patch', (-.03, 0), (.03, .06))
        editing.add_rectangle(g, 'Loose panel', (.3, 0), (.36, .06))
        line = g.piece(base.id).lines[0].edges[0]
        sewing.add_seam(g, [sewing.edge_span(patch.outline[0].id, 0)], [sewing.edge_span(line.id, 0)])
        g.piece(base.id).state = 'frozen'
        gap = meshing.build(g, cdt).chains[0].gap
        pins.add(g, patch.id, (0, -.028), target=(0, .002, 1 + gap + .06), radius=.03)
        scene = bpy.context.scene
        root = scene.designblender.garment = store.create(bpy.context, g)
        mesh = meshing.build(store.load(root), cdt)
        points = np.column_stack((mesh.rest, np.ones(len(mesh.rest))))
        for i, piece in enumerate(mesh.pieces):
            points[mesh.vertex_piece == i, :2] += g.piece(piece).layout.position
        points[mesh.vertex_piece == 1, 2] += gap
        obj = shape_object.show(root, mesh, points)
        settings = scene.designblender_simulation
        settings.gravity, settings.floor = False, True
        result = simulate.run_to_settled(bpy.context, max_steps=600)
        self.assertTrue(result['settled'], result)
        self.assertEqual(result['open_seams'], 0)

        settings.gravity = True
        settings.start_frame, settings.end_frame = 1, 10
        job = animation.Job(bpy.context)
        self.assertIn('Animation complete', self.finish(job))
        first, last = (animation_cache.positions(obj, frame) for frame in (1, 10))
        measure = seam_gaps(job.combined, job.combined.seam_info, [0])
        self.assertTrue(.001 < measure.measure(first).widest < .002)
        loose = mesh.vertex_piece == 2
        self.assertLess(last[loose, 2].mean(), first[loose, 2].mean() - .001)

    def test_sewn_cuff_passes_check_garment_and_does_not_hold_up_a_recording(self):
        from designblender.blender import check_tools
        from designblender.blender.delaunay import cdt
        from designblender.core import document, meshing
        from pockets import STEP, cuffed_sleeve
        from samples import add_rectangle

        g, mesh, data, form = cuffed_sleeve(spacing=.025, fabric='Quilted Padding')
        sim = solver.backend().start(data, [form], gravity=0)
        try:
            for step in range(700):
                if step == 400:
                    sim.set_gravity(-9.81)
                sim.step(STEP)
            self.assertTrue(sim.sewn())
            sewn = sim.positions()
        finally:
            sim.close()
        add_rectangle(g, 'Loose panel', .06, .06)
        for piece in g.pieces:
            piece.placement = document.Placement()
        mesh = meshing.build(g, cdt)
        points = np.column_stack((mesh.rest, np.ones(len(mesh.rest)))) + (.5, 0, 0)
        points[:len(sewn)] = sewn
        scene = bpy.context.scene
        root = scene.designblender.garment = store.create(bpy.context, g)
        obj = shape_object.show(root, mesh, points)
        surface = bpy.data.meshes.new('Arm')
        surface.from_pydata(form.positions.tolist(), [], form.triangles.tolist())
        arm = scene.designblender.body = bpy.data.objects.new('Arm', surface)
        scene.collection.objects.link(arm)
        bpy.context.view_layer.update()

        self.assertEqual(bpy.ops.designblender.check_garment(), {'FINISHED'})
        findings = {f.kind: f for f in check_tools._findings}
        self.assertEqual(findings['open_seam'].count, 0, findings['open_seam'].message)

        settings = scene.designblender_simulation
        settings.gravity, settings.start_frame, settings.end_frame = True, 1, 6
        job = animation.Job(bpy.context)
        self.assertIn('Animation complete', self.finish(job))
        first, last = (animation_cache.positions(obj, frame) for frame in (1, 6))
        loose = mesh.vertex_piece == 2
        self.assertLess(last[loose, 2].mean(), first[loose, 2].mean() - .001)

    def test_first_recording_follows_an_unbaked_falling_body(self):
        from designblender.core import document, editing, pins
        scene = bpy.context.scene
        scene.frame_start, scene.frame_end = 1, 8
        scene.designblender_simulation.gravity = False
        g = document.new_garment('Pinned swatch')
        g.particle_distance = .025
        piece = editing.add_rectangle(g, 'Panel', (-.075, -.075), (.075, .075))
        piece.placement = document.Placement(location=(0, 0, 1.604))
        pins.add(g, piece.id, (0, 0), radius=.035, hold='body')
        root = scene.designblender.garment = store.create(bpy.context, g)
        obj = shape_object.sync(root, g)
        pinned = np.linalg.norm(shape_object.read(obj).rest, axis=1) < .035
        bpy.ops.mesh.primitive_cube_add(size=.2, location=(0, 0, 1.5))
        bpy.ops.rigidbody.object_add()
        cube = scene.designblender.body = bpy.context.object
        cube.rigid_body.type = 'ACTIVE'
        scene.frame_set(1)
        self.assertIn('Animation complete', self.finish(animation.Job(bpy.context)))
        # Play only after the first recording. Playing first fills Blender's cache.
        heights = []
        for frame in range(1, 9):
            scene.frame_set(frame)
            z = animation_cache.positions(obj, frame)[pinned, 2].mean()
            heights.append(z)
            self.assertAlmostEqual(z, cube.matrix_world.translation.z + .104, delta=.002)
        self.assertTrue((np.diff(heights) < 0).all())
        self.assertGreater(heights[0] - heights[-1], .4)

    def test_stop_keeps_complete_frames_and_clear_restores_the_drape(self):
        job = self.job(end=30)
        before = shape_object.read(job.obj).positions
        message = self.finish(job, stop_at=5)
        self.assertIn('Kept frames 3–5', message)
        self.assertFalse(job.runner.alive())
        self.assertEqual(animation_cache.record(job.obj)['end'], 5)
        self.assertEqual(bpy.ops.designblender.clear_animation(), {'FINISHED'})
        self.assertIsNone(animation_cache.record(job.obj))
        np.testing.assert_array_equal(shape_object.read(job.obj).positions, before)

    def test_save_reopen_keeps_standard_playback_beside_the_blend(self):
        job = self.job()
        self.finish(job)
        bpy.context.scene.frame_set(4)
        expected = animation_cache.positions(job.obj, 4)
        with tempfile.TemporaryDirectory() as folder:
            blend = str(Path(folder)/'moving.blend')
            bpy.ops.wm.save_as_mainfile(filepath=blend)
            modifier = job.obj.modifiers[animation_cache.MODIFIER]
            self.assertTrue(modifier.filepath.startswith('//'), modifier.filepath)
            self.assertEqual(Path(modifier.filepath[2:]).parent, Path('moving_cache'))
            self.assertTrue(Path(bpy.path.abspath(modifier.filepath)).is_file())
            bpy.ops.wm.open_mainfile(filepath=blend)
            obj = shape_object.find(state.root(bpy.context))
            np.testing.assert_allclose(animation_cache.positions(obj, 4), expected, atol=1e-6)
            evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
            np.testing.assert_allclose([v.co for v in evaluated.data.vertices], expected, atol=1e-6)
            scene = bpy.context.scene
            camera = bpy.data.objects.new('Render camera', bpy.data.cameras.new('Render camera'))
            scene.collection.objects.link(camera)
            camera.location = (0, 0, 3)
            scene.camera = camera
            scene.render.engine = 'CYCLES'
            scene.cycles.device, scene.cycles.samples = 'CPU', 1
            scene.render.resolution_x = scene.render.resolution_y = 16
            scene.render.resolution_percentage = 100
            scene.render.image_settings.file_format = 'PNG'
            output = str(Path(folder)/'animation.png')
            scene.render.filepath = output
            self.assertTrue(obj.modifiers[animation_cache.MODIFIER].show_render)
            self.assertEqual(bpy.ops.render.render(write_still=True), {'FINISHED'})
            rendered = bpy.data.images.load(output)
            self.assertEqual(tuple(rendered.size), (16, 16))

    def test_pattern_drape_and_hand_edits_disable_old_playback(self):
        for edit in ('pattern', 'drape', 'hand', 'faces'):
            with self.subTest(edit=edit):
                job = self.job()
                self.finish(job)
                if edit == 'pattern':
                    g = store.load(job.root)
                    g.pieces[0].name = 'Changed'
                    store.save(job.root, g)
                elif edit == 'drape':
                    shape_object.move(job.obj, shape_object.read(job.obj).positions+(0, 0, .01))
                elif edit == 'hand':
                    job.obj.data.vertices[0].co.z += .01
                    job.obj.data.update()
                    bpy.context.view_layer.update()
                else:
                    import bmesh
                    bm = bmesh.new()
                    bm.from_mesh(job.obj.data)
                    bm.faces.ensure_lookup_table()
                    bmesh.ops.delete(bm, geom=[bm.faces[0]], context='FACES_ONLY')
                    bm.to_mesh(job.obj.data)
                    bm.free()
                    job.obj.data.update()
                    bpy.context.view_layer.update()
                self.assertTrue(animation_cache.record(job.obj)['stale'])
                modifier = job.obj.modifiers[animation_cache.MODIFIER]
                self.assertFalse(modifier.show_viewport or modifier.show_render)

    def test_finish_requires_a_drape_in_this_pose(self):
        job = self.job()
        self.finish(job)
        with self.assertRaisesRegex(ValueError, 'Use Frame as Drape'):
            finished_mesh.create(job.root, store.load(job.root))

    def test_saved_fit_and_the_current_drape_survive_starting_animation(self):
        from designblender.blender import fit
        job = self.job()
        self.finish(job)
        bpy.ops.designblender.clear_animation()
        obj, g, mesh = fit.keep(job.root, .9)
        before = shape_object.read(obj)
        fitted = job.root[store.PROPERTY]
        again = animation.Job(bpy.context)
        self.finish(again)
        self.assertEqual(again.root[store.PROPERTY], fitted)
        np.testing.assert_array_equal(shape_object.read(again.obj).rest, before.rest)
        np.testing.assert_allclose(animation_cache.positions(again.obj, again.start), before.positions, atol=1e-6)

    def test_scrubbing_while_waiting_keeps_the_submitted_empty_transform(self):
        job = self.job(start=1, end=2)
        before = shape_object.read(job.obj).positions
        job.root.keyframe_insert('location', frame=1)
        job.root.location.x = .1
        job.root.keyframe_insert('location', frame=2)
        bpy.context.scene.frame_set(2)
        self.finish(job)
        bpy.context.scene.frame_set(1)
        np.testing.assert_allclose(animation_cache.positions(job.obj, 1), before, atol=1e-6)

    def test_frame_rate_uses_fps_base_and_the_body_is_read_on_the_main_thread(self):
        import threading
        from unittest import mock
        bpy.context.scene.render.fps = 60
        bpy.context.scene.render.fps_base = 1.25
        bpy.ops.mesh.primitive_uv_sphere_add(radius=.05, location=(5, 0, 0))
        bpy.context.scene.designblender.body = bpy.context.object
        job = self.job()
        self.assertAlmostEqual(job.seconds, 1.25/60)
        native = job.runner
        original = job.reader.read
        threads = []
        def read(*args):
            threads.append(threading.get_ident())
            return original(*args)
        with mock.patch.object(job.reader, 'read', read):
            self.finish(job)
        self.assertEqual(threads, [threading.get_ident()]*2)
        self.assertGreater(native.steps, 0)

    def test_sheets_and_overlapping_shells_keep_their_recipe(self):
        bpy.ops.mesh.primitive_plane_add()
        sheet = bpy.context.object
        reader = body.AnimationBody(bpy.context, sheet)
        first = reader.initial
        sheet.data.vertices[0].co.z = .2
        sheet.data.update()
        bpy.context.view_layer.update()
        after = reader.read(bpy.context, sheet)
        np.testing.assert_array_equal(after.triangles, first.triangles)
        self.assertEqual(len(after.positions), 8)
        bpy.ops.mesh.primitive_cube_add(location=(4, 0, 0))
        left = bpy.context.object
        bpy.ops.mesh.primitive_cube_add(location=(7, 0, 0))
        right = bpy.context.object
        left.select_set(True)
        bpy.ops.object.join()
        reader = body.AnimationBody(bpy.context, right)
        first = reader.initial
        for v in right.data.vertices:
            if v.co.x < -1:
                v.co.x += 2
        right.data.update()
        bpy.context.view_layer.update()
        after = reader.read(bpy.context, right)
        np.testing.assert_array_equal(after.triangles, first.triangles)
        self.assertEqual(len(after.positions), 16)

    def test_caps_and_separate_shells_keep_their_topology_when_they_overlap(self):
        bpy.ops.mesh.primitive_cylinder_add(vertices=12, end_fill_type='NOTHING')
        target = bpy.context.object
        reader = body.AnimationBody(bpy.context, target)
        first = reader.initial
        self.assertEqual(len(first.triangles), 44)
        for v in target.data.vertices:
            v.co.x += .3*v.co.z*v.co.z
        target.data.update()
        bpy.context.view_layer.update()
        after = reader.read(bpy.context, target)
        np.testing.assert_array_equal(first.triangles, after.triangles)
        self.assertFalse(np.array_equal(first.positions, after.positions))

    def test_changed_topology_names_the_frame(self):
        bpy.ops.mesh.primitive_cube_add()
        target = bpy.context.object
        reader = body.AnimationBody(bpy.context, target)
        target.modifiers.new('More points', 'SUBSURF')
        bpy.context.scene.frame_set(7)
        with self.assertRaisesRegex(body.BodyError, 'topology at frame 7'):
            reader.read(bpy.context, target)

    def test_armature_shape_keys_constraints_and_object_motion_are_evaluated(self):
        bpy.ops.mesh.primitive_cube_add()
        target = bpy.context.object
        target.shape_key_add(name='Basis')
        key = target.shape_key_add(name='Longer')
        for v in key.data:
            v.co.z *= 1.25
        key.value = 0
        key.keyframe_insert('value', frame=1)
        key.value = 1
        key.keyframe_insert('value', frame=2)
        target.location = (0, 0, 0)
        target.keyframe_insert('location', frame=1)
        target.location = (.2, .1, 0)
        target.keyframe_insert('location', frame=2)
        bpy.ops.object.armature_add()
        rig = bpy.context.object
        group = target.vertex_groups.new(name=rig.data.bones[0].name)
        group.add(list(range(8)), 1, 'REPLACE')
        target.modifiers.new('Pose', 'ARMATURE').object = rig
        bone = rig.pose.bones[0]
        bone.location = (0, 0, 0)
        bone.keyframe_insert('location', frame=1)
        bone.location = (.1, 0, 0)
        bone.keyframe_insert('location', frame=2)
        empty = bpy.data.objects.new('Motion', None)
        bpy.context.collection.objects.link(empty)
        empty.keyframe_insert('location', frame=1)
        empty.location.y = .3
        empty.keyframe_insert('location', frame=2)
        constraint = target.constraints.new('COPY_LOCATION')
        constraint.target, constraint.use_offset = empty, True
        bpy.context.scene.frame_set(1)
        reader = body.AnimationBody(bpy.context, target)
        bpy.context.scene.frame_set(2)
        after = reader.read(bpy.context, target)
        self.assertGreater(after.positions[:, 0].mean(), .25)
        self.assertGreater(after.positions[:, 1].mean(), .3)
        self.assertGreater(np.ptp(after.positions[:, 2]), np.ptp(reader.initial.positions[:, 2])+.4)

    def test_topology_change_during_a_range_does_not_publish_a_failed_run(self):
        bpy.ops.mesh.primitive_cube_add(size=.1, location=(4, 0, 0))
        target = bpy.context.object
        bpy.context.scene.designblender.body = target
        job = self.job(end=8)
        deadline = time.monotonic()+10
        while job.completed < 4 and time.monotonic() < deadline:
            job.tick(bpy.context)
            time.sleep(.002)
        self.assertEqual(job.pending, 5)
        target.modifiers.new('Changing topology', 'SUBSURF')
        error = None
        while time.monotonic() < deadline:
            try:
                job.tick(bpy.context)
            except body.BodyError as caught:
                error = str(caught)
                break
            time.sleep(.002)
        message = job.close(error or 'Timed out')
        self.assertIn('topology at frame 6', message)
        self.assertIsNone(animation_cache.record(job.obj))

    def test_animation_cache_matches_playback_and_can_become_a_drape(self):
        garment, mesh, data, collider = skirt(distance=.06, height=.18, flare=0)
        root = store.create(bpy.context, garment)
        bpy.context.scene.designblender.garment = root
        obj = shape_object.show(root, mesh, data.positions)
        settings = bpy.context.scene.designblender_simulation
        settings.gravity = False
        settings.start_frame, settings.end_frame = 3, 5
        job = animation.Job(bpy.context)
        try:
            deadline = time.monotonic() + 30
            message = None
            while message is None and time.monotonic() < deadline:
                message = job.tick(bpy.context)
                time.sleep(.005)
            self.assertEqual(message, 'Animation complete')
            self.assertEqual(job.completed, 5)
        finally:
            job.close('Done')
        bpy.context.scene.frame_set(4)
        expected = animation_cache.positions(job.obj, 4)
        evaluated = job.obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        actual = np.array([v.co for v in evaluated.data.vertices])
        np.testing.assert_allclose(actual, expected, atol=1e-6)
        self.assertEqual(bpy.ops.designblender.animation_drape(), {'FINISHED'})
        np.testing.assert_allclose(shape_object.read(job.obj).positions, expected, atol=1e-6)
        self.assertTrue(animation_cache.record(job.obj)['stale'])
