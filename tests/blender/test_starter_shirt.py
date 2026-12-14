# SPDX-License-Identifier: Apache-2.0
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import bmesh
import bpy
import numpy as np
from mathutils import Matrix

import designblender
import dressing
import odd_avatars
from designblender import api, solver
from designblender.blender import (
    body, drape_run, placement_tools, shape_object, simulate, start_clearance, starter_tools, state, store,
)
from designblender.core import buttons, checks, curves, folding, meshing, placement, starter_shirt, starters
from designblender.core.editing import edge_curve
from test_placement_tools import make_standing_body


class ShirtPlacementTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        state.selection.clear()

    def _add_clear_shirt(self, form, **measurements):
        bpy.context.view_layer.update()
        bpy.context.scene.designblender.body = form
        self.assertEqual(bpy.ops.designblender.add_starter(kind='shirt', **measurements), {'FINISHED'})
        root = state.root(bpy.context)
        g = store.load(root)
        mesh, x, _ = shape_object.starting_shape(root, g)
        skin = body.read(bpy.context, form)
        self.assertFalse(checks.check_cloth_crossings(x, mesh.triangles).count)
        self.assertFalse(checks.check_surface_crossings(x, mesh.triangles, skin.positions, skin.triangles).count)
        return g

    def test_t_pose_starts_with_low_caps_clear_of_the_shoulders(self):
        g = self._add_clear_shirt(odd_avatars.build('T pose').object)
        for sleeve in (p for p in g.pieces if p.name.endswith(' Sleeve')):
            arm = next(guide for guide in g.guides if guide.id == sleeve.placement.guide)
            cap = sleeve.outline[2]
            height = sleeve.points[cap.end][1] - sleeve.points[cap.start][1]
            self.assertLess(height, arm.start_radius)

    def _preview_shirt(self, form, **measurements):
        g = self._add_clear_shirt(form, **measurements)
        root = state.root(bpy.context)
        settings = bpy.context.scene.designblender_simulation
        settings.quality = 'PREVIEW'
        mesh, x, _ = shape_object.starting_shape(root, g, spacing_scale=settings.spacing / 100)
        return g, mesh, x, body.read(bpy.context, form)

    def test_lowered_arms_clear_the_back_at_add_and_preview(self):
        form = odd_avatars.skin(odd_avatars.person(arm_angle=20))
        for degrees in (0, 45, 180):
            with self.subTest(degrees=degrees):
                form.rotation_euler.z = math.radians(degrees)
                _, mesh, x, skin = self._preview_shirt(form)
                self.assertFalse(checks.check_cloth_crossings(x, mesh.triangles).count)
                self.assertFalse(checks.check_surface_crossings(x, mesh.triangles, skin.positions, skin.triangles).count)
                self.assertFalse(checks.check_body_penetration(skin.positions, skin.triangles, x).count)

    def test_straight_female_shirt_settles_at_preview_after_replacing_poplin(self):
        bpy.ops.designblender.add_mannequin(kind='FEMALE')
        self.assertEqual(bpy.ops.designblender.add_starter(kind='shirt', shaping=0), {'FINISHED'})
        self.assertEqual(bpy.ops.designblender.apply_fabric_preset(preset='Cotton Poplin'), {'FINISHED'})
        preview = api.simulate(quality='Preview')
        self.assertTrue(preview['ok'], preview['problems'])
        self.assertTrue(preview['result']['settled'])
        self.assertEqual(preview['result']['open_seams'], 0)
        checked = api.check()
        self.assertTrue(checked['ok'], checked['problems'])

    def test_preview_stitches_pass_between_the_sleeves_and_the_back(self):
        bpy.ops.designblender.add_mannequin(kind='FEMALE')
        self._check_preview_stitches(bpy.context.scene.designblender.body)

    def test_extra_ease_in_the_mannequin_template_keeps_the_sleeve_stitches_clear(self):
        for kind in ('FEMALE', 'MALE'):
            with self.subTest(kind=kind):
                bpy.ops.designblender.add_mannequin(kind=kind)
                self._check_preview_stitches(bpy.context.scene.designblender.body, ease=.14, shaping=0.)

    def _check_preview_stitches(self, form, **measurements):
        g, mesh, x, skin = self._preview_shirt(form, **measurements)
        # The panels can be clear while their stitches run through an arm.
        names = [g.piece(pid).name for pid in mesh.pieces]
        sleeves = np.array([name.endswith(' Sleeve') for name in names])
        sleeve_faces = mesh.triangles[sleeves[mesh.triangle_piece]]
        back_faces = mesh.triangles[mesh.triangle_piece == names.index('Back')]
        sides = [dressing.stitch_tree(x, sleeve_faces), dressing.stitch_tree(skin.positions, skin.triangles)]
        back = dressing.stitch_tree(x, back_faces)
        checked = set()
        for chain in mesh.chains:
            a, b = (names[mesh.vertex_piece[row[0]]] for row in (chain.a, chain.b))
            if b == 'Back' and a.endswith(' Front'):
                trees = sides
            elif a == b and a.endswith(' Sleeve'):
                trees = [back]
            else:
                continue
            checked.add(a)
            dressing.assert_stitches_clear(self, x, chain, *trees)
        self.assertEqual(checked, {'Left Front', 'Right Front', 'Left Sleeve', 'Right Sleeve'})

    def test_preview_sews_the_shirt_from_a_noisy_start(self):
        form = odd_avatars.skin(odd_avatars.person(), voxel=.025)
        self._check_noisy_sewing(form, seed=1, amplitude=3e-8)

    def test_preview_sews_the_male_button_shirt_template_from_a_noisy_start(self):
        bpy.ops.designblender.add_mannequin(kind='MALE')
        form = bpy.context.scene.designblender.body
        self._check_noisy_sewing(form, seed=0, amplitude=1e-7, ease=.14, shaping=0.)

    def _check_noisy_sewing(self, form, seed, amplitude, **measurements):
        g, mesh, x, skin = self._preview_shirt(form, **measurements)
        settings = bpy.context.scene.designblender_simulation
        x += np.random.default_rng(seed).uniform(-amplitude, amplitude, x.shape)
        data, _ = solver.cloth_input(g, mesh, x)
        start_clearance.prepare([(g.name, data, False)], [skin])
        sim = solver.backend().start(data, [skin], gravity=0.)
        self.addCleanup(sim.close)
        sim.set_iterations(settings.iterations)
        for _ in range(3 * settings.substeps):
            sim.step(1 / settings.substeps)
            if sim.sewn():
                break
        self.assertTrue(sim.sewn())

    def test_thick_arms_in_a_t_pose_start_with_cuffs_at_the_wrists(self):
        form = odd_avatars.skin(odd_avatars.person(arm_angle=90, arm_r=.07))
        g = self._add_clear_shirt(form)
        by = starter_shirt._named(g)
        for side in ('Left', 'Right'):
            cuff = by[side + ' Cuff']
            guide = next(a for a in g.guides if a.id == cuff.placement.guide)
            height = np.ptp([p[1] for p in cuff.points.values()])
            self.assertLess(abs(cuff.placement.height - guide.length), height / 2)

    def test_t_pose_armholes_allow_for_a_deep_neckline(self):
        form = odd_avatars.skin(odd_avatars.person(arm_angle=90, trunk=.50, neck_r=.085))
        self._add_clear_shirt(form)
        root = state.root(bpy.context)
        with self.assertRaisesRegex(RuntimeError, 'Neck girth is too large'):
            bpy.ops.designblender.add_starter(kind='shirt', armhole_depth=.14)
        self.assertEqual(state.root(bpy.context), root)

    def test_add_can_reuse_t_pose_guides_without_the_body(self):
        odd_avatars.build('T pose')
        self.assertEqual(bpy.ops.designblender.add_starter(kind='shirt'), {'FINISHED'})
        original = state.root(bpy.context)
        bpy.context.scene.designblender.body = None
        self.assertEqual(bpy.ops.designblender.add_starter(kind='shirt'), {'FINISHED'})
        root = state.root(bpy.context)
        self.assertNotEqual(root, original)
        guides = {g.name: g for g in store.load(root).guides}
        for arm in store.load(original).guides:
            if arm.name.endswith(' Arm'):
                np.testing.assert_allclose(guides[arm.name].rotation, arm.rotation)

    def test_reusing_fitted_guides_keeps_both_sleeves_outside_the_mannequin(self):
        scene = bpy.context.scene
        scene.designblender_placement.facing = 'NEG_Y'
        bpy.ops.designblender.add_mannequin(kind='MALE')
        form = scene.designblender.body
        self._add_clear_shirt(form)
        first = state.root(bpy.context)
        scene.designblender.body = None
        self.assertEqual(bpy.ops.designblender.add_starter(kind='shirt'), {'FINISHED'})
        root = state.root(bpy.context)
        self.assertNotEqual(first, root)
        for obj in (first, *first.children_recursive):
            obj.hide_set(True)
        scene.designblender.body = form
        bpy.context.view_layer.update()
        skin = body.read(bpy.context, form)
        scene.designblender_simulation.quality = 'PREVIEW'
        for scale in (1, scene.designblender_simulation.spacing / 100):
            with self.subTest(scale=scale):
                mesh, x, _ = shape_object.starting_shape(root, store.load(root), spacing_scale=scale)
                self.assertFalse(checks.check_body_penetration(skin.positions, skin.triangles, x).count)
                self.assertFalse(checks.check_surface_crossings(x, mesh.triangles, skin.positions, skin.triangles).count)

    def test_add_clears_both_fronts_without_separating_the_buttons(self):
        for spec in (dict(arm_angle=18), dict(arm_angle=60, arm_r=.07)):
            with self.subTest(**spec):
                form = odd_avatars.skin(odd_avatars.person(**spec))
                g = self._add_clear_shirt(form)
                by = starter_shirt._named(g)
                left, right = by['Left Front'], by['Right Front']
                holes = placement.positions(g, left, [h.position for h in left.buttonholes])
                row = placement.positions(g, right, [b.position for b in right.buttons])
                np.testing.assert_allclose(holes[:, [0, 2]], row[:, [0, 2]], atol=1e-6)
                self.assertTrue(np.all(holes[:, 1] < row[:, 1]))

    def test_chest_tape_stops_below_joined_arms(self):
        for angle in (25, 30):
            with self.subTest(angle=angle):
                form = odd_avatars.skin(odd_avatars.person(arm_angle=angle))
                bpy.context.view_layer.update()
                bpy.context.scene.designblender.body = form
                guides, _, skin, _ = starter_tools._try_human_guides(bpy.context, 'shirt')
                fit = starters.measurements_from_guides('shirt', guides, skin.positions, skin.triangles)
                self.assertAlmostEqual(fit['chest_girth'], .85, delta=.04)
                self.assertLess(fit['shoulder_width'], .45)

    def test_subdividing_flat_shoulders_keeps_the_same_fit(self):
        bm = bmesh.new()
        self.addCleanup(bm.free)

        def block(center, dims, angle=0.):
            matrix = Matrix.Translation(center) @ Matrix.Rotation(angle, 4, 'Y') @ Matrix.Diagonal((*dims, 1.))
            bmesh.ops.create_cube(bm, size=1., matrix=matrix)

        block((0, 0, 1.1), (.36, .19, .60))
        across = [edge for edge in bm.edges if abs((edge.verts[0].co - edge.verts[1].co).x) > .1]
        block((0, 0, 1.46), (.09, .09, .12))
        block((0, 0, 1.62), (.19, .18, .20))
        for side in (-1, 1):
            block((side * .1, 0, .40), (.122, .113, .8))
            block((side * .1, -.09, .04), (.11, .25, .08))
            block((side * .405, 0, 1.137), (.08, .08, .64), -side * .8)
        fits = []
        for cuts in (0, 17):
            if cuts:
                bmesh.ops.subdivide_edges(bm, edges=across, cuts=cuts, use_grid_fill=True)
            mesh = bpy.data.meshes.new('Blocks')
            bm.to_mesh(mesh)
            form = bpy.data.objects.new('Blocks', mesh)
            bpy.context.scene.collection.objects.link(form)
            bpy.context.view_layer.update()
            bpy.context.scene.designblender.body = form
            guides, _, skin, _ = starter_tools._try_human_guides(bpy.context, 'shirt')
            fits.append(starters.measurements_from_guides('shirt', guides, skin.positions, skin.triangles))
            self.assertEqual(bpy.ops.designblender.add_starter(kind='shirt'), {'FINISHED'})
        for name, value in fits[0].items():
            self.assertAlmostEqual(value, fits[1][name], delta=.0001, msg=name)

    def test_small_and_large_bodies_keep_clear_stands_and_wearable_buttons(self):
        for name in ('3 cm tall', '10 m tall'):
            with self.subTest(name=name):
                form = odd_avatars.build(name).object
                self.assertEqual(bpy.ops.designblender.add_starter(kind='shirt'), {'FINISHED'})
                root = state.root(bpy.context)
                g = store.load(root)
                mesh, x, _ = shape_object.starting_shape(root, g)
                surface = body.read(bpy.context, form)
                self.assertEqual(checks.check_cloth_crossings(x, mesh.triangles).count, 0)
                self.assertFalse(checks.check_surface_crossings(x, mesh.triangles, surface.positions, surface.triangles).count)
                self.assertFalse(checks.check_body_penetration(surface.positions, surface.triangles, x).count)
                for piece in g.pieces:
                    for hole in piece.buttonholes:
                        self.assertTrue(all(buttons.on_cloth(piece, point) for point in buttons.slit(hole)))
                if name == '3 cm tall':
                    self.assertEqual(bpy.ops.designblender.add_starter(kind='shirt', manual_placement=True), {'FINISHED'})
                    root = state.root(bpy.context)
                    _, x, _ = shape_object.starting_shape(root, store.load(root))
                    self.assertLess(np.ptp(x, axis=0).max(), .03)

    def test_each_sleeve_reaches_its_own_wrist(self):
        odd_avatars.build('uneven')
        self.assertEqual(bpy.ops.designblender.add_starter(kind='shirt'), {'FINISHED'})
        g = store.load(state.root(bpy.context))
        lengths = []
        for guide in g.guides:
            if guide.name.endswith(' Arm'):
                sleeve, cuff = sorted((p for p in g.pieces if p.placement.guide == guide.id),
                                      key=lambda p: p.name.endswith('Cuff'))
                reach = np.ptp([pt[1] for pt in sleeve.points.values()])
                lengths.append((guide.length, reach))
                height = np.ptp([pt[1] for pt in cuff.points.values()])
                self.assertLess(abs(cuff.placement.height - guide.length), height / 2)
        (short, a), (long, b) = sorted(lengths)
        self.assertGreater(long - short, .19)
        self.assertAlmostEqual(b - a, long - short, delta=.02)

    def test_simulate_refits_only_untouched_old_sleeves_on_its_copy(self):
        odd_avatars.build('person')
        self.assertEqual(bpy.ops.designblender.add_starter(kind='shirt'), {'FINISHED'})
        root = state.root(bpy.context)
        g = store.load(root)
        mesh, fresh, _ = shape_object.starting_shape(root, g)
        by = {p.name: p for p in g.pieces}
        old = fresh.copy()
        for side in ('Left', 'Right'):
            sleeve, cuff = by[side + ' Sleeve'], by[side + ' Cuff']
            arm = sleeve.placement
            guide = next(v for v in g.guides if v.id == arm.guide)
            turn = placement.rotation_matrix(arm.rotation)
            sleeve.placement, cuff.placement = starter_shirt._arm(guide, sleeve, cuff, arm.around, turn, old=True)
            for piece in (sleeve, cuff):
                own = mesh.vertex_piece == mesh.pieces.index(piece.id)
                old[own] = placement.positions(g, piece, mesh.rest[own])
        # An edit to a sleeve must keep that whole arm in place.
        right = mesh.vertex_piece == mesh.pieces.index(by['Right Sleeve'].id)
        old[right, 0] += .01
        store.save(root, g)
        obj = shape_object.show(root, mesh, old)
        saved, shown = root[store.PROPERTY], shape_object.read(obj).positions
        run = SimpleNamespace()
        drape_run.inputs(run, root, bpy.context)  # Recording starts at the saved shape.
        np.testing.assert_allclose(run.positions, old, atol=2e-7)
        drape_run.inputs(run, root, bpy.context, for_drape=True)
        left = np.isin(mesh.vertex_piece, [mesh.pieces.index(by['Left ' + p].id) for p in ('Sleeve', 'Cuff')])
        self.assertGreater(np.max(np.abs(old[left] - fresh[left])), .005)
        np.testing.assert_allclose(run.positions[left], fresh[left], atol=2e-7)
        np.testing.assert_allclose(run.positions[~left], old[~left], atol=2e-7)
        self.assertEqual(root[store.PROPERTY], saved)
        np.testing.assert_array_equal(shape_object.read(obj).positions, shown)

    def test_three_centimeter_shirt_has_a_clear_collar_after_settling(self):
        self._check_three_centimeter_shirt()

    def test_three_centimeter_sleeves_settle_without_crossing_from_a_noisy_start(self):
        original = solver.cloth_input

        def noisy(garment, mesh, positions, *args, **kwargs):
            noise = np.random.default_rng(11).uniform(-1e-7, 1e-7, positions.shape)
            return original(garment, mesh, positions + noise, *args, **kwargs)

        # The inside sleeve seam can fold flat during the final pass.
        with patch.object(solver, 'cloth_input', noisy):
            self._check_three_centimeter_shirt()

    def _check_three_centimeter_shirt(self):
        odd_avatars.build('3 cm tall')
        self.assertEqual(bpy.ops.designblender.add_starter(kind='shirt'), {'FINISHED'})
        result = simulate.run_to_settled(bpy.context, max_steps=1800)
        self.assertEqual(result['state'], 'settled', result['error'])
        shape = shape_object.read(shape_object.find(state.root(bpy.context)))
        self.assertFalse(result['open_seams'])
        self.assertEqual(checks.check_cloth_crossings(shape.positions, shape.triangles).count, 0)

    def test_manual_shirt_follows_parent_and_reuses_cursor_once(self):
        bpy.context.scene.cursor.location = (2, 0, 0)
        self.assertEqual(bpy.ops.designblender.add_starter(kind='shirt', manual_placement=True), {'FINISHED'})
        root = state.root(bpy.context)
        g = store.load(root)
        m, before, _ = shape_object.starting_shape(root, g)
        move = Matrix.Translation((2, 0, 0)) @ Matrix.Rotation(.4, 4, 'Z')
        root.matrix_world = move @ root.matrix_world
        bpy.context.view_layer.update()
        for guide in g.guides:
            np.testing.assert_allclose(shape_object.manual_transform(root, guide.id), move, atol=1e-6)
        with tempfile.TemporaryDirectory() as tmp:
            starter_tools._custom_starters_dir = Path(tmp)
            self.addCleanup(setattr, starter_tools, '_custom_starters_dir', None)
            path = starter_tools.save_starter_file(root, 'Moved')
            state.selection.update(m.pieces)
            self.assertEqual(bpy.ops.designblender.reset_placement(), {'FINISHED'})
            _, after, _ = shape_object.starting_shape(root, store.load(root))
            np.testing.assert_allclose(after, before @ np.array(move)[:3, :3].T + [2, 0, 0], atol=4e-6)
            self.assertEqual(bpy.ops.designblender.load_saved_starter(filepath=str(path)), {'FINISHED'})
        loaded = state.root(bpy.context)
        _, after, _ = shape_object.starting_shape(loaded, store.load(loaded))
        np.testing.assert_allclose(after, before, atol=4e-6)
        self.assertEqual(bpy.ops.designblender.add_starter(kind='shirt'), {'FINISHED'})
        torso = next(v for v in store.load(state.root(bpy.context)).guides if v.name == 'Torso')
        self.assertAlmostEqual(torso.location[0], 2, places=5)

    def test_moved_manual_guides_can_be_detached_and_refitted(self):
        bpy.context.scene.cursor.location = (2, 0, 0)
        self.assertEqual(bpy.ops.designblender.add_starter(kind='shirt', manual_placement=True), {'FINISHED'})
        root = state.root(bpy.context)
        root.location.x += 1
        bpy.context.view_layer.update()
        g = store.load(root)
        front = next(p for p in g.pieces if p.name == 'Left Front')
        state.selection.clear()
        state.selection.add(front.id)
        center = shape_object.placed_positions(root, g, front, [[0, 0]])
        bpy.context.scene.designblender_placement.guide = 'NONE'
        g = store.load(root)
        self.assertIsNone(g.piece(front.id).placement.guide)
        np.testing.assert_allclose(shape_object.placed_positions(root, g, g.piece(front.id), [[0, 0]]), center, atol=1e-6)
        odd_avatars.build('person')
        frames = shape_object.manual_frames(root)
        with patch.object(placement_tools, '_sync_and_save', side_effect=placement.PlacementError('Cannot place')):
            with self.assertRaisesRegex(RuntimeError, 'Cannot place'):
                bpy.ops.designblender.fit_guides()
        for key, frame in shape_object.manual_frames(root).items():
            np.testing.assert_array_equal(frame, frames[key])
        self.assertEqual(shape_object.manual_frames(root).keys(), frames.keys())
        self.assertEqual(bpy.ops.designblender.fit_guides(), {'FINISHED'})
        for guide in store.load(root).guides:
            if guide.name.endswith(' Arm'):
                self.assertIsNone(shape_object.manual_transform(root, guide.id))

    def test_manual_fallback_preserves_fold_through_temporary_obstruction(self):
        odd_avatars.build('seated')
        with self.assertRaisesRegex(RuntimeError, 'body or pose.*Manual at Cursor'):
            bpy.ops.designblender.add_starter(kind='shirt')
        self.assertEqual(bpy.ops.designblender.add_starter(kind='shirt', manual_placement=True), {'FINISHED'})
        root = state.root(bpy.context)
        g = store.load(root)
        self.assertGreater(starter_shirt.collar_seam(g).fold.angle, math.radians(170))
        bpy.context.scene.designblender.body = None
        state.selection.update(p.id for p in g.pieces)
        self.assertEqual(bpy.ops.designblender.reset_placement(), {'FINISHED'})
        self.assertGreater(starter_shirt.collar_seam(store.load(root)).fold.angle, math.radians(170))

    def test_applying_size_scales_manual_guides_about_the_garment_origin(self):
        bpy.context.scene.cursor.location = (2, 0, 0)
        self.assertEqual(bpy.ops.designblender.add_starter(kind='shirt', manual_placement=True), {'FINISHED'})
        root = state.root(bpy.context)
        root.scale = (1.3,) * 3
        bpy.context.view_layer.update()
        mesh, before, _ = shape_object.starting_shape(root, store.load(root))
        self.assertEqual(bpy.ops.designblender.apply_size(), {'FINISHED'})
        state.selection.update(mesh.pieces)
        self.assertEqual(bpy.ops.designblender.reset_placement(), {'FINISHED'})
        g = store.load(root)
        self.assertGreater(starter_shirt.collar_seam(g).fold.angle, math.radians(170))
        _, after, _ = shape_object.starting_shape(root, g)
        # Fold spacing follows the thickness of the fabric after resizing.
        np.testing.assert_allclose(after, before, atol=.001)

    def test_add_and_redo_share_the_fit_and_folded_mesh(self):
        odd_avatars.build('person')
        for redo in (False, True):
            args = dict(initialized=True, use_guides=True, length=.76) if redo else {}
            with patch.object(meshing, 'build', wraps=meshing.build) as build, \
                    patch.object(starter_tools, '_try_human_guides', wraps=starter_tools._try_human_guides) as fit, \
                    patch.object(folding, 'refold', wraps=folding.refold) as replay:
                self.assertEqual(bpy.ops.designblender.add_starter(kind='shirt', **args), {'FINISHED'})
                self.assertEqual(fit.call_count, 1)
                self.assertLessEqual(build.call_count, 2)
                replay.assert_not_called()

    def test_narrow_waist_with_one_arm_out_keeps_the_full_sleeve(self):
        form = odd_avatars.narrow_waist(odd_avatars.person(arm_angle=90, right_arm_angle=40))
        by = starter_shirt._named(self._add_clear_shirt(form))
        front = by['Left Front']
        seam = edge_curve(front, front.outline[2])
        self.assertAlmostEqual(curves.evaluate(seam, .5)[0], seam[[0, -1], 0].mean(), delta=.0001)
        sleeve = by['Left Sleeve']
        sides = [edge_curve(sleeve, sleeve.outline[i]) for i in (1, 4)]
        a, b = [curves.evaluate(edge, .5) for edge in sides]
        self.assertGreater(abs(a[0] - b[0]), .34)

    def test_narrow_waist_keeps_its_shape_on_redo(self):
        form = odd_avatars.narrow_waist(odd_avatars.person())
        g = self._add_clear_shirt(form)

        def side(garment):
            p = starter_shirt._named(garment)['Left Front']
            return edge_curve(p, p.outline[2])

        seam = side(g)
        self.assertLess(curves.evaluate(seam, .5)[0], (seam[0, 0] + seam[-1, 0]) / 2 - .01)
        guides, _, skin, _ = starter_tools._try_human_guides(bpy.context, 'shirt')
        fit = starters.measurements_from_guides('shirt', guides, skin.positions, skin.triangles)
        self.assertEqual(bpy.ops.designblender.add_starter(
            kind='shirt', initialized=True, use_guides=True, **fit), {'FINISHED'})
        np.testing.assert_allclose(side(store.load(state.root(bpy.context))), seam)

    def test_saved_starter_keeps_turned_collar_and_curved_placements(self):
        with tempfile.TemporaryDirectory() as tmp:
            starter_tools._custom_starters_dir = Path(tmp)
            self.addCleanup(setattr, starter_tools, '_custom_starters_dir', None)
            bpy.context.scene.cursor.location = (.2, -.3, .1)
            self.assertEqual(bpy.ops.designblender.add_starter(kind='shirt', use_guides=False), {'FINISHED'})
            root = state.root(bpy.context)
            g = store.load(root)
            m, before, _ = shape_object.starting_shape(root, g)
            path = starter_tools.save_starter_file(root, 'Collar')
            self.assertEqual(bpy.ops.designblender.load_saved_starter(filepath=str(path)), {'FINISHED'})
            loaded = state.root(bpy.context)
            g = store.load(loaded)
            m, after, _ = shape_object.starting_shape(loaded, g)
            np.testing.assert_allclose(after, before, atol=3e-6)
            for h in folding.hinges(g, m, starter_shirt.folds(g)):
                for c in h.creases:
                    self.assertLess(folding.measured(c, m, after), -math.radians(145))

    def test_collar_starts_down_and_clear_on_turned_and_stocky_forms(self):
        for stocky, angle in ((False, 0), (False, math.pi / 2), (True, 0)):
            with self.subTest(stocky=stocky, angle=angle):
                form = make_standing_body('Form', facing_y=-1)
                bpy.context.view_layer.objects.active = form
                form.select_set(True)
                if stocky:
                    # Broaden this independent primitive form at its torso.
                    for v in form.data.vertices:
                        if .85 < v.co.z < 1.4 and abs(v.co.x) < .2:
                            v.co.x *= 1.25
                            v.co.y *= 1.3
                form.data.remesh_voxel_size = .025
                bpy.ops.object.voxel_remesh()
                form.matrix_world = Matrix.Translation((.3, -.2, 0)) @ Matrix.Rotation(angle, 4, 'Z')
                bpy.context.view_layer.update()
                bpy.context.scene.designblender.body = form
                self.assertEqual(bpy.ops.designblender.add_starter(kind='shirt'), {'FINISHED'})
                root = state.root(bpy.context)
                g = store.load(root)
                m, x, _ = shape_object.starting_shape(root, g)
                surface = body.read(bpy.context, form)
                self.assertEqual(checks.check_cloth_crossings(x, m.triangles).count, 0)
                self.assertEqual(checks.check_surface_crossings(x, m.triangles, surface.positions, surface.triangles).count, 0)
                by = {p.name: p for p in g.pieces}
                right, left = by['Right Front'], by['Left Front']
                holes = {h.id: h.position for h in left.buttonholes}
                buttons = placement.positions(g, right, [b.position for b in right.buttons])
                slits = placement.positions(g, left, [holes[b.hole] for b in right.buttons])
                np.testing.assert_allclose(buttons[:, 2], slits[:, 2], atol=1e-6)
                self.assertLess(np.max(np.ptp(buttons[:, :2], axis=0)), 1e-6)
                h, = folding.hinges(g, m, starter_shirt.folds(g))
                for c in h.creases:
                    self.assertLess(folding.measured(c, m, x), -math.radians(145))
                # Turning the collar should leave its cloth close to rest.
                r, p = m.rest[m.triangles], x[m.triangles]
                gradient = ((p[:, 1:] - p[:, :1]).transpose(0, 2, 1)
                            @ np.linalg.inv((r[:, 1:] - r[:, :1]).transpose(0, 2, 1)))
                stretch = np.linalg.svd(gradient, compute_uv=False)[:, 0]
                collar = m.pieces.index(next(p.id for p in g.pieces if p.name == 'Collar'))
                self.assertLess(np.percentile(stretch[m.triangle_piece == collar], 95), 1.10)
                owners = g.edge_owners()
                join = next(s.id for s in g.seams if {owners[v.edge][0].name for v in s.a + s.b}
                            == {'Left Collar Stand', 'Right Collar Stand'})
                for chain in m.chains:
                    if chain.seam == join:
                        self.assertLess(np.linalg.norm(x[chain.a] - x[chain.b], axis=1).max(), .001)
                # Exercise the same input builder and solver used by Simulate.
                data, warnings = solver.cloth_input(g, m, x, np.array(root.matrix_world))
                self.assertEqual(warnings, [])
                sim = solver.backend().start(data, [surface], -9.81, None)
                try:
                    for _ in range(12):
                        sim.step(1 / 120)
                    self.assertTrue(np.isfinite(sim.positions()).all())
                finally:
                    sim.close()

    def test_large_body_reset_and_saved_starter_clear_the_chin(self):
        form = make_standing_body('Large', facing_y=-1)
        bpy.context.view_layer.objects.active = form
        form.select_set(True)
        form.data.remesh_voxel_size = .025
        bpy.ops.object.voxel_remesh()
        form.matrix_world = Matrix.Scale(1.5, 4)
        bpy.context.view_layer.update()
        bpy.context.scene.designblender.body = form
        self.assertEqual(bpy.ops.designblender.add_starter(kind='shirt'), {'FINISHED'})
        root = state.root(bpy.context)
        g = store.load(root)
        m, before, _ = shape_object.starting_shape(root, g)
        state.selection.update(m.pieces)
        self.assertEqual(bpy.ops.designblender.reset_placement(), {'FINISHED'})
        g = store.load(root)
        self.assertEqual(len(starter_shirt.folds(g)), 1)
        _, after, _ = shape_object.starting_shape(root, g)
        np.testing.assert_allclose(after, before, atol=3e-6)
        with tempfile.TemporaryDirectory() as tmp:
            starter_tools._custom_starters_dir = Path(tmp)
            self.addCleanup(setattr, starter_tools, '_custom_starters_dir', None)
            path = starter_tools.save_starter_file(root, 'Large')
            self.assertEqual(bpy.ops.designblender.load_saved_starter(filepath=str(path)), {'FINISHED'})
        loaded = state.root(bpy.context)
        other, saved, _ = shape_object.starting_shape(loaded, store.load(loaded))

        # Triangulating the saved pattern can reorder vertices.
        def order(mesh):
            return np.lexsort((mesh.rest[:, 1].round(7), mesh.rest[:, 0].round(7), mesh.vertex_piece))

        np.testing.assert_allclose(other.rest[order(other)], m.rest[order(m)], atol=1e-7)
        np.testing.assert_allclose(saved[order(other)], before[order(m)], atol=3e-6)
