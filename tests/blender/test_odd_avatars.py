# SPDX-License-Identifier: Apache-2.0
"""Small workflow regression; the larger rendered trial is measure_odd_avatars.py."""
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

import designblender
from designblender import solver
from designblender.blender import body, shape_object, starter_tools, store
from designblender.core import body_guides, checks, cloth_scale, document, starters
import dressing
import odd_avatars


class OddAvatarTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        body._cache.clear()

    def _check_branch(self, avatar, part, base, axis, radius):
        axis = np.array(axis) / np.linalg.norm(axis)
        surface = body.read(bpy.context, avatar.object, require_closed=False)
        tree = BVHTree.FromPolygons(surface.positions.tolist(), surface.triangles.tolist(), all_triangles=True)
        point, normal, _, _ = tree.find_nearest(Vector(avatar.parts[part][0]))
        point, normal = np.array(point), np.array(normal)
        section = starters.find_cross_section(surface.positions, surface.triangles, point, normal)
        self.assertLess(starters._loop_point_distance(section.loop, point), 1e-6)
        self.assertAlmostEqual(section.radius, radius, delta=.006)
        self.assertLess(np.linalg.norm(np.cross(section.center - base, axis)), .01)
        self.assertGreater(section.direction @ axis, .98)

        turn = np.array(Matrix.Rotation(1.9, 3, Vector((2, -1, 3))))
        turned = starters.find_cross_section(surface.positions @ turn.T, surface.triangles,
                                             turn @ point, turn @ normal)
        np.testing.assert_allclose(turned.center @ turn, section.center, atol=.001)
        np.testing.assert_allclose(turned.direction @ turn, section.direction, atol=.02)
        self.assertAlmostEqual(turned.girth, section.girth, delta=.002)

        # Check the actual panels against the modeled branch, independently
        # of the ring the operator chose and of Check Garment.
        root, messages = dressing.start(bpy.context, avatar, 'tube', part)
        self.assertFalse(messages)
        _, mesh, positions = dressing.drape(root)
        self.assertTrue(dressing.surrounds(positions, mesh.triangles, base, axis))
        self.assertGreater(np.array(root.matrix_world)[:3, 2] @ axis, .98)
        self.assertLess(np.linalg.norm(np.cross(positions - base, axis), axis=1).max(), 1.8 * radius)
        cloth = BVHTree.FromPolygons(positions.tolist(), mesh.triangles.tolist(), all_triangles=True)
        self.assertFalse(tree.overlap(cloth))

    def test_tube_on_the_short_arm_and_turned_arm(self):
        self._check_branch(odd_avatars.build('uneven'), 'left arm', (.15, 0., 1.32), (.574, 0., -.819), .04)

    def test_tube_on_the_short_arm_lowered_toward_the_chest(self):
        shape = odd_avatars.person(left=.45, left_leg=.75, arm_angle=25)
        avatar = odd_avatars.Avatar(odd_avatars.skin(shape), shape.parts, [])
        bpy.context.view_layer.update()
        bpy.context.scene.designblender.body = avatar.object
        self._check_branch(avatar, 'left arm', (.15, 0., 1.32), (.423, 0., -.906), .04)

    def test_hover_stays_on_the_arm_even_when_the_inner_gap_closes(self):
        shape = odd_avatars.person(left=.45, left_leg=.75, arm_angle=20)
        obj = odd_avatars.skin(shape)
        bpy.context.view_layer.update()
        mesh, tree = starter_tools._around_body_mesh(bpy.context, obj)
        point, normal, _, _ = tree.find_nearest(shape.parts["left arm"][0])
        section = mesh.find_cross_section(point, normal)
        self.assertLess(section.girth, .36)
        self.assertGreater(section.center[0], .18)
        self.assertGreater(section.direction @ (.342, 0., -.940), .98)

    def test_tube_on_the_tail_and_turned_tail(self):
        self._check_branch(odd_avatars.build('four legs'), 'tail', (-.47, 0., .67), (-.23, 0., -.10), .05)

    def test_waist_click_and_small_hand_motion_hang_the_skirt_down(self):
        avatar = odd_avatars.build("person")
        mesh, tree = starter_tools._around_body_mesh(bpy.context, avatar.object)
        point, normal, _, _ = tree.find_nearest(Vector(avatar.parts["waist"][0]))
        section = mesh.find_cross_section(point, normal)
        for travel in (0., .002):
            props, _, _ = starter_tools._measure_drag(mesh, "skirt", section, travel)
            bpy.context.scene.designblender.garment = None
            bpy.ops.designblender.starter_around_body("EXEC_DEFAULT", **props)
            _, _, positions = dressing.drape(bpy.context.scene.designblender.garment)
            self.assertLess(positions[:, 2].min(), point.z - .45)
            self.assertLess(positions[:, 2].max(), point.z + .08)
            scarf, _, _ = starter_tools._measure_drag(mesh, "scarf", section, travel)
            self.assertGreater(scarf["frame_direction"][2], .99)
        upward = .27 * section.direction[2]
        props, _, _ = starter_tools._measure_drag(mesh, "skirt", section, upward)
        self.assertLess(props["frame_direction"][2], -.99)

    def test_drag_from_a_tilted_opening_ends_at_the_pointer(self):
        op = starter_tools.DESIGNBLENDER_OT_starter_around_body
        area = SimpleNamespace(header_text_set=lambda text: None, tag_redraw=lambda: None)
        context = SimpleNamespace(scene=bpy.context.scene, area=area)
        for name, part in (("four legs", "tail"), ("uneven", "left arm")):
            avatar = odd_avatars.build(name)
            mesh, tree = starter_tools._around_body_mesh(bpy.context, avatar.object)
            click, end = avatar.parts[part]
            point, normal, _, _ = tree.find_nearest(Vector(click))
            section = mesh.find_cross_section(point, normal)
            axis = section.direction
            view = -section.radial
            drag = SimpleNamespace(kind="tube", _section_mesh=mesh, _locked_section=section,
                                   _raycast_body=lambda ctx, p: (p - 2 * view, view, None, None))
            op._update_drag(drag, context, section.point)
            self.assertIsNone(drag._drag_end_loop)
            self.assertIsNotNone(drag._drag_properties)
            # Moving into the tilted ring shouldn't create a backwards sleeve.
            op._update_drag(drag, context, section.center)
            self.assertIsNone(drag._drag_properties)
            self.assertIn("past the start ring", drag._preview_message)
            releases = [np.array(tree.find_nearest(Vector(end))[0])]
            if name == "uneven":
                releases.append(section.center + .19 * axis)
            for release in releases:
                op._update_drag(drag, context, release)
                props = drag._drag_properties
                self.assertIsNotNone(props)
                np.testing.assert_allclose((drag._drag_end_loop - release) @ axis, 0., atol=1e-6)
                tip = np.array(props["frame_center"]) + props["length"] * np.array(props["frame_direction"])
                np.testing.assert_allclose(tip, drag._drag_end_center, atol=1e-6)

    def test_dressing_refuses_a_missing_end_on_the_seated_leg(self):
        avatar = odd_avatars.build("seated")
        objects = set(bpy.data.objects)
        with self.assertRaisesRegex(starters.StarterError, "No closed loop on this part"):
            dressing.start(bpy.context, avatar, "tube", "left leg")
        self.assertIsNone(bpy.context.scene.designblender.garment)
        self.assertEqual(set(bpy.data.objects), objects)

    def test_ordinary_sections_keep_their_measurements(self):
        avatar = odd_avatars.build('person')
        surface = body.read(bpy.context, avatar.object)
        mesh = starters.prepare_cross_section_mesh(surface.positions, surface.triangles)
        for part, center, axis, girth in (
                ('left arm', (.262, 0., 1.160), (.574, 0., -.819), .244),
                ('left leg', (.09, 0., .496), (0., 0., 1.), .387),
                ('neck', (0., 0., 1.412), (0., 0., 1.), .365),
                ('chest', (0., 0., 1.172), (0., 0., 1.), .842)):
            with self.subTest(part=part):
                section = mesh.find_cross_section(avatar.parts[part][0])
                np.testing.assert_allclose(section.center, center, atol=.005)
                self.assertGreater(abs(section.direction @ axis), .99)
                self.assertAlmostEqual(section.girth, girth, delta=.006)

    def test_tiny_avatar_keeps_small_starter_measurements(self):
        avatar = odd_avatars.build('3 cm tall')
        root, _ = dressing.start(bpy.context, avatar, 'tube', 'left arm')
        garment = store.load(root)
        self.assertLess(garment.particle_distance, .002)
        self.assertTrue(all(f.thickness < .0001 for f in garment.fabrics))
        self.assertLess(np.ptp(shape_object.read(shape_object.find(root)).positions, axis=0).max(), .02)
        # The operator used to clamp both widths to 5 mm and refuse the shirt.
        top, _ = dressing.start(bpy.context, avatar, 'tshirt')
        self.assertIsNotNone(top)
        self.assertLess(store.load(top).particle_distance, .002)
        garment, mesh, positions = dressing.drape(top)
        cloth, _ = solver.cloth_input(garment, mesh, positions, np.array(top.matrix_world))
        surface = body.read(bpy.context, avatar.object)
        simulation = solver.backend().start(cloth, [surface], gravity=0.)
        try:
            simulation.step(1 / 120)
            self.assertTrue(np.isfinite(simulation.positions()).all())
            self.assertLess(np.ptp(simulation.positions(), axis=0).max(), .03)
        finally:
            simulation.close()

    def test_cape_just_above_31_mm_keeps_the_outline_scale(self):
        with patch.dict(odd_avatars._MESHES, {'small': (odd_avatars._scaled(.0305), [], True)}):
            avatar = odd_avatars.build('small')
            root, _ = dressing.start(bpy.context, avatar, 'cape')
            garment, mesh, positions = dressing.drape(root)
            data, _ = solver.cloth_input(garment, mesh, positions)
            self.assertEqual(data.working_unit(), cloth_scale.pattern_unit(garment.pieces))
            sim = solver.backend().start(data, [body.read(bpy.context, avatar.object)], gravity=0.)
            self.addCleanup(sim.close)
            sim.step(1 / 120)

    def test_tiny_cape_resumes_after_fit_across_31_mm_and_reopening(self):
        avatar = odd_avatars.build('3 cm tall')
        root, _ = dressing.start(bpy.context, avatar, 'cape')
        before, original, _ = dressing.drape(root)
        run = dressing.simulate(bpy.context, close=1, hang=35, fit=1.03)
        self.assertFalse(run.refused)
        self.assertGreater(run.fit, 1.02)
        fitted, mesh, _ = dressing.drape(root)
        # The solver can finish another step between requesting Stop and saving.
        def width(m):
            return max(np.ptp(m.rest[m.vertex_piece == i], axis=0).max() for i in range(len(m.pieces)))
        self.assertGreater(width(mesh), .03125)
        self.assertAlmostEqual(fitted.particle_distance / before.particle_distance, width(mesh) / width(original))
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / 'Fitted cape.blend')
            bpy.ops.wm.save_as_mainfile(filepath=path)
            bpy.ops.wm.open_mainfile(filepath=path)
        saved = store.load(bpy.context.scene.designblender.garment)
        self.assertEqual(saved.particle_distance, fitted.particle_distance)
        resumed = dressing.simulate(bpy.context, close=1, hang=1)
        self.assertFalse(resumed.refused, resumed.messages)
        self.assertGreater(resumed.steps, 0)

    def test_intersecting_round_parts_are_usable_by_the_solver(self):
        for name in ('separate pieces', 'crowded edges'):
            with self.subTest(avatar=name):
                avatar = odd_avatars.build(name)
                surface = body.read(bpy.context, avatar.object)
                root, _ = dressing.start(bpy.context, avatar, 'tube', 'left arm')
                dressing.coarsen(root)
                garment, mesh, positions = dressing.drape(root)
                cloth, _ = solver.cloth_input(garment, mesh, positions, np.array(root.matrix_world))
                simulation = solver.backend().start(cloth, [surface], gravity=0.)
                try:
                    simulation.step(1 / 120)
                    self.assertTrue(np.isfinite(simulation.positions()).all())
                finally:
                    simulation.close()

    def test_waist_hover_uses_the_visible_union_of_separate_pieces(self):
        avatar = odd_avatars.build("separate pieces")
        mesh, tree = starter_tools._around_body_mesh(bpy.context, avatar.object)
        for shift in (0., .002, .004):
            point, normal, _, _ = tree.find_nearest(Vector(avatar.parts["waist"][0] + [0., 0., shift]))
            section = mesh.find_cross_section(point, normal)
            self.assertAlmostEqual(section.girth, .789, delta=.004)
            self.assertLess(starters._loop_point_distance(section.loop, np.array(point)), 1e-6)

    def test_sweep_human_starters_match_the_interactive_click(self):
        for name, kind, part in (("short and wide", "tshirt", "chest"),
                                 ("blob", "poncho", "waist"),
                                 ("no neck", "cape", "neck")):
            with self.subTest(avatar=name, kind=kind):
                avatar = odd_avatars.build(name)
                surface = body.read(bpy.context, avatar.object)
                tree = BVHTree.FromPolygons(surface.positions.tolist(), surface.triangles.tolist(),
                                            all_triangles=True)
                point, normal, _, _ = tree.find_nearest(Vector(avatar.parts[part][0]))
                hover = SimpleNamespace(kind=kind, _last_hover_co=None,
                                        _raycast_body=lambda context, event: (None, None, point, normal))
                context = SimpleNamespace(scene=bpy.context.scene,
                                          evaluated_depsgraph_get=bpy.context.evaluated_depsgraph_get,
                                          area=SimpleNamespace(header_text_set=lambda text: None,
                                                               tag_redraw=lambda: None))
                starter_tools.DESIGNBLENDER_OT_starter_around_body._update_hover(hover, context, None)
                self.assertIsNone(hover._preview_section)
                self.assertIn("Manual at Cursor", hover._preview_message)
                with self.assertRaisesRegex(starters.StarterError, "Manual at Cursor.*G/R/S"):
                    dressing.around(bpy.context, avatar, kind, part)
                # A scripted EXEC must not bypass the refusal shown while hovering.
                with self.assertRaisesRegex(RuntimeError, "Manual at Cursor.*G/R/S"):
                    bpy.ops.designblender.starter_around_body(
                        'EXEC_DEFAULT', kind=kind, initialized=True, use_frame=True,
                        frame_center=point)
                self.assertIsNone(bpy.context.scene.designblender.garment)

    def test_automatic_fit_checks_the_aligned_body_at_each_heading(self):
        avatar = odd_avatars.build("faces +X")
        context = bpy.context
        context.scene.designblender_placement.facing = 'AUTO'
        for kind in ("tshirt", "trousers"):
            # Without alignment, still refuse the unsuitable guide frame cleanly.
            objects = set(bpy.data.objects)
            with patch.object(starter_tools, "_turned_body", return_value=None):
                with self.assertRaisesRegex(RuntimeError, "Manual at Cursor.*G/R/S.*pins"):
                    bpy.ops.designblender.add_starter(kind=kind, add_to_current=True)
            self.assertIsNone(context.scene.designblender.garment)
            self.assertEqual(set(bpy.data.objects), objects)
        for angle in (0., np.pi / 2, np.pi, -np.pi / 2):
            avatar.object.matrix_world = Matrix.Rotation(angle, 4, 'Z')
            context.view_layer.update()
            surface = body.read(context, avatar.object)
            for kind in ("tshirt", "trousers"):
                with self.subTest(angle=angle, kind=kind):
                    root, _ = dressing.start(context, avatar, kind)
                    garment, mesh, points = dressing.drape(root)
                    self.assertEqual(len(garment.guides), 6)
                    self.assertFalse(checks.check_surface_crossings(
                        points, mesh.triangles, surface.positions, surface.triangles).count)
                    self.assertFalse(checks.check_body_penetration(
                        surface.positions, surface.triangles, points).count)
                    dressing._remove(root)

    def test_short_arm_error_follows_the_wearer_and_explains_trouser_measurements(self):
        obj = odd_avatars.skin(odd_avatars.person(arm_angle=90, left=.06))
        bpy.context.scene.designblender.body = obj
        for angle in (0., np.pi):
            obj.matrix_world = Matrix.Rotation(angle, 4, 'Z')
            bpy.context.view_layer.update()
            for kind in ("tshirt", "shirt", "trousers"):
                with self.subTest(angle=angle, kind=kind):
                    with self.assertRaisesRegex(RuntimeError, "Left Arm.*Manual at Cursor") as error:
                        bpy.ops.designblender.add_starter(kind=kind)
                    if kind == "trousers":
                        self.assertNotIn("armhole", str(error.exception))
                        self.assertIn("all six human guides", str(error.exception))

    def test_incompatible_starters_refuse_without_changing_the_scene(self):
        for name, kinds in (("short and wide", ("tshirt", "trousers")),
                            ("huge head", ("tshirt", "trousers")),
                            ("arms down", ("tshirt", "trousers")),
                            ("hunched", ("tshirt", "trousers")),
                            ("no neck", ("cape", "shirt")),
                            ("blob", ("sleeveless_top", "poncho", "shirt")),
                            ("wings", ("tshirt", "hooded_jacket", "shirt")),
                            ("six limbs", ("tshirt", "shirt"))):
            avatar = odd_avatars.build(name)
            for kind in kinds:
                with self.subTest(avatar=name, kind=kind):
                    objects = set(bpy.data.objects)
                    with self.assertRaisesRegex(RuntimeError, "Manual at Cursor.*G/R/S.*pins"):
                        bpy.ops.designblender.add_starter(kind=kind, add_to_current=True)
                    self.assertIsNone(bpy.context.scene.designblender.garment)
                    self.assertEqual(set(bpy.data.objects), objects)

    def test_section_check_catches_the_old_skin_point_start(self):
        for name, kind, clicked, intended in (("short and wide", "tshirt", "chest", "chest"),
                                               ("short and wide", "trousers", "chest", "waist"),
                                               ("no neck", "cape", "neck", "neck")):
            with self.subTest(avatar=name, kind=kind):
                avatar = odd_avatars.build(name)
                surface = body.read(bpy.context, avatar.object)
                tree = BVHTree.FromPolygons(surface.positions.tolist(), surface.triangles.tolist(), all_triangles=True)
                point, normal, _, _ = tree.find_nearest(Vector(avatar.parts[clicked][0]))
                radial = body_guides._plane_basis(np.array(normal))[0]
                frame = starter_tools._frame_matrix(point, (0, 0, 1), radial)
                garment = starters.draft(kind, **starters.default_measurements(kind, starter_tools._body_scale(bpy.context)))
                target, target_normal, _, _ = tree.find_nearest(Vector(avatar.parts[intended][0]))
                section = starters.find_cross_section(surface.positions, surface.triangles, target, target_normal)
                problems = starters.placement_problems(
                    garment, kind, section.center, section.direction, section.radius, root_matrix=frame)
                self.assertTrue(problems, "The former fallback must not pass the section check")

    def test_ordinary_human_starters_still_surround_their_guides(self):
        avatar = odd_avatars.build("person")
        for kind in starters.HUMAN_GUIDE_KINDS:
            with self.subTest(kind=kind):
                root, said = dressing.start(bpy.context, avatar, kind)
                if kind == "hooded_jacket":
                    self.assertEqual(said, ["Simulate with Gravity and Stop When Settled on."])
                else:
                    self.assertEqual(said, [])
                garment = store.load(root)
                self.assertEqual(starters.placement_problems(
                    garment, kind, *starters.placement_section(kind, garment.guides)), [])
                dressing._remove(root)

    def test_bad_clearance_move_cannot_change_an_existing_garment(self):
        avatar = odd_avatars.build("person")
        root, _ = dressing.start(bpy.context, avatar, "tshirt")
        before = document.dumps(store.load(root))
        objects = set(bpy.data.objects)

        def wrong_side(context, garment, root_matrix=None):
            back = next(p for p in garment.pieces if p.name == "Back")
            back.placement.location = (0., -.8, 0.)
            return []

        with patch.object(starter_tools, "_clear_garment_against_body", wrong_side):
            with self.assertRaisesRegex(RuntimeError, "same side.*Manual at Cursor"):
                bpy.ops.designblender.add_starter(kind="tshirt", add_to_current=True)
        self.assertEqual(bpy.context.scene.designblender.garment, root)
        self.assertEqual(document.dumps(store.load(root)), before)
        self.assertEqual(set(bpy.data.objects), objects)

    def test_coarse_tshirt_clears_person_after_finishing_and_refitting(self):
        from blender.test_finish_clearance import surface
        from designblender.blender import finished_mesh
        context = bpy.context
        avatar = odd_avatars.build('person')
        root, _ = dressing.start(context, avatar, 'tshirt')
        dressing.coarsen(root)
        result = dressing.simulate(context, fit=1.03)
        self.assertFalse(result.refused, result.refused)
        self.assertAlmostEqual(result.fit, 1.03, places=3)
        dressing.inspect(context, root, result)
        self.assertFalse(result.worn, result.worn)
        self.assertFalse(result.problems, result.problems)
        self.assertEqual(dressing.finish(context, root), '')
        self.assertEqual(dressing.fallen(body.read(context, avatar.object), *surface(finished_mesh.find(root))), '')

        other = avatar.object.copy()
        other.data = avatar.object.data.copy()
        other.data.transform(Matrix.Scale(.98, 4))
        context.scene.collection.objects.link(other)
        context.view_layer.update()
        self.assertEqual(dressing.rebuild(context, root, other), '')
        refit = dressing.inspect(context, root, dressing.Result())
        self.assertFalse(refit.worn, refit.worn)
        self.assertFalse(refit.problems, refit.problems)
        self.assertEqual(dressing.fallen(body.read(context, other), *surface(finished_mesh.find(root))), '')

    def test_turned_snake_can_be_dressed_finished_rebuilt_and_exported(self):
        from designblender.core.held_points import attachment_points
        from sansar_file import welded_particle_ids
        avatar = odd_avatars.build('snake')
        matrix = Matrix.Translation((1, -2, .3)) @ Matrix.Rotation(.7, 4, 'Z')
        avatar.object.matrix_world = matrix
        avatar.parts = {key: tuple(np.array(matrix @ Vector(p)) for p in points)
                        for key, points in avatar.parts.items()}
        bpy.context.view_layer.update()
        root, _ = dressing.start(bpy.context, avatar, 'tube', 'neck')
        dressing.coarsen(root)
        dressing.hold_top(root)
        result = dressing.simulate(bpy.context, close=100, hang=120, fit=1.03)
        self.assertFalse(result.refused, result.refused)
        self.assertAlmostEqual(result.fit, 1.03, places=3)
        self.assertGreater(result.motion, .001)
        properties = dressing.around(bpy.context, avatar, 'tube', 'neck')
        dressing.inspect(bpy.context, root, result, (properties['frame_center'], properties['frame_direction']))
        self.assertFalse(result.problems, result.problems)
        self.assertFalse(result.worn, result.worn)
        self.assertEqual(dressing.finish(bpy.context, root), '')
        garment = store.load(root)
        mesh, positions, missing = shape_object.starting_shape(root, garment)
        self.assertFalse(missing)
        cloth, warnings = dressing.read_export(bpy.context, root)
        self.assertFalse(warnings, warnings)
        self.assertEqual([piece['id'] for piece in cloth.extension['pieces']], mesh.pieces)
        ids = welded_particle_ids(mesh)
        expected = np.zeros((ids.max() + 1, 3))
        np.add.at(expected, ids, positions)
        expected /= np.bincount(ids)[:, None]
        np.testing.assert_allclose(cloth.positions, expected * (-1., -1., 1.), atol=2e-7, rtol=0)
        band, = garment.attachments
        hold, = cloth.extension['attachments']
        self.assertEqual((hold['kind'], hold['name'], hold['region']), ('body', band.id, band.region))
        held = attachment_points(garment, mesh)[band.id]
        rim = set(ids[held])
        # v3 shares the covered area with the other corners of each triangle.
        adjacent = mesh.triangles[np.isin(mesh.triangles, held).any(axis=1)]
        saved = set(cloth.read(hold['particles']))
        self.assertTrue(rim and rim <= saved <= set(ids[adjacent].ravel()))
        self.assertTrue((cloth.read(hold['weights']) > 0).all())
        # Another head shape, with the dressed neck unchanged.
        other = avatar.object.copy()
        other.data = avatar.object.data.copy()
        for vertex in other.data.vertices:
            if vertex.co.z > .65:
                vertex.co.z += .01
        bpy.context.scene.collection.objects.link(other)
        bpy.context.view_layer.update()
        self.assertEqual(dressing.rebuild(bpy.context, root, other), '')
