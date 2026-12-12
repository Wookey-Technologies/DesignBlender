# SPDX-License-Identifier: Apache-2.0
"""Small workflow regression; the larger rendered trial is measure_odd_avatars.py."""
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
from designblender.core import body_guides, document, starters
import dressing
import odd_avatars


class OddAvatarTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        body._cache.clear()

    def _check_branch(self, name, part, base, axis, radius):
        avatar = odd_avatars.build(name)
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
        self._check_branch('uneven', 'left arm', (.15, 0., 1.32), (.574, 0., -.819), .04)

    def test_tube_on_the_tail_and_turned_tail(self):
        self._check_branch('four legs', 'tail', (-.47, 0., .67), (-.23, 0., -.10), .05)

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

    def test_incompatible_starters_refuse_without_changing_the_scene(self):
        for name, kinds in (("short and wide", ("tshirt", "trousers")),
                            ("huge head", ("tshirt", "trousers")),
                            ("arms down", ("tshirt", "trousers")),
                            ("hunched", ("tshirt", "trousers")),
                            ("faces +X", ("tshirt", "trousers")),
                            ("no neck", ("cape",)),
                            ("blob", ("sleeveless_top", "poncho")),
                            ("wings", ("tshirt", "hooded_jacket")),
                            ("six limbs", ("tshirt",))):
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
                    self.assertEqual(said, ["Sew with Gravity off and Stop When Settled on. Once settled, enable Gravity and Simulate again."])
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

    def test_turned_snake_can_be_dressed_finished_rebuilt_and_exported(self):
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
        for version in ('V1', 'V2'):
            self.assertEqual(dressing.export(bpy.context, root, version), '')
        # Another head shape, with the dressed neck unchanged.
        other = avatar.object.copy()
        other.data = avatar.object.data.copy()
        for vertex in other.data.vertices:
            if vertex.co.z > .65:
                vertex.co.z += .01
        bpy.context.scene.collection.objects.link(other)
        bpy.context.view_layer.update()
        self.assertEqual(dressing.rebuild(bpy.context, root, other), '')
