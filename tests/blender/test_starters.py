# SPDX-License-Identifier: Apache-2.0
import contextlib
import io
import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

import designblender
import dressing
from designblender import solver
from designblender.blender import (body as collision_body, check_tools, drape_run, finish_checks, graphic_look,
                                   mannequin_tools, shape_object, start_clearance, starter_tools, state, store)
from designblender.core import checks, document, editing, fabrics, mirroring, placement, starters, trims
from designblender.core.document import Graphic
from test_placement_tools import make_remeshed_body, make_standing_body


def _make_cylinder_obj(name="Limb", r0=0.09, r1=0.07, length=0.65, rot=(0.0, 0.0, 0.0), loc=(0.0, 0.0, 0.4)):
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=True, segments=32,
        radius1=r0, radius2=r1, depth=length,
    )
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.rotation_euler = Euler(rot, "XYZ")
    obj.location = Vector(loc)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.update()
    return obj


def _make_shoulder_form(name="Form"):
    """Single clean closed ellipsoid body (no overlapping boolean parts)."""
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=3, radius=1.0,
                               matrix=Matrix.Translation((0, 0, 1.15)) @ Matrix.Diagonal((0.18, 0.13, 0.24, 1.0)))
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.update()
    return obj


def _simulate_short(body_obj, root, close_steps=140, hang_steps=40, particle_distance=0.03):
    garment = store.load(root)
    garment.particle_distance = particle_distance
    store.save(root, garment)
    body_data = collision_body.read(bpy.context, body_obj, require_closed=True)
    mesh, start_pos, _ = shape_object.starting_shape(root, garment)
    cloth, _ = solver.cloth_input(garment, mesh, start_pos, pin_matrix=np.array(root.matrix_world))
    sim = solver.backend().start(cloth, [body_data], 0.0, False)
    closed_at = None
    try:
        for step in range(1, close_steps + 1):
            sim.step(1.0 / 60.0)
            if sim.sewn():
                closed_at = step
                break
        sim.set_gravity(-9.81)
        for step in range(1, hang_steps + 1):
            sim.step(1.0 / 60.0)
            if closed_at is None and sim.sewn():
                closed_at = close_steps + step
        final_pos = sim.positions()
    finally:
        sim.close()
    findings = checks.run_all(garment, mesh, final_pos, body_data.positions, body_data.triangles)
    return closed_at, final_pos, findings, mesh.triangles


class StarterBlenderTest(unittest.TestCase):
    def _manual_report(self, kind, **kwargs):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = bpy.ops.designblender.add_starter(kind=kind, manual_placement=True, **kwargs)
        self.assertEqual(result, {'FINISHED'})
        return output.getvalue()

    def _start_warnings(self, root, skin):
        run = SimpleNamespace()
        drape_run.prepare(run, root, [skin], bpy.context.scene.designblender_simulation)
        drape_run.resize(run)
        run.entries = [(run.root, run.data, False)]
        run.members = [run]
        run.combined = run.data  # one garment is its own outfit
        messages = []
        run.report = lambda level, text: messages.append((level, text))
        drape_run._prepare_start(run, [skin])
        for level, text in messages:
            self.assertEqual(level, {'WARNING'})
            self.assertIn(text, run.warnings)
        return " ".join(text for _, text in messages)

    def test_manual_add_and_merge_report_only_the_new_panels_to_place(self):
        context = bpy.context
        bpy.ops.mesh.primitive_cube_add(size=2.)
        prop = context.object
        context.scene.designblender.body = prop
        first = self._manual_report('tshirt')
        self.assertIn("Warning: Cloth inside the body (Front, Back, Left Sleeve", first)
        root = state.root(context)
        root.select_set(False)
        prop.select_set(True)
        context.view_layer.objects.active = prop
        added = self._manual_report('sleeveless_top', add_to_current=True)
        self.assertEqual(state.root(context), root)
        garment = store.load(root)
        names = [p.name for p in garment.pieces if p.id in state.selection]
        self.assertEqual(len(names), 2)
        self.assertIn(f"Warning: Cloth inside the body ({', '.join(names)})", added)
        self.assertNotIn("Sleeve", added)
        self.assertIn("Place Piece", added)
        self.assertNotIn("with G", added)

    def test_manual_miniature_away_from_origin_warns_at_add_and_simulate(self):
        context = bpy.context
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=.5, location=(7.,) * 3)
        prop = context.object
        prop.scale = (.03,) * 3
        context.scene.cursor.location = prop.location
        context.scene.designblender.body = prop
        context.view_layer.update()
        added = self._manual_report('tshirt')
        root = state.root(context)
        names = ", ".join(p.name for p in store.load(root).pieces)
        self.assertIn(f"Warning: Cloth inside the body ({names})", added)
        warning = self._start_warnings(root, collision_body.read(context, prop))
        self.assertIn(f"Cloth inside the body ({names})", warning)
        self.assertIn("Stop if running", warning)
        self.assertIn("Place Piece", warning)

    def test_manual_start_checks_pieces_again_after_moving_the_garment(self):
        context = bpy.context
        form = _make_cylinder_obj("Prop", r0=.15, r1=.15, length=1.7, loc=(0., 0., .85))
        context.scene.designblender.body = form
        context.scene.cursor.location = (2., 0., 0.)
        with patch.object(finish_checks, 'placement_warning', wraps=finish_checks.placement_warning) as check:
            self.assertEqual(bpy.ops.designblender.add_starter(kind='tshirt', manual_placement=True), {'FINISHED'})
            check.assert_called_once()
        root = state.root(context)
        skin = collision_body.read(context, form)

        with patch.object(finish_checks, '_surface', wraps=finish_checks._surface) as surface:
            self.assertNotIn("inside the body", self._start_warnings(root, skin))
            surface.assert_not_called()
        root.location = (0., 0., 1.15)
        context.view_layer.update()
        before = shape_object.read(shape_object.find(root)).positions
        warning = self._start_warnings(root, skin)
        self.assertIn("Front, Back", warning)
        self.assertNotIn("Sleeve", warning)
        self.assertIn("outside", warning)
        np.testing.assert_array_equal(shape_object.read(shape_object.find(root)).positions, before)
        root.location.x = 1.
        context.view_layer.update()
        self.assertNotIn("inside the body", self._start_warnings(root, skin))

    def test_manual_flush_patch_between_vertices_but_not_edge_contact(self):
        bpy.ops.mesh.primitive_cube_add(size=.125)
        skin = collision_body.read(bpy.context, bpy.context.object)
        garment = document.new_garment("Bag")
        piece = editing.add_rectangle(garment, "Flap", (0, 0), (1, 1))
        mesh = SimpleNamespace(pieces=[piece.id], triangles=np.array([[0, 1, 2]]),
                               vertex_piece=np.zeros(3, int), source_unit=1.)
        points = np.array([[-1., -1., .0625], [1., -1., .0625], [0., 1., .0625]])
        self.assertIn("Flap", finish_checks.placement_warning(garment, mesh, points, skin))
        points[:2, 1] = .0625
        self.assertFalse(finish_checks.placement_warning(garment, mesh, points, skin))

    def test_manual_warning_includes_a_buried_piece_and_a_crossing_between_vertices(self):
        bpy.ops.mesh.primitive_cube_add(size=1.)
        skin = collision_body.read(bpy.context, bpy.context.object)
        garment = document.new_garment("Pack")
        pieces = [editing.add_rectangle(garment, name, (0, 0), (1, 1)).id
                  for name in ("Tab", "Flap", "Strap")]
        mesh = SimpleNamespace(pieces=pieces, triangles=np.arange(9).reshape(-1, 3),
                               vertex_piece=np.repeat(np.arange(3), 3), source_unit=1.)
        tab = np.array([[0., 0., 0.], [.2, 0., 0.], [0., .2, 0.]])
        points = np.vstack((tab, [[-2., -2., 0.], [2., -2., 0.], [0., 2., 0.]], tab + 1.))
        warning = finish_checks.placement_warning(garment, mesh, points, skin)
        self.assertIn("Tab, Flap", warning)
        self.assertNotIn("Strap", warning)
        added = finish_checks.placement_warning(garment, mesh, points, skin, pieces=pieces[1:])
        self.assertIn("Flap", added)
        self.assertNotIn("Tab", added)
        self.assertFalse(finish_checks.placement_warning(garment, mesh, points, skin, pieces=pieces[2:]))

    def test_human_guide_refusal_reports_the_failed_opening(self):
        import odd_avatars
        odd_avatars.build("no neck")
        with self.assertRaisesRegex(RuntimeError, "neck opening.*Manual at Cursor"):
            bpy.ops.designblender.add_starter(kind="cape")
        self.assertIsNone(state.root(bpy.context))

    def test_saved_starter_clears_marks_from_a_refused_fit(self):
        import odd_avatars
        context = bpy.context
        bpy.ops.designblender.add_starter(kind="scarf")
        saved = starter_tools.save_starter_file(state.root(context), "Scarf")
        odd_avatars.build("six limbs")
        with self.assertRaisesRegex(RuntimeError, "orange marks"):
            bpy.ops.designblender.add_starter(kind="tshirt")
        self.assertIsNotNone(check_tools.guide_miss(context))
        with self.assertRaisesRegex(RuntimeError, "all six human guides.*orange marks") as error:
            bpy.ops.designblender.add_starter(kind="trousers")
        self.assertNotIn("opening", str(error.exception))
        self.assertIsNotNone(check_tools.guide_miss(context))
        context.scene.cursor.location = (3., 0., 0.)
        self.assertEqual(bpy.ops.designblender.load_saved_starter(filepath=str(saved)), {'FINISHED'})
        self.assertIsNone(check_tools.guide_miss(context))

    def test_saved_choices_keep_their_pre_shirt_enum_numbers(self):
        bpy.ops.designblender.add_starter(kind="scarf")
        root = state.root(bpy.context)
        settings = bpy.context.scene.designblender_starters
        for index, name in enumerate(("Apron", "Bib"), 10):
            path = starter_tools.save_starter_file(root, name)
            settings["starter"] = index
            self.assertEqual(settings.starter, "saved:" + str(path))
        settings.starter = "shirt"
        self.assertEqual(settings["starter"], 9)

    def test_legacy_trousers_selection_keeps_its_enum_number(self):
        settings = bpy.context.scene.designblender_starters
        settings['starter'] = 7  # Blender's stored value before the jacket was added.
        self.assertEqual(settings.starter, 'trousers')
        settings.starter = 'hooded_jacket'
        self.assertEqual(settings['starter'], 8)

    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        state.selection.clear()
        state.set_preview(None)
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        starter_tools._custom_starters_dir = Path(self._tmp.name)
        self.addCleanup(setattr, starter_tools, "_custom_starters_dir", None)

    def test_scarf_sews_without_catching_its_front_in_the_side_seam(self):
        form = make_remeshed_body()
        rings, tree = starter_tools._around_body_mesh(bpy.context, form)
        box = [form.matrix_world @ Vector(c) for c in form.bound_box]
        center = sum(box, Vector()) / 8
        neck = min(p.z for p in box) + .87 * form.dimensions.z
        point, normal, _, _ = tree.ray_cast(Vector((center.x, -5, neck)), Vector((0, 1, 0)))
        props, _, _ = starter_tools._measure_drag(rings, 'scarf', rings.find_cross_section(point, normal), 0.)
        self.assertEqual(bpy.ops.designblender.starter_around_body('EXEC_DEFAULT', **props), {'FINISHED'})

        root = state.root(bpy.context)
        garment = store.load(root)
        mesh, start, _ = shape_object.starting_shape(root, garment)
        skin = collision_body.read(bpy.context, form)
        data, _ = solver.cloth_input(garment, mesh, start)
        start_clearance.prepare([(root.name, data, False)], [skin])
        sewn = self._weld_without_gravity(data, skin)
        for finding in checks.run_all(garment, mesh, sewn, skin.positions, skin.triangles):
            self.assertFalse(finding.count, finding.message)

    def _weld_without_gravity(self, data, skin):
        sim = solver.backend().start(data, [skin], gravity=0.)
        try:
            for _ in range(240):
                sim.step(1 / 120)
                if sim.sewn():
                    break
            self.assertTrue(sim.sewn())
            sewn = sim.positions()
        finally:
            sim.close()
        for a, b in data.seams:
            np.testing.assert_array_equal(sewn[a], sewn[b])
        return sewn

    def test_free_tshirt_welds_from_a_noisy_start_without_gravity(self):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, location=(0, 0, -.1))
        form = bpy.context.object
        form.scale = (.191, .093, .382)
        bpy.context.view_layer.update()
        skin = collision_body.read(bpy.context, form, require_closed=True)
        garment = starters.draft('tshirt')
        garment.particle_distance = .035
        root = store.create(bpy.context, garment)
        mesh, start, _ = shape_object.starting_shape(root, garment)
        noisy = start + np.random.default_rng(0).normal(0, 1e-7, start.shape)
        cloth, _ = solver.cloth_input(garment, mesh, noisy, pin_matrix=np.array(root.matrix_world))
        self._weld_without_gravity(cloth, skin)

    def test_tshirt_after_converting_a_rigged_body_from_centimeters(self):
        units = bpy.context.scene.unit_settings
        units.system = 'METRIC'
        units.scale_length = .01
        form = make_remeshed_body(location=(0, 0, 0))
        bpy.ops.object.armature_add()
        rig = bpy.context.object
        form.parent = rig
        rig.scale = (100,) * 3
        bpy.context.view_layer.update()
        meters = np.array(form.dimensions) * units.scale_length

        # Unit Scale alone leaves the starter measuring a hundred times too large.
        units.scale_length = 1.
        surface = collision_body.read(bpy.context, form, require_closed=False)
        np.testing.assert_allclose(np.ptp(surface.positions, axis=0), meters * 100, rtol=1e-5)
        rig.scale *= .01
        bpy.context.view_layer.update()
        surface = collision_body.read(bpy.context, form, require_closed=False)
        np.testing.assert_allclose(np.ptp(surface.positions, axis=0), meters, rtol=1e-5)
        self.assertEqual(bpy.ops.designblender.add_starter(kind='tshirt'), {'FINISHED'})
        self.assertEqual(len(state.garment(bpy.context).pieces), 6)

    def test_automatic_tshirt_aligns_to_turned_body_and_can_start_sewing(self):
        form = make_remeshed_body(degrees=25, location=(0., 0., 0.))
        bpy.context.scene.designblender_placement.facing = 'AUTO'

        # With unaligned measurements the sleeves pierce the front and back.
        before = set(bpy.data.objects)
        with patch.object(starter_tools, '_turned_body', return_value=None):
            with self.assertRaisesRegex(RuntimeError, 'pieces cross.*Manual at Cursor'):
                bpy.ops.designblender.add_starter(kind='tshirt')
        self.assertEqual(set(bpy.data.objects), before)
        self.assertIsNone(state.root(bpy.context))

        self.assertEqual(bpy.ops.designblender.add_starter(kind='tshirt'), {'FINISHED'})
        root = state.root(bpy.context)
        garment = store.load(root)
        mesh, positions, _ = shape_object.starting_shape(root, garment)
        self.assertEqual(checks.check_cloth_crossings(positions, mesh.triangles).count, 0)
        skin = collision_body.read(bpy.context, form, require_closed=True)
        cloth, _ = solver.cloth_input(garment, mesh, positions, np.array(root.matrix_world))
        simulation = solver.backend().start(cloth, [skin], 0., None)
        try:
            simulation.step(1 / 120)
            self.assertTrue(np.isfinite(simulation.positions()).all())
        finally:
            simulation.close()

    def test_reusing_turned_guides_keeps_tshirt_outside_the_body(self):
        scene = bpy.context.scene
        form = make_remeshed_body(degrees=60)
        self.assertEqual(bpy.ops.designblender.add_starter(kind='tshirt'), {'FINISHED'})
        original = state.root(bpy.context)
        skin = collision_body.read(bpy.context, form, require_closed=True)
        for facing in ('AUTO', 'NEG_Y'):
            with self.subTest(facing=facing):
                scene.designblender.garment = original
                scene.designblender.body = None
                scene.designblender_placement.facing = facing
                self.assertEqual(bpy.ops.designblender.add_starter(kind='tshirt'), {'FINISHED'})
                scene.designblender.body = form
                root = state.root(bpy.context)
                mesh, pos, _ = shape_object.starting_shape(root, store.load(root))
                self.assertFalse(checks.check_body_penetration(skin.positions, skin.triangles, pos).count)
                self.assertFalse(checks.check_surface_crossings(pos, mesh.triangles, skin.positions, skin.triangles).count)
                self.assertNotIn('inside the body', self._start_warnings(root, skin))

    def _check_tshirt_stitches(self, form, *, check_skin=True):
        from mathutils.bvhtree import BVHTree

        root = state.root(bpy.context)
        garment = store.load(root)
        mesh, positions, _ = shape_object.starting_shape(root, garment)
        skin = collision_body.read(bpy.context, form, require_closed=True)

        # The panels themselves were clear, but both side seams pulled through
        # the sleeves and caught a fold at the bottom of each armhole.
        sleeves = np.array(['Sleeve' in garment.piece(pid).name for pid in mesh.pieces])
        faces = mesh.triangles[sleeves[mesh.triangle_piece]]
        trees = [BVHTree.FromPolygons(positions.tolist(), faces.tolist(), all_triangles=True)]
        if check_skin:
            trees.append(BVHTree.FromPolygons(skin.positions.tolist(), skin.triangles.tolist(), all_triangles=True))
        bodice = [chain for chain in mesh.chains
                  if not sleeves[mesh.vertex_piece[[chain.a[0], chain.b[0]]]].any()]
        self.assertEqual(len(bodice), 4)
        for chain in bodice:
            for a, b in zip(positions[chain.a], positions[chain.b]):
                delta = Vector(b - a)
                for tree in trees:
                    self.assertIsNone(tree.ray_cast(Vector(a), delta.normalized(), delta.length)[0], chain.seam)
        return garment, mesh, positions, skin

    def test_tshirt_upper_sleeve_clears_the_stitches_even_when_the_cuff_does(self):
        for wrist, options in ((.44, {'sleeve_length': .30}), (.49, {})):
            with self.subTest(wrist=wrist):
                form = make_remeshed_body(wrist_x=wrist)
                self.assertEqual(bpy.ops.designblender.add_starter(kind='tshirt', **options), {'FINISHED'})
                self._check_tshirt_stitches(form)

    def test_tshirt_sleeve_can_travel_the_full_cap_depth(self):
        for wrist in (.36, .362):
            with self.subTest(wrist=wrist):
                form = make_remeshed_body(wrist_x=wrist)
                self.assertEqual(bpy.ops.designblender.add_starter(kind='tshirt'), {'FINISHED'})
                # Two stitches per side pull across skin but no longer catch cloth.
                g, _, _, _ = self._check_tshirt_stitches(form, check_skin=False)
                for sleeve in g.pieces[2:]:
                    arm = next(a for a in g.guides if a.id == sleeve.placement.guide)
                    cap = sleeve.outline[2]
                    low, high = sorted(sleeve.points[i][1] for i in (cap.start, cap.end))
                    self.assertAlmostEqual(sleeve.placement.height - high - .01 * arm.length, high - low)

    def test_saved_tshirt_keeps_its_wrapped_start(self):
        form = make_remeshed_body()
        self.assertEqual(bpy.ops.designblender.add_starter(kind='tshirt'), {'FINISHED'})
        garment, mesh, before, _ = self._check_tshirt_stitches(form)
        path = starter_tools.save_starter_file(state.root(bpy.context), 'Fitted tee')
        self.assertEqual(bpy.ops.designblender.load_saved_starter(filepath=str(path)), {'FINISHED'})
        loaded, after_mesh, after, _ = self._check_tshirt_stitches(form)
        self.assertEqual(len(loaded.guides), len(garment.guides))
        np.testing.assert_allclose(after_mesh.rest, mesh.rest, atol=1e-8)
        np.testing.assert_allclose(after, before, atol=2e-7)
        self.assertEqual(bpy.ops.designblender.reset_placement(), {'FINISHED'})
        _, _, reset, _ = self._check_tshirt_stitches(form)
        np.testing.assert_allclose(reset, before, atol=2e-7)

    def test_tshirt_side_seams_clear_the_sleeves_and_sew_on_the_mannequin(self):
        form = make_remeshed_body()
        self.assertEqual(bpy.ops.designblender.add_starter(kind='tshirt'), {'FINISHED'})
        garment, mesh, positions, skin = self._check_tshirt_stitches(form)

        cloth, _ = solver.cloth_input(garment, mesh, positions)
        simulation = solver.backend().start(cloth, [skin])
        try:
            for _ in range(240):
                simulation.step(1 / 120)
                if simulation.sewn():
                    break
            self.assertTrue(simulation.sewn())
            # Let the shoulders settle after the weld. A trapped neckline
            # stayed stretched to more than twice its cut length.
            for _ in range(120):
                simulation.step(1 / 120)
            sewn = simulation.positions()
        finally:
            simulation.close()

        def length(points, indices):
            return sum(np.linalg.norm(np.diff(points[mesh.edge_vertices[p.outline[i].id]], axis=0), axis=1).sum()
                       for p in garment.pieces[:2] for i in indices)

        for edges in ((4, 5), (0,)):  # neckline, hem
            self.assertLess(length(sewn, edges), 1.3 * length(mesh.rest, edges))

    def _trouser_start(self):
        root = state.root(bpy.context)
        garment = store.load(root)
        mesh, points, _ = shape_object.starting_shape(root, garment)
        return root, garment, mesh, points

    def _check_trouser_seams(self, mesh, points, skin):
        from mathutils.bvhtree import BVHTree
        tree = BVHTree.FromPolygons(skin.positions.tolist(), skin.triangles.tolist(), all_triangles=True)
        self.assertEqual(len(mesh.chains), 6)
        for chain in mesh.chains:
            for a, b in zip(points[chain.a], points[chain.b]):
                delta = Vector(b - a)
                self.assertIsNone(tree.ray_cast(Vector(a), delta.normalized(), delta.length)[0], chain.seam)

    def test_trousers_align_even_on_a_small_turn_before_sewing(self):
        form = make_remeshed_body(degrees=6)
        self.assertEqual(bpy.ops.designblender.add_starter(kind='trousers'), {'FINISHED'})
        root, garment, mesh, start = self._trouser_start()
        torso = next(g for g in garment.guides if g.name == 'Torso')
        across = placement.rotation_matrix(torso.rotation)[:, 0]
        np.testing.assert_allclose(across, form.matrix_world.to_3x3().col[0], atol=.001)
        skin = collision_body.read(bpy.context, form)
        self._check_trouser_seams(mesh, start, skin)
        data, _ = solver.cloth_input(garment, mesh, start)
        self.assertIsNone(start_clearance.prepare([(root.name, data, False)], [skin]))
        self._check_trouser_seams(mesh, data.positions, skin)
        sim = solver.backend().start(data, [skin], 0., None)
        try:
            for _ in range(240):
                sim.step(1 / 120)
                if sim.sewn():
                    break
            self.assertTrue(sim.sewn())
        finally:
            sim.close()

    def test_trousers_refuse_a_fallback_with_stitches_through_the_legs(self):
        make_remeshed_body()
        with patch.object(starters, 'trouser_positions', return_value=None):
            with self.assertRaisesRegex(RuntimeError, 'seam.*body.*Manual at Cursor'):
                bpy.ops.designblender.add_starter(kind='trousers')
        self.assertIsNone(state.root(bpy.context))

    def test_trousers_follow_the_gap_beside_a_shifted_full_calf(self):
        form = make_remeshed_body()
        for vertex in form.data.vertices:
            point = vertex.co
            if point.z < .69:
                if point.x > 0:
                    scale = 1 + .4 * np.clip((.58 - point.z) / .16, 0, 1) * np.clip((point.z - .1) / .08, 0, 1)
                    point.x = .09 + scale * (point.x - .09)
                    point.y *= scale
                point.x -= .025 * min(1., (.69 - point.z) / .28)
        form.data.update()
        bpy.context.view_layer.update()
        self.assertEqual(bpy.ops.designblender.add_starter(kind='trousers'), {'FINISHED'})
        _, garment, mesh, start = self._trouser_start()
        hem = sum(starters._edge_lengths(p)[0] for p in garment.pieces if p.name.endswith('Left'))
        self.assertGreater(hem, .50)
        self._check_trouser_seams(mesh, start, collision_body.read(bpy.context, form))

    def test_trousers_start_under_the_existing_sleeveless_top(self):
        form = make_remeshed_body()
        skin = collision_body.read(bpy.context, form)
        ops = bpy.ops.designblender
        self.assertEqual(ops.add_starter(kind='sleeveless_top'), {'FINISHED'})
        root, _, top, before = self._trouser_start()
        with contextlib.redirect_stdout(io.StringIO()) as messages:
            self.assertEqual(ops.add_starter(kind='trousers', add_to_current=True), {'FINISHED'})
        self.assertIn('Simulate with Gravity and Stop When Settled on.', messages.getvalue())
        _, garment, mesh, start = self._trouser_start()
        old = np.isin(mesh.vertex_piece, [mesh.pieces.index(pid) for pid in top.pieces])
        np.testing.assert_allclose(start[old], before, atol=2e-7)
        self.assertFalse(checks.check_cloth_crossings(start, mesh.triangles).count)
        data, _ = solver.cloth_input(garment, mesh, start)
        self.assertIsNone(start_clearance.prepare([(root.name, data, False)], [skin]))
        self.assertFalse(checks.check_cloth_crossings(data.positions, mesh.triangles).count)
        sim = solver.backend().start(data, [skin])
        try:
            sim.step(1 / 120)
        finally:
            sim.close()
        self.assertEqual(ops.reset_placement(), {'FINISHED'})
        np.testing.assert_allclose(self._trouser_start()[3], start, atol=2e-7)

    def test_no_room_for_trousers_keeps_the_existing_garment(self):
        make_remeshed_body()
        ops = bpy.ops.designblender
        self.assertEqual(ops.add_starter(kind='sleeveless_top'), {'FINISHED'})
        root = state.root(bpy.context)
        root.scale = (1.001,) * 3
        bpy.context.view_layer.update()
        scale = tuple(root.scale)
        root, garment, _, before = self._trouser_start()
        with patch.object(starter_tools, '_fit_under_cloth', side_effect=lambda torso, mesh, x, moving, skin: x):
            with self.assertRaisesRegex(RuntimeError, 'existing cloth'):
                ops.add_starter(kind='trousers', add_to_current=True)
        self.assertEqual(store.load(root), garment)
        self.assertEqual(tuple(root.scale), scale)
        np.testing.assert_array_equal(self._trouser_start()[3], before)

    def test_trousers_keep_the_base_fit_when_saved_in_a_larger_size(self):
        form = make_remeshed_body()
        skin = collision_body.read(bpy.context, form)
        ops = bpy.ops.designblender
        self.assertEqual(ops.add_starter(kind='trousers'), {'FINISHED'})
        root, _, _, before = self._trouser_start()
        self.assertEqual(ops.sizes_percent(names='S,M,L', percents='95,100,105'), {'FINISHED'})
        self.assertEqual(ops.size(action='SWITCH', name='L'), {'FINISHED'})
        path = starter_tools.save_starter_file(root, 'Three sizes')
        self.assertEqual(ops.load_saved_starter(filepath=str(path)), {'FINISHED'})
        _, garment, mesh, points = self._trouser_start()
        self.assertEqual(garment.current_size, 'L')
        self.assertEqual(len(garment.guides), 6)
        self._check_trouser_seams(mesh, points, skin)
        self.assertEqual(ops.size(action='SWITCH', name='M'), {'FINISHED'})
        self.assertEqual(ops.reset_placement(), {'FINISHED'})
        np.testing.assert_allclose(self._trouser_start()[3], before, atol=2e-7)

    def test_trousers_keep_the_wrap_after_relabeling_or_splitting_edges(self):
        form = make_remeshed_body()
        skin = collision_body.read(bpy.context, form)
        ops = bpy.ops.designblender
        for change in ('region', 'hem', 'waist', 'inseam'):
            with self.subTest(change=change):
                self.assertEqual(ops.add_starter(kind='trousers'), {'FINISHED'})
                root, garment, _, _ = self._trouser_start()
                if change == 'region':
                    state.selection.clear()
                    state.selection.add(garment.attachments[0].id)
                    bpy.context.scene.designblender_attachment.region = 'hips'
                    self.assertEqual(store.load(root).attachments[0].region, 'hips')
                else:
                    edge = garment.pieces[0].outline[{'hem': 0, 'waist': 3, 'inseam': 1}[change]]
                    editing.split_edge(garment, edge.id, .5)
                    store.save(root, garment)
                state.selection.update(p.id for p in garment.pieces)
                self.assertEqual(ops.reset_placement(), {'FINISHED'})
                _, _, mesh, start = self._trouser_start()
                self._check_trouser_seams(mesh, start, skin)
                path = starter_tools.save_starter_file(root, change)
                self.assertEqual(ops.load_saved_starter(filepath=str(path)), {'FINISHED'})
                _, loaded, mesh, after = self._trouser_start()
                self.assertEqual(len(loaded.guides), 6)
                self._check_trouser_seams(mesh, after, skin)

    def test_trouser_distance_and_around_survive_reset_and_load(self):
        make_remeshed_body()
        ops = bpy.ops.designblender
        self.assertEqual(ops.add_starter(kind='trousers'), {'FINISHED'})
        root, garment, _, before = self._trouser_start()
        mirroring.set_link(garment, garment.pairs[0].id, placement=False)
        store.save(root, garment)
        controls = bpy.context.scene.designblender_placement
        for field in ('distance', 'around'):
            with self.subTest(field=field):
                state.selection.clear()
                state.selection.add(garment.pieces[0].id)
                setattr(controls, field, .18 if field == 'distance' else controls.around - .1)
                _, _, _, edited = self._trouser_start()
                self.assertFalse(np.allclose(edited, before))
                state.selection.update(p.id for p in garment.pieces)
                self.assertEqual(ops.reset_placement(), {'FINISHED'})
                np.testing.assert_allclose(self._trouser_start()[3], edited, atol=2e-7)
                path = starter_tools.save_starter_file(root, field)
                self.assertEqual(ops.load_saved_starter(filepath=str(path)), {'FINISHED'})
                root, garment, _, before = self._trouser_start()
                np.testing.assert_allclose(before, edited, atol=2e-7)

    def test_trousers_keep_their_torso_when_merging_different_fits_in_either_order(self):
        form = make_remeshed_body()
        ops = bpy.ops.designblender
        for first, second in (('tshirt', 'trousers'), ('trousers', 'tshirt')):
            with self.subTest(first=first):
                for i, kind in enumerate((first, second)):
                    form.location.x = 2. if kind == 'tshirt' else 0.
                    bpy.context.view_layer.update()
                    self.assertEqual(ops.add_starter(kind=kind, add_to_current=bool(i)), {'FINISHED'})
                form.location.x = 0.
                bpy.context.view_layer.update()
                _, garment, _, before = self._trouser_start()
                self.assertEqual(sum(g.name.startswith('Torso') for g in garment.guides), 2)
                state.selection.clear()
                state.selection.update(p.id for p in garment.pieces if p.name.endswith((' Left', ' Right')))
                self.assertEqual(len(state.selection), 4)
                self.assertEqual(ops.reset_placement(), {'FINISHED'})
                np.testing.assert_allclose(self._trouser_start()[3], before, atol=2e-7)

    def test_trouser_stitches_clear_the_legs_after_turn_save_and_reset(self):
        form = make_remeshed_body(degrees=90)
        skin = collision_body.read(bpy.context, form, require_closed=True)
        self.assertEqual(bpy.ops.designblender.add_starter(kind='trousers'), {'FINISHED'})
        root, _, mesh, start = self._trouser_start()
        self._check_trouser_seams(mesh, start, skin)
        path = starter_tools.save_starter_file(root, 'Fitted trousers')
        self.assertEqual(bpy.ops.designblender.load_saved_starter(filepath=str(path)), {'FINISHED'})
        loaded = state.root(bpy.context)
        for reset in (False, True):
            if reset:
                self.assertEqual(bpy.ops.designblender.reset_placement(), {'FINISHED'})
            _, points, _ = shape_object.starting_shape(loaded, store.load(loaded))
            np.testing.assert_allclose(points, start, atol=2e-7)

    def test_trousers_sew_and_hold_the_waist_on_straight_sides(self):
        form = make_remeshed_body()
        self.assertEqual(bpy.ops.designblender.add_starter(kind='trousers'), {'FINISHED'})
        root = state.root(bpy.context)
        garment = store.load(root)
        mesh, start, _ = shape_object.starting_shape(root, garment)
        skin = collision_body.read(bpy.context, form, require_closed=True)
        cloth, _ = solver.cloth_input(garment, mesh, start)
        sim = solver.backend().start(cloth, [skin])
        try:
            for _ in range(240):
                sim.step(1 / 120)
            self.assertTrue(sim.sewn())
            sewn = sim.positions()
        finally:
            sim.close()
        torso = next(g for g in garment.guides if g.name == "Torso")
        hems = []
        for p in garment.pieces:
            waist = mesh.edge_vertices[p.outline[3].id]
            hem = mesh.edge_vertices[p.outline[0].id]
            self.assertGreater(sewn[waist, 2].min(), torso.location[2] + .27 * torso.length)
            self.assertLess(sewn[hem, 2].max(), .16)
            hems.append(np.median(sewn[hem, 2]))
        for left, right in zip(hems[::2], hems[1::2]):
            self.assertAlmostEqual(left, right, delta=.01)
        for finding in checks.run_all(garment, mesh, sewn, skin.positions, skin.triangles):
            self.assertFalse(finding.count, finding.message)

    def test_explicit_facing_survives_rotating_the_body_for_measurement(self):
        for feet, setting, expected in ((-1, 'POS_Y', 1), (0, 'NEG_Y', -1)):
            with self.subTest(feet=feet, setting=setting):
                form = make_standing_body('Turned', facing_y=feet)
                form.matrix_world = Matrix.Rotation(math.radians(25), 4, 'Z')
                bpy.context.view_layer.update()
                bpy.context.scene.designblender.body = form
                bpy.context.scene.designblender_placement.facing = setting
                guides, facing, surface, rigid = starter_tools._try_human_guides(bpy.context)
                self.assertIsNotNone(guides)
                self.assertIsNotNone(rigid)
                self.assertEqual(facing, expected)
                self.assertEqual(bpy.ops.designblender.add_starter(kind='tshirt'), {'FINISHED'})
                root = state.root(bpy.context)
                g = store.load(root)
                mesh, x, _ = shape_object.starting_shape(root, g)
                front = next(i for i, pid in enumerate(mesh.pieces) if g.piece(pid).name == 'Front')
                axis = np.array(form.matrix_world)[:3, :3] @ np.array([0., 1., 0.])
                self.assertGreater(float(x[mesh.vertex_piece == front].mean(0) @ axis) * expected, .1)

    def test_body_picker_before_a_garment_and_excludes_its_cloth(self):
        settings = bpy.context.scene.designblender
        poll = state.SceneSettings.__annotations__["body"].keywords["poll"]
        avatar = _make_cylinder_obj()
        self.assertIsNone(settings.garment)
        self.assertTrue(poll(settings, avatar))
        settings.body = avatar
        bpy.ops.designblender.add_starter(kind="tube")
        root = state.root(bpy.context)
        self.assertTrue(poll(settings, avatar))
        self.assertFalse(poll(settings, root))
        self.assertFalse(poll(settings, shape_object.find(root)))

    def test_human_guide_placement_and_free_group_transforms(self):
        # Standing human body: Top takes measurements and placements from human guides.
        human = make_standing_body("Human", facing_y=1)
        bpy.context.scene.designblender.body = human
        self.assertEqual(bpy.ops.designblender.add_starter(kind="sleeveless_top"), {"FINISHED"})
        root = state.root(bpy.context)
        self.assertIsNotNone(root)
        g = store.load(root)
        self.assertTrue(len(g.guides) >= 6)
        self.assertTrue(all(p.placement is not None and p.placement.guide is not None for p in g.pieces))
        self.assertIsNotNone(shape_object.find(root))

        # A non-human body needs an explicit manual start at the cursor.
        limb = _make_cylinder_obj("Alien", r0=0.20, r1=0.14, length=0.85, rot=(0.4, 0.3, 0.9))
        bpy.context.scene.designblender.body = limb
        bpy.context.scene.designblender.garment = None
        bpy.context.scene.cursor.location = Vector((1.2, -0.5, 0.8))
        with self.assertRaisesRegex(RuntimeError, "Manual at Cursor.*G/R/S"):
            bpy.ops.designblender.add_starter(kind="tshirt")
        self.assertIsNone(state.root(bpy.context))
        self.assertEqual(bpy.ops.designblender.add_starter(kind="tshirt", manual_placement=True), {"FINISHED"})
        root2 = state.root(bpy.context)
        self.assertIsNotNone(root2)
        g2 = store.load(root2)
        self.assertEqual(g2.guides, [])
        self.assertTrue(all(p.placement is not None and p.placement.guide is None for p in g2.pieces))
        self.assertTrue(np.allclose(root2.location, (1.2, -0.5, 0.8), atol=1e-5))

        # Normal Blender transforms on the garment Empty move, rotate and scale all pieces together.
        before = shape_object.read(shape_object.find(root2)).positions.copy()
        root2.location += Vector((0.3, 0.2, -0.1))
        root2.rotation_euler = Euler((0.0, 0.0, math.radians(45.0)), "XYZ")
        root2.scale = (1.5, 1.5, 1.5)
        bpy.context.view_layer.update()
        after = shape_object.read(shape_object.find(root2)).positions
        self.assertGreater(float(np.linalg.norm(after.mean(axis=0) - before.mean(axis=0))), 0.2)
        self.assertAlmostEqual(
            float(np.linalg.norm(after.max(axis=0) - after.min(axis=0)))
            / float(np.linalg.norm(before.max(axis=0) - before.min(axis=0))),
            1.5, delta=0.15,
        )

    def test_mannequin_requires_a_local_collection(self):
        context = bpy.context
        layer = context.view_layer
        bpy.ops.mesh.primitive_cube_add()
        previous = context.object
        context.scene.designblender.body = previous
        path = str(Path(self._tmp.name) / "collections.blend")
        bpy.data.libraries.write(path, {bpy.data.collections.new("Props")})
        with bpy.data.libraries.load(path, link=True) as (_, target):
            target.collections = ["Props"]
        linked = target.collections[0]
        context.scene.collection.children.link(linked)
        layer.update()
        add = bpy.ops.designblender.add_mannequin
        for collection in (linked, linked.override_hierarchy_create(context.scene, layer, do_fully_editable=True)):
            layer.update()
            layer.active_layer_collection = next(c for c in layer.layer_collection.children if c.collection == collection)
            self.assertFalse(add.poll())
            with self.assertRaisesRegex(RuntimeError, "local collection"):
                add(kind="MALE")
            self.assertEqual(list(bpy.data.objects), [previous])
            self.assertEqual(context.selected_objects, [previous])
            self.assertEqual(context.scene.designblender.body, previous)
        layer.active_layer_collection = layer.layer_collection
        self.assertEqual(add(kind="MALE"), {"FINISHED"})
        self.assertEqual(context.active_object.name, "Male")

    def test_failed_mannequin_link_keeps_previous_body_and_selection(self):
        context = bpy.context
        bpy.ops.mesh.primitive_cube_add()
        previous = context.object
        context.scene.designblender.body = previous
        data = (bpy.data.objects, bpy.data.meshes, bpy.data.armatures, bpy.data.materials)
        before = [set(items) for items in data]

        def link(obj):
            if obj.type == "MESH":
                raise RuntimeError("Cannot link mesh")
            context.collection.objects.link(obj)

        reports = []
        operator = SimpleNamespace(kind="MALE", report=lambda level, message: reports.append(message))
        collection = SimpleNamespace(objects=SimpleNamespace(link=link))
        target = SimpleNamespace(scene=context.scene, collection=collection, selected_objects=context.selected_objects)
        result = mannequin_tools.DESIGNBLENDER_OT_add_mannequin.execute(operator, target)
        self.assertEqual(result, {"CANCELLED"})
        self.assertIn("local collection", reports[0])
        self.assertEqual([set(items) for items in data], before)
        self.assertEqual(context.selected_objects, [previous])
        self.assertEqual(context.active_object, previous)
        self.assertEqual(context.scene.designblender.body, previous)

    def test_mannequin_warns_when_selection_is_locked_on_collection_or_parent(self):
        context = bpy.context
        parent = bpy.data.collections.new("Props")
        child = bpy.data.collections.new("Models")
        context.scene.collection.children.link(parent)
        parent.children.link(child)
        layer = context.view_layer
        layer.update()
        layer.active_layer_collection = layer.layer_collection.children[parent.name].children[child.name]
        for locked in (child, parent):
            locked.hide_select = True
            layer.update()
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(bpy.ops.designblender.add_mannequin(kind="FEMALE"), {"FINISHED"})
            rig = context.scene.designblender.body.parent
            self.assertTrue(locked.hide_select)
            self.assertFalse(rig.select_get())
            self.assertIn("Outliner", output.getvalue())
            self.assertIn(rig.name, output.getvalue())
            locked.hide_select = False

    def test_mannequin_preserves_scene_scale_and_simulation_requires_meters(self):
        units = bpy.context.scene.unit_settings
        units.system = "METRIC"
        units.scale_length = .01
        self.assertEqual(bpy.ops.designblender.add_mannequin(kind="MALE"), {"FINISHED"})
        self.assertAlmostEqual(units.scale_length, .01)
        self.assertEqual(bpy.ops.designblender.add_starter(kind="tshirt"), {"FINISHED"})
        self.assertIn("Unit Scale to 1.0", dressing.simulate(bpy.context).refused)

    def test_mannequins_at_cursor_have_independent_rigs_and_undo(self):
        context = bpy.context
        context.scene.cursor.location = (1, 2, .5)
        bpy.ops.ed.undo_push(message="Before mannequins")
        bodies = []
        for _ in range(2):
            self.assertEqual(bpy.ops.designblender.add_mannequin("EXEC_DEFAULT", True, kind="MALE"), {"FINISHED"})
            body = context.scene.designblender.body
            bodies.append(body)
            self.assertEqual(body, context.active_object)
            self.assertEqual(set(context.selected_objects), {body, body.parent})
            self.assertEqual(body.parent.type, "ARMATURE")
            self.assertEqual(body.find_armature(), body.parent)
            self.assertEqual(body.matrix_world.translation, context.scene.cursor.location)
        self.assertNotEqual(bodies[0].parent, bodies[1].parent)
        self.assertNotEqual(bodies[0].data, bodies[1].data)
        bpy.ops.ed.undo()
        self.assertEqual(context.scene.designblender.body.name, "Male")
        bpy.ops.ed.undo()
        self.assertIsNone(context.scene.designblender.body)
        self.assertFalse(context.scene.objects)

    def test_posing_one_mannequin_only_deforms_its_own_collision_surface(self):
        context = bpy.context
        for kind in ("MALE", "FEMALE"):
            with self.subTest(kind=kind):
                bpy.ops.designblender.add_mannequin(kind=kind)
                first = context.scene.designblender.body
                bpy.ops.designblender.add_mannequin(kind=kind)
                second = context.scene.designblender.body
                rest = collision_body.read(context, first).positions.copy()
                before = collision_body.read(context, second).positions.copy()
                elbow = second.parent.pose.bones["L_elbow"]
                elbow.rotation_mode = "XYZ"
                elbow.rotation_euler.z = .5
                context.view_layer.update()
                posed = collision_body.read(context, second).positions
                self.assertGreater(np.linalg.norm(posed - before, axis=1).max(), .1)
                np.testing.assert_allclose(collision_body.read(context, first).positions, rest, atol=1e-6)

    def test_mannequin_rest_symmetry(self):
        def mirror(name):
            return {"L_": "R_", "R_": "L_"}.get(name[:2], name[:2]) + name[2:]

        for kind in ("MALE", "FEMALE"):
            bpy.ops.designblender.add_mannequin(kind=kind)
            body = bpy.context.scene.designblender.body
            names = body.vertex_groups.keys()
            vertices = {tuple(v.co): {names[g.group]: g.weight for g in v.groups} for v in body.data.vertices}
            self.assertEqual(len(vertices), len(body.data.vertices))
            for (x, y, z), weights in vertices.items():
                self.assertEqual(vertices[-x, y, z], {mirror(k): w for k, w in weights.items()})
            bones = body.parent.data.bones
            for bone in bones:
                other = bones[mirror(bone.name)]
                for attr in ("head_local", "tail_local"):
                    x, y, z = getattr(bone, attr)
                    self.assertLess((Vector((-x, y, z)) - getattr(other, attr)).length, .0005)

    def test_tshirt_drapes_on_both_mannequins(self):
        for kind in ("MALE", "FEMALE"):
            with self.subTest(kind=kind):
                bpy.ops.designblender.add_mannequin(kind=kind)
                body = bpy.context.scene.designblender.body
                self.assertEqual(bpy.ops.designblender.add_starter(kind="tshirt"), {"FINISHED"})
                closed, positions, findings, triangles = _simulate_short(
                    body, state.root(bpy.context), particle_distance=.04, hang_steps=15)
                self.assertIsNotNone(closed)
                self.assertGreater(positions[:, 2].max(), 1.25)
                surface = collision_body.read(bpy.context, body)
                self.assertEqual(dressing.fallen(surface, positions, triangles), "")
                spine = body.parent.matrix_world @ body.parent.data.bones["spine2"].head_local
                self.assertTrue(dressing.surrounds(positions, triangles, spine, (0, 0, 1)))
                for finding in findings:
                    self.assertFalse(finding.skipped or finding.count, finding.message)

    def test_add_starter_single_undo_and_active(self):
        bpy.ops.ed.undo_push(message="Initial")
        self.assertEqual(bpy.ops.designblender.add_starter("EXEC_DEFAULT", True, kind="skirt"), {"FINISHED"})
        root = state.root(bpy.context)
        self.assertIsNotNone(root)
        self.assertEqual(bpy.context.scene.designblender.garment, root)
        self.assertEqual(len(store.load(root).pieces), 4)

        # One undo step removes the starter garment completely.
        bpy.ops.ed.undo()
        self.assertIsNone(state.root(bpy.context))

    def test_save_load_merge_confirm_delete_and_error_handling(self):
        # Create a garment with custom fabric, graphic image reference, free placement and simulated shape.
        self.assertEqual(bpy.ops.designblender.add_starter(kind="tube", panels=3, start_girth=0.40, end_girth=0.30, length=0.28), {"FINISHED"})
        root = state.root(bpy.context)
        g = store.load(root)
        fabrics.set_fabric(g, g.default_fabric, name="Canvas", color=(0.7, 0.3, 0.2))
        trim = trims.add_trim(g, [g.pieces[0].outline[0].id], kind='binding', width=.005,
                              fabric=g.default_fabric, color=(.2, .4, .6))
        img_path = Path(self._tmp.name) / "badge.png"
        img = bpy.data.images.new("Badge", width=4, height=4)
        img.filepath_raw = str(img_path)
        img.file_format = "PNG"
        img.save()
        key = graphic_look.link_image(root, g, img)
        g.pieces[0].graphics.append(Graphic(g.new_id("graphic"), "Badge", key, (0.0, 0.0), 0.0, 0.05, 0.05))
        store.save(root, g)
        # Deform 3D mesh to verify the draped shape is NOT stored in the saved starter.
        shape_obj = shape_object.find(root)
        deformed = shape_object.read(shape_obj).positions + np.array([0.0, 0.0, 2.5])
        shape_object.move(shape_obj, deformed)

        # Save starter.
        self.assertEqual(bpy.ops.designblender.save_starter(name="My Custom Tube"), {"FINISHED"})
        saved = starter_tools.list_saved_starters()
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0][0], "My Custom Tube")
        saved_path = saved[0][1]

        # Replacing without overwrite is refused; overwrite=True succeeds.
        with self.assertRaisesRegex(RuntimeError, "already exists"):
            bpy.ops.designblender.save_starter(name="My Custom Tube", overwrite=False)
        self.assertEqual(bpy.ops.designblender.save_starter(name="My Custom Tube", overwrite=True), {"FINISHED"})

        # Load as a new garment: fresh IDs, fabric + graphic image restored, starts from free placement (not +2.5 m drape).
        orig_ids = {p.id for p in store.load(root).pieces}
        bpy.ops.ed.undo_push(message="Before load")
        self.assertEqual(bpy.ops.designblender.load_saved_starter("EXEC_DEFAULT", True, filepath=str(saved_path)), {"FINISHED"})
        loaded_root = state.root(bpy.context)
        self.assertNotEqual(loaded_root, root)
        loaded_g = store.load(loaded_root)
        self.assertEqual(len(loaded_g.pieces), 3)
        self.assertEqual(loaded_g.fabrics[0].name, "Canvas")
        self.assertEqual(len(loaded_g.trims), 1)
        loaded_trim, = loaded_g.trims
        self.assertEqual((loaded_trim.kind, loaded_trim.width, loaded_trim.color),
                         (trim.kind, trim.width, trim.color))
        self.assertEqual(loaded_trim.fabric, loaded_g.default_fabric)
        self.assertIn(loaded_trim.spans[0].edge, loaded_g.edge_owners())
        self.assertIsNotNone(graphic_look.image_for_graphic(loaded_root, loaded_g.pieces[0].graphics[0]))
        loaded_pos = shape_object.read(shape_object.find(loaded_root)).positions
        self.assertLess(float(loaded_pos[:, 2].mean()), 1.0)

        # Load with add_to_current=True merges with brand-new IDs.
        before_count = len(loaded_g.pieces)
        before_ids = {p.id for p in loaded_g.pieces}
        self.assertEqual(
            bpy.ops.designblender.load_saved_starter("EXEC_DEFAULT", True, filepath=str(saved_path), add_to_current=True),
            {"FINISHED"},
        )
        merged_g = store.load(loaded_root)
        self.assertEqual(len(merged_g.trims), 2)
        self.assertNotEqual(merged_g.trims[0].id, merged_g.trims[1].id)
        self.assertNotEqual(merged_g.trims[0].spans, merged_g.trims[1].spans)
        self.assertNotEqual(merged_g.trims[0].fabric, merged_g.trims[1].fabric)
        self.assertEqual(len(merged_g.pieces), before_count + 3)
        new_ids = {p.id for p in merged_g.pieces} - before_ids
        self.assertEqual(len(new_ids), 3)
        self.assertTrue(orig_ids or True)

        # Delete removes file; deleting missing file raises plain error.
        self.assertEqual(bpy.ops.designblender.delete_saved_starter(filepath=str(saved_path), name="My Custom Tube"), {"FINISHED"})
        self.assertFalse(saved_path.exists())
        with self.assertRaisesRegex(RuntimeError, "not found"):
            bpy.ops.designblender.delete_saved_starter(filepath=str(saved_path), name="My Custom Tube")

        # Plain error messages for missing, broken JSON, and newer schema version.
        with self.assertRaisesRegex(starters.StarterError, "missing"):
            starter_tools.load_starter_file(saved_path)

        broken = Path(self._tmp.name) / "broken.json"
        broken.write_text("{not json", encoding="utf-8")
        with self.assertRaisesRegex(starters.StarterError, "broken JSON"):
            starter_tools.load_starter_file(broken)

        newer = Path(self._tmp.name) / "newer.json"
        newer.write_text(json.dumps({"schema_version": document.SCHEMA_VERSION + 5, "garment": {}}), encoding="utf-8")
        with self.assertRaisesRegex(starters.StarterError, "newer DesignBlender"):
            starter_tools.load_starter_file(newer)

        # Extension folder helper falls back cleanly when running from source.
        starter_tools._custom_starters_dir = None
        fallback_dir = starter_tools.starters_dir(create=False)
        self.assertIsInstance(fallback_dir, Path)
        self.assertTrue(str(fallback_dir).endswith("starters"))

    def test_short_simulation_tapered_tube_on_tilted_cone(self):
        cone = _make_cylinder_obj("TaperedLimb", r0=0.12, r1=0.075, length=0.55, rot=(0.45, -0.35, 0.7), loc=(0.2, -0.1, 0.5))
        bpy.context.scene.designblender.body = cone
        surf = collision_body.read(bpy.context, cone, require_closed=True)
        w0 = cone.matrix_world @ Vector((0.105, 0.0, -0.12))
        w1 = cone.matrix_world @ Vector((0.088, 0.0, 0.14))
        sec = starters.find_cross_section(surf.positions, surf.triangles, np.array(w0, float))
        proj = float(np.array(w1 - w0, float) @ sec.direction)
        end_girth, _, end_max_r, _ = starters.cross_section_at_offset(surf.positions, surf.triangles, sec, proj)
        drag_dir = sec.direction if proj >= 0 else -sec.direction
        g = starters.draft_tube(
            panels=4, start_girth=sec.girth, end_girth=end_girth, length=abs(proj),
            ease=0.03, start_max_radius=sec.max_radius, end_max_radius=end_max_r,
        )
        root, _ = starter_tools._install_garment(bpy.context, g, root_matrix=starter_tools._frame_matrix(sec.center, drag_dir, sec.radial))
        closed_at, _, findings, _ = _simulate_short(cone, root, particle_distance=0.025)
        self.assertIsNotNone(closed_at)
        for f in findings:
            self.assertEqual(f.count, 0, f"{f.label}: {f.message}")

    def test_short_simulation_poncho_and_sleeveless_top(self):
        # 1. Round poncho on simple shoulder form (free placement).
        form = _make_shoulder_form()
        bpy.context.scene.designblender.body = form
        g = starters.draft_poncho(style="round", neck_girth=0.40, length=0.40, width=0.80, ease=0.04)
        root, _ = starter_tools._install_garment(bpy.context, g, root_matrix=Matrix.Translation((0.0, 0.0, 1.40)))
        closed_at, final_pos, findings, _ = _simulate_short(form, root, particle_distance=0.04)
        self.assertIsNotNone(closed_at)
        self.assertGreater(float(final_pos[:, 2].max()), 1.15)
        for f in findings:
            self.assertEqual(f.count, 0, f"{f.label}: {f.message}")

        # 2. Sleeveless top on standing human (fitted guides, voxel-remeshed for clean manifold).
        bpy.data.objects.remove(form, do_unlink=True)
        human = make_standing_body("Human", facing_y=1)
        bpy.ops.object.select_all(action="DESELECT")
        human.select_set(True)
        bpy.context.view_layer.objects.active = human
        human.data.remesh_voxel_size = 0.025
        bpy.ops.object.voxel_remesh()
        bpy.context.scene.designblender.body = human
        bpy.context.scene.designblender.garment = None
        self.assertEqual(bpy.ops.designblender.add_starter(kind="sleeveless_top"), {"FINISHED"})
        top_root = state.root(bpy.context)
        closed_at, final_pos, findings, _ = _simulate_short(human, top_root, particle_distance=0.032)
        self.assertIsNotNone(closed_at)
        self.assertGreater(float(final_pos[:, 2].max()), 1.25)
        for f in findings:
            self.assertEqual(f.count, 0, f"{f.label}: {f.message}")

    def test_real_operator_and_runner_with_default_gravity(self):
        # Around Body operator + shared sizing + Runner with default gravity ON from step 1.
        import time
        from mathutils.bvhtree import BVHTree
        from designblender.solver.runner import Runner

        cone = _make_cylinder_obj("Limb", r0=0.11, r1=0.075, length=0.55, rot=(0.3, -0.25, 0.5), loc=(0.1, -0.1, 0.5))
        bpy.context.scene.designblender.body = cone
        surf = collision_body.read(bpy.context, cone, require_closed=True)
        prep = starters.prepare_cross_section_mesh(surf.positions, surf.triangles)
        w0 = cone.matrix_world @ Vector((0.098, 0.0, -0.10))
        w1 = cone.matrix_world @ Vector((0.084, 0.0, 0.14))
        sec = starters.find_cross_section(prep, None, np.array(w0, float))
        drag_offset = float(np.array(w1 - w0, float) @ sec.direction)
        end_sec = starters.cross_section_at_offset(prep, None, sec, drag_offset)
        props = starters.around_body_properties("tube", sec, drag_offset=drag_offset, end_section=end_sec, panels=4)
        self.assertEqual(bpy.ops.designblender.starter_around_body("EXEC_DEFAULT", **props), {"FINISHED"})

        root = state.root(bpy.context)
        g = store.load(root)
        g.particle_distance = 0.025
        store.save(root, g)
        mesh, start_pos, _ = shape_object.starting_shape(root, g)
        # Zero starting triangle overlap with the body.
        bvh_b = BVHTree.FromPolygons(surf.positions.tolist(), surf.triangles.tolist(), all_triangles=True)
        bvh_s = BVHTree.FromPolygons(start_pos.tolist(), mesh.triangles.tolist(), all_triangles=True)
        self.assertEqual(len(bvh_b.overlap(bvh_s)), 0)

        cloth, _ = solver.cloth_input(g, mesh, start_pos, pin_matrix=np.array(root.matrix_world))
        runner = Runner(solver.backend(), cloth, [surf], gravity=-9.81, floor=None)
        latest = start_pos
        try:
            while runner.state not in {"settled", "failed", "stopped"} and runner.steps < 320:
                p = runner.take_positions()
                if p is not None:
                    latest = p
                time.sleep(0.01)
        finally:
            runner.stop(wait=True)
            p = runner.take_positions()
            if p is not None:
                latest = p
        self.assertNotEqual(runner.state, "failed", runner.error)
        findings = checks.run_all(g, mesh, latest, surf.positions, surf.triangles)
        for f in findings:
            self.assertEqual(f.count, 0, f"{f.label}: {f.message}")

    def test_piece_clearance_belly_redo_poncho_and_unclearable(self):
        from mathutils.bvhtree import BVHTree

        # 1. Body with narrow waist (z=0.5) and wide belly below (z=0.34).
        bm = bmesh.new()
        n_seg, n_rings = 32, 16
        ring_verts = []
        for k, z in enumerate(np.linspace(0.0, 0.75, n_rings)):
            r = 0.10 + 0.065 * math.exp(-((z - 0.34) / 0.11) ** 2)
            ring = [bm.verts.new((r * math.cos(math.tau * i / n_seg), r * math.sin(math.tau * i / n_seg), z)) for i in range(n_seg)]
            ring_verts.append(ring)
        for k in range(n_rings - 1):
            for i in range(n_seg):
                j = (i + 1) % n_seg
                bm.faces.new((ring_verts[k][i], ring_verts[k][j], ring_verts[k + 1][j], ring_verts[k + 1][i]))
        bm.faces.new(list(reversed(ring_verts[0])))
        bm.faces.new(ring_verts[-1])
        bmesh.ops.triangulate(bm, faces=bm.faces)
        mesh_data = bpy.data.meshes.new("Belly")
        bm.to_mesh(mesh_data)
        bm.free()
        belly = bpy.data.objects.new("Belly", mesh_data)
        bpy.context.collection.objects.link(belly)
        bpy.context.view_layer.update()
        bpy.context.scene.designblender.body = belly

        surf = collision_body.read(bpy.context, belly, require_closed=True)
        prep = starters.prepare_cross_section_mesh(surf.positions, surf.triangles)
        sec = starters.find_cross_section(prep, None, np.array([0.10, 0.0, 0.50]))
        props = starters.around_body_properties("skirt", sec, drag_offset=-0.42)
        self.assertEqual(bpy.ops.designblender.starter_around_body("EXEC_DEFAULT", **props), {"FINISHED"})
        root = state.root(bpy.context)
        g = store.load(root)
        mesh, pos, _ = shape_object.starting_shape(root, g)
        bvh_b = BVHTree.FromPolygons(surf.positions.tolist(), surf.triangles.tolist(), all_triangles=True)
        bvh_c = BVHTree.FromPolygons(pos.tolist(), mesh.triangles.tolist(), all_triangles=True)
        self.assertEqual(len(bvh_b.overlap(bvh_c)), 0)
        self.assertEqual(checks.check_body_penetration(surf.positions, surf.triangles, pos).count, 0)

        # Redo-panel tweak (tighter waist & smaller flare) still clears the belly.
        props2 = dict(props)
        props2["flare"] = 1.2
        props2["ease"] = 0.005
        self.assertEqual(bpy.ops.designblender.starter_around_body("EXEC_DEFAULT", **props2), {"FINISHED"})
        root2 = state.root(bpy.context)
        g2 = store.load(root2)
        mesh2, pos2, _ = shape_object.starting_shape(root2, g2)
        bvh_c2 = BVHTree.FromPolygons(pos2.tolist(), mesh2.triangles.tolist(), all_triangles=True)
        self.assertEqual(len(bvh_b.overlap(bvh_c2)), 0)

        # 2. Poncho on standing human clears neck/shoulders without throwing pieces far away.
        human = make_standing_body("Human", facing_y=-1)
        bpy.context.scene.designblender.body = human
        bpy.context.scene.designblender.garment = None
        self.assertEqual(bpy.ops.designblender.add_starter(kind="poncho"), {"FINISHED"})
        p_root = state.root(bpy.context)
        p_g = store.load(p_root)
        p_mesh, p_pos, _ = shape_object.starting_shape(p_root, p_g)
        h_surf = collision_body.read(bpy.context, human, require_closed=True)
        bvh_h = BVHTree.FromPolygons(h_surf.positions.tolist(), h_surf.triangles.tolist(), all_triangles=True)
        bvh_p = BVHTree.FromPolygons(p_pos.tolist(), p_mesh.triangles.tolist(), all_triangles=True)
        self.assertEqual(len(bvh_h.overlap(bvh_p)), 0)
        self.assertLess(float(p_pos[:, 2].max()), float(h_surf.positions[:, 2].max()) + 0.15)

        # 3. Buried starter inside a giant solid block is still added and reports plainly.
        block = _make_cylinder_obj("Block", r0=2.5, r1=2.5, length=5.0, loc=(0.0, 0.0, 0.0))
        bpy.context.scene.designblender.body = block
        bpy.context.scene.designblender.garment = None
        bpy.context.scene.cursor.location = Vector((0.0, 0.0, 0.0))
        self.assertEqual(bpy.ops.designblender.add_starter(kind="tube", start_girth=0.30, end_girth=0.30, length=0.25), {"FINISHED"})
        self.assertIsNotNone(state.root(bpy.context))
        level, msg = starter_tools._placement_report("tube", has_body=True, at_cursor=True, unclear=["Panel 1"])
        self.assertEqual(level, "WARNING")
        self.assertIn("Panel 1", msg)
        self.assertIn("3D cursor", msg)

    def test_saved_starters_full_read_cache_unicode_and_atomic_write(self):
        # 1. Real multi-piece garment (> 4096 bytes JSON) with starter_name at the end is always found.
        self.assertEqual(bpy.ops.designblender.add_starter(kind="tshirt"), {"FINISHED"})
        root = state.root(bpy.context)
        path_real = starter_tools.save_starter_file(root, "Large T-Shirt Starter")
        raw_data = json.loads(path_real.read_text(encoding="utf-8"))
        # Rewrite with sort_keys=True so starter_name is well past byte 4096!
        sorted_text = json.dumps(raw_data, sort_keys=True, indent=1)
        self.assertGreater(sorted_text.find('"starter_name"'), 4096)
        path_real.write_text(sorted_text, encoding="utf-8")
        starter_tools._saved_list_cache = None
        starter_tools._saved_name_cache.clear()
        found = dict((p, d) for d, p in starter_tools.list_saved_starters())
        self.assertEqual(found[path_real], "Large T-Shirt Starter")

        # 2. Cache avoids re-reading disk when folder & file stats are unchanged.
        calls = []
        orig_reader = starter_tools._read_starter_display_name

        def counting_reader(p):
            calls.append(p)
            return orig_reader(p)

        starter_tools._read_starter_display_name = counting_reader
        try:
            starter_tools.list_saved_starters()
            starter_tools.list_saved_starters()
            self.assertEqual(len(calls), 0)
        finally:
            starter_tools._read_starter_display_name = orig_reader

        # 3. Non-Latin scripts, accents and punctuation never collide on disk.
        names = ["着物", "قميص", "café", "cafe", "My Top", "My_Top"]
        paths = []
        for nm in names:
            paths.append(starter_tools.save_starter_file(root, nm))
        self.assertEqual(len(set(paths)), len(names))
        listed_names = {d for d, _ in starter_tools.list_saved_starters()}
        for nm in names:
            self.assertIn(nm, listed_names)

        # 4. Atomic save: if os.replace fails, the existing file stays intact and no temp file remains.
        target_path = starter_tools.save_starter_file(root, "Keep Safe")
        before_bytes = target_path.read_bytes()
        orig_replace = os.replace

        def failing_replace(src, dst):
            raise OSError("Simulated disk failure")

        os.replace = failing_replace
        try:
            with self.assertRaises(starters.StarterError):
                starter_tools.save_starter_file(root, "Keep Safe", overwrite=True)
        finally:
            os.replace = orig_replace
        self.assertEqual(target_path.read_bytes(), before_bytes)
        leftover_tmps = list(target_path.parent.glob(".tmp-starter-*"))
        self.assertEqual(leftover_tmps, [])

    def test_guides_prefer_body_respect_empty_transform_and_add_to_current(self):
        # 1. Fit garment 1 to Human A at origin, then switch Body to Human B at x=+2.0.
        human_a = make_standing_body("HumanA", facing_y=1)
        bpy.context.scene.designblender.body = human_a
        self.assertEqual(bpy.ops.designblender.add_starter(kind="sleeveless_top"), {"FINISHED"})
        root_a = state.root(bpy.context)

        human_b = make_standing_body("HumanB", facing_y=1)
        human_b.location = Vector((2.0, 0.0, 0.0))
        bpy.context.view_layer.update()
        bpy.context.scene.designblender.body = human_b
        self.assertEqual(bpy.ops.designblender.add_starter(kind="sleeveless_top"), {"FINISHED"})
        root_b = state.root(bpy.context)
        pos_b = shape_object.read(shape_object.find(root_b)).positions
        # Must fit Human B at x ~ 2.0, NOT reuse Human A's guides at x ~ 0.0!
        self.assertAlmostEqual(float(pos_b[:, 0].mean()), 2.0, delta=0.15)

        # Switching Body to a non-human limb cannot reuse Human B's guides.
        limb = _make_cylinder_obj("Alien", r0=0.15, r1=0.10, length=0.70, rot=(0.5, 0.3, 0.8), loc=(0.0, 0.0, 0.5))
        bpy.context.scene.designblender.body = limb
        bpy.context.scene.cursor.location = Vector((-1.5, 0.5, 0.3))
        with self.assertRaisesRegex(RuntimeError, "Manual at Cursor"):
            bpy.ops.designblender.add_starter(kind="sleeveless_top")
        self.assertEqual(state.root(bpy.context), root_b)
        self.assertEqual(bpy.ops.designblender.add_starter(kind="sleeveless_top", manual_placement=True), {"FINISHED"})
        root_alien = state.root(bpy.context)
        self.assertEqual(store.load(root_alien).guides, [])
        self.assertTrue(np.allclose(root_alien.location, (-1.5, 0.5, 0.3), atol=1e-4))
        level, msg = starter_tools._placement_report("sleeveless_top", has_body=True, at_cursor=True, unclear=[])
        self.assertEqual(level, "INFO")
        self.assertIn("3D cursor", msg)
        self.assertIn("around the body", msg)

        # 2. No body chosen: reuse current garment's guides taking Empty move, rotation and scale into account.
        bpy.context.scene.designblender.body = None
        bpy.context.scene.designblender.garment = root_a
        root_a.location = Vector((3.0, -1.0, 0.2))
        root_a.rotation_euler = Euler((0.0, 0.0, math.radians(45.0)), "XYZ")
        root_a.scale = (1.5, 1.5, 1.5)
        bpy.context.view_layer.update()
        self.assertEqual(bpy.ops.designblender.add_starter(kind="sleeveless_top"), {"FINISHED"})
        root_reused = state.root(bpy.context)
        pos_reused = shape_object.read(shape_object.find(root_reused)).positions
        self.assertAlmostEqual(float(pos_reused[:, 0].mean()), 3.0, delta=0.25)
        self.assertAlmostEqual(float(pos_reused[:, 1].mean()), -1.0, delta=0.25)
        # Height of reused 1.5x top is ~1.5x larger than unscaled root_a.
        orig_h = float(np.ptp(shape_object.read(shape_object.find(root_b)).positions[:, 2]))
        reused_h = float(np.ptp(pos_reused[:, 2]))
        self.assertAlmostEqual(reused_h / orig_h, 1.5, delta=0.15)

        # 3. Add to Current Garment with guides when current Empty is moved, rotated & scaled
        #    and already has guides of its own!
        bpy.context.scene.designblender.garment = root_a
        bpy.context.scene.designblender.body = human_b
        old_piece_ids = {p.id for p in store.load(root_a).pieces}
        old_pos = shape_object.read(shape_object.find(root_a)).positions.copy()
        # Add both a guide-placed starter (trousers) and a guide-fitted free-placed starter (poncho).
        self.assertEqual(bpy.ops.designblender.add_starter(kind="poncho", add_to_current=True), {"FINISHED"})
        self.assertEqual(bpy.ops.designblender.add_starter(kind="trousers", add_to_current=True), {"FINISHED"})
        merged = store.load(root_a)
        sh_merged = shape_object.read(shape_object.find(root_a))
        # Old pieces stayed right at root_a's transformed world location (~x=3.0).
        old_mask = np.array([sh_merged.pieces[int(pi)] in old_piece_ids for pi in sh_merged.vertex_piece])
        self.assertAlmostEqual(float(sh_merged.positions[old_mask, 0].mean()), float(old_pos[:, 0].mean()), delta=0.05)
        # Newly added poncho and trousers landed accurately on Human B at x ~ 2.0 (NOT double-transformed!).
        new_mask = ~old_mask
        self.assertAlmostEqual(float(sh_merged.positions[new_mask, 0].mean()), 2.0, delta=0.25)
        document.validate(merged)


if __name__ == "__main__":
    unittest.main()
