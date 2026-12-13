# SPDX-License-Identifier: Apache-2.0
import math
import os
import tempfile
import unittest
from unittest.mock import patch

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix

import designblender
from designblender.blender import body, check_tools, finished_mesh, outfit, sansar_export, shape_object, state, store
from designblender.blender.delaunay import cdt
from designblender.core import checks, document, drape, editing, measure, meshing
from designblender.core.document import Placement, Seam, Span
from samples import add_rectangle


def _make_cylinder_object(name="Body", radius=0.18, depth=1.0, segs=32, cap_ends=True):
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm, cap_ends=cap_ends, cap_tris=True, segments=segs,
        radius1=radius, radius2=radius, depth=depth,
        matrix=Matrix.Translation((0.0, 0.0, depth / 2.0)),
    )
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.update()
    return obj


def _make_draped_tube(radius=0.21, front_h=0.50, back_h=0.50, flip_seam=False, push_in=0.0):
    g = document.new_garment("Tube")
    g.particle_distance = 0.04
    width = math.pi * radius
    front = add_rectangle(g, "Front", width, front_h)
    back = add_rectangle(g, "Back", width, back_h)
    # Properly sewn: Front right (edge 1, up) <-> Back left (edge 3, reversed = up).
    if flip_seam:
        g.seams.append(Seam(g.new_id("seam"), [Span(front.outline[1].id)], [Span(back.outline[1].id)]))
        g.seams.append(Seam(g.new_id("seam"), [Span(front.outline[3].id)], [Span(back.outline[3].id)]))
    else:
        g.seams.append(Seam(g.new_id("seam"), [Span(front.outline[1].id)], [Span(back.outline[3].id, 1.0, 0.0)]))
        g.seams.append(Seam(g.new_id("seam"), [Span(front.outline[3].id)], [Span(back.outline[1].id, 1.0, 0.0)]))
    for p in g.pieces:
        p.placement = Placement()
    root = store.create(bpy.context, g)
    bpy.context.scene.designblender.garment = root
    mesh = meshing.build(g, cdt)
    pos = np.empty((len(mesh.rest), 3), dtype=float)
    for pi in (0, 1):
        own = mesh.vertex_piece == pi
        u, v = mesh.rest[own, 0] / width, mesh.rest[own, 1]
        if pi == 0:
            ang = -math.pi + u * math.pi  # -pi .. 0 (front -Y, CCW outward)
        else:
            ang = u * math.pi  # 0 .. +pi (back +Y, CCW outward)
        r = radius - (push_in if pi == 0 else 0.0)
        pos[own] = np.column_stack([r * np.cos(ang), r * np.sin(ang), 0.25 + v])
    # A sewn drape shares each seam point exactly. The two pieces' angles above
    # can differ by a few nanometres, which float32 storage may or may not merge.
    for chain in mesh.chains:
        closed = np.linalg.norm(pos[chain.a] - pos[chain.b], axis=1) < 1e-6
        pos[chain.b[closed]] = pos[chain.a[closed]]
    obj = shape_object.show(root, mesh, pos)
    return root, obj, mesh


def editing_copy(root):
    """The stored garment with one piece renamed."""
    garment = store.load(root)
    garment.pieces[0].name = "Renamed"
    return garment


class CheckToolsTest(unittest.TestCase):
    def test_open_miniature_seam_keeps_its_nonzero_gap_in_the_panel(self):
        finding = checks.Finding('open_seam', 'Open seams', '', 1, np.empty(0, dtype=int),
                                 detail={'max_gap': .00004})
        self.assertEqual(check_tools._finding_summary(bpy.context, finding),
                         'Open seams: 1 (max 0.04 mm)')

    def test_seam_gap_summary_always_uses_millimeters(self):
        finding = checks.Finding('open_seam', 'Open seams', '', 1, np.empty(0, dtype=int),
                                 detail={'max_gap': .0028})
        for unit in ('MM', 'CM', 'IN'):
            bpy.context.scene.designblender.unit = unit
            self.assertEqual(check_tools._finding_summary(bpy.context, finding),
                             'Open seams: 1 (max 2.8 mm)')

    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)

    def test_inside_body_uses_the_collision_caps(self):
        cylinder = _make_cylinder_object(cap_ends=False)
        bpy.context.scene.designblender.body = cylinder
        _, obj, _ = _make_draped_tube()
        positions = shape_object.read(obj).positions
        positions[:] = (0, 0, 1.01)
        positions[0] = (0, 0, .99)
        shape_object.move(obj, positions)
        self.assertEqual(bpy.ops.designblender.check_garment(), {"FINISHED"})
        np.testing.assert_array_equal(check_tools._findings[0].vertices, [0])

    def test_evaluated_body_includes_shape_keys_armature_and_open_meshes(self):
        cyl = _make_cylinder_object("Avatar", radius=0.18, depth=1.0, cap_ends=False)
        # Collision gets caps; measurement keeps the visible openings.
        prepared = body.read(bpy.context, cyl)
        open_body = body.read(bpy.context, cyl, require_closed=False)
        self.assertGreater(len(prepared.triangles), len(open_body.triangles))
        g0 = measure.body_girth(open_body.positions, open_body.triangles, (0, 0, 0.5), (0, 0, 1), (0.18, 0, 0.5))
        self.assertAlmostEqual(g0.tape_length, 2 * math.pi * 0.18, delta=0.01)

        # Add a shape key scaling the body out by 20% in XY.
        cyl.shape_key_add(name="Basis")
        wide = cyl.shape_key_add(name="Wide")
        for v in wide.data:
            v.co.x *= 1.2
            v.co.y *= 1.2
        wide.value = 1.0
        bpy.context.view_layer.update()
        eval_sk = body.read(bpy.context, cyl, require_closed=False)
        g1 = measure.body_girth(eval_sk.positions, eval_sk.triangles, (0, 0, 0.5), (0, 0, 1), (0.216, 0, 0.5))
        self.assertAlmostEqual(g1.tape_length, 1.2 * g0.tape_length, delta=0.01)

        # Add an armature scaling the body by 1.1x via a posed bone.
        arm_data = bpy.data.armatures.new("Rig")
        arm_obj = bpy.data.objects.new("Rig", arm_data)
        bpy.context.collection.objects.link(arm_obj)
        bpy.context.view_layer.objects.active = arm_obj
        bpy.ops.object.mode_set(mode="EDIT")
        bone = arm_data.edit_bones.new("Spine")
        bone.head = (0, 0, 0)
        bone.tail = (0, 0, 1)
        bpy.ops.object.mode_set(mode="OBJECT")
        vg = cyl.vertex_groups.new(name="Spine")
        vg.add(list(range(len(cyl.data.vertices))), 1.0, "REPLACE")
        mod = cyl.modifiers.new("Armature", "ARMATURE")
        mod.object = arm_obj
        # Bone local Y runs along head->tail (+Z), so local X and Z scale world XY.
        arm_obj.pose.bones["Spine"].scale = (1.1, 1.0, 1.1)
        bpy.context.view_layer.update()
        eval_arm = body.read(bpy.context, cyl, require_closed=False)
        g2 = measure.body_girth(eval_arm.positions, eval_arm.triangles, (0, 0, 0.5), (0, 0, 1), (0.24, 0, 0.5))
        self.assertAlmostEqual(g2.tape_length, 1.1 * g1.tape_length, delta=0.01)

    def test_check_garment_clean_and_failing_and_select_undo(self):
        cyl = _make_cylinder_object("Body", radius=0.18, depth=1.0, cap_ends=True)
        bpy.context.scene.designblender.body = cyl

        # Clean tube around cylinder -> zero findings on all 5 checks.
        _make_draped_tube(radius=0.21, front_h=0.50, back_h=0.50, flip_seam=False, push_in=0.0)
        self.assertEqual(bpy.ops.designblender.check_garment(), {"FINISHED"})
        self.assertEqual(len(check_tools._findings), 5)
        for f in check_tools._findings:
            self.assertEqual(f.count, 0, f"{f.kind}: {f.message}")

        # Garment with penetration (front pushed 5 cm inward), seam length mismatch, and flipped seams.
        _, obj, _ = _make_draped_tube(radius=0.21, front_h=0.50, back_h=0.60, flip_seam=True, push_in=0.05)
        bpy.ops.ed.undo_push(message="Before select")
        self.assertEqual(bpy.ops.designblender.check_garment(), {"FINISHED"})
        by_kind = {f.kind: f for f in check_tools._findings}
        self.assertGreater(by_kind["body_penetration"].count, 0)
        self.assertGreater(by_kind["open_seam"].count, 0)
        self.assertGreater(by_kind["seam_length"].count, 0)
        self.assertGreater(by_kind["flipped_seam"].count, 0)

        # Selecting affected vertices enters Edit Mode with those exact vertices selected.
        self.assertEqual(
            bpy.ops.designblender.select_check_finding("EXEC_DEFAULT", True, kind="body_penetration"),
            {"FINISHED"})
        self.assertEqual(bpy.context.mode, "EDIT_MESH")
        obj.update_from_editmode()
        selected = {v.index for v in obj.data.vertices if v.select}
        self.assertEqual(selected, set(by_kind["body_penetration"].vertices.tolist()))
        # The results are still current there, so another finding can be chosen.
        self.assertEqual(check_tools._findings_stamp, check_tools._stamp(bpy.context, state.root(bpy.context)))
        self.assertTrue(bpy.ops.designblender.select_check_finding.poll())

        # Undo restores Object Mode cleanly.
        self.assertEqual(bpy.ops.ed.undo(), {"FINISHED"})
        self.assertEqual(bpy.context.mode, "OBJECT")

    def test_finished_crossing_marks_only_the_evaluated_surface_and_warns_at_export(self):
        from designblender.blender import finish_clearance
        root, cloth, _ = _make_draped_tube()
        target = _make_cylinder_object('Dress form', radius=.206, segs=96)
        bpy.context.scene.designblender.body = target
        root.designblender_finish.density = 0
        obj, _ = finished_mesh.create(root, store.load(root))
        obj.name = 'Hand shaped coat'
        self.assertEqual(bpy.ops.designblender.check_garment(), {'FINISHED'})
        self.assertFalse(any(f.count for f in check_tools._findings))
        # Small enough that the automatic clearance budget could erase this edit.
        for v in obj.data.vertices:
            if v.co.y < -.17:
                v.co.y += .006
        obj.data.update()
        bpy.context.view_layer.update()
        self.assertFalse(check_tools.current(bpy.context, root))
        hand = finish_clearance.shape(obj.data)
        drape = shape_object.read(cloth).positions
        finished_mesh.create(root, store.load(root))
        root.designblender_finish.thickness = False
        root.designblender_finish.thickness = True
        np.testing.assert_allclose(finish_clearance.shape(obj.data), hand, atol=1e-7)
        self.assertEqual(bpy.ops.designblender.check_garment(), {'FINISHED'})
        finding, = [f for f in check_tools._findings if f.count]
        self.assertEqual(finding.kind, 'finished_crossing')
        for word in (obj.name, target.name, 'Front', 'crosses', 'near'):
            self.assertIn(word, finding.message)
        self.assertEqual(len(check_tools._marks[0]), finding.count)
        self.assertEqual(len(finding.vertices), 0)
        self.assertTrue(check_tools.current(bpy.context, root))

        # Export checks again, even with the finish hidden and old results gone.
        finished_mesh.show(root, False)
        check_tools.clear_state()
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'garment.glb')
            warnings = sansar_export.export(bpy.context, root, path)
            self.assertTrue(any(finding.message in warning for warning in warnings), warnings)
            self.assertTrue(obj.hide_viewport)
        np.testing.assert_array_equal(shape_object.read(cloth).positions, drape)
        np.testing.assert_allclose(finish_clearance.shape(obj.data), hand, atol=1e-7)

    def test_check_edited_finish_with_and_without_modifiers(self):
        root, _, _ = _make_draped_tube()
        bpy.context.scene.designblender.body = _make_cylinder_object()
        obj, _ = finished_mesh.create(root, store.load(root))
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        for density, thickness in ((0, False), (1, True)):
            with self.subTest(density=density, thickness=thickness):
                root.designblender_finish.density = density
                root.designblender_finish.thickness = thickness
                obj.location.x = .045
                self.assertEqual(bpy.ops.designblender.check_garment(), {'FINISHED'})
                original, = [f for f in check_tools._findings if f.count]
                bpy.ops.object.mode_set(mode='EDIT')
                try:
                    self.assertEqual(bpy.ops.designblender.check_garment(), {'FINISHED'})
                    edited, = [f for f in check_tools._findings if f.count]
                    self.assertEqual(edited.kind, 'finished_crossing')
                    self.assertEqual(edited.count, original.count)
                    self.assertRegex(edited.message, ' on (Front|Back) ')
                    self.assertEqual(obj.mode, 'EDIT')
                    self.assertTrue(check_tools.current(bpy.context, root))
                finally:
                    bpy.ops.object.mode_set(mode='OBJECT')

    def test_hidden_finish_reads_the_paused_shape_key_for_checks_and_export(self):
        context = bpy.context
        root, _, _ = _make_draped_tube()
        context.scene.designblender.body = _make_cylinder_object()
        obj, _ = finished_mesh.create(root, store.load(root))
        obj.shape_key_add(name='Basis')
        key = obj.shape_key_add(name='Dent')
        for v in key.data:
            if v.co.y < -.14:
                v.co.y += .05
        for frame, value in ((1, 0.), (2, 1.)):
            key.value = value
            key.keyframe_insert(data_path='value', frame=frame)
        context.scene.frame_set(1)
        finished_mesh.show(root, False)
        self.assertEqual(bpy.ops.designblender.check_garment(), {'FINISHED'})
        self.assertIsNone(check_tools._marks)
        context.scene.frame_set(2, subframe=.25)
        self.assertFalse(check_tools.current(context, root))
        self.assertEqual(bpy.ops.designblender.check_garment(), {'FINISHED'})
        finding, = [f for f in check_tools._findings if f.count]
        self.assertIn(obj.name + ' crosses', finding.message)
        self.assertTrue(obj.hide_viewport)
        # Start again from a clean key so export must catch up on its own.
        context.scene.frame_set(1)
        self.assertEqual(bpy.ops.designblender.check_garment(), {'FINISHED'})
        self.assertIsNone(check_tools._marks)
        context.scene.frame_set(2, subframe=.25)
        with tempfile.TemporaryDirectory() as folder:
            warnings = sansar_export.export(context, root, os.path.join(folder, 'dent.glb'))
        self.assertTrue(any(finding.message in w for w in warnings), warnings)
        self.assertTrue(obj.hide_viewport)
        self.assertEqual(context.scene.frame_current_final, 2.25)

    def test_frame_change_outdates_both_clear_and_crossing_results(self):
        context = bpy.context
        root, _, _ = _make_draped_tube()
        target = _make_cylinder_object()
        context.scene.designblender.body = target
        obj, _ = finished_mesh.create(root, store.load(root))
        for moving in (obj, target):
            for frame, x in ((1, 0.), (2, .045)):
                moving.location.x = x
                moving.keyframe_insert(data_path='location', frame=frame)
            context.scene.frame_set(1)
            self.assertEqual(bpy.ops.designblender.check_garment(), {'FINISHED'})
            self.assertIsNone(check_tools._marks)
            self.assertTrue(check_tools.current(context, root))
            context.scene.frame_set(2)
            self.assertFalse(check_tools.current(context, root))
            self.assertEqual(bpy.ops.designblender.check_garment(), {'FINISHED'})
            self.assertTrue(any(f.kind == 'finished_crossing' and f.count for f in check_tools._findings))
            self.assertTrue(check_tools.current(context, root))
            context.scene.frame_set(1)
            self.assertFalse(check_tools.current(context, root))
            self.assertFalse(bpy.ops.designblender.select_check_finding.poll())
            moving.animation_data_clear()

    def test_hidden_finish_settings_outdate_checks_without_a_saved_body(self):
        root, _, _ = _make_draped_tube()
        settings = root.designblender_finish
        settings.density = 0
        obj, _ = finished_mesh.create(root, store.load(root))
        bpy.context.scene.designblender.body = _make_cylinder_object(radius=.206, segs=96)
        finished_mesh._modifier(obj, 'SOLIDIFY').thickness = .012
        settings.thickness = False
        settings.show = 'SIMULATED'
        for enabled in (True, False):
            self.assertEqual(bpy.ops.designblender.check_garment(), {'FINISHED'})
            self.assertTrue(check_tools.current(bpy.context, root))
            self.assertEqual(check_tools._marks is None, enabled)
            settings.thickness = enabled
            self.assertFalse(check_tools.current(bpy.context, root))
        self.assertEqual(bpy.ops.designblender.check_garment(), {'FINISHED'})
        self.assertIsNone(check_tools._marks)
        settings.density = 1
        self.assertFalse(check_tools.current(bpy.context, root))
        self.assertTrue(obj.hide_viewport)

    def test_finished_checks_follow_the_live_shell_and_body(self):
        root, _, _ = _make_draped_tube()
        target = _make_cylinder_object('Mannequin', radius=.2)
        bpy.context.scene.designblender.body = target
        obj, _ = finished_mesh.create(root, store.load(root))
        shell = finished_mesh._modifier(obj, 'SOLIDIFY')
        self.assertEqual(bpy.ops.designblender.check_garment(), {'FINISHED'})
        self.assertFalse(any(f.count for f in check_tools._findings))
        shell.thickness = .04
        bpy.context.view_layer.update()
        self.assertFalse(check_tools.current(bpy.context, root))
        self.assertEqual(bpy.ops.designblender.check_garment(), {'FINISHED'})
        self.assertTrue(any(obj.name in f.message and f.count for f in check_tools._findings))
        target.data.transform(Matrix.Scale(.7, 4))
        target.data.update()
        bpy.context.view_layer.update()
        self.assertFalse(check_tools.current(bpy.context, root))
        self.assertEqual(bpy.ops.designblender.check_garment(), {'FINISHED'})
        self.assertFalse(any(f.count for f in check_tools._findings))
        self.assertIsNone(check_tools._marks)

    def test_missing_body_is_not_a_pass_and_changes_outdate_results(self):
        context = bpy.context
        root, obj, _ = _make_draped_tube()
        self.assertEqual(bpy.ops.designblender.check_garment(), {"FINISHED"})
        inside = check_tools._findings[0]
        self.assertTrue(inside.skipped)
        self.assertEqual(check_tools._finding_summary(context, inside), "Inside body: not checked (no body chosen)")

        cylinder = _make_cylinder_object()
        context.scene.designblender.body = cylinder
        changes = [lambda: cylinder.matrix_world.translation.__setitem__(0, 0.1),
                   lambda: shape_object.move(obj, shape_object.read(obj).positions + (0, 0, 0.01)),
                   lambda: store.save(root, editing_copy(root))]
        for change in changes:
            self.assertEqual(bpy.ops.designblender.check_garment(), {"FINISHED"})
            self.assertFalse(check_tools._findings[0].skipped)
            self.assertEqual(check_tools._findings_stamp, check_tools._stamp(context, root))
            change()
            context.view_layer.update()
            self.assertNotEqual(check_tools._findings_stamp, check_tools._stamp(context, root))
            self.assertFalse(bpy.ops.designblender.select_check_finding.poll())

    def test_fit_map_replaces_show_stretch_and_keeps_export_clean(self):
        cyl = _make_cylinder_object("Body", radius=0.18, depth=1.0, cap_ends=True)
        bpy.context.scene.designblender.body = cyl
        root, obj, _ = _make_draped_tube(radius=0.21)
        objects_before = set(bpy.data.objects.keys())
        mats_before = list(obj.data.materials)
        attrs_before = set(obj.data.attributes.keys())

        from designblender.blender import fit_map
        self.assertFalse(hasattr(bpy.context.scene.designblender_checks, 'show_stretch'))
        settings = bpy.context.scene.designblender_fit_map
        settings.mode = 'STRETCH'
        settings.stretch = 15.0
        display = fit_map.current(bpy.context)
        self.assertIsNotNone(display)
        self.assertTrue(display.prepare(settings))
        with tempfile.TemporaryDirectory() as folder:
            p_on = os.path.join(folder, "on.glb")
            p_off = os.path.join(folder, "off.glb")
            sansar_export.export(bpy.context, root, p_on)
            settings.mode = 'OFF'
            sansar_export.export(bpy.context, root, p_off)
            self.assertEqual(open(p_on, "rb").read(), open(p_off, "rb").read())

        self.assertEqual(set(bpy.data.objects.keys()), objects_before)
        self.assertEqual(list(obj.data.materials), mats_before)
        self.assertEqual(set(obj.data.attributes.keys()), attrs_before)

    def test_body_choice_immediately_outdates_checks(self):
        cylinder = _make_cylinder_object()
        root, _, _ = _make_draped_tube()
        for target in (cylinder, None):
            self.assertEqual(bpy.ops.designblender.check_garment(), {'FINISHED'})
            self.assertTrue(check_tools.current(bpy.context, root))
            bpy.context.scene.designblender.body = target
            self.assertFalse(check_tools.current(bpy.context, root))
            self.assertFalse(bpy.ops.designblender.select_check_finding.poll())

    def test_other_garment_mode_immediately_outdates_checks(self):
        root, _, _ = _make_draped_tube()
        other, _, _ = _make_draped_tube(radius=.205)
        bpy.context.scene.designblender.garment = root
        outfit.choose(root, other, 'IGNORE')
        for mode in ('STILL', 'SIMULATE', 'IGNORE'):
            self.assertEqual(bpy.ops.designblender.check_garment(), {'FINISHED'})
            self.assertTrue(check_tools.current(bpy.context, root))
            self.assertEqual(bpy.ops.designblender.other_garment(
                garment=other.name, action='MODE', mode=mode), {'FINISHED'})
            self.assertFalse(check_tools.current(bpy.context, root))
            self.assertFalse(bpy.ops.designblender.select_check_finding.poll())

    def test_stopped_pocket_checks_exact_saved_coordinates(self):
        from pockets import coupon
        garment, _, positions = coupon(frozen=True)
        garment.fabrics[0].thickness = .003
        mesh = meshing.build(garment, cdt)
        positions[mesh.vertex_piece == 1, 2] = 1.001
        root = store.create(bpy.context, garment)
        bpy.context.scene.designblender.garment = root
        obj = shape_object.show(root, mesh, positions)
        saved = shape_object.read(obj)
        expected = check_tools.checks.run_all(store.load(root), mesh, saved.positions)
        expected_seam = next(f for f in expected if f.kind == 'open_seam')
        self.assertEqual(expected_seam.count, 3)
        original = check_tools.checks.run_all

        def check_saved(garment, checked_mesh, checked_positions, *args):
            np.testing.assert_array_equal(checked_positions, saved.positions)
            np.testing.assert_array_equal(checked_mesh.triangles, saved.triangles)
            return original(garment, checked_mesh, checked_positions, *args)

        with patch.object(check_tools.checks, 'run_all', side_effect=check_saved) as checked:
            check_tools.simulation_failure(bpy.context)
            self.assertEqual(checked.call_count, 1)
            self.assertEqual(bpy.ops.designblender.check_garment(), {'FINISHED'})
            self.assertEqual(checked.call_count, 2)
        actual = next(f for f in check_tools._findings if f.kind == 'open_seam')
        self.assertEqual(actual.count, expected_seam.count)
        self.assertAlmostEqual(actual.detail['max_gap'], expected_seam.detail['max_gap'])
        self.assertTrue(check_tools.current(bpy.context, root))
        np.testing.assert_array_equal(shape_object.read(obj).positions, saved.positions)

    def test_checks_keep_hand_edited_faces_and_remap_seam_vertices(self):
        root, obj, mesh = _make_draped_tube(back_h=.6)
        before = shape_object.read(obj)
        expected = check_tools.checks.run_all(store.load(root), mesh, before.positions)
        order = np.arange(len(before.rest))[::-1]
        inverse = np.argsort(order)
        # Legacy cloth with reversed vertex order and one face removed.
        edited = drape.Shape(before.pieces, before.vertex_piece[order], before.rest[order],
                             inverse[before.triangles[1:]], before.positions[order])
        obj = shape_object.show(root, edited, edited.positions)
        original = check_tools.checks.run_all

        def check_saved(garment, checked_mesh, positions, *args):
            np.testing.assert_array_equal(positions, shape_object.read(obj).positions)
            np.testing.assert_array_equal(checked_mesh.triangles, edited.triangles)
            for source, actual in zip(mesh.chains, checked_mesh.chains):
                np.testing.assert_array_equal(actual.a, inverse[source.a])
                np.testing.assert_array_equal(actual.b, inverse[source.b])
            return original(garment, checked_mesh, positions, *args)

        with patch.object(check_tools.checks, 'run_all', side_effect=check_saved):
            self.assertEqual(bpy.ops.designblender.check_garment(), {'FINISHED'})
        self.assertEqual(next(f.count for f in check_tools._findings if f.kind == 'open_seam'),
                         next(f.count for f in expected if f.kind == 'open_seam'))

    def test_cloth_face_edit_outdates_checks_without_moving_vertices(self):
        root, obj, _ = _make_draped_tube()
        self.assertEqual(bpy.ops.designblender.check_garment(), {'FINISHED'})
        before = shape_object.read(obj).positions
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bm.faces.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[bm.faces[0]], context='FACES_ONLY')
        bm.to_mesh(obj.data)
        bm.free()
        obj.data.update()
        bpy.context.view_layer.update()
        np.testing.assert_array_equal(shape_object.read(obj).positions, before)
        self.assertFalse(check_tools.current(bpy.context, root))
        self.assertFalse(bpy.ops.designblender.select_check_finding.poll())

    def test_clear_measure_leaves_no_objects(self):
        objects_before = set(bpy.data.objects.keys())
        check_tools._measurement = {"kind": "length", "p0": np.zeros(3), "p1": None,
                                    "path": None, "anchor": np.zeros(3), "label": "x", "result": None}
        self.assertEqual(bpy.ops.designblender.clear_measure(), {"FINISHED"})
        self.assertIsNone(check_tools._measurement)
        self.assertEqual(set(bpy.data.objects.keys()), objects_before)

    def test_checks_panel_splits_parenthetical_details(self):
        root, _, _ = _make_draped_tube()
        self.assertEqual(bpy.ops.designblender.check_garment(), {"FINISHED"})

        class _FakeLayout:
            def __init__(self):
                self.labels = []
                self.enabled = True

            def label(self, text="", icon="NONE", **_kwargs):
                self.labels.append((text, icon))

            def prop(self, *_args, **_kwargs):
                pass

            def operator(self, *_args, **_kwargs):
                return type("_Op", (), {})()

            def separator(self):
                pass

            def box(self):
                return self

            def column(self, **_kwargs):
                return self

            def row(self, **_kwargs):
                return self

        fake = _FakeLayout()
        check_tools.DESIGNBLENDER_PT_checks.draw(type("_P", (), {"layout": fake})(), bpy.context)
        self.assertIn(("Inside body: not checked", "QUESTION"), fake.labels)
        self.assertIn(("no body chosen", "BLANK1"), fake.labels)

    def test_other_length_and_angle_field_precisions(self):
        from designblender.blender import line_tools, shape_tools
        self.assertGreaterEqual(shape_tools.ShapeSettings.bl_rna.properties["pleat_depth"].precision, 4)
        self.assertGreaterEqual(shape_tools.ShapeSettings.bl_rna.properties["pleat_spacing"].precision, 4)
        self.assertGreaterEqual(line_tools.LineSettings.bl_rna.properties["fold_angle"].precision, 4)


if __name__ == "__main__":
    unittest.main()
