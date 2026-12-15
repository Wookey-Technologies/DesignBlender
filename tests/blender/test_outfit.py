# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

import designblender
from designblender import api, solver
from designblender.blender import (
    animation, animation_cache, body, cloth_drag, hardware_mesh, drape_record, drape_run, fit_map, outfit, pin_tools,
    retarget_tools, shape_object, simulate, start_clearance, state, store, surface_parts,
)
from designblender.core import colorways, document, checks, editing, elastic, fabrics, measure, meshing, pins, sewing, sizes
from designblender.blender.delaunay import cdt
from designblender.solver import outfit as cloth_scene
from held_bands import four_legged_body, rotation
from outfit_samples import garments
from pockets import coupon
from samples import add_rectangle
from test_layers import clean


class Run(simulate.Run):
    modal = simulate.DESIGNBLENDER_OT_simulate.modal


def wait(predicate, seconds=40):
    deadline = time.monotonic()+seconds
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError('Outfit simulation timed out')
        time.sleep(.002)


class OutfitTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        settings = bpy.context.scene.designblender_simulation
        settings.gravity, settings.stop_when_settled = False, False

    def start(self):
        run = Run()
        run._start(bpy.context)
        simulate._operator = run
        self.addCleanup(simulate._stop)
        wait(lambda: run.runner.steps >= 90 or run.runner.state == 'failed')
        self.assertNotEqual(run.runner.state, 'failed', run.runner.error)
        positions = run.runner.take_positions()
        run.shown = positions
        for member in run.members:
            drape_run.show(member, positions[member.region], run.runner)
        return run

    def panel(self, name, height, *, frozen=False):
        garment = document.new_garment(name)
        panel = add_rectangle(garment, "Panel", .4, .4)
        if frozen:
            panel.state = "frozen"
            add_rectangle(garment, "Movable", .1, .1)
        garment.particle_distance = .04
        mesh = meshing.build(garment, cdt)
        root = store.create(bpy.context, garment)
        points = np.column_stack((mesh.rest, np.full(len(mesh.rest), height)))
        points[mesh.vertex_piece == 1, 0] += .5
        shape_object.show(root, mesh, points)
        return root

    def panel_pair(self, *, frozen=False):
        bpy.ops.mesh.primitive_cube_add(size=1.9)
        scene = bpy.context.scene
        scene.designblender.body = bpy.context.object
        inner = self.panel("Inner", .973)
        outer = self.panel("Outer", .972 if frozen else .980, frozen=frozen)
        outfit.order([inner, outer])
        scene.designblender.garment = outer
        outfit.choose(outer, inner, 'STILL')
        self.settle()
        return inner, outer

    def reopen_pair(self):
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "pair.blend")
            bpy.ops.wm.save_as_mainfile(filepath=path)
            bpy.ops.wm.open_mainfile(filepath=path)
        self.settle()
        mesh = shape_object.read(shape_object.find(bpy.data.objects["Outer"]))
        return mesh.positions[mesh.vertex_piece == 0, 2]

    def test_moving_a_still_neighbor_during_a_restart_does_not_save_reversed_order(self):
        inner, _ = self.panel_pair()
        run = self.start()
        inner.location.z += .017
        bpy.context.view_layer.update()
        self.assertEqual(run.advance(bpy.context), {'FINISHED'})
        self.assertIn("garment changed", simulate._message)
        self.assertGreater(self.reopen_pair().min(), .990)

    def test_zero_scale_on_a_resumed_garment_stops_the_whole_run(self):
        inner, outer = self.panel_pair()
        outfit.choose(outer, inner, 'SIMULATE')
        run = self.start()
        outer.scale.z = 0.
        bpy.context.view_layer.update()
        self.assertEqual(run.advance(bpy.context), {'FINISHED'})
        self.assertIn("garment changed", simulate._message)
        self.assertFalse(simulate.running())
        self.assertNotIn("designblender_worn_over", shape_object.find(outer).data)

    def test_thawed_panel_gets_its_first_chance_to_move_outside(self):
        _, outer = self.panel_pair(frozen=True)
        garment = store.load(outer)
        garment.pieces[0].state = 'active'
        store.save(outer, garment)
        self.assertGreater(self.reopen_pair().min(), .973)

    def test_replacing_the_body_reverses_which_side_is_outside(self):
        self.panel_pair()
        bpy.ops.mesh.primitive_cube_add(size=1.9, location=(0, 0, 1.95))
        bpy.context.scene.designblender.body = bpy.context.object
        self.assertLess(self.reopen_pair().max(), .973)

    def test_older_drape_fingerprints_verify_a_shared_move_but_not_a_body_edit(self):
        inner, outer = self.panel_pair()
        mesh = shape_object.find(outer).data
        del mesh["designblender_contact_body"]
        target = bpy.context.scene.designblender.body
        for item in (target, inner, outer):
            item.location.x += 2.
        bpy.context.view_layer.update()
        low, high = self.restart_levels()
        self.assertEqual(low.max(), high.min())
        target.data.vertices[0].co.x += .01
        target.data.update()
        bpy.context.view_layer.update()
        low, high = self.restart_levels()
        self.assertLess(low.max(), high.min())

    def test_move_to_an_identical_translated_body_keeps_exact_local_cloth_and_contact(self):
        inner, outer = self.panel_pair()
        source = bpy.context.scene.designblender.body
        skin = body.read(bpy.context, source)
        mesh = bpy.data.meshes.new("Translated")
        mesh.from_pydata((skin.positions + (2.1, 0, 0)).tolist(), [], skin.triangles.tolist())
        target = bpy.data.objects.new("Translated", mesh)
        bpy.context.scene.collection.objects.link(target)
        bpy.context.view_layer.update()
        for root in (inner, outer):
            obj = shape_object.find(root)
            before = shape_object.local_positions(obj)
            retarget_tools.move(bpy.context, root, source, target, grade=True)
            np.testing.assert_array_equal(shape_object.local_positions(obj), before)
        low, high = self.restart_levels()
        self.assertEqual(low.max(), high.min())

    def pocket_outfit(self, heights=(.997,)):
        bpy.ops.mesh.primitive_cube_add(size=1.9)
        scene = bpy.context.scene
        scene.designblender.body = bpy.context.object
        lower = [self.panel(name, z) for name, z in zip(("Under", "Middle"), heights)]
        garment, mesh, points = coupon(spacing=.04)
        garment.pieces[1].layer = 1
        coat = store.create(bpy.context, garment)
        shape_object.show(coat, mesh, points)
        scene.designblender.garment = coat
        outfit.order([*lower, coat])
        for root in lower:
            outfit.choose(coat, root, 'STILL')
        return *lower, coat

    def settle(self):
        reply = api.simulate("Normal", max_steps=500)
        self.assertTrue(reply["ok"], reply["problems"])

    def restart_levels(self):
        with patch.object(start_clearance, "prepare", wraps=start_clearance.prepare) as prepare:
            reply = api.simulate("Normal", max_steps=2)
        self.assertEqual(reply["result"]["state"], "step_limit", reply)
        entries, _, combined = prepare.call_args.args
        return np.split(combined.layers, np.cumsum([len(d.triangles) for _, d, _ in entries])[:-1])

    def test_resuming_a_coat_still_pushes_the_middle_panel_outside_the_inner_one(self):
        inner, middle, coat = self.pocket_outfit((.980, .970))
        self.settle()
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "order.blend")
            bpy.ops.wm.save_as_mainfile(filepath=path)
            bpy.ops.wm.open_mainfile(filepath=path)
        middle = bpy.data.objects["Middle"]
        outfit.choose(state.root(bpy.context), middle, 'SIMULATE')
        self.settle()
        self.assertGreater(shape_object.read(shape_object.find(middle)).positions[:, 2].min(), .980)

    def settle_stack(self, include_inner):
        inner, middle, coat = self.pocket_outfit((.970, .997))
        scene = bpy.context.scene
        scene.designblender.garment = middle
        outfit.choose(middle, inner, 'STILL')
        outfit.choose(middle, coat, 'IGNORE')
        self.settle()
        scene.designblender.garment = coat
        if not include_inner:
            outfit.choose(coat, inner, 'IGNORE')
        self.settle()
        for other in (inner, middle):
            outfit.choose(coat, other, 'SIMULATE')
        return self.restart_levels()

    def test_only_a_stack_settled_together_can_share_contact(self):
        low, mid, high = self.settle_stack(include_inner=True)
        self.assertEqual(low.max(), mid.min())
        self.assertEqual(mid.max(), high.min())
        self.assertGreater(high.max(), high.min())

    def test_overlapping_contact_pairs_do_not_merge_all_three_garments(self):
        low, mid, high = self.settle_stack(include_inner=False)
        self.assertLess(low.max(), mid.min())
        self.assertEqual(mid.max(), high.min())
        self.assertGreater(high.max(), high.min())

    def test_plain_outer_panel_keeps_contact_after_saving_a_short_stop(self):
        inner = self.panel("Inner", .97)
        lower, upper = self.panel("Lining", .997), self.panel("Shell", 1.)
        scene = bpy.context.scene
        outfit.order([inner, lower, upper])
        scene.designblender.garment = lower
        outfit.choose(lower, inner, 'STILL')
        outfit.choose(lower, upper, 'IGNORE')
        self.settle()
        scene.designblender.garment = upper
        outfit.choose(upper, inner, 'STILL')
        outfit.choose(upper, lower, 'STILL')
        self.settle()
        low, mid, high = self.restart_levels()
        self.assertEqual(low.max(), mid.min())
        self.assertEqual(mid.max(), high.min())
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "stopped.blend")
            bpy.ops.wm.save_as_mainfile(filepath=path)
            bpy.ops.wm.open_mainfile(filepath=path)
            low, mid, high = self.restart_levels()
            self.assertEqual(low.max(), mid.min())
            self.assertEqual(mid.max(), high.min())

    def test_contact_survives_switching_which_moving_garment_is_active(self):
        inner, coat = self.pocket_outfit()
        self.settle()
        for active, other in ((inner, coat), (coat, inner), (inner, coat)):
            bpy.context.scene.designblender.garment = active
            outfit.choose(active, other, 'SIMULATE')
            low, high = self.restart_levels()
            self.assertEqual(low.max(), high.min())
            self.assertGreater(high.max(), high.min())

    def test_changing_pressure_inside_does_not_reopen_the_outer_pair(self):
        inner, middle, coat = self.pocket_outfit((.970, .997))
        self.settle()
        g = store.load(inner)
        g.pieces[0].pressure = -1
        store.save(inner, g)
        bpy.context.scene.designblender.garment = inner
        for other in (middle, coat):
            outfit.choose(inner, other, 'STILL')
        self.restart_levels()
        self.assertLess(shape_object.read(shape_object.find(inner)).positions[:, 2].min(), .970)
        bpy.context.scene.designblender.garment = coat
        low, mid, high = self.restart_levels()
        self.assertLess(low.max(), mid.min())
        self.assertEqual(mid.max(), high.min())

    def test_pressure_edit_under_a_settled_stack_keeps_contact_without_writing_to_still_meshes(self):
        inner, middle, coat = self.pocket_outfit((.970, .997))
        scene = bpy.context.scene
        scene.designblender.garment = middle
        outfit.choose(middle, inner, 'STILL')
        outfit.choose(middle, coat, 'IGNORE')
        self.settle()
        scene.designblender.garment = coat
        self.settle()

        def records():
            return [shape_object.find(r).data['designblender_worn_over'].to_dict() for r in (middle, coat)]

        saved = records()
        g = store.load(inner)
        g.pieces[0].pressure = -.05
        store.save(inner, g)
        scene.designblender.garment = inner
        for other in (middle, coat):
            outfit.choose(inner, other, 'STILL')
        self.settle()
        self.assertLess(shape_object.read(shape_object.find(inner)).positions[:, 2].min(), .970)
        self.assertEqual(saved, records())
        scene.designblender.garment = coat
        low, mid, high = self.restart_levels()
        self.assertEqual(low.max(), mid.min())
        self.assertEqual(mid.max(), high.min())

    def test_animation_starts_with_the_same_contact_as_simulate_too(self):
        lower, coat = self.pocket_outfit()
        self.settle()
        outfit.choose(coat, lower, 'SIMULATE')
        settings = bpy.context.scene.designblender_simulation
        settings.start_frame, settings.end_frame = 1, 2
        job = animation.Job(bpy.context)
        try:
            first = len(shape_object.find(lower).data.polygons)
            levels = job.combined.layers
            self.assertEqual(max(levels[:first]), min(levels[first:]))
            self.assertEqual(len(set(levels[first:])), 2)
            from test_animation_outfit import complete
            self.assertEqual(complete(job), 'Animation complete')
            self.assertEqual(job.completed, 2)
            self.assertTrue(all(r['inside'] == r['crossings'] == 0 for r in job.reports))
        finally:
            job.close('Cleanup', keep=False)

    def test_keeping_two_recordings_preserves_the_starting_drape_for_simulate(self):
        from test_animation_outfit import complete
        lower, coat = self.pocket_outfit()
        self.settle()
        outfit.choose(coat, lower, 'SIMULATE')
        settings = bpy.context.scene.designblender_simulation
        settings.start_frame, settings.end_frame = 1, 2
        first = len(shape_object.find(lower).data.polygons)
        for _ in range(2):
            job = animation.Job(bpy.context)
            try:
                levels = job.combined.layers
                self.assertEqual(max(levels[:first]), min(levels[first:]))
                self.assertEqual(complete(job), 'Animation complete')
            finally:
                job.close('Stopped')
            self.assertTrue(drape_record.was_draped(shape_object.find(coat).data))
        low, high = self.restart_levels()
        self.assertEqual(low.max(), high.min())

    def test_library_mesh_contains_only_contact_hashes_and_relative_frames(self):
        inner, middle, coat = self.pocket_outfit((.970, .997))
        self.settle()
        mesh = shape_object.find(coat).data
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "coat.blend")
            bpy.data.libraries.write(path, {mesh})
            with bpy.data.libraries.load(path) as (source, targets):
                self.assertEqual(source.objects, [])
                targets.meshes = source.meshes
            saved = targets.meshes[0]["designblender_worn_over"].to_dict()
            self.assertEqual(set(saved), {"key", "contacts"})
            self.assertEqual(len(saved["contacts"]), 2)
            for item in saved["contacts"]:
                self.assertEqual(set(item), {"key", "frame"})
                self.assertEqual(len(item["key"]), 64)
                self.assertEqual(len(item["frame"]), 16)

    def test_ignoring_first_of_two_identical_panels_keeps_second_contact(self):
        inner, middle, coat = self.pocket_outfit((.970, .997))
        self.settle()
        outfit.choose(coat, inner, 'IGNORE')
        low, high = self.restart_levels()
        self.assertEqual(low.max(), high.min())
        middle.location.z -= .001
        low, high = self.restart_levels()
        self.assertLess(low.max(), high.min())

    def test_sewn_pocket_keeps_contact_on_resume_until_a_garment_moves(self):
        lower, coat = self.pocket_outfit()

        def drape(still=True, steps=500):
            with patch.object(start_clearance, "prepare", wraps=start_clearance.prepare) as prepare:
                reply = api.simulate("Normal", max_steps=steps)
            if steps == 2:
                self.assertEqual(reply["result"]["state"], "step_limit", reply)
            else:
                self.assertTrue(reply["ok"], reply["problems"])
            entries, _, combined = prepare.call_args.args
            first = len(entries[0][1].triangles)
            self.assertEqual(combined.locked[combined.garments[0]].all(), still)
            self.assertEqual(len(set(combined.layers[first:])), 2)
            return max(combined.layers[:first]) < min(combined.layers[first:])

        self.assertTrue(drape())
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "pocket.blend")
            bpy.ops.wm.save_as_mainfile(filepath=path)
            bpy.ops.wm.open_mainfile(filepath=path)
            self.assertFalse(drape(steps=2))
            self.assertFalse(drape())
            scene = bpy.context.scene
            for obj in (scene.designblender.body, bpy.data.objects["Under"], scene.designblender.garment):
                obj.location.x += 2
            self.assertFalse(drape())
            outfit.choose(scene.designblender.garment, bpy.data.objects["Under"], 'SIMULATE')
            self.assertFalse(drape(still=False, steps=2))
            self.assertFalse(drape(still=False))
            bpy.ops.wm.open_mainfile(filepath=path)
        bpy.data.objects["Under"].location.z -= .001
        self.assertTrue(drape())

    def test_rejected_pocket_outfit_keeps_every_patterns_size_transform_and_mesh(self):
        g, _, _ = coupon()
        editing.scale_garment(g, 1 / 64)
        g.fabrics[0].thickness /= 64
        mesh = meshing.build(g, cdt)
        xyz = np.column_stack((mesh.rest, np.zeros(len(mesh.rest))))
        xyz[mesh.vertex_piece == 1] += [.15 / 64, .1 / 64, mesh.chains[0].gap]
        coat = store.create(bpy.context, g)
        shape_object.show(coat, mesh, xyz)
        coat.scale = (2,) * 3
        other = document.new_garment('Other layer')
        add_rectangle(other, 'Back', .022, .022)
        other.particle_distance = .001
        other.fabrics[0].thickness = g.fabrics[0].thickness
        layer = store.create(bpy.context, other)
        mesh = meshing.build(other, cdt)
        shape_object.show(layer, mesh, np.column_stack((mesh.rest, np.full(len(mesh.rest), -.003))))
        bpy.context.scene.designblender.garment = coat
        bpy.context.view_layer.update()

        def snapshot():
            return [(r[store.PROPERTY], tuple(r.scale), shape_object.find(r).data.session_uid,
                     shape_object.read(shape_object.find(r)).rest.tobytes()) for r in (coat, layer)]

        before = snapshot()
        self.assertEqual(dict(outfit.choices(bpy.context.scene, coat))[layer], 'STILL')
        run = Run()
        messages = []
        run.report = lambda level, text: messages.append(text)
        result = simulate.DESIGNBLENDER_OT_simulate.invoke(run, bpy.context, None)
        self.assertEqual(result, {'CANCELLED'})
        self.assertIn('different clearances', messages[-1])
        self.assertFalse(simulate.running())
        self.assertEqual(snapshot(), before)

        outfit.choose(coat, layer, 'SIMULATE')
        layer.scale = (1.1,) * 3
        bpy.context.view_layer.update()
        before = snapshot()
        with self.assertRaisesRegex(solver.SolverError, 'different clearances'):
            animation.Job(bpy.context)
        self.assertEqual(snapshot(), before)

    def test_still_panels_use_the_same_compact_layout_as_moving_panels(self):
        g = document.new_garment('Accessory')
        for i in range(21):
            add_rectangle(g, str(i), .0015, .0015)
        g.particle_distance = .0003
        fabrics.apply_preset(g, g.default_fabric, 'Cotton Poplin')
        mesh = meshing.build(g, cdt)
        xyz = np.column_stack((mesh.rest, np.zeros(len(mesh.rest))))
        xyz[:, 0] += .0018 * (mesh.vertex_piece % 7)
        xyz[:, 1] += .0018 * (mesh.vertex_piece // 7)
        root = store.create(bpy.context, g)
        shape_object.show(root, mesh, xyz)
        moving, _ = solver.cloth_input(g, mesh, xyz)
        still = drape_run.obstacle(root).data
        np.testing.assert_allclose(still.rest, moving.rest, atol=1e-9)
        trim = document.new_garment('Trim')
        add_rectangle(trim, 'Band', .0015, .0005)
        trim.particle_distance = g.particle_distance
        fabrics.apply_preset(trim, trim.default_fabric, 'Cotton Poplin')
        mesh = meshing.build(trim, cdt)
        band, _ = solver.cloth_input(trim, mesh, np.column_stack((mesh.rest, np.full(len(mesh.rest), .0005))))
        data, _ = cloth_scene.combine([('Panels', still, True), ('Trim', band, False)])
        sim = solver.backend().start(data, gravity=0.)
        self.addCleanup(sim.close)
        sim.step(1 / 120)

    def test_defaults_hidden_near_far_deleted_renamed_and_saved_object_pointers(self):
        roots, _ = garments(3)
        shirt, jacket, coat = roots
        self.assertEqual(outfit.choices(bpy.context.scene, coat), [(jacket, 'STILL'), (shirt, 'STILL'), (coat, 'SIMULATE')])
        outfit.choose(coat, shirt, 'SIMULATE')
        shirt.name = 'Renamed shirt'
        self.assertEqual(dict(outfit.choices(bpy.context.scene, coat))[shirt], 'SIMULATE')
        obj = shape_object.find(shirt)
        obj.hide_set(True)
        self.assertEqual(dict(outfit.choices(bpy.context.scene, coat))[shirt], 'IGNORE')
        obj.hide_set(False)
        jacket.location.x += 4
        bpy.context.view_layer.update()
        self.assertEqual(dict(outfit.choices(bpy.context.scene, coat))[jacket], 'IGNORE')
        outfit.order([coat, shirt, jacket])
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder)/'outfit.blend')
            bpy.ops.wm.save_as_mainfile(filepath=path)
            bpy.ops.wm.open_mainfile(filepath=path)
        coat = state.root(bpy.context)
        shirt = bpy.data.objects['Renamed shirt']
        self.assertEqual(coat.designblender_other_garments[0].garment, shirt)
        self.assertEqual([r.name for r, _ in outfit.choices(bpy.context.scene, coat)], ['Coat', 'Renamed shirt', 'Jacket'])
        bpy.data.objects.remove(shirt, do_unlink=True)
        self.assertEqual(len(outfit.choices(bpy.context.scene, coat)), 2)
        self.assertIsNone(coat.designblender_other_garments[0].garment)

    def test_total_order_controls_under_over_and_three_garments(self):
        shirt, jacket, coat = garments(3)[0]
        class Layout:
            def __init__(self):
                self.operator_context = 'INVOKE_DEFAULT'
                self.labels, self.buttons, self.sections = [], [], []
            def row(self, **options):
                return self
            column = box = split = row
            def label(self, text, **options):
                self.labels.append(text)
            def prop(self, *args, **options):
                pass
            def operator(self, name, **options):
                button = SimpleNamespace(name=name, **options)
                self.buttons.append(button)
                return button
            def panel(self, name, *, default_closed):
                self.sections.append((name, default_closed))
                return self, self
        layout = Layout()
        with patch.object(simulate, '_message', ''):
            simulate.DESIGNBLENDER_PT_simulate.draw(SimpleNamespace(layout=layout), bpy.context)
        self.assertEqual([button.kind for button in layout.buttons if button.name == 'designblender.add_mannequin'],
                         ['MALE', 'FEMALE'])
        self.assertIn(('designblender_other_garments', True), layout.sections)
        self.assertIn('Other Garments · inside to outside', layout.labels)
        self.assertTrue({'Shirt', 'Jacket', 'Coat (active)'}.issubset(layout.labels))
        for action in ('MODE', 'UNDER', 'OVER', 'IN', 'OUT'):
            self.assertTrue(any(getattr(button, 'action', None) == action for button in layout.buttons))
        modes = {button.mode for button in layout.buttons if getattr(button, 'action', None) == 'MODE'}
        self.assertEqual(modes, {'IGNORE', 'STILL', 'SIMULATE'})
        for other in (shirt, jacket):
            bpy.ops.designblender.other_garment(garment=other.name, mode='SIMULATE', action='MODE')
        bpy.ops.designblender.other_garment(garment=shirt.name, action='OVER')
        self.assertEqual([r for r, _ in outfit.choices(bpy.context.scene, coat)], [jacket, coat, shirt])
        bpy.ops.designblender.other_garment(garment=shirt.name, action='IN')
        self.assertEqual([r for r, _ in outfit.choices(bpy.context.scene, coat)], [jacket, shirt, coat])
        bpy.ops.designblender.other_garment(garment=jacket.name, action='OUT')
        self.assertEqual([r for r, _ in outfit.choices(bpy.context.scene, coat)], [shirt, jacket, coat])
        run = self.start()
        self.assertEqual(len(run.members), 3)
        clean(self, run.shown, run.combined.triangles, [run.simulated_body])
        run._finish(bpy.context, 'Stopped')

    def test_keep_still_mesh_document_materials_and_transform_are_bitwise_unchanged(self):
        roots, collider = garments(start='crossing')
        shirt, jacket = roots
        obj = shape_object.find(shirt)
        before, mesh, document = animation_cache.stamp(obj), obj.data, shirt[store.PROPERTY]
        points, matrix, record = shape_object.read(obj).positions, obj.matrix_world.copy(), drape_record.read(obj.data)
        run = self.start()
        self.assertEqual(len(run.members), 1)
        self.assertEqual(jacket.designblender_other_garments[0].garment, shirt)
        self.assertEqual(jacket.designblender_other_garments[0].mode, 'STILL')
        self.assertTrue(run.combined.locked[:len(points)].all())
        clean(self, run.shown, run.combined.triangles, [collider])
        run._finish(bpy.context, 'Stopped')
        self.assertEqual(obj.data, mesh)
        self.assertEqual(animation_cache.stamp(obj), before)
        self.assertEqual(shirt[store.PROPERTY], document)
        self.assertEqual(obj.matrix_world, matrix)
        self.assertEqual(drape_record.read(obj.data), record)
        np.testing.assert_array_equal(shape_object.read(obj).positions, points)
        self.assertIsNotNone(drape_record.read(shape_object.find(jacket).data))

    def test_keep_still_failure_names_the_authored_seam_and_lengths(self):
        garment = document.new_garment('Undercoat')
        garment.particle_distance = .03
        front = add_rectangle(garment, 'Front', .06, .06)
        back = add_rectangle(garment, 'Back', .06, .09)
        seam = sewing.add_seam(garment, [document.Span(front.outline[1].id)],
                              [document.Span(back.outline[3].id, 1., 0.)])
        mesh = meshing.build(garment, cdt)
        positions = np.column_stack((mesh.rest, np.ones(len(mesh.rest))))
        positions[mesh.vertex_piece == 1, 0] += .12
        root = store.create(bpy.context, garment)
        shape_object.show(root, mesh, positions)
        still = drape_run.obstacle(root).data
        rest = np.array([[1., 0.], [1.1, 0.], [1., .1]])
        triangles = np.array([[0, 1, 2]])
        outer = solver.ClothInput(np.column_stack((rest, np.ones(3))), rest, triangles,
            rest[triangles], np.zeros(3, bool), [], garment.fabrics, np.zeros(1, int))
        data, regions = cloth_scene.combine([('Undercoat', still, True), ('Outercoat', outer, False)])
        self.assertEqual(len(data.seam_info), len(data.seams))
        self.assertEqual(data.seam_info[0].id, f'0/{seam.id}')
        self.assertEqual(data.seam_info[0].name, 'Undercoat: Front and Back')
        np.testing.assert_allclose(data.seam_info[0].lengths, (.06, .09))
        simulation = solver.backend().start(data, gravity=0)
        self.addCleanup(simulation.close)
        with self.assertRaisesRegex(solver.SolverError,
                rf'Undercoat: Front and Back \(0/{seam.id}\).*different lengths \(6.0 cm and 9.0 cm\)'):
            for _ in range(720):
                simulation.step(1/120)
        np.testing.assert_array_equal(simulation.positions()[regions[0]], still.positions)

    def test_simulate_too_sizes_fabrics_live_displays_hand_pins_and_saved_drapes(self):
        roots, collider = garments()
        shirt, jacket = roots
        outfit.choose(jacket, shirt, 'SIMULATE')
        for index, root in enumerate(roots):
            garment = store.load(root)
            sizes.from_percent(garment, {'Large': 105+5*index})
            # Keep different current sizes without changing their authored fit.
            if index:
                sizes.switch(garment, 'Large')
            piece = garment.pieces[0]
            pins.add(garment, piece.id, (0, 0), radius=.015)
            elastic.set_edges(garment, [piece.outline[0].id], 98, .03)
            elastic.set_pieces(garment, [piece.id], pressure=1+index)
            elastic.set_pieces(garment, [p.id for p in garment.pieces], layer=500-index*1000)
            store.save(root, garment)
        run = self.start()
        self.assertEqual(len(run.members), 2)
        self.assertEqual(len(run.combined.pins), 2)
        self.assertEqual(len(run.combined.holds), 2)
        self.assertTrue(run.combined.elastics)
        self.assertEqual(set(run.combined.pressures), {0, 1, 2})
        self.assertNotEqual(run.combined.fabrics[0].density, run.combined.fabrics[-1].density)
        main, other = run, next(m for m in run.members if m is not run)
        for member in run.members:
            obj = bpy.data.objects[member.shape]
            np.testing.assert_allclose(member.drag.positions, shape_object.read(obj).positions, atol=1e-7)
            np.testing.assert_array_equal(member.fit_display.positions, member.drag.positions)
            self.assertEqual(member.sewing.object, obj.name)
        with patch.object(run.runner, 'grab') as grab:
            main.drag.runner.grab(np.array([0]), np.zeros((1, 3)))
            np.testing.assert_array_equal(grab.call_args.args[0], [main.region.start])
        garment = store.load(jacket)
        pin = next(p for piece in garment.pieces for p in piece.pins)
        pins.set(garment, [pin.id], target=(0, 0, 1.1))
        with patch.object(run.runner, 'set_pins', wraps=run.runner.set_pins) as update:
            pin_tools.save(bpy.context, garment, pin.id)
        requested = update.call_args.args[0]
        self.assertEqual(len(requested), 2)
        self.assertEqual(len({p.id for p in requested}), 2)
        pin_tools.selected = other.root, other.data.pins[0].id
        self.assertIs(pin_tools.selected_member(), other)
        bpy.ops.designblender.pin_hold(hold='body')
        self.assertTrue(other.data.pins[0].body)
        settings = bpy.context.scene.designblender_fit_map
        settings.mode = 'STRETCH'
        face = other.data.triangles[0]
        point = other.drag.positions[face].mean(0)
        with patch.object(cloth_drag, 'hit', side_effect=lambda context, event, obj:
                          (None, point, 0) if obj.name == other.shape else None):
            found = fit_map.at_pointer(bpy.context, 0, 0, main.fit_display)
        self.assertIs(found[0], other.fit_display)
        self.assertTrue(np.isfinite(found[1]))
        run._finish(bpy.context, 'Stopped')
        for root in roots:
            self.assertIsNotNone(drape_record.read(shape_object.find(root).data))
            self.assertEqual(store.load(root).current_size, 'Large' if root == jacket else 'Base')
        self.assertEqual(next(p for piece in store.load(jacket).pieces for p in piece.pins).target, (0, 0, 1.1))

    def test_colorways_keep_every_running_member_and_obstacle_current(self):
        for mode in ('STILL', 'SIMULATE'):
            with self.subTest(mode=mode):
                roots, _ = garments()
                shirt, jacket = roots
                outfit.choose(jacket, shirt, mode)
                run = self.start()
                runner = run.runner
                for root in roots:
                    garment = store.load(root)
                    look = colorways.add(garment, 'Blue')
                    colorways.switch(garment, look.id)
                    garment.fabrics[0].color = (.01, .1, .4)
                    store.save(root, garment)
                    self.assertIs(run.runner, runner)
                    self.assertIsNone(run._changed(bpy.context))
                # A look-only text replacement must also preserve live pin edits.
                garment = store.load(jacket)
                garment.fabrics[0].color = (.02, .2, .5)
                jacket[store.PROPERTY] = document.dumps(garment)
                run.pins_changed = True
                self.assertIsNone(run._changed(bpy.context))
                run._finish(bpy.context, 'Stopped')
                self.assertEqual(store.load(jacket).fabrics[0].color, (.02, .2, .5))
                self.assertEqual(store.load(shirt).fabrics[0].color, (.01, .1, .4))
                # A physical edit must still stop the next run.
                run = self.start()
                garment = store.load(shirt)
                garment.fabrics[0].density *= 2
                store.save(shirt, garment)
                self.assertEqual(run._changed(bpy.context), 'garment')
                run._finish(bpy.context, 'Stopped')
                for root in store.roots(bpy.context.scene):
                    bpy.data.objects.remove(root, do_unlink=True)

    def test_each_moving_garment_supplies_its_hardware_footprint_after_resize_and_for_animation(self):
        roots, _ = garments()
        outfit.choose(roots[-1], roots[0], 'SIMULATE')
        for root in roots:
            root.scale = (1.01,)*3
        def footprints(root, garment):
            return {root.name: np.array([[.01, .02]])}
        original = solver.cloth_input
        def cloth_input(garment, *args, **kwargs):
            self.assertIn(garment.name, kwargs['hardware_footprints'])
            data, warnings = original(garment, *args, **kwargs)
            data.point_masses = [.001]*len(data.positions)
            return data, warnings
        with patch.object(hardware_mesh, 'footprints', side_effect=footprints) as read, patch.object(solver, 'cloth_input', side_effect=cloth_input):
            run = self.start()
            self.assertEqual(read.call_count, 4)
            self.assertEqual(set(run.combined.point_masses), {.001})
            run._finish(bpy.context, 'Stopped')
            for root in roots:
                garment = store.load(root)
                garment.attachments.clear()
                store.save(root, garment)
            scene = bpy.context.scene
            scene.designblender_simulation.start_frame = scene.designblender_simulation.end_frame = 1
            read.reset_mock()
            job = animation.Job(bpy.context)
            try:
                self.assertEqual(read.call_count, 2)
                self.assertTrue(all(set(m.data.point_masses) == {.001} for m in job.members))
                with patch.object(animation, '_job', job):
                    for root in roots:
                        garment = store.load(root)
                        colorways.switch(garment, colorways.add(garment, 'Ivory').id)
                        store.save(root, garment)
                        self.assertFalse(job.changed(bpy.context))
            finally:
                job.close('Stopped', keep=False)

    def test_moved_or_deleted_participant_stops_before_publishing_into_it(self):
        roots, _ = garments()
        shirt, jacket = roots
        outfit.choose(jacket, shirt, 'SIMULATE')
        run = self.start()
        shirt.location.x += .01
        bpy.context.view_layer.update()
        self.assertEqual(run._changed(bpy.context), 'garment')
        bpy.data.objects.remove(shirt, do_unlink=True)
        self.assertEqual(run._changed(bpy.context), 'garment')
        run._finish(bpy.context, 'Stopped')

    def test_fit_resizes_both_patterns_and_keeps_the_kept_garment(self):
        roots, _ = garments(3)
        shirt, jacket, coat = roots
        outfit.choose(coat, jacket, 'SIMULATE')
        before = [store.load(root) for root in roots]
        kept = animation_cache.stamp(shape_object.find(shirt)), shirt[store.PROPERTY]
        run = self.start()
        run.runner.set_fit(1.01)
        wait(lambda: run.runner.rest_scale >= 1.01 or run.runner.state == 'failed')
        self.assertNotEqual(run.runner.state, 'failed', run.runner.error)
        positions = run.runner.take_positions()
        self.assertEqual(run.runner.shown_scale, 1.01)
        for member in run.members:
            drape_run.show(member, positions[member.region], run.runner)
        run._finish(bpy.context, 'Stopped')
        self.assertEqual(kept, (animation_cache.stamp(shape_object.find(shirt)), shirt[store.PROPERTY]))
        for index, root in enumerate(roots[1:], 1):
            after = store.load(root)
            for a, b in zip(before[index].pieces, after.pieces):
                np.testing.assert_allclose(np.array(list(b.points.values())), np.array(list(a.points.values()))*1.01, atol=1e-8)

    def test_checks_name_both_garments_and_ignore_leaves_them_out(self):
        roots, _ = garments(start='crossing')
        shirt, jacket = roots
        garment = store.load(jacket)
        mesh, positions, _ = shape_object.starting_shape(jacket, garment)
        finding = outfit.crossings(bpy.context.scene, jacket, mesh, positions)
        self.assertGreater(finding.count, 0)
        self.assertIn('Jacket crosses Shirt', finding.message)
        self.assertLess(finding.vertices.max(), len(positions))
        outfit.choose(jacket, shirt, 'IGNORE')
        self.assertEqual(outfit.crossings(bpy.context.scene, jacket, mesh, positions).count, 0)

    def test_only_simulated_garments_move_or_hide_their_surface_parts(self):
        from animation_samples import garment, points
        rows = [garment() for _ in range(3)]
        for root, obj in rows:
            surface_parts.refresh(root)
        before = {obj.name: (points(obj), obj.hide_viewport, obj.hide_render)
                  for root, _ in rows for obj in root.children if obj.type == 'MESH'}
        operator = SimpleNamespace(members=[SimpleNamespace(root=root.name) for root, _ in rows[:2]])
        with patch.object(simulate, '_operator', operator), patch.object(simulate, '_runner', object()):
            for root, obj in rows[:2]:
                shape_object.move(obj, shape_object.read(obj).positions+(0, 0, .025))
            surface_parts._tick()
            for root, source in rows:
                for kind in surface_parts.kinds():
                    objects = kind.instances(root) if hasattr(kind, 'instances') else [kind.find(root)]
                    for obj in objects:
                        if obj is None:
                            continue
                        if root == rows[-1][0]:
                            old, hidden, render_hidden = before[obj.name]
                            np.testing.assert_array_equal(points(obj), old)
                            self.assertEqual((obj.hide_viewport, obj.hide_render), (hidden, render_hidden))
                        elif getattr(kind, 'LIVE', False):
                            np.testing.assert_allclose(points(obj), before[obj.name][0]+(0, 0, .025), atol=1e-6)
                        else:
                            self.assertTrue(obj.hide_viewport)
        surface_parts._tick()

    def test_single_garment_solver_positions_remain_bitwise_identical(self):
        root = garments(1)[0][0]
        garment = store.load(root)
        mesh, positions, _ = shape_object.starting_shape(root, garment)
        data = solver.cloth_input(garment, mesh, positions, shape_object.world_matrix(root))[0]
        combined, _ = cloth_scene.combine([(root.name, data, False)])
        self.assertIs(combined, data)
        a, b = solver.backend().start(data, gravity=0), solver.backend().start(combined, gravity=0)
        try:
            for _ in range(120):
                a.step(1/120)
                b.step(1/120)
                np.testing.assert_array_equal(a.positions(), b.positions())
        finally:
            a.close()
            b.close()

    def test_animation_two_garments_keep_separate_local_caches_and_own_transforms(self):
        roots, _ = garments()
        shirt, jacket = roots
        outfit.choose(jacket, shirt, 'SIMULATE')
        scene = bpy.context.scene
        scene.designblender_simulation.start_frame, scene.designblender_simulation.end_frame = 1, 3
        for index, root in enumerate(roots):
            garment = store.load(root)
            garment.attachments.clear()
            for piece in garment.pieces:
                piece.state = 'frozen'
            store.save(root, garment)
            root.keyframe_insert('location', frame=1)
            root.location.z += .002*(index+1)
            root.keyframe_insert('location', frame=3)
        scene.frame_set(1)
        before = [shape_object.read(shape_object.find(root)).positions for root in roots]
        job = animation.Job(bpy.context)
        self.addCleanup(lambda: job.close('Cleanup', keep=False) if job.runner.alive() else None)
        message = None
        def complete():
            nonlocal message
            message = job.tick(bpy.context)
            return message is not None
        wait(complete)
        self.assertEqual(message, 'Animation complete')
        job.close(message)
        records = [animation_cache.record(shape_object.find(root)) for root in roots]
        self.assertNotEqual(records[0]['path'], records[1]['path'])
        for index, root in enumerate(roots):
            obj = shape_object.find(root)
            self.assertEqual(records[index]['end'], 3)
            np.testing.assert_allclose(animation_cache.positions(obj, 3), before[index]+(0, 0, .002*(index+1)), atol=1e-6)
            self.assertTrue(all(r['inside'] == r['crossings'] == 0 for r in records[index]['diagnostics']))
        expected = [(root.name, animation_cache.positions(shape_object.find(root), 3)) for root in roots]
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder)/'animated-outfit.blend')
            bpy.ops.wm.save_as_mainfile(filepath=path)
            bpy.ops.wm.open_mainfile(filepath=path)
            for name, positions in expected:
                obj = shape_object.find(bpy.data.objects[name])
                self.assertTrue(animation_cache.enabled(obj))
                np.testing.assert_allclose(animation_cache.positions(obj, 3), positions, atol=1e-6)

    def test_animation_keep_still_requires_full_current_playback_before_changes(self):
        roots, _ = garments()
        shirt, jacket = roots
        obj = shape_object.find(shirt)
        settings = bpy.context.scene.designblender_simulation
        settings.start_frame, settings.end_frame = 1, 2
        for playback in (False, True):
            if playback:
                cache = animation_cache.writer(len(obj.data.vertices))
                local = np.empty(len(obj.data.vertices)*3, np.float32)
                obj.data.vertices.foreach_get('co', local)
                cache.append(local.reshape(-1, 3))
                animation_cache.attach(shirt, obj, cache, 1, [])
                cache.close()
            before = animation_cache.stamp(obj), shirt[store.PROPERTY], bpy.context.scene.frame_current
            with self.assertRaisesRegex(ValueError, 'Shirt: Choose Simulate Too or animate it first'):
                animation.Job(bpy.context)
            self.assertEqual(before, (animation_cache.stamp(obj), shirt[store.PROPERTY], bpy.context.scene.frame_current))

    def test_animation_recovers_two_active_garments_and_follows_the_moving_body(self):
        roots, _ = garments(start='crossing')
        outfit.choose(roots[1], roots[0], 'SIMULATE')
        scene = bpy.context.scene
        settings = scene.designblender_simulation
        settings.start_frame, settings.end_frame = 1, 3
        target = scene.designblender.body
        target.keyframe_insert('location', frame=1)
        target.location.x += .006
        target.keyframe_insert('location', frame=3)
        job = animation.Job(bpy.context)
        try:
            message = None
            def complete():
                nonlocal message
                message = job.tick(bpy.context)
                return message is not None
            wait(complete)
            self.assertEqual(message, 'Animation complete')
        finally:
            job.close('Stopped')
        for frame in range(1, 4):
            scene.frame_set(frame)
            points, faces, offset = [], [], 0
            for root in roots:
                obj = shape_object.find(root)
                shape = shape_object.read(obj)
                positions = animation_cache.positions(obj, frame)
                points.append(positions)
                faces.append(shape.triangles+offset)
                offset += len(positions)
            from designblender.blender import body
            clean(self, np.concatenate(points), np.concatenate(faces), [body.read(bpy.context, target)])


class OutfitRecoveryTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)

    def test_independent_crossed_tubes_recover_in_order_on_upright_tilted_and_four_legged_bodies(self):
        for kind in ('upright', 'tilted', 'four-legged'):
            for still in (False, True):
                with self.subTest(body=kind, keep_still=still):
                    for root in store.roots(bpy.context.scene):
                        bpy.data.objects.remove(root, do_unlink=True)
                    roots, collider = garments(start='crossing', body=four_legged_body() if kind == 'four-legged' else None,
                                               turn=rotation(55) if kind == 'tilted' else None)
                    entries = []
                    for index, root in enumerate(roots):
                        if still and index == 0:
                            data = drape_run.obstacle(root).data
                        else:
                            garment = store.load(root)
                            mesh, positions, _ = shape_object.starting_shape(root, garment)
                            data = solver.cloth_input(garment, mesh, positions, shape_object.world_matrix(root))[0]
                            data.holds.clear()
                        entries.append((root.name, data, still and index == 0))
                    data, regions = cloth_scene.combine(entries)
                    sim = solver.backend().start(data, [collider], gravity=0)
                    try:
                        for step in range(121):
                            if step % 30 == 0:
                                clean(self, sim.positions(), data.triangles, [collider])
                            sim.step(1/120)
                        positions = sim.positions()
                        if still:
                            np.testing.assert_array_equal(positions[regions[0]], data.positions[regions[0]])
                        lower = data.triangles[np.all(data.triangles < regions[0].stop, axis=1)]
                        tree = BVHTree.FromPolygons(positions.tolist(), lower.tolist(), all_triangles=True)
                        upper = positions[regions[1]]
                        closest = [tree.find_nearest(p) for p in upper]
                        face = np.array([c[2] for c in closest])
                        a, b, c = (positions[lower[face, k]] for k in range(3))
                        feet, features = measure.tri_closest_features(upper, a, b, c)
                        face_n, edge_n, vertex_n, edges, edge_b, vertex_b, _ = checks._body_normals(positions, lower)
                        normal = face_n[face].copy()
                        vertex, edge = features < 3, (features >= 3) & (features < 6)
                        normal[vertex] = vertex_n[lower[face[vertex], features[vertex]]]
                        normal[edge] = edge_n[edges[face[edge], features[edge]-3]]
                        over = np.ones(len(upper), bool)
                        over[vertex] = ~vertex_b[lower[face[vertex], features[vertex]]]
                        over[edge] = ~edge_b[edges[face[edge], features[edge]-3]]
                        body_tree = BVHTree.FromPolygons(collider.positions.tolist(), collider.triangles.tolist(), all_triangles=True)
                        away = feet - np.array([body_tree.find_nearest(p)[0] for p in feet])
                        normal[np.einsum('ij,ij->i', normal, away) < 0] *= -1
                        separation = np.einsum('ij,ij->i', upper-feet, normal)
                        self.assertTrue(over.any())
                        self.assertGreater(separation[over].min(), -1e-5)
                    finally:
                        sim.close()
