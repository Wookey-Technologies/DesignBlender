# SPDX-License-Identifier: Apache-2.0
from contextlib import chdir
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import bpy
from mathutils import Vector
import numpy as np

import designblender
from designblender import api
from designblender.blender import (
    animation_cache, api_render, body, check_tools, drape_record, fabric_look, shape_object, simulate, starter_build,
    state, store,
)
from designblender.core import document, editing, mirroring
from designblender.export import point_cache, sansar_v3_check
from sansar_file import Cloth
from test_check_tools import _make_cylinder_object, _make_draped_tube
from test_start_checks import crossing_garment


class AuthoringTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def result(self, reply):
        json.dumps(reply, allow_nan=False)
        self.assertTrue(reply["ok"], reply["problems"])
        return reply["result"]

    def problem(self, reply, code):
        json.dumps(reply, allow_nan=False)
        self.assertFalse(reply["ok"])
        row = reply["problems"][0]
        self.assertEqual(row["code"], code, reply)
        self.assertEqual(set(row["where"]), {"pieces", "seams", "edges"})
        self.assertTrue(row["fix"])
        self.assertFalse(reply["artifacts"])

    def test_first_edit_of_an_older_garment_changes_only_warp_bend(self):
        garment = document.new_garment("Trousers")
        self.result(api.set_garment_json(document.dumps(garment)))
        root = state.root(bpy.context)
        old = json.loads(root[store.PROPERTY])
        old["schema_version"] = 22
        fabric = old["garment"]["fabrics"][0]
        del fabric["buckling"], fabric["legacy_bend"]
        fabric.update(bend_warp=12e-6, bend_weft=9e-6)
        root[store.PROPERTY] = json.dumps(old)
        current = self.result(api.get_garment_json())["document"]
        self.assertEqual(current["schema_version"], document.SCHEMA_VERSION)
        self.assertEqual(json.loads(root[store.PROPERTY]), old)
        current["garment"]["fabrics"][0]["bend_warp"] = 33e-6
        self.result(api.set_garment_json(current))
        edited = store.load(root).fabrics[0]
        self.assertEqual((edited.bend_warp, edited.bend_weft), (33e-6, (12e-6 + 9e-6) / 2))
        self.assertIsNone(edited.legacy_bend)

    def example(self, name):
        guide = Path(__file__).resolve().parents[2] / "docs/guide/agents.md"
        source = guide.read_text().split("```python\n", 1)[1].split("```", 1)[0]
        namespace = {"__name__": "example"}
        with patch.object(sys, 'path', sys.path.copy()):
            exec(compile(source, str(guide), 'exec'), namespace)
        run, fit = namespace[name](self.folder)
        self.assertTrue(run["settled"])
        self.assertEqual(run["state"], "settled")
        self.assertGreater(run["steps"], 0)
        root = state.root(bpy.context)
        obj = shape_object.find(root)
        self.assertTrue(drape_record.read(obj.data)["settled"])
        self.assertEqual(len(fit["pieces"]), len(store.load(root).pieces))
        for piece in fit["pieces"]:
            self.assertLessEqual(piece["clearance_min_mm"], piece["clearance_p05_mm"])
            self.assertIsInstance(piece["stretch_p95_percent"], float)
        self.assertGreaterEqual(fit["widest_seam_gap_mm"], 0)
        for view in ("front", "side", "back", "three_quarter", "pattern"):
            self.assertTrue((self.folder / (view + ".png")).read_bytes().startswith(b"\x89PNG"))
        self.assertEqual(len(bpy.data.scenes), 1)
        data = (self.folder / "cloth.glb").read_bytes()
        ext = sansar_v3_check.check(data)["extensions"]["SANSAR_cloth"]
        self.assertEqual(ext["schemaVersion"], 3)
        self.assertGreater(ext["particleCount"], 0)
        return fit

    def test_guide_shirt(self):
        fit = self.example("shirt")
        self.assertTrue(fit["girths"][0]["complete"])
        self.assertEqual(bpy.context.scene.designblender.body.name, "Female")

    def test_guide_tail_and_export_guards(self):
        fit = self.example("tail")
        self.assertTrue(fit["girths"][0]["complete"])
        self.assertIsNotNone(fit["girths"][0]["ease_m"])
        path = self.folder / "cloth.glb"
        saved = path.read_bytes()
        points = Cloth(saved).positions
        # The tail stays behind the animal when its front turns from +X to +Y.
        self.assertLess(points[:, 1].max(), -.5)
        self.assertLess(np.abs(points[:, 0]).max(), .1)
        row = self.result(api.check())["findings"][0]
        for change in (dict(skipped=True), dict(count=1)):
            with patch.object(check_tools, "collect", return_value=[dict(row, **change)]):
                self.problem(api.export_sansar(path, "-Y"), row["kind"])
        target = bpy.context.scene.designblender.body
        target.location.z += .1
        self.problem(api.export_sansar(path, "-Y"), "stale_drape")
        target.location.z = 0
        obj = shape_object.find(state.root(bpy.context))
        original = obj.data.vertices[0].co.copy()
        obj.data.vertices[0].co.z += .01
        self.problem(api.export_sansar(path, "-Y"), "stale_drape")
        obj.data.vertices[0].co = original
        self.result(api.edit([dict(op="set_fabric", preset="Linen")]))
        self.problem(api.export_sansar(path, "-Y"), "stale_drape")
        self.assertEqual(path.read_bytes(), saved)

    def test_presets_set_the_finish_as_the_fabric_library_does(self):
        def finish():
            root = state.root(bpy.context)
            mat = fabric_look.material(root, store.load(root).default_fabric)
            return [round(value, 3) for value in (fabric_look.roughness(mat), fabric_look.metallic(mat))]
        self.result(api.new_garment("scarf", fabric="Silk Satin", placement="cursor"))
        self.assertEqual(finish(), [.3, .5])
        self.problem(api.edit([dict(op="set_fabric", preset="Fleece"), dict(op="move_point", point="?", position=[0, 0])]),
                     "edit_error")
        self.assertEqual(finish(), [.3, .5])
        self.result(api.edit([dict(op="set_fabric", preset="Fleece")]))
        self.assertEqual(finish(), [1, 0])
        root = state.root(bpy.context)
        for replace in (lambda: self.result(api.edit([dict(op="set_fabric", preset="Fleece")])),
                        lambda: bpy.ops.designblender.apply_fabric_preset(preset="Fleece")):
            fabric_look.set_roughness(fabric_look.material(root, store.load(root).default_fabric), .4)
            replace()
            self.assertEqual(finish(), [1, 0])

    def test_unit_scale_keeps_a_settled_drape_and_resize_keeps_its_folds(self):
        root, obj, _ = _make_draped_tube()
        root.location = (1, 2, 3)
        bpy.context.view_layer.update()
        before = shape_object.read(obj)
        text = root[store.PROPERTY]
        key = drape_record.cloth_key(text, before)
        obj.data[drape_record.CLOTH_KEY] = key
        drape_record.restore(obj.data, {"settled": True})
        self.result(api.edit([dict(op="scale_garment", factor=1.)]))
        self.assertEqual(root[store.PROPERTY], text)
        self.assertTrue(drape_record.read(obj.data)["settled"])
        self.assertEqual(obj.data[drape_record.CLOTH_KEY], key)
        np.testing.assert_array_equal(shape_object.read(obj).positions, before.positions)
        self.result(api.edit([dict(op="scale_garment", factor=1.25)]))
        after = shape_object.read(obj)
        origin = np.array(root.location)
        np.testing.assert_allclose(after.positions, origin + (before.positions - origin) * 1.25, atol=2e-7)
        np.testing.assert_allclose(after.rest, before.rest * 1.25, atol=1e-7)

    def test_refusal_preserves_custom_quality(self):
        self.result(api.new_garment("tube", placement="cursor"))
        settings = bpy.context.scene.designblender_simulation
        settings.spacing, settings.substeps, settings.iterations, settings.settle = 77, 131, 10, .4

        def quality():
            return settings.quality, settings.spacing, settings.substeps, settings.iterations, settings.settle

        original = quality()
        for arguments in (dict(max_steps=0), dict(timeout_s=-1), {}):
            self.problem(api.simulate(**arguments), "refused")
            self.assertEqual(quality(), original)

    def test_bad_input_refusal_and_step_limit(self):
        self.problem(api.new_garment("unknown"), "unknown_starter")
        self.assertIsNone(state.root(bpy.context))
        self.assertFalse(api.new_garment("tshirt", placement="guides")["ok"])
        self.assertEqual(self.result(api.new_garment("tube"))["placement_used"], "cursor")
        self.problem(api.simulate(), "refused")
        settings = bpy.context.scene.designblender_simulation
        settings.gravity = settings.stop_when_settled = False
        reply = api.simulate(max_steps=2)
        self.problem(reply, "step_limit")
        self.assertEqual(reply["result"]["steps"], 2)
        self.assertFalse(settings.stop_when_settled)
        self.assertFalse(simulate.running())
        self.problem(api.export_sansar(self.folder / "bad.glb", "+Y"), "unsettled")

    def test_solver_refusal_locates_the_crossing_on_the_submitted_pieces(self):
        _, garment, _, _ = crossing_garment()
        reply = api.simulate("Normal", max_steps=2)
        self.problem(reply, "refused")
        self.assertEqual(set(reply["problems"][0]["where"]["pieces"]), {p.id for p in garment.pieces})
        self.assertFalse(simulate.running())

    def test_timeout_stops_the_worker_and_keeps_the_file(self):
        self.result(api.new_garment("tube"))
        self.result(api.use_body(_make_cylinder_object(radius=.03)))
        path = self.folder / "existing.glb"
        path.write_bytes(b"keep")
        with patch.object(simulate, "time") as clock:
            clock.monotonic.side_effect = [0., 2.]
            reply = api.simulate(timeout_s=1)
        self.problem(reply, "timeout")
        self.assertFalse(simulate.running())
        self.problem(api.export_sansar(path, "-Y"), "unsettled")
        self.assertEqual(path.read_bytes(), b"keep")

    def test_mannequins_keep_their_rigs_and_reject_mixed_sources(self):
        scene = bpy.context.scene
        scene.cursor.location = (1, 2, 3)
        female = self.result(api.use_body("mannequin:female"))
        first = scene.designblender.body
        male = self.result(api.use_body(mannequin="male"))
        second = scene.designblender.body
        self.assertEqual((female["name"], male["name"]), ("Female", "Male"))
        self.assertNotEqual(female["mesh_sha256"], male["mesh_sha256"])
        for obj in (first, second):
            self.assertEqual(obj.parent.type, "ARMATURE")
            self.assertIn(obj.parent.name, scene.objects)
            self.assertEqual(obj.parent.location, scene.cursor.location)
        before = set(scene.objects)
        for reply in (api.use_body(), api.use_body("mannequin:missing"), api.use_body("mannequin:male", "Skin"),
                      api.use_body("Female", mannequin="male"), api.use_body("mannequin:male", mannequin="female")):
            self.problem(reply, "use_body_error")
        with patch.object(body, "read", side_effect=body.BodyError("Cannot read body")):
            self.problem(api.use_body("mannequin:female"), "use_body_error")
        self.assertEqual(set(scene.objects), before)
        self.assertEqual(scene.designblender.body, second)

    def test_mannequin_prefix_allows_scene_names_and_relative_files(self):
        target = _make_cylinder_object()
        target.name = "mannequin:Animal"
        expected = self.result(api.use_body(target))
        self.assertEqual(self.result(api.use_body(target.name)), expected)
        if os.name != "nt":  # Windows file names cannot contain a colon.
            path = self.folder / "mannequin:animal.blend"
            bpy.data.libraries.write(str(path), {target})
            with chdir(self.folder):
                loaded = self.result(api.use_body(path.name))
            self.assertEqual(loaded["mesh_sha256"], expected["mesh_sha256"])
            self.assertNotEqual(bpy.context.scene.designblender.body, target)

    def test_failed_body_read_removes_imported_dependencies(self):
        mesh = _make_cylinder_object()
        self.result(api.use_body(mesh))
        parent = bpy.data.objects.new("Stand", None)
        bpy.context.collection.objects.link(parent)
        mesh.parent = parent
        path = self.folder / "body.blend"
        bpy.data.libraries.write(str(path), {mesh, parent})
        before = set(bpy.data.objects)
        with patch.object(body, "read", side_effect=body.BodyError("Cannot read body")) as read:
            self.problem(api.use_body(path), "use_body_error")
            read.assert_called_once()
        self.assertEqual(set(bpy.data.objects), before)
        self.assertEqual(bpy.context.scene.designblender.body, mesh)

    def test_body_file_and_repairs_even_after_a_cached_read(self):
        target = _make_cylinder_object(cap_ends=False)
        path = self.folder / "limb.blend"
        bpy.data.libraries.write(str(path), {target})
        result = self.result(api.use_body(path))
        self.assertFalse(result["closed"])
        self.assertTrue(result["collision_closed"])
        self.assertTrue(result["repairs"])
        self.assertEqual(result, self.result(api.use_body(result["name"])))

    def test_named_obj_uses_the_source_name_before_blender_renames_it(self):
        bpy.ops.mesh.primitive_cube_add()
        existing = bpy.context.object
        path = self.folder / "pair.obj"
        path.write_text("o Cube\nv 0 0 0\nv 0 1 0\nv 1 0 0\nv 0 0 1\n"
                        "f 1 2 3\nf 1 4 2\nf 2 4 3\nf 1 3 4\n"
                        "o Cube.001\nv 4 0 0\nv 4 1 0\nv 5 0 0\nv 4 0 1\n"
                        "f 5 6 7\nf 5 8 6\nf 6 8 7\nf 5 7 8\n")
        bounds = self.result(api.use_body(path, "Cube.001"))["bounds_m"]
        np.testing.assert_allclose(np.array(bounds)[:, 0], [4, 5])
        self.assertEqual(existing.name, "Cube")
        self.assertEqual(len(bpy.context.scene.objects), 2)

    def test_single_mesh_blend_keeps_the_parent_world_transform(self):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(1, 0, 0))
        obj = bpy.context.object
        parent = bpy.data.objects.new("Stand", None)
        bpy.context.collection.objects.link(parent)
        parent.location = (2, 3, 4)
        parent.rotation_euler.z = np.pi / 2
        parent.scale = (1, 1, 3)
        obj.parent = parent
        expected = self.result(api.use_body(obj))["bounds_m"]
        path = self.folder / "body.blend"
        bpy.data.libraries.write(str(path), {parent, obj})
        for name in (None, "Cube"):
            bounds = self.result(api.use_body(path, name))["bounds_m"]
            np.testing.assert_allclose(bounds, expected, atol=1e-6)

    def test_evaluated_body_selection_survives_reload(self):
        bpy.ops.mesh.primitive_cube_add()
        obj = bpy.context.object
        evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        self.result(api.use_body(evaluated))
        self.assertEqual(bpy.context.scene.designblender.body, obj)
        path = str(self.folder / "chosen.blend")
        bpy.ops.wm.save_as_mainfile(filepath=path)
        bpy.ops.wm.open_mainfile(filepath=path, load_ui=False)
        self.assertEqual(bpy.context.scene.designblender.body, bpy.context.scene.objects["Cube"])

    def test_vector_edit_and_unsupported_value_are_safe_for_a_whole_batch(self):
        garment = document.new_garment("Patch")
        front = editing.add_rectangle(garment, "Front", (0, 0), (.1, .15))
        editing.add_rectangle(garment, "Back", (.2, 0), (.3, .15))
        before = self.result(api.set_garment_json(document.dumps(garment)))
        ops = [dict(op="delete_pieces", pieces=["Back"]),
               dict(op="place_piece", piece="Front", location=[0, 0, 0]),
               dict(op="move_point", point=front.outline[0].start, position=object())]
        self.problem(api.edit(ops), "edit_error")
        self.assertEqual(self.result(api.get_garment_json()), before)
        self.assertIsNone(shape_object.find(state.root(bpy.context)))
        ops[-1]["position"] = Vector((-.06, -.086))
        result = self.result(api.edit(ops))
        self.assertEqual(result["changes"][-1]["position"], list(ops[-1]["position"]))
        self.assertEqual(len(result["pieces"]), 1)
        self.assertEqual(result["document"], self.result(api.get_garment_json())["document"])

    def test_placing_at_the_saved_location_still_resets_the_chosen_panel(self):
        root, obj, _ = _make_draped_tube()
        before = shape_object.read(obj)
        panel = store.load(root).pieces[0]
        self.result(api.edit([dict(op="place_piece", piece=panel.id, location=panel.placement.location)]))
        after = shape_object.read(obj)
        own = after.vertex_piece == after.pieces.index(panel.id)
        np.testing.assert_allclose(after.positions[own, 2], 0, atol=1e-7)
        np.testing.assert_array_equal(after.positions[~own], before.positions[~own])

    def test_crossed_unplaced_panel_rolls_back_deletion(self):
        garment = document.new_garment("Draft")
        panel = editing.add_rectangle(garment, "Front", (0, 0), (.2, .2))
        editing.add_rectangle(garment, "Back", (.3, .3), (.5, .5))
        before = self.result(api.set_garment_json(document.dumps(garment)))
        point = panel.outline[0].start
        self.problem(api.edit([dict(op="delete_pieces", pieces=["Back"]),
                               dict(op="move_point", point=point, position=[.15, 0])]), "edit_error")
        self.assertEqual(self.result(api.get_garment_json()), before)
        editing.set_point_position(garment, point, [.15, 0])
        self.problem(api.set_garment_json(document.dumps(garment)), "set_garment_json_error")
        self.assertEqual(self.result(api.get_garment_json()), before)

    def recorded_patch(self):
        bpy.ops.mesh.primitive_cube_add(size=.2)
        self.result(api.use_body(bpy.context.object))
        garment = document.new_garment("Patch")
        panel = editing.add_rectangle(garment, "Front", (0, 0), (.14, .11))
        panel.placement = document.Placement(location=(0, -.12, 0), rotation=(2**-.5, 2**-.5, 0, 0))
        self.result(api.set_garment_json(document.dumps(garment)))
        root = state.root(bpy.context)
        obj = shape_object.find(root)
        local = shape_object.local_positions(obj)
        cache = point_cache.Writer(self.folder / "shift.pc2", len(local))
        try:
            cache.append(local)
            cache.append(local + [.02, .03, 0])
        finally:
            cache.close()
        animation_cache.attach(root, obj, cache, 1, [])
        return root, obj

    def test_checks_measurements_and_views_follow_the_recorded_frame(self):
        self.recorded_patch()
        for frame, clearance in [(1, 20), (2, -10)]:
            bpy.context.scene.frame_set(frame)
            problems = api.check()["problems"]
            self.assertEqual(any(p["code"] == "body_penetration" for p in problems), clearance < 0)
            piece = self.result(api.measure())["pieces"][0]
            self.assertAlmostEqual(piece["clearance_min_mm"], clearance, places=3)
            with patch.object(api_render, "_surface", wraps=api_render._surface) as draw:
                self.result(api.render("front", 128, self.folder))
            # Compare the actual render surfaces in units of the 200 mm cube.
            body, patch_points = [call.args[2] for call in draw.call_args_list]
            gap = body[:, 1].min() - patch_points[:, 1].mean()
            self.assertAlmostEqual(200 * gap / np.ptp(body[:, 1]), clearance, places=3)
            self.assertEqual(bpy.context.scene.frame_current, frame)

    def test_color_only_json_keeps_playback_and_changed_geometry_disables_it(self):
        root, obj = self.recorded_patch()
        before = animation_cache.positions(obj, 2)
        garment = store.load(root)
        garment.fabrics[0].color = (.7, .5, .4)
        self.result(api.set_garment_json(document.dumps(garment)))
        self.assertEqual(store.load(root).fabrics[0].color, garment.fabrics[0].color)
        self.assertTrue(animation_cache.enabled(obj))
        np.testing.assert_array_equal(animation_cache.positions(obj, 2), before)
        garment.particle_distance *= 1.5
        self.result(api.set_garment_json(document.dumps(garment)))
        self.assertFalse(animation_cache.enabled(obj))

    def test_tape_does_not_measure_both_sides_of_a_repaired_sheet(self):
        bpy.ops.mesh.primitive_plane_add(size=.09, rotation=(np.pi / 2, 0, 0), location=(0, 0, .45))
        self.assertFalse(self.result(api.use_body(bpy.context.object))["closed"])
        _make_draped_tube()
        section = dict(point=[0, 0, .45], normal=[0, 0, 1])
        girth = self.result(api.measure([section]))["girths"][0]
        self.assertFalse(girth["complete"])
        self.assertIsNone(girth["ease_m"])
        self.assertIn("message", girth)

    def test_wide_skirt_fits_in_each_view_with_front_on_positive_x(self):
        bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=.1, depth=.17, location=(0, 0, .1))
        self.result(api.use_body(bpy.context.object))
        wrap = dict(mode="around_body", start=[.1, 0, .17], end=[.1, 0, .025])
        self.result(api.new_garment("skirt", placement=wrap))
        views = {}

        def capture(scene, *args):
            camera = scene.camera
            points = np.array([v.co[:] for obj in scene.objects if obj.type == "MESH" for v in obj.data.vertices])
            local = (points - np.array(camera.location)) @ np.array(camera.rotation_euler.to_matrix())
            views[Path(scene.render.filepath).stem] = (camera.location.normalized()[:],
                                                       np.abs(local[:, :2]).max() / camera.data.ortho_scale)

        bpy.app.handlers.render_pre.append(capture)
        try:
            self.result(api.render(["front", "side", "three_quarter"], 128, self.folder, facing="+X"))
        finally:
            bpy.app.handlers.render_pre.remove(capture)
        np.testing.assert_allclose(views["front"][0], [1, 0, 0])
        np.testing.assert_allclose(views["side"][0], [0, 1, 0])
        self.assertEqual(len(views), 3)
        for name, (_, extent) in views.items():
            self.assertLess(extent, .5, name)

    def test_document_edits_and_mirror_sewing(self):
        garment = document.new_garment("Vest")
        front = editing.add_rectangle(garment, "Left Front", (0, 0), (.1, .2))
        back = editing.add_rectangle(garment, "Left Back", (.2, 0), (.3, .2))
        mirroring.mirror_copy(garment, [front.id, back.id])
        start = self.result(api.set_garment_json(document.dumps(garment)))
        self.assertEqual(self.result(api.get_garment_json()), start)
        edge = dict(piece="Left Front", edge="Outline 2")
        ops = [dict(op="move_point", point=front.outline[0].start, position=[-.06, -.1]),
               dict(op="set_edge_length", edge=edge, length=.21),
               dict(op="sew", a=edge, b=back.outline[3].id),
               dict(op="place_piece", piece=front.id, location=[.3, 0, .2]),
               dict(op="scale_garment", factor=1.05)]
        updated = self.result(api.edit(ops))
        self.assertEqual(len(updated["changes"]), len(ops))
        self.assertEqual(len(updated["changes"][2]["seams"]), 2)
        self.assertEqual(len(updated["seams"]), 2)
        self.assertIn(front.id, shape_object.piece_ids(state.root(bpy.context)))
        self.assertFalse(api.edit([dict(op="delete_pieces", pieces=[back.id]), dict(op="bad")])["ok"])
        self.assertEqual(self.result(api.get_garment_json())["document"], updated["document"])
        deleted = self.result(api.edit([dict(op="delete_pieces", pieces=[back.id])]))
        self.assertEqual(len(deleted["pieces"]), 3)
        self.result(api.set_garment_json(updated["document"]))

    def test_shared_starter_checks_and_simulation(self):
        self.assertIn("Linen", self.result(api.catalog())["fabrics"])
        context = bpy.context
        with patch.object(starter_build, "build", wraps=starter_build.build) as build:
            data = self.result(api.new_garment("tube", placement="cursor"))
            self.assertEqual(bpy.ops.designblender.add_starter(kind="tube", manual_placement=True), {"FINISHED"})
            self.assertEqual(build.call_count, 2)
            self.assertEqual(self.result(api.get_garment_json())["document"], data["document"])
        with patch.object(check_tools, "collect", wraps=check_tools.collect) as collect:
            self.assertEqual(bpy.ops.designblender.check_garment(), {"FINISHED"})
            rows = api.check()["result"]["findings"]
            self.assertEqual(collect.call_count, 2)
            self.assertEqual([(r["kind"], r["count"]) for r in rows],
                             [(f.kind, f.count) for f in check_tools._findings])
        context.scene.designblender_simulation.gravity = False
        with patch.object(simulate.Run, "advance", autospec=True, side_effect=simulate.Run.advance) as advance:
            self.problem(api.simulate(max_steps=1), "step_limit")
            run = simulate.Run()
            run._start(context)
            self.addCleanup(simulate._stop)
            run.runner.stop()
            event = SimpleNamespace(type="TIMER", value="NOTHING")
            self.assertEqual(simulate.DESIGNBLENDER_OT_simulate.modal(run, context, event), {"FINISHED"})
            self.assertEqual(advance.call_count, 2)
            advance.assert_called_with(run, context, timer=True)
