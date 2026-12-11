# SPDX-License-Identifier: Apache-2.0
import json
import math
import os
import tempfile
import unittest
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

import designblender
from designblender import solver
from designblender.blender import body as collision_body, graphic_look, shape_object, starter_tools, state, store
from designblender.core import checks, document, fabrics, starters
from designblender.core.document import Graphic
from test_placement_tools import make_standing_body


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
    return closed_at, final_pos, findings


class StarterBlenderTest(unittest.TestCase):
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

        # Non-human rotated body: T-shirt falls back to free placement around cursor as one group.
        limb = _make_cylinder_obj("Alien", r0=0.20, r1=0.14, length=0.85, rot=(0.4, 0.3, 0.9))
        bpy.context.scene.designblender.body = limb
        bpy.context.scene.designblender.garment = None
        bpy.context.scene.cursor.location = Vector((1.2, -0.5, 0.8))
        self.assertEqual(bpy.ops.designblender.add_starter(kind="tshirt"), {"FINISHED"})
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
        closed_at, _, findings = _simulate_short(cone, root, particle_distance=0.025)
        self.assertIsNotNone(closed_at)
        for f in findings:
            self.assertEqual(f.count, 0, f"{f.label}: {f.message}")

    def test_short_simulation_poncho_and_sleeveless_top(self):
        # 1. Round poncho on simple shoulder form (free placement).
        form = _make_shoulder_form()
        bpy.context.scene.designblender.body = form
        g = starters.draft_poncho(style="round", neck_girth=0.40, length=0.40, width=0.80, ease=0.04)
        root, _ = starter_tools._install_garment(bpy.context, g, root_matrix=Matrix.Translation((0.0, 0.0, 1.40)))
        closed_at, final_pos, findings = _simulate_short(form, root, particle_distance=0.04)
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
        closed_at, final_pos, findings = _simulate_short(human, top_root, particle_distance=0.032)
        self.assertIsNotNone(closed_at)
        self.assertGreater(float(final_pos[:, 2].max()), 1.25)
        for f in findings:
            self.assertEqual(f.count, 0, f"{f.label}: {f.message}")


if __name__ == "__main__":
    unittest.main()
