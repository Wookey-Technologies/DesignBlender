# SPDX-License-Identifier: Apache-2.0
import math
import tempfile
from pathlib import Path
import time
import unittest
from unittest.mock import patch

import bpy
import numpy as np

import designblender
from designblender import solver
from designblender.blender import fabric_panels, pattern_editor, select_tools, shape_object, state, store
from designblender.blender.delaunay import cdt
from designblender.core import document, editing, fabrics, lines, meshing
from designblender.core.document import Placement
from designblender.solver import sansar_clothfit
from samples import add_rectangle, pair_up, two_panels

STEP = 1 / 120


def solid_cube(size, center):
    """A closed axis-aligned cube with triangles facing outward."""
    h = size / 2.0
    cx, cy, cz = center
    corners = np.array([
        (cx - h, cy - h, cz - h),
        (cx + h, cy - h, cz - h),
        (cx + h, cy + h, cz - h),
        (cx - h, cy + h, cz - h),
        (cx - h, cy - h, cz + h),
        (cx + h, cy - h, cz + h),
        (cx + h, cy + h, cz + h),
        (cx - h, cy + h, cz + h),
    ], dtype=float)
    faces = np.array([
        (0, 3, 2), (0, 2, 1),  # bottom (-Z)
        (4, 5, 6), (4, 6, 7),  # top (+Z)
        (0, 1, 5), (0, 5, 4),  # front (-Y)
        (2, 3, 7), (2, 7, 6),  # back (+Y)
        (0, 4, 7), (0, 7, 3),  # left (-X)
        (1, 2, 6), (1, 6, 5),  # right (+X)
    ], dtype=int)
    return solver.Body(corners, faces)


def largest_stretch(mesh, positions):
    pairs = np.concatenate([mesh.triangles[:, [0, 1]], mesh.triangles[:, [1, 2]], mesh.triangles[:, [2, 0]]])
    now = np.linalg.norm(positions[pairs[:, 0]] - positions[pairs[:, 1]], axis=1)
    rest = np.linalg.norm(mesh.rest[pairs[:, 0]] - mesh.rest[pairs[:, 1]], axis=1)
    return float((now / rest).max())


class _FakeLayout:
    """Minimal UILayout stand-in to verify panel draw() labels without mutating data."""

    def __init__(self):
        self.labels = []
        self.enabled = True

    def label(self, text="", **_kwargs):
        self.labels.append(text)

    def menu(self, _name, text="", **_kwargs):
        self.labels.append(text)

    def prop(self, *_args, **_kwargs):
        pass

    def operator(self, *_args, **_kwargs):
        return type("_Op", (), {})()

    def popover(self, *_args, **_kwargs):
        pass

    def row(self, **_kwargs):
        return self

    def column(self, **_kwargs):
        return self

    def box(self):
        return self


class FabricPanelsTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        state.selection.clear()
        state.set_preview(None)

    def make_garment(self, paired=False):
        g = two_panels()
        if paired:
            pair_up(g)
        root = store.create(bpy.context, g)
        bpy.context.scene.designblender.garment = root
        return root, g.pieces[0].id, g.pieces[1].id

    def test_selected_item_describes_lines_notches_and_all_details(self):
        root, front, _ = self.make_garment()
        g = store.load(root)
        p = g.piece(front)
        line_id = lines.add_line(g, front, [(.1, .1), (.2, .2)])
        p.notches.append(document.Notch(g.new_id('notch'), p.outline[0].id, .5))
        p.buttons.append(document.Button(g.new_id('button'), (.1, .1)))
        p.buttonholes.append(document.Buttonhole(g.new_id('buttonhole'), (.2, .1)))
        p.hardware.append(document.Hardware(g.new_id('hardware'), 'Buckle', g.new_id('mesh'), (.1, .2)))
        g.trims.append(document.Trim(g.new_id('trim'), 'Binding', [document.Span(p.outline[0].id)]))
        g.attachments.append(document.Attachment(g.new_id('attachment'), 'waist', [document.Span(p.outline[1].id)]))
        store.save(root, g)
        text = root[store.PROPERTY]
        items = [(line_id, 'Internal line'), (p.lines[0].edges[0].id, 'Internal line'),
                 (p.notches[0].id, 'Notch'), (p.buttons[0].id, 'Button'),
                 (p.buttonholes[0].id, 'Buttonhole'), (p.hardware[0].id, 'Hardware'),
                 (g.trims[0].id, 'Trim'), (g.attachments[0].id, 'Held band')]
        for item, label in items:
            with self.subTest(label=label):
                state.selection.clear()
                state.selection.add(item)
                fake = _FakeLayout()
                fabric_panels.DESIGNBLENDER_PT_selected_item.draw(type('_P', (), {'layout': fake})(), bpy.context)
                self.assertTrue(any(label in text for text in fake.labels), fake.labels)
                self.assertNotIn('Nothing selected', fake.labels)
                self.assertEqual(fabric_panels.selection_names(g), [select_tools.describe(g, item)])
        state.selection.update(item for item, _ in items)
        fake = _FakeLayout()
        fabric_panels.DESIGNBLENDER_PT_selected_item.draw(type('_P', (), {'layout': fake})(), bpy.context)
        self.assertIn(f'{len(items)} items selected', fake.labels)
        self.assertEqual(root[store.PROPERTY], text)
        state.selection.clear()
        fake = _FakeLayout()
        fabric_panels.DESIGNBLENDER_PT_selected_item.draw(type('_P', (), {'layout': fake})(), bpy.context)
        self.assertEqual(fake.labels, ['Nothing selected'])

    def test_fabric_operators_and_properties(self):
        root, front_id, _ = self.make_garment()
        settings = bpy.context.scene.designblender_fabric
        default_id = store.load(root).default_fabric

        # Cannot delete or re-default the default fabric.
        self.assertFalse(bpy.ops.designblender.delete_fabric.poll())
        self.assertFalse(bpy.ops.designblender.make_default_fabric.poll())

        # Add from preset selects the new fabric.
        self.assertEqual(bpy.ops.designblender.add_fabric(preset="Denim"), {"FINISHED"})
        g = store.load(root)
        self.assertEqual(len(g.fabrics), 2)
        denim = fabric_panels.active_fabric(bpy.context, g)
        self.assertEqual(denim.name, "Denim")
        self.assertAlmostEqual(settings.fabric_density, 0.40, places=5)
        self.assertAlmostEqual(settings.fabric_bend_warp, 45.0, places=4)
        self.assertAlmostEqual(settings.fabric_bend_weft, 30.0, places=4)
        self.assertAlmostEqual(settings.fabric_buckling, .95, places=5)
        self.assertAlmostEqual(settings.fabric_thickness, 1.0, places=4)

        # Edit physical properties, name and color through the settings properties.
        settings.fabric_name = "Heavy Denim"
        settings.fabric_color = (0.1, 0.2, 0.3)
        settings.fabric_density = 0.45
        settings.fabric_stretch_warp = 6500.0
        settings.fabric_stretch_weft = 5000.0
        settings.fabric_shear = 90.0
        settings.fabric_bend_warp = 50.0  # uN m -> 5e-5 N m
        settings.fabric_bend_weft = 35.0
        settings.fabric_buckling = .6
        settings.fabric_friction = 0.42
        settings.fabric_thickness = 1.1  # mm -> 0.0011 m

        fab = fabrics.find_fabric(store.load(root), denim.id)
        self.assertEqual(fab.name, "Heavy Denim")
        np.testing.assert_allclose(fab.color, (0.1, 0.2, 0.3), atol=1e-6)
        self.assertAlmostEqual(fab.density, 0.45, places=6)
        self.assertAlmostEqual(fab.stretch_warp, 6500.0, places=3)
        self.assertAlmostEqual(fab.stretch_weft, 5000.0, places=3)
        self.assertAlmostEqual(fab.shear, 90.0, places=4)
        self.assertAlmostEqual(fab.bend_warp, 5e-5, places=9)
        self.assertAlmostEqual(fab.bend_weft, 3.5e-5, places=9)
        self.assertAlmostEqual(fab.buckling, .6, places=5)
        self.assertAlmostEqual(fab.friction, 0.42, places=6)
        self.assertAlmostEqual(fab.thickness, 0.0011, places=7)

        # Duplicate and apply preset.
        self.assertEqual(bpy.ops.designblender.duplicate_fabric(), {"FINISHED"})
        g = store.load(root)
        dup = fabric_panels.active_fabric(bpy.context, g)
        self.assertEqual(dup.name, "Heavy Denim 2")
        self.assertEqual(bpy.ops.designblender.apply_fabric_preset(preset="Chiffon"), {"FINISHED"})
        dup = fabrics.find_fabric(store.load(root), dup.id)
        self.assertEqual(dup.name, "Heavy Denim 2")
        self.assertAlmostEqual(dup.density, 0.04, places=6)

        # Assign dup to piece, then delete dup -> piece returns to default (None).
        state.selection.add(front_id)
        settings.piece_fabric = dup.id
        self.assertEqual(store.load(root).piece(front_id).fabric, dup.id)
        self.assertTrue(bpy.ops.designblender.delete_fabric.poll())
        self.assertEqual(bpy.ops.designblender.delete_fabric(), {"FINISHED"})
        g = store.load(root)
        self.assertIsNone(g.piece(front_id).fabric)
        self.assertEqual(fabric_panels.active_fabric(bpy.context, g).id, default_id)

        # Select denim and make it default.
        bpy.ops.designblender.select_fabric(fabric_id=denim.id)
        self.assertTrue(bpy.ops.designblender.make_default_fabric.poll())
        self.assertEqual(bpy.ops.designblender.make_default_fabric(), {"FINISHED"})
        self.assertEqual(store.load(root).default_fabric, denim.id)

    def test_piece_panel_single_multi_and_linked(self):
        root, a_id, b_id = self.make_garment(paired=True)
        settings = bpy.context.scene.designblender_fabric
        bpy.ops.designblender.add_fabric(preset="Linen")
        linen_id = fabric_panels.active_fabric(bpy.context, store.load(root)).id

        state.selection.add(a_id)
        settings.piece_name = "Left Panel"
        settings.piece_fabric = linen_id
        settings.piece_grain = math.radians(20.0)
        settings.piece_particle_distance = 15.0
        settings.piece_state = "frozen"

        g = store.load(root)
        self.assertEqual(g.piece(a_id).name, "Left Panel")
        self.assertEqual(g.piece(b_id).name, "Back")
        self.assertEqual(g.piece(a_id).fabric, linen_id)
        self.assertEqual(g.piece(b_id).fabric, linen_id)
        self.assertAlmostEqual(g.piece(a_id).grain, math.radians(20.0), places=5)
        self.assertAlmostEqual(g.piece(b_id).grain, math.radians(-20.0), places=5)
        self.assertAlmostEqual(g.piece(a_id).particle_distance, 0.015, places=6)
        self.assertAlmostEqual(g.piece(b_id).particle_distance, 0.015, places=6)
        self.assertEqual(g.piece(a_id).state, "frozen")
        self.assertEqual(g.piece(b_id).state, "active")

        # Reset particle distance back to garment default.
        self.assertTrue(bpy.ops.designblender.reset_piece_particle_distance.poll())
        self.assertEqual(bpy.ops.designblender.reset_piece_particle_distance(), {"FINISHED"})
        g = store.load(root)
        self.assertIsNone(g.piece(a_id).particle_distance)
        self.assertIsNone(g.piece(b_id).particle_distance)
        self.assertFalse(bpy.ops.designblender.reset_piece_particle_distance.poll())

        # Select both pieces: name edit is ignored, state applies to both.
        state.selection.add(b_id)
        settings.piece_name = "Should Not Rename"
        settings.piece_state = "off"
        settings.piece_fabric = "DEFAULT"
        g = store.load(root)
        self.assertEqual(g.piece(a_id).name, "Left Panel")
        self.assertEqual(g.piece(b_id).name, "Back")
        self.assertEqual(g.piece(a_id).state, "off")
        self.assertEqual(g.piece(b_id).state, "off")
        self.assertIsNone(g.piece(a_id).fabric)
        self.assertIsNone(g.piece(b_id).fabric)

    def test_garment_particle_distance_and_limits(self):
        root, _, _ = self.make_garment()
        settings = bpy.context.scene.designblender_fabric
        settings.garment_particle_distance = 20.0
        self.assertAlmostEqual(store.load(root).particle_distance, 0.02, places=6)

        # Too small for 0.5 x 0.6 m pieces -> refused, document unchanged.
        before = root[store.PROPERTY]
        settings.garment_particle_distance = 1.0
        self.assertEqual(root[store.PROPERTY], before)

    def test_repeated_enum_edits_apply_to_every_selected_piece(self):
        root, a, b = self.make_garment()
        g = store.load(root)
        g.piece(b).state = "frozen"
        denim = fabrics.add_fabric(g, "Denim")
        g.piece(b).fabric = denim.id
        store.save(root, g)
        state.selection.update({a, b})
        settings = bpy.context.scene.designblender_fabric
        settings.piece_state = "off"
        settings.piece_state = "active"
        self.assertEqual([p.state for p in store.load(root).pieces], ["active", "active"])
        settings.piece_fabric = denim.id
        settings.piece_fabric = "DEFAULT"
        self.assertEqual([p.fabric for p in store.load(root).pieces], [None, None])

    def test_active_fabric_is_remembered_for_each_garment(self):
        first, _, _ = self.make_garment()
        bpy.ops.designblender.add_fabric(preset="Denim")
        chosen = fabric_panels.active_fabric(bpy.context, store.load(first)).id
        second, _, _ = self.make_garment()
        bpy.ops.designblender.add_fabric(preset="Linen")
        bpy.context.scene.designblender.garment = first
        self.assertEqual(fabric_panels.active_fabric(bpy.context, store.load(first)).id, chosen)
        bpy.context.scene.designblender.garment = second
        self.assertEqual(fabric_panels.active_fabric(bpy.context, store.load(second)).name, "Linen")

    def test_deleted_active_fabric_falls_back_without_resurrecting_edits(self):
        root, _, _ = self.make_garment()
        bpy.ops.designblender.add_fabric(preset="Denim")
        settings = bpy.context.scene.designblender_fabric
        settings.fabric_density = 0.5
        g = store.load(root)
        fabrics.delete_fabric(g, fabric_panels.active_fabric(bpy.context, g).id)
        store.save(root, g)
        self.assertEqual(settings.fabric_name, "Default")
        settings.fabric_density = 0.4
        self.assertEqual(len(store.load(root).fabrics), 1)
        self.assertAlmostEqual(store.load(root).fabrics[0].density, 0.4, places=6)

    def test_file_load_clears_field_and_fabric_view_state(self):
        self.make_garment()
        bpy.ops.designblender.add_fabric(preset="Denim")
        bpy.context.scene.designblender_fabric.fabric_density = 0.5
        self.assertIsNotNone(fabric_panels._field_edit)
        with tempfile.TemporaryDirectory(dir=".") as folder:
            path = str(Path(folder, "fabric.blend").resolve())
            bpy.ops.wm.save_as_mainfile(filepath=path, check_existing=False)
            bpy.ops.wm.open_mainfile(filepath=path, load_ui=False)
        self.assertIsNone(fabric_panels._field_edit)
        self.assertFalse(fabric_panels._active_fabrics)
        self.assertEqual(bpy.context.scene.designblender_fabric.fabric_name, "Default")

    def test_invalid_field_values_leave_saved_document_intact(self):
        root, a, b = self.make_garment()
        state.selection.update({a, b})
        settings = bpy.context.scene.designblender_fabric
        for field, value in (("piece_name", "  "), ("fabric_name", ""),
                             ("piece_grain", math.nan), ("fabric_density", math.inf),
                             ("piece_particle_distance", 1.0)):
            with self.subTest(field=field):
                text = root[store.PROPERTY]
                setattr(settings, field, value)
                self.assertEqual(root[store.PROPERTY], text)

    def test_field_cancel_restores_exact_document(self):
        root, a_id, b_id = self.make_garment()
        settings = bpy.context.scene.designblender_fabric
        state.selection.update({a_id, b_id})
        g = store.load(root)
        g.piece(b_id).grain = 0.5
        store.save(root, g)

        # Cancel on piece_particle_distance restores None (not 0.01).
        text = root[store.PROPERTY]
        orig_pd = settings.piece_particle_distance
        settings.piece_particle_distance = 20.0
        self.assertIsNotNone(store.load(root).piece(a_id).particle_distance)
        settings.piece_particle_distance = orig_pd
        self.assertEqual(root[store.PROPERTY], text)
        self.assertIsNone(store.load(root).piece(a_id).particle_distance)

        # Cancel on multi-piece grain restores both distinct angles exactly.
        text = root[store.PROPERTY]
        orig_grain = settings.piece_grain
        settings.piece_grain = 0.25
        self.assertNotEqual(root[store.PROPERTY], text)
        settings.piece_grain = orig_grain
        self.assertEqual(root[store.PROPERTY], text)
        self.assertEqual(store.load(root).piece(b_id).grain, 0.5)

        # Cancel on scaled fabric property (bend_warp) and color restores exact float64 JSON.
        for prop, changed in (
            ("fabric_bend_warp", 25.0),
            ("fabric_buckling", .75),
            ("fabric_thickness", 1.5),
            ("fabric_density", 0.33),
            ("fabric_color", (0.1, 0.2, 0.3)),
            ("garment_particle_distance", 25.0),
        ):
            with self.subTest(prop=prop):
                text = root[store.PROPERTY]
                orig = tuple(getattr(settings, prop)) if prop == "fabric_color" else getattr(settings, prop)
                setattr(settings, prop, changed)
                self.assertNotEqual(root[store.PROPERTY], text)
                setattr(settings, prop, orig)
                self.assertEqual(root[store.PROPERTY], text)

        # An external edit invalidates _field_edit so setting the old value does not revert it.
        orig = settings.fabric_density
        settings.fabric_density = 0.25
        g = store.load(root)
        g.name = "Edited elsewhere"
        store.save(root, g)
        settings.fabric_density = orig
        self.assertEqual(store.load(root).name, "Edited elsewhere")
        self.assertAlmostEqual(store.load(root).fabrics[0].density, orig, places=6)

    def test_simulated_shape_kept_on_fabric_name_or_color_change(self):
        root, a_id, _ = self.make_garment()
        g = store.load(root)
        for p in g.pieces:
            p.placement = Placement()
        store.save(root, g)
        obj = shape_object.sync(root, store.load(root))
        deformed = shape_object.read(obj).positions + (0.0, 0.0, 0.42)
        shape_object.move(obj, deformed)
        expected = shape_object.read(obj).positions.copy()

        settings = bpy.context.scene.designblender_fabric
        bpy.ops.designblender.add_fabric(preset="Silk Satin")
        silk_id = fabric_panels.active_fabric(bpy.context, store.load(root)).id
        state.selection.add(a_id)
        settings.piece_name = "Renamed Front"
        settings.piece_fabric = silk_id
        settings.fabric_name = "Custom Silk"
        settings.fabric_color = (0.3, 0.4, 0.5)
        settings.fabric_density = 0.11

        np.testing.assert_array_equal(shape_object.read(obj).positions, expected)
        _, next_positions, _ = shape_object.starting_shape(root, store.load(root))
        np.testing.assert_allclose(next_positions, expected, atol=1e-6)

    def test_draw_never_changes_document_and_shows_units(self):
        root, a_id, _ = self.make_garment()
        state.selection.add(a_id)
        text = root[store.PROPERTY]

        # Particle distance always uses mm, independently of the pattern unit.
        for unit, expected in (("MM", "10 mm"), ("CM", "10 mm"), ("IN", "10 mm")):
            bpy.context.scene.designblender.unit = unit
            fake = _FakeLayout()
            panel = type("_P", (), {"layout": fake})()
            fabric_panels.DESIGNBLENDER_PT_piece.draw(panel, bpy.context)
            self.assertTrue(any(expected in label for label in fake.labels), (unit, fake.labels))
        self.assertEqual(root[store.PROPERTY], text)

        # Pieces whose fabrics differ in friction or thickness get a note; the document never changes.
        fake = _FakeLayout()
        fabric_panels.DESIGNBLENDER_PT_fabric_behavior.draw(type("_P", (), {"layout": fake})(), bpy.context)
        self.assertFalse(any("Friction and thickness" in label for label in fake.labels))
        self.assertEqual(root[store.PROPERTY], text)

        bpy.ops.designblender.add_fabric(preset="Denim")
        denim_id = fabric_panels.active_fabric(bpy.context, store.load(root)).id
        bpy.context.scene.designblender_fabric.piece_fabric = denim_id
        text = root[store.PROPERTY]
        fake = _FakeLayout()
        fabric_panels.DESIGNBLENDER_PT_fabric_behavior.draw(type("_P", (), {"layout": fake})(), bpy.context)
        self.assertTrue(any("Friction and thickness" in label for label in fake.labels), fake.labels)
        self.assertEqual(root[store.PROPERTY], text)

        # Garment panel draw never changes the document.
        fake = _FakeLayout()
        # Background Blender has no active editor for its tool header.
        with patch.object(pattern_editor.ToolSelectPanelHelper, "draw_active_tool_header") as header:
            pattern_editor.DESIGNBLENDER_PT_garment.draw(type("_P", (), {"layout": fake})(), bpy.context)
        header.assert_called_once_with(bpy.context, fake, show_tool_icon_always=True)
        self.assertEqual(root[store.PROPERTY], text)

    def test_exact_drafting_point_and_edge_fields(self):
        root, front_id, back_id = self.make_garment(paired=True)
        g = store.load(root)
        g.piece(front_id).placement = Placement(location=(0.0, -0.2, 1.0))
        g.piece(back_id).placement = Placement(location=(0.0, 0.2, 1.0))
        store.save(root, g)
        shape_object.sync(root, g)
        settings = bpy.context.scene.designblender_fabric
        rna = fabric_panels.FabricSettings.bl_rna.properties

        # Tooltips explain the origin and edge-length behavior.
        self.assertIn("center", rna["point_x"].description.lower())
        self.assertIn("center", rna["point_y"].description.lower())
        self.assertIn("start point", rna["edge_length"].description.lower())
        self.assertIn("handles", rna["edge_length"].description.lower())
        self.assertGreaterEqual(rna["piece_grain"].precision, 4)

        # Edit one point in all three units; linked partner and placed cloth follow.
        front = store.load(root).piece(front_id)
        pid = front.outline[1].start
        state.selection.clear()
        state.selection.add(pid)
        for unit, size in (("CM", 0.01), ("MM", 0.001), ("IN", 0.0254)):
            bpy.context.scene.designblender.unit = unit
            fabric_panels._forget_field_edit()
            before = root[store.PROPERTY]
            orig_x = settings.point_x
            settings.point_x = orig_x + 2.0
            updated = store.load(root).piece(front_id)
            self.assertAlmostEqual(updated.points[pid][0], (orig_x + 2.0) * size, places=5)
            # Partner mirrored in X.
            partner = store.load(root).piece(back_id)
            partner_pid = store.load(root).pairs[0].match[pid]
            self.assertAlmostEqual(partner.points[partner_pid][0], -updated.points[pid][0], places=5)
            # Restoring the original value restores the exact JSON snapshot.
            settings.point_x = orig_x
            self.assertEqual(root[store.PROPERTY], before)

        # Invalid point move (collapsing an edge) is refused without changing the document.
        bpy.context.scene.designblender.unit = "CM"
        fabric_panels._forget_field_edit()
        before = root[store.PROPERTY]
        other_x = store.load(root).piece(front_id).points[front.outline[0].start][0] / 0.01
        settings.point_x = other_x
        self.assertEqual(root[store.PROPERTY], before)

        # Edit one curved edge's length and verify placed cloth still transfers cleanly.
        g = store.load(root)
        edge_id = g.piece(front_id).outline[0].id
        editing.bend_edge(g, edge_id, 0.5, (0.0, -0.04))
        store.save(root, g)
        state.selection.clear()
        state.selection.add(edge_id)
        fabric_panels._forget_field_edit()
        settings.edge_length = 60.0
        updated = store.load(root)
        from designblender.core import curves
        actual = curves.length(editing.edge_curve(updated.piece(front_id), updated.piece(front_id).outline[0]))
        self.assertAlmostEqual(actual, 0.60, places=5)
        mesh, positions, _ = shape_object.starting_shape(root, updated)
        self.assertTrue(np.isfinite(positions).all())

        # Zero length is refused without changing the document.
        before = root[store.PROPERTY]
        fabric_panels._forget_field_edit()
        settings.edge_length = 0.0
        self.assertEqual(root[store.PROPERTY], before)


@unittest.skipIf(sansar_clothfit.library_missing(), "solver library not built; run scripts/build_native.sh")
class PresetSolverTest(unittest.TestCase):
    # Keep the original eight-fabric performance workload and its 60 s budget.
    original = ("Cotton Poplin", "Linen", "Silk Satin", "Chiffon", "Wool Suiting",
                "Denim", "Jersey Knit", "Leather")

    def test_all_presets_drape_over_cube(self):
        elapsed = self.drape_over_cube(self.original)
        self.assertLess(elapsed, 60.0)

    def test_added_presets_drape_over_cube(self):
        added = tuple(name for name in fabrics.PRESETS if name not in self.original)
        self.assertEqual(len(added), 22)
        self.drape_over_cube(added)

    def drape_over_cube(self, presets):
        center = np.array([0.0, 0.0, 0.5])
        half = 0.06
        cube = solid_cube(2 * half, center)
        steps = 240  # 2 simulated seconds at 1/120 s
        total_start = time.process_time()

        for preset_name in presets:
            with self.subTest(preset=preset_name):
                g = document.new_garment(preset_name)
                g.particle_distance = 0.01
                fabrics.apply_preset(g, g.default_fabric, preset_name)
                add_rectangle(g, "Square", 0.3, 0.3)
                mesh = meshing.build(g, cdt)
                start = np.column_stack([
                    mesh.rest - 0.15,
                    np.full(len(mesh.rest), center[2] + half + 0.006),
                ])
                data, warnings = solver.cloth_input(g, mesh, start)
                self.assertEqual(warnings, [])

                t0 = time.process_time()
                sim = solver.backend().start(data, [cube])
                try:
                    for _ in range(steps):
                        sim.step(STEP)
                    end = sim.positions()
                finally:
                    sim.close()
                elapsed = time.process_time() - t0

                clearance = np.max(np.abs(end - center), axis=1).min() - half
                stretch = largest_stretch(mesh, end)
                print(f"[{preset_name}: {elapsed:.2f}s, clearance={clearance*1000:.2f}mm, stretch={stretch:.3f}] ",
                      end="", flush=True)
                self.assertTrue(np.isfinite(end).all())
                self.assertGreaterEqual(clearance, 0.0, f"{preset_name} penetrated cube by {-clearance*1000:.2f} mm")
                self.assertLessEqual(stretch, 1.25, f"{preset_name} stretched {stretch:.3f}")
                # Verify it stayed on the cube and draped down its sides.
                self.assertGreater(end[:, 2].max(), center[2] + half)
                self.assertLess(end[:, 2].min(), center[2] + half - 0.02)

        total_elapsed = time.process_time() - total_start
        print(f"(total {total_elapsed:.2f}s) ", end="")
        return total_elapsed
