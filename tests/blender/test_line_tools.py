# SPDX-License-Identifier: Apache-2.0
"""Tests internal lines, holes, folds, notches and panel helpers inside Blender."""
import math
import unittest
from unittest.mock import patch

import bpy
import numpy as np

import designblender
import test_folds
from designblender import solver
from designblender.blender import draw_tools, line_tools, pattern_editor, state, store
from designblender.blender.delaunay import cdt
from designblender.core import curves, document as doc, editing, lines, meshing, picking
from designblender.solver import sansar_clothfit
from samples import pair_up, two_panels


def mesh_areas(mesh):
    a, b, c = (mesh.rest[mesh.triangles[:, k]] for k in range(3))
    return 0.5 * ((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])


class LinesMeshingTest(unittest.TestCase):
    def check_meshes(self, garment):
        doc.validate(garment)
        mesh = meshing.build(garment, cdt)
        self.assertGreater(mesh_areas(mesh).min(), 0)
        self.assertEqual(len(np.unique(mesh.triangles)), len(mesh.rest))
        return mesh

    def test_open_attached_closed_hole_fold_and_notch_all_mesh(self):
        g = doc.new_garment("Garment")
        piece = editing.add_rectangle(g, "Front", (0.0, 0.0), (0.5, 0.6))
        # Open line attached to outline corner and mid-edge.
        open_id = lines.add_line(g, piece.id, [
            piece.outline[0].start, (0.12, 0.25), (piece.outline[3].id, 0.7)])
        self.check_meshes(g)

        # Second open line sharing the same outline corner.
        lines.add_line(g, piece.id, [piece.outline[0].start, (0.2, 0.08)])
        self.check_meshes(g)

        # Both ends attached to the same outline edge.
        lines.add_line(g, piece.id, [(piece.outline[1].id, 0.2), (0.42, 0.3), (piece.outline[1].id, 0.8)])
        self.check_meshes(g)

        # Rectangular hole and elliptical fold line.
        rect_id = lines.add_rectangle(g, piece.id, (0.2, 0.2), (0.35, 0.35))
        oval_id = lines.add_ellipse(g, piece.id, (0.2, 0.42), (0.36, 0.54))
        lines.set_hole(g, [rect_id], True)
        lines.set_fold(g, [open_id, oval_id], math.pi / 3, "valley")
        mesh = self.check_meshes(g)
        self.assertAlmostEqual(mesh_areas(mesh).sum(), 0.5 * 0.6 - 0.15 * 0.15, places=5)

        # Line to piece keeps area and meshes both pieces.
        cutout_id = lines.line_to_piece(g, oval_id)
        mesh = self.check_meshes(g)
        self.assertEqual(len(mesh.pieces), 2)
        cutout_idx = mesh.pieces.index(cutout_id)
        cutout_area = mesh_areas(mesh)[mesh.triangle_piece == cutout_idx].sum()
        self.assertAlmostEqual(cutout_area, math.pi * 0.08 * 0.06, places=4)

        # Notches on outline and internal line.
        n1 = lines.add_notch(g, piece.outline[0].id, 0.5)
        n2 = lines.add_notch(g, piece.lines[0].edges[0].id, 0.4)
        lines.move_notch(g, n1, 0.25)
        self.check_meshes(g)
        lines.delete_notches(g, [n2])
        self.check_meshes(g)

    def test_attached_line_on_curved_outline_meshes(self):
        g = doc.new_garment("Curved")
        oval = editing.add_ellipse(g, "Oval", (0.0, 0.0), (0.4, 0.3))
        lines.add_line(g, oval.id, [(oval.outline[0].id, 0.5), (0.2, 0.15), (oval.outline[2].id, 0.5)])
        self.check_meshes(g)

    def test_line_close_to_concave_outline_on_moved_rotated_linked_pieces_meshes(self):
        g = doc.new_garment("Concave")
        piece = editing.add_polygon(g, "U", [
            (0, 0), (1, 0), (1, 1), (.6, 1), (.6, .2), (.4, .2), (.4, 1), (0, 1)])
        local = editing.to_local(piece, [(.9, .9), (.60002, .9), (.60002, .19998),
                                        (.39998, .19998), (.39998, .9), (.1, .9)])
        editing.move_pieces(g, [piece.id], (1.7, -.6))
        editing.rotate_pieces(g, [piece.id], .73, (0, 0))
        editing.duplicate_pieces(g, [piece.id], (1.5, 0))
        pair_up(g)
        editing._mirror_geometry(g, piece)
        lines.add_line(g, piece.id, editing.to_table(piece, local))
        self.check_meshes(g)

    def test_line_beside_curve_is_refused_before_it_can_break_meshing(self):
        g = doc.new_garment("Curved")
        piece = editing.add_ellipse(g, "Oval", (0, 0), (.4, .3))
        curve = editing.to_table(piece, editing.edge_curve(piece, piece.outline[0]))
        center = np.array([.2, .15])
        end = curves.evaluate(curve, .123)
        end += (center - end) / np.linalg.norm(center - end) * .00002
        before = doc.dumps(g)
        with self.assertRaisesRegex(editing.EditError, "particle distance"):
            lines.add_line(g, piece.id, [end, center])
        self.assertEqual(doc.dumps(g), before)
        self.check_meshes(g)
        piece.particle_distance = .003
        lines.add_line(g, piece.id, [end, center])
        self.check_meshes(g)

    def test_two_arc_loop_must_survive_particle_sampling(self):
        g = doc.new_garment("Small loop")
        piece = editing.add_rectangle(g, "Panel", (0, 0), (.4, .4))
        piece.particle_distance = .02
        arcs = [np.array([[.195, .2], [.195, .207], [.205, .207], [.205, .2]]),
                np.array([[.205, .2], [.205, .193], [.195, .193], [.195, .2]])]
        before = doc.dumps(g)
        with self.assertRaisesRegex(editing.EditError, "particle distance"):
            lines.add_curved_line(g, piece.id, arcs)
        self.assertEqual(doc.dumps(g), before)
        self.check_meshes(g)
        piece.particle_distance = .003
        lines.add_curved_line(g, piece.id, arcs)
        lines.set_hole(g, [piece.lines[0].id], True)
        mesh = self.check_meshes(g)
        self.assertLess(mesh_areas(mesh).sum(), .4 * .4)

    def test_line_checks_the_linked_partners_particle_distance(self):
        g = two_panels()
        pair_up(g)
        editing._mirror_geometry(g, g.pieces[0])
        source, partner = g.pieces
        source.particle_distance = .003
        partner.particle_distance = .02
        arcs = [np.array([[.195, .2], [.195, .207], [.205, .207], [.205, .2]]),
                np.array([[.205, .2], [.205, .193], [.195, .193], [.195, .2]])]
        before = doc.dumps(g)
        with self.assertRaisesRegex(editing.EditError, "particle distance"):
            lines.add_curved_line(g, source.id, arcs)
        self.assertEqual(doc.dumps(g), before)
        partner.particle_distance = .003
        lines.add_curved_line(g, source.id, arcs)
        self.check_meshes(g)

    def test_mirrored_pair_operations_all_mesh(self):
        g = two_panels()
        pair_up(g)
        editing._mirror_geometry(g, g.pieces[0])
        front, back = g.pieces
        l1 = lines.add_line(g, front.id, [
            (front.outline[0].id, 0.3), (0.25, 0.3), (front.outline[2].id, 0.7)])
        l2 = lines.add_rectangle(g, back.id, (-0.42, 0.1), (-0.32, 0.2))
        lines.set_fold(g, [l1], 1.0, "mountain")
        lines.set_hole(g, [l2], True)
        n = lines.add_notch(g, front.outline[1].id, 0.4)
        lines.move_notch(g, n, 0.6)
        self.check_meshes(g)
        lines.delete_notches(g, [n])
        self.check_meshes(g)


class LinePanelAndDrawingTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)

    def test_shape_preview_before_first_click_does_not_raise(self):
        tool = draw_tools._ShapeTool()
        tool.start = None
        tool.snapped = lambda: np.array([.1, .2])
        self.assertEqual(tool.preview(bpy.context).lines, [])

    def test_outline_snap_skips_distant_curves(self):
        g = doc.new_garment("Curved")
        piece = editing.add_ellipse(g, "Oval", (0, 0), (.4, .3))
        for _ in range(3):
            for edge in list(piece.outline):
                editing.split_edge(g, edge.id, .5)
        with patch.object(curves, "nearest", side_effect=AssertionError("unneeded curve solve")):
            self.assertIsNone(line_tools._pick_outline_snap(piece, np.array([.2, .15]), .001))

    def test_line_properties_do_not_mutate_on_read_and_update_document(self):
        bpy.ops.designblender.new_garment()
        root = state.root(bpy.context)
        g = store.load(root)
        piece = editing.add_rectangle(g, "Front", (0.0, 0.0), (0.4, 0.4))
        line_id = lines.add_rectangle(g, piece.id, (0.1, 0.1), (0.3, 0.3))
        store.save(root, g)
        state.selection.clear()
        state.selection.add(line_id)

        before_text = root[store.PROPERTY]
        settings = bpy.context.scene.designblender_line
        self.assertFalse(settings.hole)
        self.assertAlmostEqual(settings.fold_angle, 0.0)
        self.assertEqual(settings.fold_direction, "mountain")
        self.assertEqual(root[store.PROPERTY], before_text)

        settings.fold_angle = math.pi / 2
        settings.fold_direction = "valley"
        updated = state.garment(bpy.context).pieces[0].lines[0]
        self.assertAlmostEqual(updated.fold.angle, math.pi / 2, places=6)
        self.assertEqual(updated.fold.direction, "valley")

        settings.hole = True
        updated = state.garment(bpy.context).pieces[0].lines[0]
        self.assertTrue(updated.hole)
        self.assertAlmostEqual(updated.fold.angle, 0.0)

    @unittest.skipIf(sansar_clothfit.library_missing(), "solver library not built; run scripts/build_native.sh")
    def test_fold_set_in_the_panel_bends_the_cloth(self):
        garment = doc.new_garment("Panel fold")
        piece = editing.add_rectangle(garment, "Strip", (0, 0), (0.08, 0.06))
        line_id = lines.add_line(garment, piece.id, [(piece.outline[0].id, 0.5), (piece.outline[2].id, 0.5)])
        root = store.create(bpy.context, garment)
        bpy.context.scene.designblender.garment = root
        state.selection.clear()
        state.selection.add(line_id)
        settings = bpy.context.scene.designblender_line
        for direction, expected in (("mountain", 90), ("valley", -90)):
            settings.fold_angle = math.pi / 2
            settings.fold_direction = direction
            mesh = meshing.build(store.load(root), cdt)
            start = np.column_stack([mesh.rest, np.zeros(len(mesh.rest))])
            data, warnings = solver.cloth_input(store.load(root), mesh, start)
            self.assertEqual(warnings, [])
            # add_rectangle centers the piece, so the line runs along x = 0.
            data.locked[:] = mesh.rest[:, 0] <= 1e-8
            end, _, _ = test_folds.settle(data)
            self.assertAlmostEqual(test_folds.angle_at_fold(mesh, end, "line", 0.0), expected, delta=1)

    def test_notch_hover_drawing_shows_tick_and_distance_to_nearer_end(self):
        g = doc.new_garment("Garment")
        piece = editing.add_rectangle(g, "Front", (0.0, 0.0), (0.4, 0.2))
        edge = piece.outline[0]
        hover = picking.Hit("notch_place", edge.id, piece.id, (0.3, 0.0), 0.75)
        drawing = pattern_editor.build(g, set(), hover, lambda m: f"{m * 100:.1f} cm")
        self.assertIn("10.0 cm", [text for _, text in drawing.labels])
        # A tick line was added for the hovered notch placement.
        self.assertTrue(any(len(pts) == 2 and width == 3.0 for pts, width, _ in drawing.lines))


if __name__ == "__main__":
    unittest.main()
