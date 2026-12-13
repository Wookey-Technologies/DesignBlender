# SPDX-License-Identifier: Apache-2.0
"""Cloth lookups and hidden pieces, without a window."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import bpy
import numpy as np
from mathutils import Matrix, Vector

import designblender
from designblender.blender import (
    animation_cache, cloth_drag, cloth_view, finished_mesh, hidden_pieces, outfit, shape_object, state, store, surface_parts,
)
from designblender.blender.delaunay import cdt
from designblender.core import curves, document, editing, lines, meshing, stitches
from samples import add_rectangle, two_panels


def lookup(root):
    shown = cloth_view._views.setdefault(root.session_uid, cloth_view.View())
    return shown.update(bpy.context, root)


def evaluated(obj):
    bpy.context.view_layer.update()
    mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    points = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", points)
    return points.reshape(-1, 3)


class SelectClothTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)

    def show(self, garment, positions=None):
        root = store.create(bpy.context, garment)
        bpy.context.scene.designblender.garment = root
        mesh = meshing.build(garment, cdt)
        if positions is None:
            positions = np.column_stack((mesh.rest, np.where(mesh.vertex_piece == 0, 0, .3)))
        return root, shape_object.show(root, mesh, positions), mesh

    def test_curved_edges_lines_and_seams_lie_on_the_cloth(self):
        g = two_panels()
        front = g.pieces[0]
        editing.bend_edge(g, front.outline[2].id, .5, (0, .08))
        line = lines.add_line(g, front.id, [(.1, .1), (.2, .3), (.4, .3)])
        root, obj, mesh = self.show(g)
        shown = lookup(root)
        for edge in front.outline:
            curve = editing.edge_curve(front, edge)
            path, = shown.lines.paths(shown.samples, edge.id)
            away = max(curves.nearest(curve, p[:2])[2] for p in path)
            self.assertLess(away, .0005)
            self.assertAlmostEqual(np.linalg.norm(np.diff(path, axis=0), axis=1).sum(), curves.length(curve), delta=.001)
        self.assertEqual(len(shown.lines.paths(shown.samples, line)), 2)
        seam = g.seams[0]
        sides = shown.lines.paths(shown.samples, seam.id)
        self.assertEqual(sorted(round(p[:, 2].mean(), 4) for p in sides), [0, .3])
        self.assertEqual(shown.lines.seams_at(seam.a[0].edge, .5), [seam.id])

    def test_a_partial_seam_covers_only_its_part(self):
        g = two_panels()
        g.seams[0].a[0].end, g.seams[0].b[0].end = .5, .5
        root, obj, mesh = self.show(g)
        shown = lookup(root)
        edge = g.seams[0].a[0].edge
        self.assertEqual(shown.lines.seams_at(edge, .2), [g.seams[0].id])
        self.assertEqual(shown.lines.seams_at(edge, .8), [])
        path = shown.lines.paths(shown.samples, g.seams[0].id)[0]
        self.assertAlmostEqual(np.linalg.norm(path[-1] - path[0]), .3, places=4)

    def test_sewing_fractions_and_direction_follow_the_pattern_in_perspective(self):
        g = document.new_garment("Tilted panel")
        piece = add_rectangle(g, "Panel", .5, .4)
        edge = piece.outline[0].id
        root, obj, mesh = self.show(g)
        x, y = mesh.rest.T
        shape_object.move(obj, np.column_stack((x, y, 2 * x)))
        bpy.context.view_layer.update()
        area = next(a for a in bpy.context.screen.areas if a.type == "VIEW_3D")
        region = SimpleNamespace(width=1000, height=1000, x=0, y=0)
        # A camera at z=2. Screen x depends on depth as well as pattern x.
        view = SimpleNamespace(is_perspective=True, perspective_matrix=Matrix(
            ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, -1, 2))))
        def ray(region, view, x, y):
            return Vector((0, 0, 2)), Vector((x / 500 - 1, y / 500 - 1, -1)).normalized()
        fraction = .731
        event = SimpleNamespace(mouse_x=500 + 500 * .5 * fraction / (2 - fraction), mouse_y=500)
        with bpy.context.temp_override(area=area), patch.object(cloth_drag, "ray", ray), \
                patch.object(cloth_drag, "view_at", return_value=(area, region, view)):
            pick = cloth_view.EdgePick(bpy.context, root, event)
        self.assertEqual(pick.place[0], edge)
        self.assertAlmostEqual(pick.place[1], fraction, places=6)
        shown = lookup(root)
        part = shown.lines.part(shown.samples, document.Span(edge, fraction, .125))
        np.testing.assert_allclose(part[[0, -1]], [[.5 * fraction, 0, fraction], [.0625, 0, .125]], atol=1e-6)
        self.assertTrue((np.diff(part[:, 0]) < 0).all())

    def test_lookup_follows_pose_and_new_lines_without_meshing_again(self):
        g = two_panels()
        root, obj, mesh = self.show(g)
        shown = lookup(root)
        version, plan = shown.version, shown.lines
        self.assertIs(lookup(root), shown)
        self.assertEqual(shown.version, version, "an unchanged garment was read again")
        shape_object.move(obj, np.column_stack((mesh.rest, np.full(len(mesh.rest), 2.))))
        bpy.context.view_layer.update()
        lookup(root)
        self.assertGreater(shown.version, version)
        self.assertIs(shown.lines, plan, "a new pose rebuilt the flat lookup")
        np.testing.assert_allclose(shown.samples[:, 2], 2, atol=1e-6)
        line = lines.add_line(g, g.pieces[0].id, [(.1, .1), (.4, .5)])
        store.save(root, g)
        path, = lookup(root).lines.paths(shown.samples, line)
        np.testing.assert_allclose(path[[0, -1]], [(.1, .1, 2), (.4, .5, 2)], atol=1e-5)

    def test_edited_edge_stays_where_the_cloth_still_has_it(self):
        g = two_panels()
        root, obj, mesh = self.show(g)
        edge = g.pieces[0].outline[0]
        before, = lookup(root).lines.paths(lookup(root).samples, edge.id)
        editing.set_point_position(g, edge.start, (.2, .2))
        store.save(root, g)
        after, = lookup(root).lines.paths(lookup(root).samples, edge.id)
        np.testing.assert_allclose(after, before, atol=1e-6)

    def test_hidden_piece_stays_in_the_cloth_and_everything_made_from_it(self):
        g = two_panels()
        stitches.add_stitch(g, [g.pieces[0].outline[0].id])
        stitches.add_stitch(g, [g.pieces[1].outline[0].id])
        root, obj, mesh = self.show(g)
        bpy.context.view_layer.update()
        before = shape_object.read(obj).positions
        count = len(evaluated(obj))
        hidden_pieces.choose(root, {g.pieces[0].id})
        moved = evaluated(obj)
        own = mesh.vertex_piece == 0
        self.assertEqual(len(moved), count)
        self.assertLess(np.ptp(moved[own], axis=0).max(), 1e-6, "the hidden piece is still shown")
        np.testing.assert_allclose(moved[~own], before[~own], atol=1e-6)
        np.testing.assert_allclose(shape_object.read(obj).positions, before)
        surface_parts.refresh(root)
        thread = next(o for o in root.children if o.get(stitch_mark()))
        heights = np.array([v.co.z for v in thread.data.vertices])
        self.assertGreater(heights.min(), .2, "thread on the hidden piece is still shown")
        cache, graph = {}, bpy.context.evaluated_depsgraph_get()
        self.assertEqual(set(surface_parts._surface(obj, graph, cache=cache)[1]), {1})
        hidden_pieces.choose(root, {g.pieces[1].id})
        bpy.context.view_layer.update()
        self.assertEqual(set(surface_parts._surface(obj, graph, cache=cache)[1]), {0},
                         "an equal-sized piece reused the other one's lookup")
        surface_parts.refresh(root)
        heights = np.array([v.co.z for v in thread.data.vertices])
        self.assertLess(heights.max(), .1)
        finished, _ = finished_mesh.create(root, store.load(root))
        self.assertEqual(len(finished.data[finished_mesh._PIECES]), 2)
        self.assertGreater(np.ptp(evaluated(finished)[:, 2]), .29)
        hidden_pieces.choose(root, ())
        self.assertIsNone(obj.modifiers.get(hidden_pieces.MODIFIER))
        self.assertNotIn(hidden_pieces._ATTRIBUTE, obj.data.attributes)
        np.testing.assert_allclose(evaluated(obj), before, atol=1e-6)

    def test_hidden_through_new_mesh_undo_save_and_load(self):
        g = two_panels()
        root, obj, mesh = self.show(g)
        bpy.ops.ed.undo_push(message="start")
        piece = g.pieces[0].id
        hidden_pieces.choose(root, {piece})
        g.particle_distance = .02
        store.save(root, g)
        denser = meshing.build(g, cdt)
        shape_object.show(root, denser, np.column_stack((denser.rest, np.zeros(len(denser.rest)))))
        obj = shape_object.find(root)
        self.assertLess(np.ptp(evaluated(obj)[denser.vertex_piece == 0], axis=0).max(), 1e-6)
        bpy.ops.ed.undo_push(message="denser")
        bpy.ops.ed.undo()
        root = bpy.context.scene.designblender.garment
        obj = shape_object.find(root)
        self.assertEqual(len(obj.data.vertices), len(mesh.rest))
        self.assertEqual(hidden_pieces.hidden(root), {piece})
        self.assertLess(np.ptp(evaluated(obj)[mesh.vertex_piece == 0], axis=0).max(), 1e-6, "undo showed the piece")
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder, "hidden.blend"))
            bpy.ops.wm.save_as_mainfile(filepath=path)
            bpy.ops.wm.open_mainfile(filepath=path)
        root = bpy.context.scene.designblender.garment
        self.assertEqual(hidden_pieces.hidden(root), {piece})
        self.assertEqual(hidden_pieces.names(root, store.load(root)), ["Front"])

    def test_hidden_on_animation_frames_and_neighbors_unchanged(self):
        g = two_panels()
        root, obj, mesh = self.show(g)
        piece = g.pieces[0].id
        hidden_pieces.choose(root, {piece})
        cache = animation_cache.writer(len(mesh.rest))
        local = np.column_stack((mesh.rest, np.zeros(len(mesh.rest))))
        for frame in range(3):
            cache.append(local + (0, 0, frame))
        animation_cache.attach(root, obj, cache, 1, [])
        cache.close()
        own = mesh.vertex_piece == 0
        for frame in (1, 3):
            bpy.context.scene.frame_set(frame)
            points = evaluated(obj)
            self.assertLess(np.ptp(points[own], axis=0).max(), 1e-6, "playback showed the hidden piece")
            np.testing.assert_allclose(points[~own, 2], frame - 1, atol=1e-6)
            np.testing.assert_allclose(lookup(root).samples[:, 2], frame - 1, atol=1e-6)
            self.assertEqual({run.piece for run in lookup(root).lines.runs}, {g.pieces[1].id})

    def test_hidden_pieces_still_count_as_near_another_garment(self):
        g = two_panels()
        root, obj, mesh = self.show(g)
        other, other_obj, _ = self.show(two_panels())
        other.location.x = .51
        bpy.context.view_layer.update()
        self.assertTrue(outfit.nearby(obj, other_obj))
        hidden_pieces.choose(root, {p.id for p in g.pieces})
        bpy.context.view_layer.update()
        self.assertTrue(outfit.nearby(obj, other_obj), "hiding pieces changed which garments collide")

    def test_linked_mesh_copies_hide_and_show_their_own_pieces(self):
        g = two_panels()
        root, obj, mesh = self.show(g)
        other, other_obj, _ = self.show(g)
        other_obj.data = obj.data
        before = shape_object.read(obj).positions
        front = mesh.vertex_piece == 0
        hidden_pieces.choose(root, {g.pieces[0].id})
        hidden_pieces.choose(other, {g.pieces[1].id})
        self.assertLess(np.ptp(evaluated(obj)[front], axis=0).max(), 1e-6)
        np.testing.assert_allclose(evaluated(obj)[~front], before[~front], atol=1e-6)
        self.assertLess(np.ptp(evaluated(other_obj)[~front], axis=0).max(), 1e-6)
        np.testing.assert_allclose(evaluated(other_obj)[front], before[front], atol=1e-6)
        # A linked copy can also inherit an existing hidden attribute.
        obj.data = other_obj.data
        hidden_pieces.choose(root, ())
        np.testing.assert_allclose(evaluated(obj), before, atol=1e-6)
        self.assertLess(np.ptp(evaluated(other_obj)[~front], axis=0).max(), 1e-6)
        self.assertIn(hidden_pieces._ATTRIBUTE, other_obj.data.attributes)

    def test_fold_occlusion_uses_garment_units_at_every_object_scale(self):
        g = document.new_garment('Folded panel')
        g.particle_distance = .025
        piece = add_rectangle(g, 'Panel', .4, .4)
        lines.add_line(g, piece.id, [(piece.outline[0].id, .5), (piece.outline[2].id, .5)])
        covered = lines.add_line(g, piece.id, [(.05, .2), (.15, .2)])
        mesh = meshing.build(g, cdt)
        positions = np.column_stack((mesh.rest, np.zeros(len(mesh.rest))))
        right = mesh.rest[:, 0] > .2
        positions[right, 0] = .4 - mesh.rest[right, 0]
        positions[right, 2] = .05*np.minimum((mesh.rest[right, 0]-.2)/.02, 1)
        root = store.create(bpy.context, g)
        shape_object.show(root, mesh, positions)
        area = next(a for a in bpy.context.screen.areas if a.type == 'VIEW_3D')
        context = SimpleNamespace(scene=bpy.context.scene, space_data=area.spaces.active,
                                  preferences=SimpleNamespace(system=SimpleNamespace(ui_scale=1)),
                                  evaluated_depsgraph_get=bpy.context.evaluated_depsgraph_get)
        region = SimpleNamespace(width=1000, height=1000, x=0, y=0)
        for scale in (1, .03, 2):
            with self.subTest(scale=scale):
                root.matrix_world = Matrix.Diagonal((scale, scale*2, scale*.5, 1))
                bpy.context.view_layer.update()
                view = SimpleNamespace(perspective_matrix=Matrix.Diagonal((4/scale, 2/scale, 1, 1)))
                def ray(region, view, x, y):
                    return Vector(((x/500-1)*scale/4, (y/500-1)*scale/2, 10)), Vector((0, 0, -1))
                with patch.object(cloth_drag, 'ray', ray):
                    targets = cloth_view.pick(context, region, view, 700, 900)
                self.assertEqual(targets[0].id, piece.id)
                self.assertTrue(any(t.id == covered and not t.visible for t in targets))

    def test_choosing_another_garment_forgets_the_selection(self):
        first, *_ = self.show(two_panels())
        state.selection.add("piece-1")
        bpy.context.scene.designblender.garment = first
        self.assertEqual(state.selection, {"piece-1"})
        self.show(two_panels())
        self.assertEqual(state.selection, set())

    def test_lookup_on_finished_mesh(self):
        g = two_panels()
        editing.bend_edge(g, g.pieces[0].outline[2].id, .5, (0, .08))
        root, obj, mesh = self.show(g)
        for seam in g.seams:
            seam.enabled = False
        store.save(root, g)
        finished_mesh.create(root, g)
        finished_mesh.show(root, True)
        bpy.context.view_layer.update()
        shown = lookup(root)
        edge = g.pieces[0].outline[2]
        path, = shown.lines.paths(shown.samples, edge.id)
        curve = editing.edge_curve(g.pieces[0], edge)
        self.assertLess(max(curves.nearest(curve, p[:2])[2] for p in path), .002)


def stitch_mark():
    from designblender.blender import stitch_mesh
    return stitch_mesh.MARK


if __name__ == "__main__":
    unittest.main()
