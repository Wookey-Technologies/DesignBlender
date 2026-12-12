# SPDX-License-Identifier: Apache-2.0
import math
import tempfile
import unittest
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

import designblender
from designblender import solver
from designblender.blender import body, shape_object, starter_tools, state, store
from designblender.core import checks, folding, placement, starter_shirt
from test_placement_tools import make_standing_body


class ShirtPlacementTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        state.selection.clear()

    def test_saved_starter_keeps_turned_collar_and_curved_placements(self):
        with tempfile.TemporaryDirectory() as tmp:
            starter_tools._custom_starters_dir = Path(tmp)
            self.addCleanup(setattr, starter_tools, '_custom_starters_dir', None)
            bpy.context.scene.cursor.location = (.2, -.3, .1)
            self.assertEqual(bpy.ops.designblender.add_starter(kind='shirt', use_guides=False), {'FINISHED'})
            root = state.root(bpy.context)
            g = store.load(root)
            m, before, _ = shape_object.starting_shape(root, g)
            path = starter_tools.save_starter_file(root, 'Collar')
            self.assertEqual(bpy.ops.designblender.load_saved_starter(filepath=str(path)), {'FINISHED'})
            loaded = state.root(bpy.context)
            g = store.load(loaded)
            m, after, _ = shape_object.starting_shape(loaded, g)
            np.testing.assert_allclose(after, before, atol=3e-6)
            for h in folding.hinges(g, m, starter_shirt.folds(g)):
                for c in h.creases:
                    self.assertLess(folding.measured(c, m, after), -math.radians(145))

    def test_collar_starts_down_and_clear_on_turned_and_stocky_forms(self):
        for stocky, angle in ((False, 0), (False, math.pi / 2), (True, 0)):
            with self.subTest(stocky=stocky, angle=angle):
                form = make_standing_body('Form', facing_y=-1)
                bpy.context.view_layer.objects.active = form
                form.select_set(True)
                if stocky:
                    # Broaden this independent primitive form at its torso.
                    for v in form.data.vertices:
                        if .85 < v.co.z < 1.4 and abs(v.co.x) < .2:
                            v.co.x *= 1.25
                            v.co.y *= 1.3
                form.data.remesh_voxel_size = .025
                bpy.ops.object.voxel_remesh()
                form.matrix_world = Matrix.Translation((.3, -.2, 0)) @ Matrix.Rotation(angle, 4, 'Z')
                bpy.context.view_layer.update()
                bpy.context.scene.designblender.body = form
                self.assertEqual(bpy.ops.designblender.add_starter(kind='shirt'), {'FINISHED'})
                root = state.root(bpy.context)
                g = store.load(root)
                m, x, _ = shape_object.starting_shape(root, g)
                surface = body.read(bpy.context, form)
                self.assertEqual(checks.check_cloth_crossings(x, m.triangles).count, 0)
                self.assertEqual(checks.check_surface_crossings(x, m.triangles, surface.positions, surface.triangles).count, 0)
                by = {p.name: p for p in g.pieces}
                right, left = by['Right Front'], by['Left Front']
                holes = {h.id: h.position for h in left.buttonholes}
                buttons = placement.positions(g, right, [b.position for b in right.buttons])
                slits = placement.positions(g, left, [holes[b.hole] for b in right.buttons])
                np.testing.assert_allclose(buttons[:, 2], slits[:, 2], atol=1e-6)
                self.assertLess(np.max(np.ptp(buttons[:, :2], axis=0)), 1e-6)
                h, = folding.hinges(g, m, starter_shirt.folds(g))
                for c in h.creases:
                    self.assertLess(folding.measured(c, m, x), -math.radians(145))
                # Turning the collar should leave its cloth close to rest.
                r, p = m.rest[m.triangles], x[m.triangles]
                gradient = ((p[:, 1:] - p[:, :1]).transpose(0, 2, 1)
                            @ np.linalg.inv((r[:, 1:] - r[:, :1]).transpose(0, 2, 1)))
                stretch = np.linalg.svd(gradient, compute_uv=False)[:, 0]
                collar = m.pieces.index(next(p.id for p in g.pieces if p.name == 'Collar'))
                self.assertLess(np.percentile(stretch[m.triangle_piece == collar], 95), 1.10)
                owners = g.edge_owners()
                join = next(s.id for s in g.seams if {owners[v.edge][0].name for v in s.a + s.b}
                            == {'Left Collar Stand', 'Right Collar Stand'})
                for chain in m.chains:
                    if chain.seam == join:
                        self.assertLess(np.linalg.norm(x[chain.a] - x[chain.b], axis=1).max(), .001)
                # Exercise the same input builder and solver used by Simulate.
                data, warnings = solver.cloth_input(g, m, x, np.array(root.matrix_world))
                self.assertEqual(warnings, [])
                sim = solver.backend().start(data, [surface], -9.81, None)
                try:
                    for _ in range(12):
                        sim.step(1 / 120)
                    self.assertTrue(np.isfinite(sim.positions()).all())
                finally:
                    sim.close()

    def test_large_body_reset_and_saved_starter_clear_the_chin(self):
        form = make_standing_body('Large', facing_y=-1)
        bpy.context.view_layer.objects.active = form
        form.select_set(True)
        form.data.remesh_voxel_size = .025
        bpy.ops.object.voxel_remesh()
        form.matrix_world = Matrix.Scale(1.5, 4)
        bpy.context.view_layer.update()
        bpy.context.scene.designblender.body = form
        self.assertEqual(bpy.ops.designblender.add_starter(kind='shirt'), {'FINISHED'})
        root = state.root(bpy.context)
        g = store.load(root)
        m, before, _ = shape_object.starting_shape(root, g)
        state.selection.update(m.pieces)
        self.assertEqual(bpy.ops.designblender.reset_placement(), {'FINISHED'})
        g = store.load(root)
        self.assertEqual(len(starter_shirt.folds(g)), 1)
        _, after, _ = shape_object.starting_shape(root, g)
        np.testing.assert_allclose(after, before, atol=3e-6)
        with tempfile.TemporaryDirectory() as tmp:
            starter_tools._custom_starters_dir = Path(tmp)
            self.addCleanup(setattr, starter_tools, '_custom_starters_dir', None)
            path = starter_tools.save_starter_file(root, 'Large')
            self.assertEqual(bpy.ops.designblender.load_saved_starter(filepath=str(path)), {'FINISHED'})
        loaded = state.root(bpy.context)
        other, saved, _ = shape_object.starting_shape(loaded, store.load(loaded))

        # Triangulating the saved pattern can reorder vertices.
        def order(mesh):
            return np.lexsort((mesh.rest[:, 1].round(7), mesh.rest[:, 0].round(7), mesh.vertex_piece))

        np.testing.assert_allclose(other.rest[order(other)], m.rest[order(m)], atol=1e-7)
        np.testing.assert_allclose(saved[order(other)], before[order(m)], atol=3e-6)
