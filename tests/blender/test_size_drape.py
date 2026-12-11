# SPDX-License-Identifier: Apache-2.0
"""A real cloth must restart after both a size switch and an ordinary scale."""
import unittest

import bpy
import numpy as np

import designblender
from designblender import solver
from designblender.blender import shape_object, state, store
from designblender.core import checks, document, editing, sizes, starters


class SizeDrapeTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)

    def run_cloth(self, g, mesh, positions, steps):
        data, _ = solver.cloth_input(g, mesh, positions, pin_matrix=np.eye(4))
        simulation = solver.backend().start(data, [], 0, None)
        try:
            for _ in range(steps):
                simulation.step(1 / 60)
            result = simulation.positions()
        finally:
            simulation.close()
        self.assertTrue(np.isfinite(result).all())
        return result

    def test_tshirt_trousers_and_tube_restart_after_size_and_ordinary_scale(self):
        for kind in ('tshirt', 'trousers', 'tube'):
            with self.subTest(kind=kind):
                g = (starters.draft_tube(start_girth=.3, end_girth=.3, length=.15)
                     if kind == 'tube' else starters.draft(kind))
                sizes.rename(g, g.base_size, 'L')
                sizes.from_percent(g, {'S': 95, 'XL': 105})
                root = store.create(bpy.context, g)
                bpy.context.scene.designblender.garment = root
                mesh, positions, _ = shape_object.starting_shape(root, g)
                self.assertEqual(checks.check_cloth_crossings(positions, mesh.triangles, mesh.chains).count, 0)
                positions = self.run_cloth(g, mesh, positions, 30)
                original = shape_object.show(root, mesh, positions)
                source = shape_object.read(original)
                for operation in ('size', 'scale'):
                    with self.subTest(operation=operation):
                        shape_object.show(root, mesh, positions)
                        edited = store.load(root)
                        if operation == 'size':
                            sizes.switch(edited, 'XL')
                        else:
                            for pid in [p.id for p in edited.pieces]:
                                p = edited.piece(pid)
                                editing.scale_pieces(edited, [pid], (1.05, 1.05), editing.to_table(p, (0, 0)))
                        target, carried, _ = shape_object.starting_shape(root, edited)
                        self.assertEqual(checks.check_cloth_crossings(carried, target.triangles, target.chains).count, 0)
                        self.run_cloth(edited, target, carried, 3)
                        if len(carried) == len(source.positions):
                            np.testing.assert_allclose(carried, source.positions, atol=2e-7)
                        expected = sizes.capture(edited)
                        for _ in range(2):
                            sizes.switch(edited, 'S')
                            sizes.switch(edited, 'XL' if operation == 'size' else 'L')
                            self.assertEqual(sizes.capture(edited), expected)
