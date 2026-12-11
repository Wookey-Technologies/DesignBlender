# SPDX-License-Identifier: Apache-2.0
"""Flat accuracy through the evaluated, transformed cloth."""
from types import SimpleNamespace
import unittest

import bpy
import numpy as np
from mathutils import Matrix

import designblender
from designblender.blender import cloth_view, draw_cloth, shape_object, store
from designblender.blender.delaunay import cdt
from designblender.core import cloth_strokes, document, editing, meshing


class DrawClothTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        g = document.new_garment('Draped panel')
        g.particle_distance = .025
        editing.add_rectangle(g, 'Panel', (-.2, -.3), (.2, .3))
        self.root = store.create(bpy.context, g)
        bpy.context.scene.designblender.garment = self.root
        mesh = meshing.build(g, cdt)
        points = np.column_stack((mesh.rest, 1 + .03*np.sin(mesh.rest[:, 0]*15)))
        self.obj = shape_object.show(self.root, mesh, points)

    def projection(self, camera):
        bpy.context.view_layer.update()
        shown = cloth_view.View().update(bpy.context, self.root)
        area = next(a for a in bpy.context.screen.areas if a.type == 'VIEW_3D')
        context = SimpleNamespace(scene=bpy.context.scene, space_data=area.spaces.active,
                                  region_data=SimpleNamespace(perspective_matrix=camera),
                                  evaluated_depsgraph_get=bpy.context.evaluated_depsgraph_get)
        return draw_cloth._projection(context, self.root, shown), shown

    def test_flat_positions_within_half_a_millimeter_on_rotated_scaled_mirrored_cloth(self):
        camera = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, -.1], [0, 0, 1, 3]], float)
        transforms = [Matrix.Identity(4), Matrix.Translation((2, -1, .5)) @ Matrix.Rotation(.7, 4, 'Y') @ Matrix.Scale(1.6, 4),
                      Matrix.Diagonal((-.03, .03, .03, 1))]
        worst = 0
        for transform in transforms:
            self.root.matrix_world = transform
            matrix = camera @ np.array(transform.inverted())
            project, shown = self.projection(matrix)
            # Independent known barycentric points inside one evaluated triangle.
            weights = np.array([[.6, .2, .2], [.2, .4, .4]])
            points = weights @ shown.corners[10]
            expected = weights @ shown.flat[10]
            clip = points @ matrix[:, :3].T + matrix[:, 3]
            screen = clip[:, :2] / clip[:, 3:]
            path, = project.trace(*screen)
            error = np.linalg.norm(path.flat[[0, -1]]-expected, axis=1).max()
            worst = max(worst, error)
            self.assertLess(error, .0005)
        print(f'Draw on Cloth flat error: {worst*1000:.6f} mm')

    def test_solid_objects_cover_cloth_but_wires_do_not(self):
        bpy.ops.mesh.primitive_cube_add(size=.2, location=(0, 0, .5))
        blocker = bpy.context.object
        # Identity projection looks toward increasing Z; the cube covers the panel.
        project, _ = self.projection(np.eye(4))
        self.assertEqual(project.trace((-.05, 0), (.05, 0)), [])
        blocker.display_type = 'WIRE'
        project, _ = self.projection(np.eye(4))
        path, = project.trace((-.05, 0), (.05, 0))
        self.assertEqual(path.piece, store.load(self.root).pieces[0].id)

    def test_drawing_on_an_old_drape_follows_the_edited_pattern(self):
        g = store.load(self.root)
        piece = g.pieces[0]
        editing.scale_pieces(g, [piece.id], (2, 2), (0, 0))
        store.save(self.root, g)
        project, _ = self.projection(np.eye(4))
        paths = project.trace((-.1, -.1), (.1, .1))
        np.testing.assert_allclose(paths[0].flat[[0, -1]], [(-.2, -.2), (.2, .2)], atol=1e-6)
        for pid, places in cloth_strokes.pattern_paths(g, paths):
            chosen = cloth_strokes.add_line(g, pid, places)
        line = next(l for l in g.pieces[0].lines if l.id == chosen)
        np.testing.assert_allclose(g.pieces[0].points[line.edges[0].start], (-.2, -.2), atol=1e-6)
        np.testing.assert_allclose(g.pieces[0].points[line.edges[-1].end], (.2, .2), atol=1e-6)
        store.save(self.root, g)
        project, _ = self.projection(np.eye(4))
        paths = project.trace((-.15, .1), (-.1, .15))
        np.testing.assert_allclose(paths[0].flat[[0, -1]], [(-.3, .2), (-.2, .3)], atol=1e-6)
if __name__ == '__main__':
    unittest.main()
