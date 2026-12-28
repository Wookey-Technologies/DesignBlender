# SPDX-License-Identifier: Apache-2.0
"""Exported cloth is shaded like the cloth in Blender along folded seams, and smoothly across gentle ones."""
from pathlib import Path
import tempfile
import unittest

import bpy
import numpy as np

import designblender
from designblender.blender import fabric_look, fabric_maps, sansar_export, shape_object, store
from designblender.blender.delaunay import cdt
from designblender.core import meshing
from designblender.core.document import Seam, Span, new_garment
from blender.test_sansar_export import _closed_tube_garment, _tube_positions
from samples import add_rectangle
from sansar_file import Cloth


def angles(a, b):
    a, b = (v / np.linalg.norm(v, axis=-1, keepdims=True) for v in (a, b))
    return np.degrees(np.arccos(np.clip((a * b).sum(axis=-1), -1, 1)))


class SansarNormalsTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)

    def compare(self, garment, place, *, normal_map=False):
        """Return the angle between Blender's and the file's normal, and which corners lie on a seam.

        Keep how far the file's normals differ within each particle, and the fold angle along each seam.
        """
        mesh = meshing.build(garment, cdt)
        root = store.create(bpy.context, garment)
        shape_object.show(root, mesh, place(mesh))
        if normal_map:
            image = bpy.data.images.new('Weave', 8, 8, is_data=True)
            fabric_maps.set_image(fabric_look.material(root, garment.default_fabric), 'normal', image)
        shown = shape_object.find(root).data
        normals = np.array([n.vector for n in shown.corner_normals])
        corners = np.array([loop.vertex_index for loop in shown.loops])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, 'cloth.glb')
            sansar_export.export(bpy.context, root, str(path), facing='+Y', texture_size=1024)
            cloth = Cloth(path.read_bytes())
        exported = []
        for primitive in cloth.doc['meshes'][0]['primitives']:
            attrs = primitive['attributes']
            self.assertEqual('TANGENT' in attrs, normal_map)
            values = cloth.read(attrs['NORMAL'])[:, [0, 2, 1]] * (1, -1, 1)
            exported.append(values[cloth.read(primitive['indices']).reshape(-1, 3)])
        exported = np.concatenate(exported)
        # Flat positions name a point of a piece, also where the piece is sewn to itself.
        key = lambda piece, flat: (int(piece), *np.round(flat, 5).tolist())
        blender = {}
        for face, vertices in zip(normals.reshape(-1, 3, 3), corners.reshape(-1, 3)):
            points = [key(mesh.vertex_piece[v], mesh.rest[v]) for v in vertices]
            blender[frozenset(points)] = dict(zip(points, face))
        expected = np.empty_like(exported)
        for i, (piece, flat) in enumerate(zip(cloth.triangle_piece, cloth.corner_rest)):
            points = [key(piece, p) for p in flat]
            expected[i] = [blender[frozenset(points)][p] for p in points]
        # A particle on a seam has more than one flat position.
        charts = {}
        for ids, piece, flat in zip(cloth.triangles, cloth.triangle_piece, cloth.corner_rest):
            for particle, point in zip(ids, flat):
                charts.setdefault(int(particle), set()).add(key(piece, point))
        seam = np.array([[len(charts[int(p)]) > 1 for p in ids] for ids in cloth.triangles])
        self.assertTrue(seam.any() and not seam.all())
        self.positions, self.seam_points = cloth.positions, np.array([p for p in charts if len(charts[p]) > 1])
        ids, flat = cloth.triangles.ravel(), exported.reshape(-1, 3)
        self.split = np.array([angles(flat[ids == p][:1], flat[ids == p]).max() for p in range(len(charts))])
        points = cloth.positions[cloth.triangles]
        faces = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
        sides = {}
        for face, ids in enumerate(cloth.triangles):
            for a, b in zip(ids, np.roll(ids, -1)):
                sides.setdefault((min(a, b), max(a, b)), []).append(face)
        self.folds = np.array([angles(faces[pair[0]], faces[pair[1]]) for (a, b), pair in sides.items()
                               if len(pair) == 2 and len(charts[int(a)]) > 1 and len(charts[int(b)]) > 1])
        return angles(exported, expected), seam

    def test_a_folded_side_seam_keeps_the_normals_of_each_panel(self):
        for normal_map in (False, True):
            with self.subTest(normal_map=normal_map):
                error, seam = self.compare(_closed_tube_garment(), lambda mesh: _tube_positions(mesh) * (1, .15, 1),
                                           normal_map=normal_map)
                self.assertGreater(self.folds.min(), 70)
                # Averaging the front and back turned these by up to 80 degrees.
                self.assertLess(error[seam].max(), .1)
                self.assertLess(error[~seam].max(), .1)

    def test_a_gentle_side_seam_stays_smooth(self):
        for flatten in (1, .6):
            with self.subTest(flatten=flatten):
                error, seam = self.compare(_closed_tube_garment(), lambda mesh: _tube_positions(mesh) * (1, flatten, 1))
                self.assertLess(self.folds.max(), 58)
                self.assertLess(self.split.max(), .1)
                self.assertLess(error[~seam].max(), .1)
                self.assertGreater(error[seam].max(), 3)  # each panel alone would show a line here

    def test_a_fold_that_varies_along_its_seam_does_not_switch(self):
        def wavy(mesh):
            points = _tube_positions(mesh)
            points[:, 1] *= .26 + .08 * np.sin(mesh.rest[:, 1] * 2 * np.pi / .2)
            return points
        error, seam = self.compare(_closed_tube_garment(), wavy)
        self.assertGreater((self.folds < 58).sum(), 4)
        self.assertGreater((self.folds > 62).sum(), 4)
        self.assertGreater(self.folds.min(), 32)
        self.assertLess(error[seam].max(), .1)

    def test_a_fold_that_opens_changes_once(self):
        def opening(mesh):
            points = _tube_positions(mesh)
            points[:, 1] *= .1 + .9 * mesh.rest[:, 1] / .6
            return points
        self.compare(_closed_tube_garment(), opening)
        for side in (-1, 1):
            points = self.seam_points[self.positions[self.seam_points, 0] * side > 0]
            split = self.split[points[np.argsort(self.positions[points, 2])]] > .1
            self.assertTrue(split[0] and not split[-1])
            self.assertEqual(np.count_nonzero(split[1:] != split[:-1]), 1)

    def test_a_fold_stays_on_its_own_seam_where_four_panels_meet(self):
        g = new_garment('Pyramid')
        g.particle_distance = .05
        a, b, c, d = (add_rectangle(g, name, .3, .3) for name in 'ABCD')
        for left, right in ((a, b), (c, d)):
            g.seams.append(Seam(g.new_id('seam'), [Span(left.outline[1].id)], [Span(right.outline[3].id, 1., 0.)]))
        for below, above in ((a, c), (b, d)):
            g.seams.append(Seam(g.new_id('seam'), [Span(below.outline[2].id)], [Span(above.outline[0].id, 1., 0.)]))

        def pyramid(mesh):
            # Flat panels. The seams along Y fold by 76 degrees and those along X by 37.
            x, y = (mesh.rest - .3 + .3 * np.column_stack((mesh.vertex_piece % 2, mesh.vertex_piece // 2))).T
            return np.column_stack((x, y, 1 - .85 * abs(x) - .44 * abs(y)))
        error, _ = self.compare(g, pyramid)
        x, y = abs(self.positions[:, :2]).T
        self.assertGreater(self.split[(x < .001) & (y > .001)].min(), 70)
        self.assertLess(self.split[(y < .001) & (x > .001)].max(), .1)
        self.assertGreater(((y < .001) & (x > .001)).sum(), 8)

    def test_a_piece_sewn_to_itself(self):
        g = new_garment('Sleeve')
        g.particle_distance = .05
        piece = add_rectangle(g, 'Sleeve', .5, .4)
        g.seams.append(Seam(g.new_id('seam'), [Span(piece.outline[1].id)], [Span(piece.outline[3].id, 1., 0.)]))

        def drop(mesh):
            # A teardrop, with its point at the seam.
            t = mesh.rest[:, 0] / .5
            angle = 2 * np.pi * t
            return np.column_stack((-.1 * np.cos(angle), -.06 * np.sin(angle) * np.sin(angle / 2), mesh.rest[:, 1]))
        error, seam = self.compare(g, drop)
        self.assertLess(error[seam].max(), .1)
        self.assertLess(error[~seam].max(), .1)


if __name__ == '__main__':
    unittest.main()
