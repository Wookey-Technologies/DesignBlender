# SPDX-License-Identifier: Apache-2.0
"""Exported cloth is shaded like the cloth in Blender, also along its seams."""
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
        """Return the angle between Blender's and the file's normal, and which corners lie on a seam."""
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
        return angles(exported, expected), seam

    def test_a_folded_side_seam_keeps_the_normals_of_each_panel(self):
        def pressed(mesh):
            return _tube_positions(mesh) * (1, .15, 1)
        for normal_map in (False, True):
            with self.subTest(normal_map=normal_map):
                error, seam = self.compare(_closed_tube_garment(), pressed, normal_map=normal_map)
                # Averaging the front and back turned these by up to 80 degrees.
                self.assertLess(error[seam].max(), .1)
                self.assertLess(error[~seam].max(), .1)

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
