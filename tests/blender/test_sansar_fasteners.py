# SPDX-License-Identifier: Apache-2.0
"""Check stitched fastenings in the decoded garment."""

from pathlib import Path
import tempfile
import unittest

import bpy
import numpy as np

import designblender
from designblender import solver
from designblender.blender import body, sansar_export, shape_object, start_clearance, state, store
from designblender.blender.delaunay import cdt
from designblender.core import buttons, checks, document, measure, meshing, tacks
from sansar_file import Cloth
from samples import add_rectangle


def _panels(spacing, gap, mark, thread=None):
    g = document.new_garment("Tab")
    g.particle_distance = spacing
    a, b = [add_rectangle(g, name, .08, .12) for name in ("Under", "Over")]
    if thread is None:
        hole = buttons.add(g, b.id, mark, buttonhole=True)
        buttons.add(g, a.id, mark, hole=hole.id, fastened=True)
    else:
        tacks.add(g, a.id, mark, b.id, mark, length=thread)
    mesh = meshing.build(g, cdt)
    return g, mesh, np.column_stack((mesh.rest, mesh.vertex_piece * gap))


def _drape(data, skin):
    sim = solver.backend().start(data, [skin], gravity=0.)
    try:
        for _ in range(240):
            sim.step(1 / 120)
        return sim.positions().copy()
    finally:
        sim.close()


class FastenerExportTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)

    def _export(self, root, skin):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "closed.glb")
            warnings = sansar_export.export(bpy.context, root, str(path), texture_size=1024)
            cloth = Cloth(path.read_bytes())
        # Undo the default facing rotation for comparison with the scene.
        points = cloth.positions * (-1., -1., 1.)
        faces = cloth.triangles
        self.assertFalse(checks.check_cloth_crossings(points, faces).count)
        self.assertFalse(checks.check_surface_crossings(points, faces, skin.positions, skin.triangles).count)
        self.assertFalse(checks.check_body_penetration(skin.positions, skin.triangles, points).count)
        return cloth, warnings

    def test_solid_between_clear_panels_blocks_button_and_tack_in_either_facing(self):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(.04, .06, .005))
        target = bpy.context.object
        target.dimensions = (.08, .08, .004)
        bpy.context.scene.designblender.body = target
        bpy.context.view_layer.update()
        skin = body.read(bpy.context, target)
        for thread in (None, 0., .004):
            g, mesh, pos = _panels(.020, .010, (.04, .06), thread)
            self.assertFalse(checks.check_surface_crossings(pos, mesh.triangles, skin.positions, skin.triangles).count)
            root = store.create(bpy.context, g)
            shape_object.show(root, mesh, pos)
            name = g.pieces[0].buttons[0].id if thread is None else g.tacks[0].id
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder, "keep.glb")
                path.write_bytes(b'existing')
                for facing in ('-Y', '+Y', '-X', '+X'):
                    with self.assertRaisesRegex(sansar_export.ExportError, f'{name}.*crosses the body'):
                        sansar_export.export(bpy.context, root, str(path), facing=facing)
                    self.assertEqual(path.read_bytes(), b'existing')

    def test_stitched_panels_keep_their_drape_around_a_solid_tip(self):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(-.044, .06, .005))
        target = bpy.context.object
        target.dimensions = (.16, .034, .004)
        bpy.context.scene.designblender.body = target
        bpy.context.view_layer.update()
        skin = body.read(bpy.context, target)
        for thread in (None, 0., .010):
            with self.subTest(thread=thread):
                g, mesh, start = _panels(.020, .010, (.04, .06), thread)
                data, _ = solver.cloth_input(g, mesh, start)
                pos = _drape(data, skin)
                self.assertFalse(checks.check_surface_crossings(pos, mesh.triangles, skin.positions, skin.triangles).count)
                root = store.create(bpy.context, g)
                bpy.context.scene.designblender.garment = root
                shape_object.show(root, mesh, pos)
                cloth, warnings = self._export(root, skin)
                self.assertEqual(len(cloth.triangles), len(mesh.triangles))
                self.assertEqual(len(cloth.positions), len(pos))
                seam, = cloth.extension['seams']
                self.assertEqual(seam['kind'], 'stitched')
                self.assertEqual(seam['name'], g.pieces[0].buttons[0].id if thread is None else g.tacks[0].id)
                pair, = cloth.read(seam['pairs'])
                np.testing.assert_array_equal(mesh.vertex_piece[pair], [0, 1])
                if thread:
                    np.testing.assert_allclose(cloth.read(seam['restLength']), [thread])
                else:
                    self.assertNotIn('restLength', seam)
                    self.assertFalse(any('current client' in w for w in warnings))

    def test_resized_shirt_keeps_collar_tacks_and_the_placket_free_between_buttons(self):
        self.assertEqual(bpy.ops.designblender.add_starter(kind="shirt", use_guides=False), {"FINISHED"})
        root = state.root(bpy.context)
        bpy.ops.mesh.primitive_cylinder_add(radius=.095, depth=.52, location=(0, 0, 1.12))
        target = bpy.context.object
        bpy.context.scene.designblender.body = target
        bpy.context.view_layer.update()
        skin = body.read(bpy.context, target)
        g = store.load(root)
        mesh, start, _ = shape_object.starting_shape(root, g)
        data, _ = solver.cloth_input(g, mesh, start)
        start_clearance.prepare([(root.name, data, False)], [skin])
        shape_object.move(shape_object.find(root), _drape(data, skin))
        root.scale = target.scale = (1.5,) * 3
        target.location *= 1.5
        bpy.context.view_layer.update()
        shape_object.apply_size(root)
        cloth, warnings = self._export(root, body.read(bpy.context, target))
        g = store.load(root)
        seams = {s['id']: s for s in cloth.extension['seams']}

        def chart(pid):
            index = next(i for i, p in enumerate(cloth.extension['pieces']) if p['id'] == pid)
            own = cloth.triangle_piece == index
            return cloth.triangles[own], cloth.corner_rest[own]

        def check_nearest(pid, mark, particle):
            faces, flat = chart(pid)
            distances = np.linalg.norm(flat - mark, axis=2)
            self.assertIn(particle, faces)
            # The saved float32 chart can round two equally near points differently.
            self.assertAlmostEqual(distances[faces == particle].min(), distances.min(), delta=1e-7)

        def midway(pid, mark):
            faces, flat = chart(pid)
            face, foot, _ = measure.nearest_triangle(mark, flat)
            np.testing.assert_allclose(foot, mark, atol=1e-7)
            return set(faces[face])

        joined = set()
        front = []
        for a, pa, b, pb, name in buttons.fastened_pairs(g):
            seam = seams[name]
            self.assertEqual(seam['kind'], 'stitched')
            pair, = cloth.read(seam['pairs'])
            check_nearest(a, pa, pair[0])
            check_nearest(b, pb, pair[1])
            joined.add(tuple(pair))
            if g.piece(a).name == "Right Front":
                front.append((pa, pb))
        self.assertEqual(len(joined), 7)
        self.assertEqual(len(g.tacks), 4)
        for tack in g.tacks:
            seam = seams[tack.id]
            self.assertEqual(seam['kind'], 'stitched')
            pair, = cloth.read(seam['pairs'])
            for (piece, mark), particle in zip(tacks.ends(g, tack), pair):
                check_nearest(piece.id, mark.position, particle)
            np.testing.assert_allclose(cloth.read(seam['restLength']), [.004])
            joined.add(tuple(pair))
        self.assertEqual(len(joined), 11)
        self.assertEqual(sum('current client' in w and 'thread' in w for w in warnings), 1)
        saved = {tuple(sorted(pair)) for seam in cloth.extension['seams'] if seam['kind'] == 'stitched'
                 for pair in cloth.read(seam['pairs'])}
        self.assertEqual(saved, {tuple(sorted(pair)) for pair in joined})
        self.assertEqual(len(front), 6)
        ids = {p.name: p.id for p in g.pieces}
        front = np.array(sorted(front, key=lambda pair: pair[0][1]))
        for a, b in (front[:-1] + front[1:]) / 2:
            self.assertTrue(midway(ids["Right Front"], a).isdisjoint(midway(ids["Left Front"], b)))
