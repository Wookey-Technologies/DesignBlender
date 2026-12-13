# SPDX-License-Identifier: Apache-2.0
"""Check Version 1 stitches in the decoded file, including the selected body."""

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
from designblender.export import sansar, sansar_glb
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
            _, payload = sansar_glb.verify_garment_glb(path.read_bytes())
        # Undo the default facing rotation for comparison with the scene.
        points = np.array(payload.arranged) * (-1., -1., 1.)
        faces = np.array(payload.triangles).reshape(-1, 3)
        self.assertFalse(checks.check_cloth_crossings(points, faces).count)
        self.assertFalse(checks.check_surface_crossings(points, faces, skin.positions, skin.triangles).count)
        self.assertFalse(checks.check_body_penetration(skin.positions, skin.triangles, points).count)
        return payload, warnings

    def test_stitches_just_past_a_solid_tip_must_clear_it_even_between_vertices(self):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(-.044, .06, .005))
        target = bpy.context.object
        target.dimensions = (.16, .034, .004)
        bpy.context.scene.designblender.body = target
        bpy.context.view_layer.update()
        skin = body.read(bpy.context, target)
        for thread in (None, .010):
            with self.subTest(thread=thread):
                g, mesh, start = _panels(.020, .010, (.04, .06), thread)
                data, _ = solver.cloth_input(g, mesh, start)
                pos = _drape(data, skin)
                self.assertFalse(checks.check_surface_crossings(pos, mesh.triangles, skin.positions, skin.triangles).count)
                root = store.create(bpy.context, g)
                bpy.context.scene.designblender.garment = root
                shape_object.show(root, mesh, pos)
                payload, warnings = self._export(root, skin)
                if thread is None:
                    marks = {}
                    for particle, corner in zip(payload.triangles, payload.corner_rest):
                        marks.setdefault(particle, set()).add(corner)
                    self.assertEqual(sum(len(positions) > 1 for positions in marks.values()), 1)
                else:
                    self.assertTrue(any(g.tacks[0].id in w and "left out" in w for w in warnings))
                    self.assertEqual(len(payload.triangles), mesh.triangles.size)

    def test_a_solid_between_the_panels_blocks_the_button_before_writing(self):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(.04, .06, .005))
        target = bpy.context.object
        target.dimensions = (.16, .16, .004)
        bpy.context.scene.designblender.body = target
        g, mesh, pos = _panels(.020, .010, (.04, .06))
        root = store.create(bpy.context, g)
        bpy.context.scene.designblender.garment = root
        shape_object.show(root, mesh, pos)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "blocked.glb")
            with self.assertRaisesRegex(sansar.ExportError, "cannot close the button safely"):
                sansar_export.export(bpy.context, root, str(path))
            self.assertFalse(path.exists())

    def test_stretch_limit_uses_the_treated_corner_lengths_in_the_glb(self):
        for shrink, mark, gap, length in ((50., (.012, .038), .009, .009), (-110., (.04, .06), .004, None)):
            with self.subTest(shrink=shrink):
                g, mesh, pos = _panels(.016, gap, mark, length)
                for piece in g.pieces:
                    piece.shrink_warp = piece.shrink_weft = shrink
                pos[:, :2] *= 1 - shrink / 100
                result = sansar.prepare(g, mesh, pos)
                self.assertIsNotNone(result.texture_mesh)
                bpy.context.view_layer.update()
                doc, binary = sansar_export._export_render_glb(bpy.context, result)
                _, payload = sansar_glb.verify_garment_glb(sansar.finish_glb(result, doc, binary))
                rest = np.array(payload.corner_rest).reshape(-1, 3, 3)[:, :, :2]
                drape = np.array(payload.arranged)[np.array(payload.triangles).reshape(-1, 3)]
                gradient = np.linalg.inv(rest[:, 1:] - rest[:, :1]) @ (drape[:, 1:] - drape[:, :1])
                self.assertLessEqual(np.linalg.svd(gradient, compute_uv=False).max(), 2.)

    def test_resized_shirt_joins_both_marks_and_keeps_the_placket_free_between_buttons(self):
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
        payload, warnings = self._export(root, body.read(bpy.context, target))
        self.assertFalse(any('left out a tack' in w for w in warnings))
        g = store.load(root)
        mesh, _, _ = shape_object.starting_shape(root, g)
        pieces = [g.piece(pid) for pid in mesh.pieces]
        _, offsets, width, height, _ = sansar._pack_pattern(pieces, mesh)
        flat = np.array(payload.corner_rest).reshape(-1, 3, 3)[:, :, :2] + (width / 2, height / 2)
        faces = np.array(payload.triangles).reshape(-1, 3)

        def particles_at_mark(pid, mark):
            # Corner coordinates are stored as float32, even on narrow triangles.
            point = offsets[mesh.pieces.index(pid)] + mark
            return set(faces[np.linalg.norm(flat - point, axis=2) < 1e-7])

        def midway(pid, mark):
            point = offsets[mesh.pieces.index(pid)] + mark
            face, foot, _ = measure.nearest_triangle(point, flat)
            np.testing.assert_allclose(foot, point, atol=1e-7)
            return set(faces[face])

        joined = set()
        front = []
        for a, pa, b, pb, _ in buttons.fastened_pairs(g):
            left, right = particles_at_mark(a, pa), particles_at_mark(b, pb)
            self.assertEqual(left, right)
            self.assertEqual(len(left), 1)
            joined.update(left)
            if g.piece(a).name == "Right Front":
                front.append((pa, pb))
        self.assertEqual(len(joined), 7)
        self.assertEqual(len(front), 6)
        ids = {p.name: p.id for p in pieces}
        front = np.array(sorted(front, key=lambda pair: pair[0][1]))
        for a, b in (front[:-1] + front[1:]) / 2:
            self.assertTrue(midway(ids["Right Front"], a).isdisjoint(midway(ids["Left Front"], b)))
