# SPDX-License-Identifier: Apache-2.0
"""Changes of piece along one continuous seam."""
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import bmesh
import bpy
import numpy as np

import designblender
import dressing
from designblender import solver
from designblender.blender import (animation_cache, body, check_tools, drape_run, finish_animation, finished_mesh,
                                   seam_view, shape_object, start_clearance, state, store, zipper_mesh)
from designblender.blender.delaunay import cdt
from designblender.core import document, editing, lines, meshing, placement, sewing


def strips(left, right, *, spacing=.028, join=True):
    """Lengths in mm, with both walks starting at the bottom."""
    g = document.new_garment('Side opening')
    g.particle_distance = spacing
    sides = []
    for k, lengths in enumerate((left, right)):
        spans, previous, height = [], None, 0.
        for i, length in enumerate(lengths):
            size = length / 1000
            piece = editing.add_rectangle(g, f'Strip {k}-{i}', (0, 0), (.07, size))
            piece.placement = document.Placement(location=(.035 if k else -.035, height + size / 2, 0))
            if join and previous:
                sewing.add_seam(g, [document.Span(previous.outline[2].id)],
                                [document.Span(piece.outline[0].id, 1, 0)])
            spans.append(document.Span(piece.outline[3].id, 1, 0) if k
                         else document.Span(piece.outline[1].id))
            previous, height = piece, height + size
        sides.append(spans)
    seam = sewing.add_seam(g, *sides)
    sewing.set_zipper(g, [seam.id])
    return g


class BandZipperTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        state.selection.clear()
        self.context = bpy.context

    def install(self, g, *, previous=False):
        root = store.create(self.context, g)
        self.context.scene.designblender.garment = root
        root.designblender_finish.density = 0
        if not previous:
            return root, shape_object.sync(root, g)
        mesh = meshing.build(g, cdt, match_breaks=False)
        self.assertEqual(sum(c.seam == g.seams[-1].id for c in mesh.chains), 3)
        self.assertNotEqual(len(mesh.rest), len(meshing.build(g, cdt).rest))
        positions = np.empty((len(mesh.rest), 3))
        for i, piece in enumerate(g.pieces):
            own = mesh.vertex_piece == i
            positions[own] = shape_object.placed_positions(root, g, piece, mesh.rest[own])
        return root, shape_object.show(root, mesh, positions)

    def reopen(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = str(Path(folder.name, 'cloth.blend'))
        bpy.ops.wm.save_as_mainfile(filepath=path)
        bpy.ops.wm.open_mainfile(filepath=path, load_ui=False)
        root = state.root(self.context)
        return root, shape_object.find(root)

    def test_apply_size_at_exact_cutoff_keeps_saved_cloth_and_next_start(self):
        root, obj = self.install(strips([180, 50], [181, 49], spacing=.02))
        before = shape_object.read(obj)
        root.scale = (1.25,) * 3
        self.assertEqual(bpy.ops.designblender.apply_size(), {'FINISHED'})
        root, obj = self.reopen()
        after = shape_object.read(obj)
        np.testing.assert_allclose(after.rest, before.rest * 1.25, atol=2e-8)
        np.testing.assert_array_equal(after.topology['triangles'], after.triangles)
        g = store.load(root)
        check_tools._check_shape(root, g)
        mesh, positions, _ = shape_object.starting_shape(root, g)
        self.assertEqual(len(mesh.chains), 4)
        np.testing.assert_allclose(positions, before.positions * 1.25, atol=2e-7)

    def test_size_refuses_a_change_in_vertex_order_before_writing(self):
        g = strips([180, 50], [181, 49])
        root, obj = self.install(g)
        root.scale = (1.25,) * 3
        data, text = obj.data, root[store.PROPERTY]
        original = meshing.build(g, cdt)
        editing.scale_garment(g, 1.25)
        changed = meshing.build(g, cdt)
        changed.rest[[0, 1]] = changed.rest[[1, 0]]
        with patch.object(meshing, 'build', side_effect=[original, changed]):
            with self.assertRaises(placement.PlacementError):
                shape_object.apply_size(root)
        self.assertIs(obj.data, data)
        self.assertEqual(root[store.PROPERTY], text)
        np.testing.assert_array_equal(root.scale, (1.25,) * 3)

    def test_follow_old_recording_on_triangles_and_quads(self):
        g = strips([182.78, 50], [182.60, 50])
        root, obj = self.install(g, previous=True)
        points = shape_object.local_positions(obj)
        cache = animation_cache.writer(len(points))
        try:
            cache.append(points)
            cache.append(points + (0, 0, .01))
        finally:
            cache.close()
        animation_cache.attach(root, obj, cache, 1, [])
        root, obj = self.reopen()
        for topology in ('TRIANGLES', 'QUADS'):
            with self.subTest(topology=topology):
                settings = root.designblender_finish
                settings.topology, settings.quad_size = topology, .028
                settings.thickness, settings.density = False, 0
                result, opened = finish_animation.follow(root)
                self.assertEqual(opened, 0)
                saved = animation_cache.record(result)
                for frame in (1, 2):
                    pose = animation_cache.sample(result, Path(saved['path']), 1, frame)
                    np.testing.assert_allclose(pose[:, 2], (frame - 1) * .01, atol=1e-7)
                    np.testing.assert_allclose(np.ptp(pose, axis=0)[:2], (.14, .23278), atol=.0002)

    def test_old_hand_cut_pocket_stays_open(self):
        g = strips([182.78, 50], [182.60, 50])
        pocket = editing.add_rectangle(g, 'Pocket', (0, 0), (.2, .2))
        pocket.placement = document.Placement(location=(.4, .15, 0))
        root, obj = self.install(g, previous=True)
        bm = bmesh.new()
        try:
            bm.from_mesh(obj.data)
            vertex = min(bm.verts, key=lambda v: (v.co.x - .4)**2 + (v.co.y - .15)**2)
            center = np.array(vertex.co)
            bmesh.ops.delete(bm, geom=[vertex], context='VERTS')
            bm.to_mesh(obj.data)
        finally:
            bm.free()
        root, obj = self.reopen()
        result, opened = finished_mesh.create(root, store.load(root))
        self.assertEqual(opened, 0)
        pocket_points = lambda o: [v.co[:] for v in o.data.vertices if v.co.x > .2]
        points = pocket_points(result)
        self.assertEqual(len(points), len(pocket_points(obj)))
        self.assertGreater(np.linalg.norm(points - center, axis=1).min(), .01)

    def test_reinforced_seam_shares_one_cut_through_the_backing(self):
        g = strips([100, 50], [101, 49])
        seam = g.seams[-1]
        sewing.set_zipper(g, [seam.id], enabled=False)
        support = editing.add_rectangle(g, 'Backing', (0, 0), (.08, .17))
        lines.add_line(g, support.id, [(.04, .01), (.04, .16)])
        line = support.lines[0].edges[0].id
        sewing.add_seam(g, seam.a, [document.Span(line)])
        sewing.add_seam(g, seam.b, [document.Span(line)])
        document.validate(g)
        for reverse in (False, True):
            if reverse:
                for side in (g.seams[-1].a, g.seams[-1].b):
                    side[:] = [document.Span(s.edge, s.end, s.start) for s in reversed(side)]
            mesh = meshing.build(g, cdt)
            runs = [c for c in mesh.chains if c.seam == seam.id]
            self.assertEqual([len(c.a) for c in runs], [5, 3])
            self.assertEqual(len(mesh.edge_vertices[line]), 7)
            self.assertFalse(sewing.crowded_pieces(g, mesh))

    def test_flip_preserves_both_joins_beside_a_short_section(self):
        g = strips([100, 20, 100], [100.8, 20.19, 99.01])
        seam = g.seams[-1]
        pairs = [(0, 3), (1, 4), (2, 5)]
        for expected in (pairs, pairs[::-1]):
            mesh = meshing.build(g, cdt)
            self.assertEqual([(mesh.vertex_piece[c.a[0]], mesh.vertex_piece[c.b[0]])
                              for c in mesh.chains if c.seam == seam.id], expected)
            sewing.flip_zipper(g, [seam.id])

    def test_slider_stays_on_last_sewn_pair_before_a_gap(self):
        g = strips([180, 50], [181, 49], join=False)
        for i in (1, 3):
            p = g.pieces[i]
            p.placement.location = (p.placement.location[0], .245, 0)
        g.seams[-1].zipper.closed = .79
        root, obj = self.install(g)
        mesh, positions, _ = shape_object.starting_shape(root, g)
        run, = sewing.sewn_runs(g, mesh)
        stop = positions[[run.a[-1], run.b[-1]]].mean(axis=0)
        slider = shape_object.local_positions(zipper_mesh.find(root))[-40:-32].mean(axis=0)
        np.testing.assert_allclose(slider[:2], stop[:2], atol=1e-7)

    def _small_skirt(self):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=12, location=(0, 0, .82))
        target = self.context.object
        target.scale = (.064, .044, .17)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        self.context.scene.designblender.body = target
        g = document.new_garment('Lined skirt')
        g.particle_distance = .028
        r = math.sqrt(.5)
        for i, (name, height) in enumerate(zip(('Front', 'Back', 'Front band', 'Back band'),
                                                (.14, .1405, .042, .042))):
            p = editing.add_rectangle(g, name, (0, 0), (.18, height))
            p.placement = document.Placement(location=(0., .06 if i % 2 else -.06, .8 if i < 2 else .897),
                                             rotation=(0., 0., r, r) if i % 2 else (r, r, 0., 0.))
        front, back, a, b = g.pieces
        for p, i, q, j in ((a, 0, front, 2), (b, 0, back, 2), (back, 1, front, 3), (b, 1, a, 3)):
            sewing.add_seam(g, [document.Span(p.outline[i].id)], [document.Span(q.outline[j].id, 1, 0)])
        seam = sewing.add_seam(g, [document.Span(p.outline[1].id) for p in (front, a)],
                               [document.Span(p.outline[3].id, 1, 0) for p in (back, b)])
        sewing.set_zipper(g, [seam.id])
        return self._line(g), seam.id

    def _line(self, g):
        root, _ = self.install(g)
        state.selection.update(p.id for p in g.pieces)
        area = next(a for a in self.context.screen.areas if a.type == 'VIEW_3D')
        with self.context.temp_override(area=area):
            self.assertEqual(bpy.ops.designblender.add_layer_inside(), {'FINISHED'})
        return root

    def test_one_simulate_closes_lined_skirt_around_a_body(self):
        root, zipper = self._small_skirt()
        g = store.load(root)
        self.assertEqual(len(g.pieces), 8)
        for match, count in ((False, 3), (True, 2)):
            mesh = meshing.build(g, cdt, match_breaks=match)
            self.assertEqual(sum(c.seam == zipper for c in mesh.chains), count)
        result = dressing.simulate(self.context, close=300, hang=0)
        self.assertFalse(result.refused, result)
        display = seam_view.current(self.context)
        self.assertEqual(display.measure.summary(display.gaps), 'All seams are closed')
        dressing.inspect(self.context, root, result, ring=((0, 0, .82), (0, 0, 1)))
        self.assertFalse(result.problems, result)
        self.assertFalse(result.worn, result)

    def _prepare_skirt(self, root, seed=None):
        scene = self.context.scene
        scene.designblender_simulation.gravity = False
        skin = body.read(self.context, scene.designblender.body)
        run = SimpleNamespace()
        drape_run.prepare(run, root, [skin], scene.designblender_simulation)
        drape_run.resize(run)
        if seed is not None:
            points = run.data.positions
            run.data.positions = points + np.random.default_rng(seed).normal(0, 1e-7, points.shape)
        start_clearance.prepare([(root.name, run.data, False)], [skin])
        return run, skin

    def _check_weld(self, root, *, seed=None, steps=300):
        run, skin = self._prepare_skirt(root, seed)
        sim = solver.backend().start(run.data, [skin], gravity=0.)
        try:
            for _ in range(steps):
                sim.step(1 / 120)
                if sim.sewn():
                    break
            self.assertTrue(sim.sewn())
            points = sim.positions()
        finally:
            sim.close()
        for a, b in run.data.seams:
            np.testing.assert_array_equal(points[a], points[b])
        return run.mesh_data, points

    def test_refined_skirt_repeats_when_body_faces_are_reordered(self):
        root, _ = self._small_skirt()
        g = store.load(root)
        g.particle_distance = .021
        store.save(root, g)
        run, skin = self._prepare_skirt(root)

        def simulate(surface):
            sim = solver.backend().start(run.data, [surface], gravity=0.)
            try:
                for _ in range(50):
                    sim.step(1 / 120)
                return sim.positions().view(np.uint64)
            finally:
                sim.close()

        # Blender can enumerate the same sphere's polygons in a different order.
        target = self.context.scene.designblender.body
        bm = bmesh.new()
        try:
            bm.from_mesh(target.data)
            bm.faces.index_update()
            bm.faces.sort(key=lambda f: -f.index)
            bm.to_mesh(target.data)
        finally:
            bm.free()
        self.context.view_layer.update()
        reordered = body.read(self.context, target)
        self.assertFalse(np.array_equal(skin.triangles, reordered.triangles))
        np.testing.assert_array_equal(simulate(skin), simulate(reordered))

    def test_change_spacing_after_lining_then_sew_without_gravity(self):
        root, _ = self._small_skirt()
        for spacing in (.021, .040):
            with self.subTest(spacing=spacing):
                g = store.load(root)
                g.particle_distance = spacing
                store.save(root, g)
                self._check_weld(root)

    def test_lined_skirt_welds_from_noisy_starts(self):
        root, _ = self._small_skirt()
        for spacing, seed in ((.021, 0), (.028, 5), (.040, 4)):
            with self.subTest(spacing=spacing, seed=seed):
                g = store.load(root)
                g.particle_distance = spacing
                store.save(root, g)
                self._check_weld(root, seed=seed)

    def test_lined_skirt_welds_with_panels_farther_apart(self):
        root, _ = self._small_skirt()
        cloth = shape_object.find(root)
        points = shape_object.read(cloth).positions.copy()
        points[:, 1] += np.sign(points[:, 1]) * .05
        shape_object.move(cloth, points)
        self._check_weld(root)

    def test_lined_skirt_welds_only_the_closed_part_of_the_zipper(self):
        root, zipper = self._small_skirt()
        state.selection.clear()
        state.selection.add(zipper)
        self.context.scene.designblender_zipper.closed = .9
        for seed in (None, 5):
            with self.subTest(seed=seed):
                mesh, points = self._check_weld(root, seed=seed, steps=400)
                _, band = [c for c in mesh.chains if c.seam == zipper]
                self.assertEqual(len(band.a), 3)
                np.testing.assert_array_equal(points[band.a[:2]], points[band.b[:2]])
                self.assertFalse(np.array_equal(points[band.a[-1]], points[band.b[-1]]))

    def test_raised_lined_band_welds_before_and_after_refining(self):
        root, _ = self._small_skirt()
        cloth = shape_object.find(root)
        shape = shape_object.read(cloth)
        points = shape.positions.copy()
        # Raise both halves of the band and their lining by 5 mm.
        points[np.isin(shape.vertex_piece, [2, 3, 6, 7]), 2] += .005
        shape_object.move(cloth, points)
        self._check_weld(root)
        g = store.load(root)
        g.particle_distance = .021
        store.save(root, g)
        self._check_weld(root)
        self._check_weld(root, seed=7)

    def test_full_length_lined_skirt_welds_without_gravity(self):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=20, location=(0, 0, .92))
        target = self.context.object
        target.scale = (.18, .128, .38)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        self.context.scene.designblender.body = target
        g = document.new_garment('A-line skirt')
        g.particle_distance = .028
        r = math.sqrt(.5)
        for i, name in enumerate(('Front', 'Back', 'Front band', 'Back band')):
            sign = 1 if i % 2 else -1
            x = sign * .4
            if i < 2:
                outline = np.array([(-.36, -.27), (.36, -.27), (.225, .27), (-.225, .27)])
                p = editing.add_polygon(g, name, outline + (x, 0))
                right, left = p.outline[1].id, p.outline[3].id
                opening = .183 / math.hypot(.135, .54)
                editing.split_edge(g, right, 1 - opening)
                editing.split_edge(g, left, opening)
            else:
                p = editing.add_rectangle(g, name, (x - .225, .32), (x + .225, .37))
            p.placement = document.Placement(location=(0., sign * .17, .8 if i < 2 else 1.115),
                                             rotation=(0., 0., r, r) if i % 2 else (r, r, 0., 0.))
        front, back, a, b = g.pieces
        for p, i, q, j in ((a, 0, front, 3), (b, 0, back, 3), (front, 1, back, 5),
                           (back, 1, front, 5), (back, 2, front, 4), (b, 1, a, 3)):
            sewing.add_seam(g, [document.Span(p.outline[i].id)], [document.Span(q.outline[j].id, 1, 0)])
        seam = sewing.add_seam(g, [document.Span(front.outline[2].id), document.Span(a.outline[1].id)],
                               [document.Span(back.outline[4].id, 1, 0), document.Span(b.outline[3].id, 1, 0)])
        sewing.set_zipper(g, [seam.id], width=.007)
        self._check_weld(self._line(g))
