# SPDX-License-Identifier: Apache-2.0
import copy
import math
from pathlib import Path
import unittest

import bpy
import numpy as np

import designblender
from designblender import solver
from designblender.blender import elastic_tools, pattern_editor, state, store
from designblender.blender.delaunay import cdt
from designblender.core import checks, document as d, editing, elastic, lines, meshing, sewing, sizes
from designblender.export import sansar_v3
from designblender.solver.sansar_clothfit import _search_radius
import test_fit
from test_fabrics import run
from test_folds import strip
from held_bands import cuff, four_legged_body, rotation, skirt
from small_details import pattern
from samples import add_rectangle
import measure_fit
from tangles import crossings

STEP = 1 / 120


def panel(distance=.02):
    g = d.new_garment('Treatments')
    g.particle_distance = distance
    p = editing.add_rectangle(g, 'Panel', (0, 0), (.12, .08))
    return g, p


def flat(g):
    mesh = meshing.build(g, cdt)
    xyz = np.column_stack((mesh.rest, np.ones(len(mesh.rest))))
    return mesh, solver.cloth_input(g, mesh, xyz)[0]


class TreatmentSolverTest(unittest.TestCase):
    @unittest.skipUnless((Path(__file__).resolve().parents[2] / 'build/main_clothfit.py').exists(),
                         'Build the main comparison library as described in native/ELASTIC.md')
    def test_untreated_steps_are_bitwise_identical_to_main(self):
        from held_bands import cylinder
        result = measure_fit.unchanged(cylinder())
        self.assertTrue(result['bitwise_identical'])
        self.assertEqual(result['steps'], 600)

    def test_gathered_waistband_on_upright_and_tilted_nonhuman_body(self):
        for nonhuman in (False, True):
            body = four_legged_body() if nonhuman else None
            g, mesh, data, body = skirt(distance=.025, body=body, height=.12,
                                        flare=.12, ease=.12, offset=.01)
            g.attachments.clear()
            elastic.set_edges(g, [p.outline[2].id for p in g.pieces], 75, 8)
            data, _ = solver.cloth_input(g, mesh, data.positions)
            if nonhuman:
                matrix = rotation(55)
                data.positions = data.positions @ matrix.T
                body = solver.Body(body.positions @ matrix.T, body.triangles)
            self.assertFalse(data.holds)
            sim = solver.backend().start(data, [body], gravity=0)
            ids = [mesh.edge_vertices[p.outline[2].id] for p in g.pieces]
            def waist(points):
                return sum(np.linalg.norm(np.diff(points[part], axis=0), axis=1).sum() for part in ids)
            start = waist(data.positions)
            try:
                for step in range(720):
                    sim.step(STEP)
                    if step % 60 == 59:
                        points = sim.positions()
                        self.assertEqual(checks.check_body_penetration(body.positions, body.triangles, points).count, 0)
                        unique, remap = np.unique(points, axis=0, return_inverse=True)
                        self.assertEqual(crossings(unique, remap[mesh.triangles]), 0)
                end = waist(sim.positions())
                print('nonhuman', nonhuman, 'waist before/after (m)', start, end, flush=True)
                self.assertTrue(sim.sewn())
                self.assertLess(end, start - .03)
            finally:
                sim.close()

    def test_elastic_cuff_grips_an_oval_horizontal_limb_without_body_holds(self):
        g, mesh, old, body = cuff()
        g.attachments.clear()
        p = g.pieces[0]
        elastic.set_edges(g, [p.outline[i].id for i in (0, 2)], 80, 4)
        old.positions[:, 1] *= .75
        old.positions[:, 2] = .9 + (old.positions[:, 2]-.9)*1.2
        body.positions[:, 1] *= .75
        body.positions[:, 2] = .9 + (body.positions[:, 2]-.9)*1.2
        data, _ = solver.cloth_input(g, mesh, old.positions)
        self.assertFalse(data.holds)
        sim = solver.backend().start(data, [body])
        ids = np.unique(np.concatenate([mesh.edge_vertices[p.outline[i].id] for i in (0, 2)]))
        try:
            for step in range(720):
                sim.step(STEP)
                if step % 60 == 59:
                    points = sim.positions()
                    self.assertEqual(checks.check_body_penetration(body.positions, body.triangles, points).count, 0)
                    unique, remap = np.unique(points, axis=0, return_inverse=True)
                    self.assertEqual(crossings(unique, remap[mesh.triangles]), 0)
            points = sim.positions()
            radius = np.linalg.norm((points[ids, 1:]-(0, .9)) / (.07*.75, .07*1.2), axis=1)
            self.assertLess(radius.mean(), 1.10)
            self.assertLess(abs(points[:, 0].mean()-data.positions[:, 0].mean()), .01)
            self.assertTrue(sim.sewn())
            print('oval cuff mean radius / body radius', radius.mean(), flush=True)
        finally:
            sim.close()

    def test_turned_grain_shrinks_only_warp_without_changing_outline(self):
        g, p = panel()
        p.grain = math.pi / 2
        p.shrink_warp = 20
        g.fabrics[0].bend_warp = g.fabrics[0].bend_weft = .03
        original = copy.deepcopy(p.points)
        mesh, data = flat(g)
        end = run(data, 1200, gravity=0)
        lengths = [np.linalg.norm(np.diff(end[mesh.edge_vertices[e.id]], axis=0), axis=1).sum()
                   for e in p.outline]
        print('turned warp edge lengths', lengths, flush=True)
        np.testing.assert_allclose(lengths, (.096, .08, .096, .08), atol=.0005, rtol=0)
        self.assertEqual(p.points, original)

    def test_interfacing_changes_stretch_and_bending_without_a_new_document_fabric(self):
        g, p = panel(.01)
        g.fabrics[0].bend_warp = g.fabrics[0].bend_weft = .0003
        mesh, plain = flat(g)
        p.interfacing = d.Interfacing(3, 100)
        _, stiff = flat(g)
        self.assertEqual(len(g.fabrics), 1)
        assigned = stiff.fabrics[stiff.triangle_fabric[0]]
        self.assertEqual(assigned.stretch_warp, 3 * plain.fabrics[0].stretch_warp)
        self.assertEqual(assigned.shear, 3 * plain.fabrics[0].shear)
        self.assertEqual((assigned.density, assigned.thickness), (g.fabrics[0].density, g.fabrics[0].thickness))
        for data in (plain, stiff):
            data.locked[:] = mesh.rest[:, 0] < -.01999
        tip = mesh.rest[:, 0] > .05999
        ends = [run(data, 1800) for data in (plain, stiff)]
        sag = [1 - end[tip, 2].mean() for end in ends]
        print('plain/interfaced deflection (m)', sag, flush=True)
        self.assertGreater(sag[0], sag[1] + .01)

    def test_shrinkage_interfacing_and_elastic_with_live_fit_folds_and_seams(self):
        for kind, gap in (('line', 0), ('seam', 0), ('seam', .006), ('seam', .025)):
            g, mesh, data = strip(kind, angle=.7, gap=gap, distance=.02)
            for p in g.pieces:
                p.grain = .4
                p.shrink_warp, p.shrink_weft = 5, -3
                p.interfacing = d.Interfacing(2, 5)
            elastic.set_edges(g, [g.pieces[0].outline[0].id], 85, .2)
            data, _ = solver.cloth_input(g, mesh, data.positions)
            with self.subTest(kind=kind, gap=gap):
                test_fit.RestSizeTest.compare(self, g, mesh, data, 1.03)

    def test_shrinkage_fit_with_dart_hole_mixed_fabrics_and_particle_distances(self):
        g = pattern('dart20', .03)
        p = g.pieces[0]
        p.shrink_warp, p.shrink_weft, p.grain = 4, -2, .7
        p.interfacing = d.Interfacing(2, 8)
        hole = lines.add_rectangle(g, p.id, (.20, .20), (.26, .26))
        lines.set_hole(g, [hole], True)
        g.seams.append(d.Seam(g.new_id('seam'), [d.Span(p.outline[1].id)], [d.Span(p.outline[2].id, 1, 0)]))
        q = add_rectangle(g, 'Pocket', .1, .12)
        q.particle_distance, q.state = .02, 'frozen'
        fabric = copy.deepcopy(g.fabrics[0])
        fabric.id = g.new_id('fabric')
        fabric.stretch_warp *= 2
        fabric.density *= .5
        g.fabrics.append(fabric)
        q.fabric = fabric.id
        mesh = meshing.build(g, cdt)
        xyz = np.column_stack((mesh.rest * .95, np.ones(len(mesh.rest))))
        xyz[:, 2] += .03 * np.sin(mesh.rest[:, 0] * 10) * np.cos(mesh.rest[:, 1] * 7)
        xyz[mesh.vertex_piece == 1, 0] += .5
        data, _ = solver.cloth_input(g, mesh, xyz)
        test_fit.RestSizeTest.compare(self, g, mesh, data, .95)

    def test_shrunk_piece_seam_keeps_point_for_point_correspondence(self):
        g, mesh, initial = strip('seam', angle=0, distance=.02)
        p = g.pieces[1]
        p.shrink_warp = 15
        elastic.set_edges(g, [p.outline[3].id], 80, .2)
        data, _ = solver.cloth_input(g, mesh, initial.positions)
        self.assertEqual([(len(a), len(b)) for a, b in data.seams], [(len(c.a), len(c.b)) for c in mesh.chains])
        end = run(data, 240, gravity=0)
        for a, b in data.seams:
            np.testing.assert_array_equal(end[a], end[b])

    def test_shrinkage_gathers_an_active_neighbor_without_elastic(self):
        g, mesh, old = strip('seam', angle=0, distance=.02)
        g.pieces[0].state = 'active'
        g.pieces[1].shrink_warp = 15
        xyz = old.positions.copy()
        xyz[:, 2] += .001 * np.sin(xyz[:, 0] * 37)
        data, _ = solver.cloth_input(g, mesh, xyz)
        self.assertFalse(data.elastics)
        end = run(data, 1200, gravity=0)
        a, b = data.seams[0]
        np.testing.assert_array_equal(end[a], end[b])
        length = np.linalg.norm(np.diff(end[a], axis=0), axis=1).sum()
        self.assertLess(length, .057)
        self.assertGreater(length, .051)
        unique, remap = np.unique(end, axis=0, return_inverse=True)
        self.assertEqual(crossings(unique, remap[mesh.triangles]), 0)

    def test_partial_internal_elastic_has_exact_endpoints_and_frozen_elastic_does_nothing(self):
        g, p = panel(.02)
        lid = lines.add_line(g, p.id, [(.02, .04), (.10, .04)])
        eid = p.lines[0].edges[0].id
        item = elastic.set_edges(g, [eid], 75, 2)
        item.spans = [d.Span(eid, .23, .71)]
        mesh, data = flat(g)
        springs = np.array(data.elastics)
        self.assertGreater(len(springs), 0)
        self.assertAlmostEqual(springs[:, 2].sum(), .08 * (.71-.23) * .75, places=9)
        for a, b, relaxed, stiffness in data.elastics:
            self.assertAlmostEqual(stiffness * (relaxed / .75 - relaxed), 2)
        p.state = 'frozen'
        mesh, data = flat(g)
        self.assertEqual(data.elastics, [])
        end = run(data, 5)
        np.testing.assert_array_equal(end, data.positions)

    def test_curved_elastic_pull_at_pattern_length_is_independent_of_sampling(self):
        for distance in (.005, .01, .02):
            g, p = panel(distance)
            edge = p.outline[2]
            editing.set_curved(g, edge.id, True)
            editing.set_handles(g, edge.id, (-.03, .015), (.03, .015))
            elastic.set_edges(g, [edge.id], 80, 3)
            mesh, data = flat(g)
            for a, b, relaxed, stiffness in data.elastics:
                length = np.linalg.norm(mesh.rest[a]-mesh.rest[b])
                self.assertAlmostEqual(stiffness * (length-relaxed), 3, places=12)

    def test_only_shrinkage_requests_intrinsic_rest_corners(self):
        g, p = panel()
        p.grain = .713
        elastic.set_edges(g, [p.outline[0].id])
        p.interfacing = d.Interfacing()
        _, data = flat(g)
        self.assertFalse(data.metric_rest)
        p.shrink_weft = .000000001
        _, data = flat(g)
        self.assertTrue(data.metric_rest)

    def test_collision_search_follows_the_shrunk_spacing(self):
        g, p = panel()
        before = _search_radius(flat(g)[1])
        p.shrink_warp = p.shrink_weft = 40
        self.assertAlmostEqual(_search_radius(flat(g)[1]), .6 * before)

    def test_elastic_alone_preserves_the_center_of_mass(self):
        g, p = panel()
        elastic.set_edges(g, [e.id for e in p.outline], 80, .5)
        mesh, data = flat(g)
        corners = data.rest[data.triangles]
        area = np.abs(np.cross(corners[:, 1]-corners[:, 0], corners[:, 2]-corners[:, 0])) / 2
        masses = np.zeros(len(data.rest))
        for k in range(3):
            np.add.at(masses, data.triangles[:, k], area / 3)
        end = run(data, 600, gravity=0)
        np.testing.assert_allclose(np.average(end, axis=0, weights=masses),
                                   np.average(data.positions, axis=0, weights=masses), atol=1e-9, rtol=0)
        self.assertGreater(np.max(np.linalg.norm(end-data.positions, axis=1)), .00005)

    def test_elastic_preserves_each_detached_pieces_center(self):
        g, p = panel()
        editing.add_rectangle(g, 'Separate panel', (.3, 0), (.42, .08))
        elastic.set_edges(g, [p.outline[0].id, p.outline[2].id], 80, 2)
        mesh, data = flat(g)
        data.positions[mesh.vertex_piece == 1, 0] += .3
        corners = data.rest[data.triangles]
        area = np.abs(np.cross(corners[:, 1]-corners[:, 0], corners[:, 2]-corners[:, 0])) / 2
        masses = np.zeros(len(data.rest))
        for k in range(3):
            np.add.at(masses, data.triangles[:, k], area / 3)
        end = run(data, 240, gravity=0)
        for index in (0, 1):
            own = mesh.vertex_piece == index
            np.testing.assert_allclose(np.average(end[own], axis=0, weights=masses[own]),
                np.average(data.positions[own], axis=0, weights=masses[own]), atol=1e-9, rtol=0)

    def test_export_keeps_elastic_and_uses_shrunk_rest_metric_without_moving_drape_or_uvs(self):
        g, p = panel()
        mesh, data = flat(g)
        plain = sansar_v3.prepare(g, mesh, data.positions)
        p.grain, p.shrink_warp, p.shrink_weft = .7, 15, -8
        p.interfacing = d.Interfacing()
        elastic.set_edges(g, [p.outline[0].id])
        result = sansar_v3.prepare(g, mesh, data.positions)
        self.assertEqual([a['kind'] for a in result.extension['attachments']], ['elastic'])
        np.testing.assert_array_equal(result.positions, plain.positions)
        np.testing.assert_array_equal(result.corner_uvs, plain.corner_uvs)
        _, treated = flat(g)
        expected = treated.metric
        actual = result.corner_rest[..., :2]
        for a, b in ((0, 1), (1, 2), (2, 0)):
            np.testing.assert_allclose(np.linalg.norm(actual[:, a]-actual[:, b], axis=1),
                                       np.linalg.norm(expected[:, a]-expected[:, b], axis=1), atol=1e-12)


class TreatmentToolsTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        g, p = panel()
        self.root = store.create(bpy.context, g)
        bpy.context.scene.designblender.garment = self.root
        state.selection.clear()
        state.selection.update((p.id, p.outline[0].id))

    def test_fields_save_and_draw_elastic_and_remove_it(self):
        settings = bpy.context.scene.designblender_treatments
        settings.elastic = True
        settings.relaxed = 73
        settings.strength = 6
        settings.shrink_warp = 9
        settings.shrink_weft = -4
        settings.interfacing = True
        settings.bending = 15
        g = store.load(self.root)
        self.assertEqual((g.elastics[0].relaxed, g.elastics[0].strength), (73, 6))
        self.assertEqual((g.pieces[0].shrink_warp, g.pieces[0].shrink_weft), (9, -4))
        self.assertEqual(g.pieces[0].interfacing, d.Interfacing(2, 15))
        drawing = pattern_editor.build(g, set(), None)
        self.assertTrue(any(color == (.7, .22, .95, 1) for _, _, color in drawing.lines))
        settings.elastic = False
        settings.interfacing = False
        g = store.load(self.root)
        self.assertEqual(g.elastics, [])
        self.assertIsNone(g.pieces[0].interfacing)
        self.assertFalse(any(color == (.7, .22, .95, 1) for _, _, color in pattern_editor.build(g, set(), None).lines))

    def test_internal_line_and_seam_selections_mark_their_edges(self):
        g = store.load(self.root)
        p = g.pieces[0]
        lid = lines.add_line(g, p.id, [(.02, .04), (.10, .04)])
        q = editing.add_rectangle(g, 'Other', (.2, 0), (.32, .08))
        seam = sewing.add_seam(g, [d.Span(p.outline[1].id)], [d.Span(q.outline[3].id, 1, 0)])
        store.save(self.root, g)
        p = g.piece(p.id)
        for selected, edges in ((lid, {e.id for e in p.lines[0].edges}),
                                 (seam.id, {s.edge for s in seam.a + seam.b})):
            state.selection.clear()
            state.selection.add(selected)
            self.assertEqual(set(elastic_tools.selected_edges(g)), edges)
            bpy.context.scene.designblender_treatments.elastic = True
            marked = store.load(self.root)
            self.assertTrue(edges <= {s.edge for item in marked.elastics for s in item.spans})

    def test_field_edit_keeps_partial_spans_and_both_sewn_elastic_layers(self):
        g = store.load(self.root)
        p = g.pieces[0]
        a, b = p.outline[:2]
        @sizes.edit(shared=True)
        def fixture(work):
            work.elastics = [d.Elastic(work.new_id('elastic'), [d.Span(a.id, .2, .8)], 70, 3),
                      d.Elastic(work.new_id('elastic'), [d.Span(a.id)], 80, 5),
                      d.Elastic(work.new_id('elastic'), [d.Span(b.id)], 85, 7)]
        fixture(g)
        store.save(self.root, g)
        state.selection.clear()
        state.selection.add(a.id)
        bpy.context.scene.designblender_treatments.strength = 6
        saved = store.load(self.root)
        self.assertEqual([e.relaxed for e in saved.elastics], [70, 80, 85])
        self.assertEqual([e.strength for e in saved.elastics], [6, 6, 7])
        self.assertEqual([e.spans for e in saved.elastics], [e.spans for e in g.elastics])

    def test_fields_without_a_garment_or_selection_do_not_write(self):
        before = self.root[store.PROPERTY]
        state.selection.clear()
        settings = bpy.context.scene.designblender_treatments
        settings.elastic, settings.shrink_warp = True, 12
        self.assertEqual(self.root[store.PROPERTY], before)
        bpy.context.scene.designblender.garment = None
        settings.elastic, settings.interfacing = True, True
        self.assertEqual(self.root[store.PROPERTY], before)
