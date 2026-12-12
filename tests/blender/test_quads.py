# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
import math
import time
import unittest

import numpy as np

from designblender.blender.delaunay import cdt
from designblender import solver
from designblender.core import cloth_scale, drape, fabrics, finish, meshing, quads, shaping
from designblender.core.document import Seam, Span, new_garment
from pleat_samples import panel
from samples import add_rectangle, two_panels
from small_details import CASES, pattern
from stitch_samples import tank
from test_meshing import add_line


def flat(mesh):
    return drape.Shape(mesh.pieces, mesh.vertex_piece, mesh.rest, mesh.triangles,
                       np.column_stack((mesh.rest, np.zeros(len(mesh.rest)))))


class QuadTest(unittest.TestCase):
    def check(self, g, size):
        mesh = quads.mesh(g, cdt, size)
        shape = flat(mesh)
        result = quads.build(g, shape, mesh)
        area = 0
        edges = {tuple(sorted((a, b))) for face in result.faces for a, b in zip(face, face[1:]+face[:1])}
        for face, rest in zip(result.faces, result.rest):
            arms = np.roll(rest, -1, axis=0)-rest
            turn = np.cross(arms, np.roll(arms, -1, axis=0))
            self.assertTrue((turn > 1e-18).all(), (face, rest))
            area += np.cross(rest, np.roll(rest, -1, axis=0)).sum()/2
        self.assertAlmostEqual(area, np.cross(mesh.rest[mesh.triangles[:, 1]]-mesh.rest[mesh.triangles[:, 0]],
                                             mesh.rest[mesh.triangles[:, 2]]-mesh.rest[mesh.triangles[:, 0]]).sum()/2)
        for ids in mesh.edge_vertices.values():
            for a, b in zip(ids, ids[1:]):
                self.assertIn(tuple(sorted(result.vertex_map[[a, b]])), edges)
        share = sum(len(face) == 4 for face in result.faces)/len(result.faces)
        return mesh, result, share

    def test_samples_curves_darts_and_tiny_corners_at_three_sizes(self):
        for case in (*CASES, 'tank'):
            for size in (.008, .016, .032):
                with self.subTest(case=case, size=size):
                    g = tank() if case == 'tank' else pattern(case, .01)
                    mesh, result, share = self.check(g, size)
                    self.assertGreater(share, .65)
                    # Samples lie on the original curves, including tiny outline edges.
                    from designblender.core import curves, editing
                    for edge in g.pieces[0].outline:
                        samples = mesh.rest[mesh.edge_vertices[edge.id]]
                        for p in samples:
                            self.assertLess(curves.nearest(editing.edge_curve(g.pieces[0], edge), p)[2], 2e-7)
                        for p in (samples[:-1]+samples[1:])/2:
                            self.assertLess(curves.nearest(editing.edge_curve(g.pieces[0], edge), p)[2], size*.1)

    def test_holes_folds_pleats_and_tiny_piece(self):
        for size in (.008, .016, .032):
            g = new_garment('Hole')
            p = add_rectangle(g, 'Panel', .3, .4)
            add_line(g, p, [(.1, .1), (.2, .1), (.2, .2), (.1, .2)], closed=True, hole=True)
            add_line(g, p, [(.24, .02), (.24, .38)])
            _, result, share = self.check(g, size)
            self.assertGreater(share, .6)
            for rest in result.rest:
                x, y = np.mean(rest, axis=0)
                self.assertFalse(.1 < x < .2 and .1 < y < .2)
            g, p, lid = panel()
            shaping.pleat(g, lid, .01, count=2, spacing=.03, close='both')
            mesh, result, _ = self.check(g, size)
            creases = {tuple(sorted(edge)) for edge in result.seams}
            for line in p.lines:
                if line.fold.angle:
                    for edge in line.edges:
                        ids = result.vertex_map[mesh.edge_vertices[edge.id]]
                        self.assertTrue(all(tuple(sorted(pair)) in creases for pair in zip(ids, ids[1:])))
            g = new_garment('Tiny')
            add_rectangle(g, 'Tab', .001, .002)
            self.check(g, size)

    def test_rectangle_of_any_size_is_all_square_quads(self):
        for width, height, size in ((.5, .7, .02), (.4963, .7071, .02), (.2, .31, .035)):
            with self.subTest(width=width, height=height, size=size):
                g = new_garment('Square')
                add_rectangle(g, 'Panel', width, height)
                _, result, share = self.check(g, size)
                self.assertGreater(share, .98)
                for face, rest in zip(result.faces, result.rest):
                    if len(face) == 4:
                        arms = np.roll(rest, -1, axis=0)-rest
                        length = np.linalg.norm(arms, axis=1)
                        sine = np.cross(arms, np.roll(arms, -1, axis=0))/(length*np.roll(length, -1))
                        self.assertGreater(sine.min(), .9)

    def test_grain_grid_and_barycentric_detail(self):
        for angle in (0, .4, 1.2):
            g = pattern('plain', .01)
            g.pieces[0].grain = angle
            old = meshing.build(g, cdt)
            source = flat(old)
            source.positions[:, 2] = .02*np.sin(old.rest[:, 0]*40)*np.sin(old.rest[:, 1]*35)
            target = quads.mesh(g, cdt, .012)
            shape = quads.carry(source, target)
            found, weights = drape._locate(old.rest, old.triangles, target.rest)
            inside = found >= 0
            expected = np.einsum('ni,nij->nj', weights[inside], source.positions[old.triangles[found[inside]]])
            np.testing.assert_allclose(shape.positions[inside], expected, atol=1e-12)
            result = quads.build(g, shape, target)
            aligned, total = 0, 0
            for face, rest in zip(result.faces, result.rest):
                if len(face) == 4:
                    uv = fabrics.pattern_uv(rest, angle)
                    arms = np.roll(uv, -1, axis=0)-uv
                    aligned += np.sum(np.min(abs(arms), axis=1) < 1e-7)
                    total += 4
            self.assertGreater(aligned/total, .8)

    def test_sewn_tube_is_watertight_along_both_seams(self):
        for size in (.008, .016, .032):
            g = two_panels()
            a, b = g.pieces
            for seam, side in zip(g.seams, (1, 3)):
                seam.b = [Span(b.outline[4-side].id, 1, 0)]
            target = quads.mesh(g, cdt, size)
            source = flat(target)
            theta = target.rest[:, 0]*2*math.pi + (target.vertex_piece == 0)*math.pi
            source.positions = np.column_stack((np.cos(theta)*.16, np.sin(theta)*.16, target.rest[:, 1]))
            result = quads.build(g, source, target)
            self.assertLess(len(result.positions), len(source.positions))
            counts = {}
            for face in result.faces:
                for a, b in zip(face, face[1:]+face[:1]):
                    edge = tuple(sorted((a, b)))
                    counts[edge] = counts.get(edge, 0)+1
            self.assertTrue(all(n <= 2 for n in counts.values()))
            for chain in target.chains:
                np.testing.assert_array_equal(result.vertex_map[chain.a], result.vertex_map[chain.b])
                for a, b in zip(result.vertex_map[chain.a[:-1]], result.vertex_map[chain.a[1:]]):
                    self.assertEqual(counts[tuple(sorted((a, b)))], 2)

    def test_several_to_one_seam_keeps_matching_points(self):
        for size in (.008, .016, .032):
            g = new_garment('Several edges')
            a = add_rectangle(g, 'Long', .3, .4)
            b = add_rectangle(g, 'Short', .3, .15)
            c = add_rectangle(g, 'Short', .3, .25)
            g.seams.append(Seam(g.new_id('seam'), [Span(a.outline[1].id)],
                                [Span(b.outline[3].id, 1, 0), Span(c.outline[3].id, 1, 0)]))
            mesh = quads.mesh(g, cdt, size)
            source = flat(mesh)
            source.positions[mesh.vertex_piece == 1, 0] += .3
            source.positions[mesh.vertex_piece == 2] += (.3, .15, 0)
            result = quads.build(g, source, mesh)
            self.assertEqual(result.open_seams, 0)
            for chain in mesh.chains:
                np.testing.assert_array_equal(result.vertex_map[chain.a], result.vertex_map[chain.b])

    def test_closed_dart_is_welded_at_three_sizes(self):
        for size in (.008, .016, .032):
            g = pattern('dart20', .01)
            legs = g.pieces[0].outline[1:3]
            g.seams.append(Seam(g.new_id('seam'), [Span(legs[0].id)], [Span(legs[1].id, 1, 0)]))
            mesh = quads.mesh(g, cdt, size)
            shape = flat(mesh)
            delta = mesh.rest-(.15, .12)
            radius = np.linalg.norm(delta, axis=1)
            angle = (np.arctan2(delta[:, 1], delta[:, 0]) + math.pi/2-math.radians(10)) % (2*math.pi)
            angle[np.isclose(angle, 2*math.pi, atol=1e-6)] = 0
            theta = angle*360/340
            factor = 340/360
            shape.positions = np.column_stack((radius*factor*np.cos(theta), radius*factor*np.sin(theta),
                                                radius*math.sqrt(1-factor**2)))
            result = quads.build(g, shape, mesh)
            self.assertEqual(result.open_seams, 0)
            for chain in mesh.chains:
                np.testing.assert_array_equal(result.vertex_map[chain.a], result.vertex_map[chain.b])

    def test_collapsed_drape_is_refused(self):
        g = pattern('plain', .01)
        mesh = quads.mesh(g, cdt, .02)
        shape = flat(mesh)
        shape.positions[:] = 0
        with self.assertRaisesRegex(meshing.MeshError, 'collapsed faces'):
            quads.build(g, shape, mesh)

    def test_curved_seam_remeshing_uses_shared_drape_samples(self):
        g = new_garment('Curved sewn edge')
        g.particle_distance = .04
        a, b = (add_rectangle(g, name, .2, .3) for name in ('Curved', 'Straight'))
        a.outline[1].start_handle, a.outline[1].end_handle = (.1, .05), (.1, -.05)
        g.seams.append(Seam(g.new_id('seam'), [Span(a.outline[1].id)], [Span(b.outline[3].id, 1, 0)]))
        old = meshing.build(g, cdt)
        source = flat(old)
        source.positions[old.vertex_piece == 1, 0] += .2
        for chain in old.chains:
            sewn = np.column_stack((np.full(len(chain.a), .2), chain.fractions*.3, np.zeros(len(chain.a))))
            source.positions[chain.a] = source.positions[chain.b] = sewn
        for size in (.008, .016, .032):
            target = quads.mesh(g, cdt, size)
            shape = quads.carry(source, target, old.chains)
            result = quads.build(g, shape, target)
            for chain in target.chains:
                np.testing.assert_allclose(shape.positions[chain.a], shape.positions[chain.b], atol=1e-12)
                np.testing.assert_array_equal(result.vertex_map[chain.a], result.vertex_map[chain.b])

    def test_curved_panel_uses_one_scale_at_every_particle_and_quad_size(self):
        g = new_garment('Curved miniature')
        a, b = (add_rectangle(g, name, .029, .02) for name in ('A', 'B'))
        a.outline[3].start_handle, a.outline[3].end_handle = (-.003003, -.006), (-.003003, .006)
        a.layout.rotation = .8
        g.seams.append(Seam(g.new_id('seam'), [Span(a.outline[1].id)], [Span(b.outline[3].id, 1, 0)]))
        unit = cloth_scale.pattern_unit(g.pieces)
        self.assertGreater(unit, 1 / 32)
        fabrics.apply_preset(g, g.default_fabric, 'Cotton Poplin')
        for spacing in (.001, .00101, .00125):
            g.particle_distance = spacing
            mesh = meshing.build(g, cdt)
            source = flat(mesh)
            source.pattern = mesh.pattern
            source.positions[mesh.vertex_piece == 1, 0] += .0295
            self.assertEqual(cloth_scale.mesh_unit(mesh), unit)
            data, _ = solver.cloth_input(g, mesh, source.positions)
            self.assertEqual(data.working_unit(), unit)
            self.assertEqual(replace(data).working_unit(), unit)
            sim = solver.backend().start(data, gravity=0.)
            self.addCleanup(sim.close)
            sim.step(1 / 120)
            self.assertEqual(finish.build(g, source, mesh.chains).open_seams, 1)
        for size in (.001, .002, .003):
            target = quads.mesh(g, cdt, size)
            shape = quads.carry(source, target, mesh.chains)
            result = quads.build(g, shape, target)
            self.assertEqual(cloth_scale.mesh_unit(shape), unit)
            self.assertEqual(result.open_seams, 1)
            self.assertEqual(len(result.positions), len(target.rest))

    def test_partial_finish_leaves_overlapping_layers_separate_and_facing_forward(self):
        g = new_garment('Two layers')
        a, b = (add_rectangle(g, name, .01, .01) for name in ('A', 'B'))
        g.seams.append(Seam(g.new_id('seam'), [Span(a.outline[1].id)], [Span(b.outline[3].id, 1, 0)]))
        mesh = quads.mesh(g, cdt, .001)
        shape = flat(mesh)
        shape.positions[mesh.vertex_piece == 1] += (.006, 0, .001)
        result = quads.build(g, shape, mesh)
        self.assertEqual(result.open_seams, 1)
        np.testing.assert_array_equal(result.positions, shape.positions)
        for face in result.faces:
            corners = result.positions[face]
            edges = np.roll(corners, -1, axis=0) - corners
            self.assertTrue((np.cross(edges, np.roll(edges, -1, axis=0))[:, 2] > 0).all())

    def test_a_weld_cannot_reverse_tiny_faces(self):
        g = new_garment('Overlapping tiny panels')
        a, b = (add_rectangle(g, name, .001, .01) for name in ('A', 'B'))
        g.seams.append(Seam(g.new_id('seam'), [Span(a.outline[1].id)], [Span(b.outline[3].id, 1, 0)]))
        mesh = quads.mesh(g, cdt, .001)
        shape = flat(mesh)
        shape.positions[mesh.vertex_piece == 1, 0] -= .002
        with self.assertRaisesRegex(meshing.MeshError, 'inside out|collapsed'):
            quads.build(g, shape, mesh)

    def test_tiny_panels_with_a_safe_open_gap_stay_separate(self):
        g = new_garment('Tiny panels')
        a, b = (add_rectangle(g, name, .001, .01) for name in ('A', 'B'))
        g.seams.append(Seam(g.new_id('seam'), [Span(a.outline[1].id)], [Span(b.outline[3].id, 1, 0)]))
        mesh = quads.mesh(g, cdt, .001)
        shape = flat(mesh)
        shape.positions[mesh.vertex_piece == 1, 0] += .002
        result = quads.build(g, shape, mesh)
        self.assertEqual(result.open_seams, 1)
        self.assertEqual(len(result.positions), len(shape.positions))

    def test_ten_thousand_points_timing(self):
        g = pattern('plain', .01)
        start = time.perf_counter()
        mesh = quads.mesh(g, cdt, .0035)
        self.assertTrue(9000 < len(mesh.rest) < 11000, len(mesh.rest))
        result = quads.build(g, flat(mesh), mesh)
        share = sum(len(face) == 4 for face in result.faces)/len(result.faces)
        print(f'Quad mesh: {len(mesh.rest)} points, {share:.1%} quads, {time.perf_counter()-start:.3f} s')
