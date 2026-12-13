# SPDX-License-Identifier: Apache-2.0
"""Runs in Blender because meshing needs a Delaunay function."""
import math
import time
import unittest

import numpy as np

from designblender.blender.delaunay import cdt
from designblender.core import document, meshing
from designblender.core.document import Edge, InternalLine, Seam, Span, new_garment
from samples import add_rectangle, two_panels
from small_details import pattern


def areas(mesh):
    a, b, c = (mesh.rest[mesh.triangles[:, k]] for k in range(3))
    return 0.5 * ((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])


def smallest_angle(mesh):
    p = mesh.rest[mesh.triangles]
    angles = []
    for k in range(3):
        u, v = p[:, (k + 1) % 3] - p[:, k], p[:, (k + 2) % 3] - p[:, k]
        angles.append(np.arctan2(np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]), (u * v).sum(axis=1)))
    return math.degrees(np.min(angles))


def add_line(garment, piece, coordinates, closed=False, hole=False):
    ids = [garment.new_id("point") for _ in coordinates]
    piece.points.update(zip(ids, coordinates))
    ends = ids[1:] + ids[:1] if closed else ids[1:]
    line = InternalLine(garment.new_id("line"),
                        [Edge(garment.new_id("edge"), a, b) for a, b in zip(ids, ends)],
                        closed=closed, hole=hole)
    piece.lines.append(line)
    return line


class MeshingTest(unittest.TestCase):
    def test_spacing_limit_gives_the_garment_field_value(self):
        garment = new_garment("Large")
        piece = add_rectangle(garment, "Back", 1., 1.)
        garment.particle_distance = .005
        with self.assertRaisesRegex(meshing.MeshError, r"effective spacing.*25%.*at least 8\.945 mm"):
            meshing.build(garment, cdt, spacing_scale=.25)
        piece.particle_distance = .001
        with self.assertRaisesRegex(meshing.MeshError, r"at least 2\.236068 mm"):
            meshing.build(garment, cdt, spacing_scale=.25)

    def test_simulation_spacing_keeps_piece_overrides(self):
        garment = two_panels()
        garment.seams.clear()
        garment.particle_distance = .04
        garment.pieces[1].particle_distance = .025
        original = document.dumps(garment)
        coarse, normal, fine = [meshing.build(garment, cdt, spacing_scale=scale)
                                for scale in (1.3, 1., .9)]
        self.assertLess(len(coarse.rest), len(normal.rest))
        self.assertLess(len(normal.rest), len(fine.rest))
        for mesh in (coarse, fine):
            np.testing.assert_array_equal(mesh.rest[mesh.vertex_piece == 1], normal.rest[normal.vertex_piece == 1])
        self.assertEqual(document.dumps(garment), original)

    def test_saved_document_keeps_particle_order_and_seams(self):
        garment = two_panels()
        for piece in garment.pieces:
            piece.points = dict(reversed(list(piece.points.items())))
        saved = document.loads(document.dumps(garment))
        self.assertNotEqual(list(garment.pieces[0].points), list(saved.pieces[0].points))
        before = meshing.build(garment, cdt)
        after = meshing.build(saved, cdt)
        np.testing.assert_array_equal(before.rest, after.rest)
        np.testing.assert_array_equal(before.triangles, after.triangles)
        self.assertEqual(len(before.chains), len(after.chains))
        for first, second in zip(before.chains, after.chains):
            self.assertEqual(first.seam, second.seam)
            np.testing.assert_array_equal(first.a, second.a)
            np.testing.assert_array_equal(first.b, second.b)

    def build(self, garment):
        mesh = meshing.build(garment, cdt)
        self.assertGreater(areas(mesh).min(), 0)  # all face the front
        self.assertEqual(len(np.unique(mesh.triangles)), len(mesh.rest))
        for chain in mesh.chains:
            self.assertEqual(len(chain.a), len(chain.b))
        return mesh

    def lengths(self, mesh, ids):
        return np.linalg.norm(np.diff(mesh.rest[ids], axis=0), axis=1)

    def test_two_panels(self):
        g = two_panels()
        mesh = self.build(g)
        self.assertAlmostEqual(areas(mesh).sum(), 2 * 0.5 * 0.6, places=6)
        self.assertGreater(smallest_angle(mesh), 25)
        self.assertEqual(len(mesh.chains), 2)
        for chain in mesh.chains:
            self.assertEqual(len(chain.a), 61)
            np.testing.assert_allclose(mesh.rest[chain.a], mesh.rest[chain.b], atol=1e-6)
            self.assertEqual(set(mesh.vertex_piece[chain.a]), {0})
            self.assertEqual(set(mesh.vertex_piece[chain.b]), {1})

    def test_winding_does_not_matter(self):
        g = two_panels()
        back = g.pieces[1]
        back.outline = [Edge(e.id, e.end, e.start) for e in reversed(back.outline)]
        for seam in g.seams:
            seam.b = [Span(seam.b[0].edge, 1.0, 0.0)]
        mesh = self.build(g)
        for chain in mesh.chains:
            np.testing.assert_allclose(mesh.rest[chain.a], mesh.rest[chain.b], atol=1e-6)

    def test_mirrored_cuff_keeps_the_original_particle_rows(self):
        from designblender.core import editing
        g = new_garment("Cuffs")
        outline = np.array([(0, 0), (.278, 0), (.278, .056), (0, .056)])
        for name, sign in (("Left", 1), ("Right", -1)):
            editing.add_polygon(g, name, outline * (sign, 1))
        mesh = self.build(g)
        # The cutter preserves the corner order. The interior grid above
        # each hem must start from the same end, even on the clockwise cuff.
        left, right = [mesh.rest[mesh.vertex_piece == i] for i in range(2)]
        def interior(xy):
            return xy[(abs(xy[:, 0]) < .138) & (abs(xy[:, 1]) < .027)]

        np.testing.assert_allclose(interior(left), interior(right), atol=1e-7)

    def test_curved_edge_with_ease(self):
        g = two_panels()
        edge = g.pieces[1].outline[1]
        edge.start_handle, edge.end_handle = (0.15, 0.2), (0.15, -0.2)
        mesh = self.build(g)
        chain = mesh.chains[0]
        a, b = self.lengths(mesh, chain.a), self.lengths(mesh, chain.b)
        self.assertGreater(b.sum(), a.sum() * 1.05)
        self.assertLess(np.ptp(a), 1e-6)
        self.assertLess(np.ptp(b) / b.mean(), 0.01)  # even in length, not in t

    def test_partial_and_many_to_many(self):
        # The front's side is sewn to two separate edges of two other pieces.
        g = new_garment("M:N")
        front = add_rectangle(g, "Front", 0.3, 0.6)
        low, high = add_rectangle(g, "Low", 0.3, 0.2), add_rectangle(g, "High", 0.3, 0.3)
        g.seams.append(Seam(g.new_id("seam"), [Span(front.outline[1].id, 0.1, 0.9)],
                            [Span(low.outline[1].id), Span(high.outline[3].id, 1.0, 0.0)]))
        mesh = self.build(g)
        self.assertEqual(len(mesh.chains), 2)  # broken where the b side jumps
        first, second = mesh.chains
        self.assertEqual(first.a[-1], second.a[0])
        np.testing.assert_allclose(mesh.rest[first.a[0]], (0.3, 0.06), atol=1e-6)
        np.testing.assert_allclose(mesh.rest[first.a[-1]], (0.3, 0.06 + 0.48 * 0.4), atol=1e-6)
        np.testing.assert_allclose(mesh.rest[second.b[0]], (0.0, 0.0), atol=1e-6)
        np.testing.assert_allclose(mesh.rest[second.b[-1]], (0.0, 0.3), atol=1e-6)

    def test_cuts_pass_through_a_chain_of_seams(self):
        g = new_garment("Chain")
        a, b, c = (add_rectangle(g, n, 0.2, 0.4) for n in "abc")
        c.particle_distance = 0.004
        for x, y in ((a, b), (b, c)):
            g.seams.append(Seam(g.new_id("seam"), [Span(x.outline[1].id)], [Span(y.outline[1].id)]))
        add_line(g, a, [(0.05, 0.1), (0.2, 0.123)])  # ends on a's sewn edge
        mesh = self.build(g)
        self.assertEqual({len(chain.a) for chain in mesh.chains}, {31 + 69 + 1})
        for piece in (a, b, c):
            on_edge = mesh.rest[mesh.edge_vertices[piece.outline[1].id]]
            self.assertLess(np.abs(on_edge[:, 1] - 0.123).min(), 1e-6)

    def test_dart_tip_is_not_sewn_to_itself(self):
        g = new_garment("Dart")
        piece = add_rectangle(g, "Front", 0.3, 0.3)
        tip = g.new_id("point")
        mouth = [g.new_id("point") for _ in range(2)]
        piece.points.update({tip: (0.15, 0.12), mouth[0]: (0.13, 0.0), mouth[1]: (0.17, 0.0)})
        bottom = piece.outline[0]
        legs = [Edge(g.new_id("edge"), mouth[0], tip), Edge(g.new_id("edge"), tip, mouth[1])]
        piece.outline[:1] = [Edge(bottom.id, bottom.start, mouth[0]), *legs,
                             Edge(g.new_id("edge"), mouth[1], bottom.end)]
        g.seams.append(Seam(g.new_id("seam"), [Span(legs[0].id)], [Span(legs[1].id, 1.0, 0.0)]))
        (chain,) = self.build(g).chains
        self.assertFalse((chain.a == chain.b).any())
        self.assertEqual(len(chain.a), 12)

    def test_holes_and_internal_lines(self):
        g = new_garment("Hole")
        piece = add_rectangle(g, "Front", 0.4, 0.4)
        add_line(g, piece, [(0.1, 0.1), (0.2, 0.1), (0.2, 0.2), (0.1, 0.2)], closed=True, hole=True)
        line = add_line(g, piece, [(0.3, 0.05), (0.3, 0.35)])
        mesh = self.build(g)
        self.assertAlmostEqual(areas(mesh).sum(), 0.16 - 0.01, places=6)
        ids = mesh.edge_vertices[line.edges[0].id]
        np.testing.assert_allclose(mesh.rest[ids][:, 0], 0.3, atol=1e-6)
        edges = {frozenset(p) for t in mesh.triangles.tolist() for p in (t[:2], t[1:], t[::2])}
        for pair in zip(ids.tolist(), ids[1:].tolist()):
            self.assertIn(frozenset(pair), edges)

    def test_off_pieces_and_disabled_seams(self):
        g = two_panels()
        g.seams[0].enabled = False
        self.assertEqual(len(self.build(g).chains), 1)
        g.pieces[1].state = "off"
        mesh = self.build(g)
        self.assertEqual(mesh.pieces, [g.pieces[0].id])
        self.assertEqual(mesh.chains, [])
        g.pieces[0].state = "off"
        self.assertEqual(len(meshing.build(g, cdt).rest), 0)

    def test_only_some_pieces(self):
        g = two_panels()
        mesh = meshing.build(g, cdt, pieces=[g.pieces[1].id])
        self.assertEqual(mesh.pieces, [g.pieces[1].id])
        self.assertEqual(mesh.chains, [])
        self.assertEqual(len(meshing.build(g, cdt, pieces=[]).rest), 0)

    def test_bad_patterns_are_named(self):
        def crossed(g):
            points = g.pieces[0].points
            a, b = list(points)[:2]
            points[a], points[b] = points[b], points[a]

        def line_across(g):  # through an existing sample of the outline
            add_line(g, g.pieces[0], [(0.1, 0.1), (0.7, 0.1)])

        def line_between_samples(g):
            add_line(g, g.pieces[0], [(0.1, 0.1), (0.7, 0.1234)])

        def tiny(g):
            g.pieces[0].particle_distance = 1e-4

        def collapsed(g):
            a, b = list(g.pieces[0].points)[:2]
            g.pieces[0].points[b] = g.pieces[0].points[a]

        for spoil in (crossed, line_across, line_between_samples, tiny, collapsed):
            g = two_panels()
            spoil(g)
            with self.subTest(spoil.__name__), self.assertRaisesRegex(meshing.MeshError, "Front"):
                meshing.build(g, cdt)

    def test_same_input_gives_same_mesh(self):
        a, b = (meshing.build(two_panels(), cdt) for _ in range(2))
        np.testing.assert_array_equal(a.rest, b.rest)
        np.testing.assert_array_equal(a.triangles, b.triangles)

    def test_straight_shoulder_has_no_sliver_faces(self):
        for distance in (0.02, 0.01):
            with self.subTest(distance=distance):
                mesh = self.build(pattern("curves", distance))
                self.assertGreater(smallest_angle(mesh), 20)

    def test_straight_armhole_has_no_sliver_faces(self):  # issue #45
        corners = [(-0.26, 0), (0.26, 0), (0.26, 0.38), (0.13, 0.6), (-0.13, 0.6), (-0.26, 0.38)]
        g = new_garment("Tank top")
        piece = add_rectangle(g, "Front", 0.52, 0.6)
        piece.points = {f"p{i}": c for i, c in enumerate(corners)}
        piece.outline = [Edge(f"e{i}", f"p{i}", f"p{(i + 1) % 6}") for i in range(6)]
        for distance in (0.03, 0.02, 0.01):
            with self.subTest(distance=distance):
                g.particle_distance = distance
                self.assertGreater(smallest_angle(self.build(g)), 20)

    def test_shoulder_seam_keeps_its_samples(self):
        g = pattern("curves", 0.01)
        shoulder = g.pieces[0].outline[3]
        band = add_rectangle(g, "Shoulder band", math.hypot(0.06, 0.03), 0.03)
        g.seams.append(Seam(g.new_id("seam"), [Span(shoulder.id)], [Span(band.outline[0].id)]))
        mesh = self.build(g)
        (chain,) = mesh.chains
        self.assertEqual(len(chain.a), 8)
        np.testing.assert_allclose(mesh.rest[chain.a], np.linspace((0.24, 0.37), (0.18, 0.4), 8),
                                   atol=2e-8)
        np.testing.assert_allclose(self.lengths(mesh, chain.a), self.lengths(mesh, chain.b), atol=2e-8)

    def test_large_garment_speed(self):
        g = two_panels()
        g.particle_distance = 0.005
        start = time.perf_counter()
        mesh = meshing.build(g, cdt)
        print(f"{len(mesh.rest)} vertices in {time.perf_counter() - start:.2f} s ", end="")
        self.assertGreater(len(mesh.rest), 20_000)
