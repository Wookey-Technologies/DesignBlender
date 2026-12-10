# SPDX-License-Identifier: Apache-2.0
import unittest

import numpy as np

from designblender.core import curves, held_points
from designblender.core.document import Attachment, Span, new_garment
from designblender.core.editing import edge_curve
from designblender.core.meshing import GarmentMesh
from designblender.solver.holds import DEFAULT_STIFFNESS, body_holds
from samples import add_rectangle


class HeldPointsTest(unittest.TestCase):
    def setUp(self):
        self.g = new_garment("Held band")
        self.a = add_rectangle(self.g, "Front", 1, 1)
        self.b = add_rectangle(self.g, "Back", 1, 1)
        points = np.array([[.2, 0], [.5, .03], [.5, .0301], [.19, 0], [.81, 0], [.5, .5]])
        self.mesh = GarmentMesh([self.a.id, self.b.id], np.tile(points, (2, 1)),
                                np.repeat([0, 1], len(points)), np.empty((0, 3), int),
                                np.empty(0, int), [], {})
        self.hold = Attachment("attachment-1", "waist", [Span(self.a.outline[0].id, .8, .2)])
        self.g.attachments.append(self.hold)

    def points(self):
        return held_points.attachment_points(self.g, self.mesh)

    def test_distance_is_flat_straight_line_in_own_piece_with_round_span_ends(self):
        np.testing.assert_array_equal(self.points()[self.hold.id], [0, 1, 3, 4])

    def test_overlap_is_unique_and_disabled_off_or_absent_pieces_are_skipped(self):
        self.hold.spans += [self.hold.spans[0], Span(self.b.outline[0].id, .2, .8)]
        np.testing.assert_array_equal(self.points()[self.hold.id], [0, 1, 3, 4, 6, 7, 9, 10])
        self.b.state = "off"
        np.testing.assert_array_equal(self.points()[self.hold.id], [0, 1, 3, 4])
        self.a.state = "frozen"
        self.assertIn(self.hold.id, self.points())
        self.mesh.pieces[0] = "not-meshed"
        self.assertEqual(self.points(), {})
        self.hold.enabled = False
        self.assertEqual(self.points(), {})

    def test_curved_span_uses_length_fractions_and_exact_band_boundary(self):
        edge = self.a.outline[0]
        edge.start_handle, edge.end_handle = (0, .8), (.7, .4)
        curve = edge_curve(self.a, edge)
        low, high = curves.fraction_to_t(curve, [.2, .8])
        path = curves.subcurve(curve, low, high)
        midpoint = curves.evaluate(path, .5)
        tangent = curves.tangent(path, .5)
        normal = np.array([-tangent[1], tangent[0]])
        self.mesh.rest[:4] = [midpoint, midpoint + normal * .03,
                              midpoint + normal * .0300001, curves.evaluate(curve, 0)]
        np.testing.assert_array_equal(self.points()[self.hold.id], [0, 1])

    def test_internal_line_and_a_band_across_pieces_keep_particle_indices(self):
        from designblender.core.document import InternalLine, Edge
        self.a.points.update({"p1": (.1, .5), "p2": (.9, .5)})
        self.a.lines.append(InternalLine("line-1", [Edge("inside", "p1", "p2")]))
        self.hold.spans = [Span("inside"), Span(self.b.outline[0].id)]
        np.testing.assert_array_equal(self.points()[self.hold.id], [5, 6, 7, 9, 10])

    def test_springs_use_a_third_of_each_adjacent_flat_triangle_area(self):
        self.hold.spans = [Span(self.a.outline[0].id)]
        self.hold.width = 2
        self.mesh.rest = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
        self.mesh.vertex_piece = np.zeros(4, int)
        self.mesh.triangles = np.array([[0, 1, 2], [0, 2, 3]])
        self.mesh.triangle_piece = np.zeros(2, int)
        positions = np.column_stack([self.mesh.rest, np.ones(4)])
        hold, = body_holds(self.g, self.mesh, positions)
        np.testing.assert_allclose(hold.stiffness / DEFAULT_STIFFNESS, [1/3, 1/6, 1/3, 1/6])
        positions[:] = 0
        self.assertTrue((hold.reference[:, 2] == 1).all())
        self.hold.stiffness = 100
        self.assertAlmostEqual(body_holds(self.g, self.mesh, positions)[0].stiffness.sum(), 100)

    def test_transverse_directions_follow_the_nearest_curve_and_rotate_with_the_cloth(self):
        self.hold.width = 2
        self.hold.spans = [Span(self.a.outline[0].id, .8, .2)]
        edge = self.a.outline[0]
        edge.start_handle, edge.end_handle = (0, .8), (0, .8)
        self.mesh.rest = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
        self.mesh.vertex_piece = np.zeros(4, int)
        self.mesh.triangles = np.array([[0, 1, 2], [0, 2, 3]])
        self.mesh.triangle_piece = np.zeros(2, int)
        positions = np.column_stack([self.mesh.rest, np.zeros(4)])
        hold, = body_holds(self.g, self.mesh, positions)
        curve = edge_curve(self.a, edge)
        curve = curves.subcurve(curve, *curves.fraction_to_t(curve, [.2, .8]))
        for i, direction in enumerate(hold.across):
            t, _, _ = curves.nearest(curve, self.mesh.rest[i])
            along = curves.tangent(curve, t)
            self.assertAlmostEqual(np.dot(direction[:2], along), 0)
            self.assertAlmostEqual(np.linalg.norm(direction), 1)
        self.assertGreater(np.ptp(hold.across[:, 0]), 1)
        matrix = np.array([[.36, -.8, .48], [.8, 0, -.6], [.48, .6, .64]])
        turned, = body_holds(self.g, self.mesh, positions @ matrix.T)
        np.testing.assert_allclose(turned.across, hold.across @ matrix.T, atol=1e-12)
