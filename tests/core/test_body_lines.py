# SPDX-License-Identifier: Apache-2.0
"""Surface traces and drawing edits are independent of garment sizes."""
import unittest

import numpy as np

from designblender.core import body_lines as lines, body_mesh, body_pattern, body_seams, flatten, document, editing, sewing, sizes, surface_pattern
from surface_samples import tube
from designblender.core.body_surface import Surface, SurfaceError, Trace, cut, face_outward, label_faces, weld


def sheet():
    return Surface([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2], [0, 2, 3]])


class BodyLinesTest(unittest.TestCase):
    def test_trace_is_smooth_through_points_and_every_segment_is_on_its_face(self):
        surface = sheet()
        at = [surface.nearest(p) for p in ((.1, .2, 0), (.5, .7, 0), (.9, .2, 0))]
        trace = surface.line(at)
        np.testing.assert_allclose(trace.points[trace.knots], [p for _, p in at])
        for k, face in enumerate(trace.faces):
            for point in trace.points[k:k+2]:
                self.assertGreaterEqual(surface.weights((face, point)).min(), -1e-8)
        k = trace.knots[1]
        a, b = trace.points[k] - trace.points[k-1], trace.points[k+1] - trace.points[k]
        self.assertGreater(a @ b / np.linalg.norm(a) / np.linalg.norm(b), .95)
        sharp = surface.line(at, corners=(1,))
        k = sharp.knots[1]
        a, b = sharp.points[k] - sharp.points[k-1], sharp.points[k+1] - sharp.points[k]
        self.assertLess(a @ b / np.linalg.norm(a) / np.linalg.norm(b), .5)

    def test_shared_points_insert_move_remove_and_roundtrip(self):
        surface, drawing = sheet(), lines.Drawing()
        a, b = [lines.add_point(drawing, surface, surface.nearest(p)) for p in ((.1, .3, 0), (.9, .3, 0))]
        drawing.lines['line'] = lines.Line([a, b])
        run = lines.traces(drawing, surface)['line'][0]
        _, segment, at = lines.nearest_on(run.trace, np.array((.5, .3, 0)))
        middle = lines.insert(drawing, surface, 'line', run, segment, at)
        drawing.lines['join'] = lines.Line([middle, a])
        drawing.points[middle].place = lines.place(surface, surface.nearest((.5, .5, 0)))
        changed = lines.traces(drawing, surface)
        np.testing.assert_allclose(changed['join'][0].trace.points[0], (.5, .5, 0))
        self.assertEqual(lines.dumps(lines.loads(lines.dumps(drawing))), lines.dumps(drawing))
        lines.remove_point(drawing, middle)
        self.assertNotIn('join', drawing.lines)
        self.assertEqual(drawing.lines['line'].points, [a, b])
        self.assertEqual(set(drawing.points), {a, b})

    def test_mirror_runs_join_at_plane_and_follow_pose(self):
        surface, drawing = sheet(), lines.Drawing()
        plane = lines.Plane((.5, 0, 0), (1, 0, 0))
        names = [lines.add_point(drawing, surface, surface.nearest(p), plane, middle=m)
                 for p, m in (((.5, .2, 0), True), ((.8, .5, 0), False), ((.5, .8, 0), True))]
        drawing.lines['arc'] = lines.Line(names, mirror=True)
        run = lines.traces(drawing, surface, plane)['arc'][0]
        self.assertTrue(run.closed)
        np.testing.assert_allclose(run.trace.points[0], run.trace.points[-1])
        posed = Surface(surface.vertices + (0, 0, .4), surface.triangles)
        for name, at in lines.spots(drawing, posed, plane).items():
            self.assertAlmostEqual(at[1][2], .4)
        self.assertEqual(lines.runs(lines.Drawing(lines=drawing.lines, points=drawing.points), 'arc', None)[0].closed, False)

    def test_separate_intersecting_parts_do_not_join_by_proximity(self):
        vertices = np.array(sheet().vertices.tolist() + (sheet().vertices + (0, 0, .1)).tolist())
        triangles = np.r_[sheet().triangles, sheet().triangles + 4]
        surface = Surface(vertices, triangles)
        with self.assertRaisesRegex(SurfaceError, 'separate part'):
            surface.line([(0, vertices[0]), (2, vertices[4])])
        self.assertEqual(len(set(label_faces(triangles))), 2)

    def test_unused_intersection_on_a_drawn_edge_does_not_break_the_seam(self):
        surface = sheet()
        diagonal = Trace(surface.vertices[[0, 2]], np.array([0]))

        def triangulate(points, edges):
            # A discarded sliver left a point on the line but no faces use it.
            middle = points[[0, 2]].mean(axis=0)
            return np.vstack([points, middle]), np.array([[0, 1, 2]]), [[0], [1], [2], []]

        mesh = cut(surface, [diagonal], triangulate)
        self.assertEqual(mesh.edges, {(0, 2)})
        self.assertEqual(len(set(label_faces(mesh.triangles, mesh.edges))), 2)
        pattern = surface_pattern.build(mesh.vertices, mesh.triangles, mesh.edges, ease=0)
        self.assertEqual(len(pattern.seams), 1)

    def test_a_thin_triangle_at_a_junction_does_not_get_its_own_region(self):
        surface = Surface([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
        traces = [Trace(np.array(points), np.array([0])) for points in (
            [(.25, 0, 0), (.25, .3 - 2e-7, 0)], [(0, .3, 0), (.7, .3, 0)])]

        def triangulate(points, edges):
            # The first six points follow the rim. Point 6 lies just below edge 3–5.
            faces = [[0, 1, 6], [0, 6, 5], [1, 2, 3], [1, 3, 6], [6, 3, 5], [5, 3, 4]]
            return points, np.array(faces), [[i] for i in range(len(points))]

        mesh = cut(surface, traces, triangulate)
        self.assertEqual(mesh.edges, {(3, 4), (4, 5), (4, 6)})
        self.assertEqual(len(set(label_faces(mesh.triangles, mesh.edges))), 3)

    def test_discarded_endpoint_keeps_its_vertex_on_the_neighboring_face(self):
        surface = sheet()
        diagonal = Trace(surface.vertices[[0, 2]], np.array([0]))

        def triangulate(points, edges):
            # The surviving face uses an intersection almost on top of point 2.
            near = points[2] - 2e-7
            return np.vstack([points, near]), np.array([[0, 1, 3]]), [[0], [1], [2], []]

        mesh = cut(surface, [diagonal], triangulate)
        self.assertEqual(mesh.edges, {(0, 2)})
        self.assertEqual(len(surface_pattern._edges(mesh.triangles)[0, 2]), 2)

    def test_private_mesh_improves_skinny_diagonal_but_keeps_cuts_and_vertices(self):
        vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, .1, 0]])
        faces = np.array([[0, 1, 2], [0, 2, 3]])
        before = vertices.tobytes(), faces.tobytes()
        improved = body_mesh.improve(vertices, faces, set())
        self.assertTrue(any(set(face) == {0, 1, 3} for face in improved))
        np.testing.assert_array_equal(body_mesh.improve(vertices, faces, {(0, 2)}), faces)
        self.assertEqual(before, (vertices.tobytes(), faces.tobytes()))

    def test_ease_spreads_through_tight_folds_without_inverting_cloth(self):
        vertices = np.array([(x, y, z) for y in (0, .1)
                             for x, z in zip((-.2, -.1, 0, .1, .2), (.05, 0, .05, 0, .05))])
        faces = np.array([face for i in range(4) for face in ((i, i+1, i+5), (i+1, i+6, i+5))])
        normals = surface_pattern.vertex_normals(vertices, faces)
        before = vertices.tobytes(), faces.tobytes(), normals.tobytes()
        def turned(directions):
            p = vertices[faces]
            old = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
            p = (vertices + .3 * directions)[faces]
            new = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
            return ((old * new).sum(axis=1) <= 0).any()
        self.assertTrue(turned(normals))
        self.assertFalse(turned(body_mesh.ease_normals(vertices, faces, normals, .3)))
        np.testing.assert_array_equal(body_mesh.ease_normals(vertices, faces, normals, 0), normals)
        self.assertEqual(before, (vertices.tobytes(), faces.tobytes(), normals.tobytes()))

    def test_sewn_curve_lengths_match_in_every_size_without_moving_endpoints(self):
        vertices, faces = tube()
        cuts = [(j * 32 + i, (j + 1) * 32 + i) for j in range(8) for i in (0, 16)]
        pattern = surface_pattern.build(vertices, faces, cuts, ease=0)
        pattern.charts[1].flat.points *= 1.004
        baseline = document.new_garment('Unequal')
        surface_pattern.add_to_garment(baseline, pattern)
        self.assertGreater(max(abs(sewing.side_length(baseline, s.a) - sewing.side_length(baseline, s.b))
                               for s in baseline.seams), .0001)
        garment = document.new_garment('Sizes')
        editing.add_rectangle(garment, 'Existing', (0, 0), (.05, .05))
        sizes.add(garment, 'Small')
        sizes.add(garment, 'Large')
        body_pattern.add_to_garment(garment, pattern, 'Drawn')
        for size in garment.sizes:
            own = sizes.at_size(garment, size.name)
            self.assertEqual(len(own.pieces), 3)
            self.assertTrue(own.seams)
            for seam in own.seams:
                self.assertAlmostEqual(sewing.side_length(own, seam.a), sewing.side_length(own, seam.b), places=8)
            for a, b in zip(baseline.pieces, own.pieces[1:]):
                np.testing.assert_allclose(list(a.points.values()), list(b.points.values()), atol=1e-10)
            document.validate(own)

    def test_a_cut_added_on_one_side_splits_and_sews_the_other_side(self):
        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
                             [2, 0, 0], [2, 1, 0], [1, .5, 0]])
        left = surface_pattern.Chart(np.array([0, 1, 2, 3]), np.array([[0, 1, 2], [1, 3, 2]]),
                                     np.array([0, 1]), [np.array([0, 1, 3, 2])])
        right = surface_pattern.Chart(np.array([1, 4, 5, 3, 6]), np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4]]),
                                      np.array([2, 3, 4]), [np.array([0, 1, 2, 3, 4])])
        for chart in (left, right):
            chart.flat = flatten.Flat(vertices[chart.source, :2].copy(), np.zeros(len(chart.triangles)), 0., False)
        pattern = surface_pattern.SurfacePattern([left, right], vertices.copy(), [], 0., 0.)
        self.assertEqual(surface_pattern._paired(pattern.charts), [])
        body_seams.synchronize(pattern, {(1, 3)})
        self.assertEqual(len(pattern.seams), 2)
        self.assertEqual(len(left.triangles), 3)
        self.assertFalse(left.flat.flipped)
        self.assertFalse(right.flat.flipped)
        self.assertLess(left.flat.stretch.max(), 1e-12)
        for a, b in pattern.seams:
            np.testing.assert_allclose(pattern.positions[pattern.charts[a[0]].source[list(a[1:])]],
                                       pattern.positions[pattern.charts[b[0]].source[list(b[1:])]][::-1])

    def test_coincident_drawn_seams_on_separate_parts_are_not_joined(self):
        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 1, 0]])
        chart = surface_pattern.Chart(np.array([0, 1, 2]), np.array([[0, 1, 2]]), np.array([0]),
                                      [np.array([0, 1, 2])], flatten.Flat(vertices[:3, :2], np.zeros(1), 0., False))
        pattern = surface_pattern.SurfacePattern([chart], vertices, [], 0., 0.)
        with self.assertRaisesRegex(ValueError, 'separate surfaces'):
            body_seams.synchronize(pattern, {(1, 2), (3, 4)})

    def test_bad_surfaces_fail_with_designer_messages_and_uv_seams_weld(self):
        with self.assertRaisesRegex(SurfaceError, 'without area'):
            Surface([[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[0, 1, 2]])
        with self.assertRaisesRegex(SurfaceError, 'two layers'):
            Surface(sheet().vertices, [[0, 1, 2], [1, 0, 3], [0, 1, 3]])
        vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 0, 0], [1, 1, 0], [0, 1, 0]])
        joined = weld(vertices, np.array([[0, 1, 2], [3, 4, 5]]))
        self.assertEqual(len(set(label_faces(joined))), 1)
        fixed = face_outward(vertices, np.array([joined[0], joined[1][::-1]]))
        self.assertEqual(len(set(label_faces(fixed))), 1)


if __name__ == '__main__':
    unittest.main()
