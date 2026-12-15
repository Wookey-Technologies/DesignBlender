# SPDX-License-Identifier: Apache-2.0
import copy
import json
import math
import unittest

import numpy as np

from designblender.core import curves, document as d, editing, fabrics, lines, mirroring, pattern_dxf, pattern_svg, sewing, shaping, symmetry, trims
from test_join import two_rectangles
from pleat_samples import panel
from tangles import crossings


class TrimTest(unittest.TestCase):
    def setUp(self):
        self.g = d.new_garment('Trims')
        self.p = editing.add_rectangle(self.g, 'Panel', (0, 0), (.3, .4))

    def add(self, indices=(0,), **kw):
        return trims.add_trim(self.g, [self.p.outline[i].id for i in indices], **kw)

    def test_schema_migration_validation_and_atomic_fields(self):
        t = self.add()
        self.assertEqual(d.loads(d.dumps(self.g)), self.g)
        data = json.loads(d.dumps(self.g))
        self.assertEqual(data['schema_version'], d.SCHEMA_VERSION)
        for version in range(1, 12):  # trims were added in schema 12
            old = copy.deepcopy(data)
            old['schema_version'] = version
            del old['garment']['trims']
            self.assertEqual(d.loads(json.dumps(old)).trims, [])
        data['schema_version'] = 12
        self.assertEqual(d.loads(json.dumps(data)).trims, [t])
        missing = copy.deepcopy(data)
        del missing['garment']['trims']
        with self.assertRaises(d.DocumentError):
            d.loads(json.dumps(missing))
        data['schema_version'] = d.SCHEMA_VERSION+1
        with self.assertRaises(d.DocumentError):
            d.loads(json.dumps(data))
        for field, value in [('width', 0), ('width', math.nan), ('width', True), ('kind', 'ribbon'),
                             ('color', (2, 0, 0)), ('color', (math.nan, 0, 0)), ('color', (0, 0)),
                             ('fabric', 'fabric-999'), ('name', 3), ('spans', []),
                             ('spans', [d.Span('edge-999')]), ('spans', [d.Span(t.spans[0].edge, .5, .5)])]:
            before = d.dumps(self.g)
            with self.subTest(field=field, value=value):
                with self.assertRaises(editing.EditError):
                    trims.set_trim(self.g, t.id, **{field: value})
                self.assertEqual(d.dumps(self.g), before)
                bad = copy.deepcopy(self.g)
                setattr(bad.trims[0], field, value)
                with self.assertRaises(d.DocumentError):
                    d.validate(bad)

    def test_binding_refuses_seams_but_allows_unsewn_part(self):
        edge = self.p.outline[0].id
        seam = sewing.add_seam(self.g, [d.Span(edge, .3, .7)], [d.Span(self.p.outline[2].id, .7, .3)])
        with self.assertRaisesRegex(editing.EditError, 'open edges'):
            self.add(kind='binding')
        t = trims.add_trim(self.g, kind='binding', spans=[d.Span(edge, 0, .2)])
        before = d.dumps(self.g)
        with self.assertRaisesRegex(editing.EditError, 'remove it'):
            sewing.set_seam_side(self.g, seam.id, 'a', [d.Span(edge)])
        self.assertEqual(d.dumps(self.g), before)
        trims.delete_trims(self.g, [t.id])
        t = trims.add_trim(self.g, spans=seam.a+seam.b)
        self.assertEqual(len(trims.paths(self.g, t)), 1)
        d.validate(self.g)

    def test_baking_piping_maps_a_reversed_partial_seam_to_both_panels(self):
        q = editing.add_rectangle(self.g, 'Other', (.4, 0), (.7, .4))
        a, b = self.p.outline[1].id, q.outline[3].id
        sewing.add_seam(self.g, [d.Span(a, .25, .75)], [d.Span(b, 1, 0)])
        t = trims.add_trim(self.g, spans=[d.Span(b, .5, 1)])
        self.assertEqual(len(trims.paths(self.g, t)), 1)
        runs = trims.paths(self.g, t, both_sides=True)
        self.assertEqual([r.piece for r in runs], [self.p.id, q.id])
        self.assertEqual({r.fabric_piece for r in runs}, {q.id})
        np.testing.assert_allclose([np.ptp(r.points[:, 1]) for r in runs], [.1, .2])
        t.spans = [d.Span(a, .25, .5)]
        self.assertEqual({r.piece for r in trims.paths(self.g, t, both_sides=True)}, {self.p.id, q.id})

    def test_zipper_piping_only_spreads_to_the_joined_part_in_either_direction(self):
        q = editing.add_rectangle(self.g, 'Other', (.4, 0), (.7, .4))
        a, b = self.p.outline[1].id, q.outline[3].id
        seam = sewing.add_seam(self.g, [d.Span(a)], [d.Span(b, 1, 0)])
        trim = self.add((1,))
        editing.split_edge(self.g, b, .25)
        for source, target in ((self.p, q), (q, self.p)):
            trim.spans = copy.deepcopy(seam.a if source is self.p else seam.b)
            for closed in (0., .5, 1.):
                sewing.set_zipper(self.g, [seam.id], closed=closed)
                runs = trims.paths(self.g, trim, both_sides=True)
                for panel, length in ((source, .4), (target, .4 * closed)):
                    paths = [r.points[:, 1] for r in runs if r.piece == panel.id]
                    self.assertAlmostEqual(sum(np.ptp(path) for path in paths), length)
                    if paths:
                        self.assertAlmostEqual(min(y.min() for y in paths), -.2)
            sewing.flip_zipper(self.g, [seam.id])
            sewing.set_zipper(self.g, [seam.id], closed=.25)
            paths = [r.points[:, 1] for r in trims.paths(self.g, trim, both_sides=True)
                     if r.piece == target.id]
            self.assertAlmostEqual(min(y.min() for y in paths), .1)
            sewing.flip_zipper(self.g, [seam.id])

    def test_existing_cords_share_one_profile_when_the_edges_are_sewn(self):
        a = self.add((0,))
        b = self.add((2,))
        sewing.add_seam(self.g, a.spans, [d.Span(self.p.outline[2].id, 1, 0)])
        self.assertTrue(trims.paths(self.g, a))
        self.assertFalse(trims.paths(self.g, b))
        before = d.dumps(self.g)
        with self.assertRaisesRegex(editing.EditError, 'already piping'):
            self.add((2,))
        self.assertEqual(d.dumps(self.g), before)
        sewing.delete_seams(self.g, [s.id for s in self.g.seams])
        self.assertTrue(trims.paths(self.g, b))
        d.validate(self.g)

    def test_partial_curved_split_merge_and_delete_preserve_locations(self):
        editing.set_curved(self.g, self.p.outline[0].id, True)
        editing.set_handles(self.g, self.p.outline[0].id, (.1, .03), (-.1, .03))
        t = self.add()
        t.spans[0].start, t.spans[0].end = .8, .2
        before = self.length(t)
        point, _ = editing.split_edge(self.g, t.spans[0].edge, .4)
        self.assertEqual(len(t.spans), 2)
        self.assertAlmostEqual(self.length(t), before, places=6)
        editing.delete_point(self.g, point)
        self.assertEqual(len(t.spans), 1)
        np.testing.assert_allclose((t.spans[0].start, t.spans[0].end), (.8, .2), atol=1e-4)
        editing.delete_pieces(self.g, [self.p.id])
        self.assertFalse(self.g.trims)

    def length(self, t):
        return sewing.side_length(self.g, t.spans)

    def test_cuts_join_spread_pleats_allowance_and_dart(self):
        for kind in ('piping', 'binding'):
            self.setUp()
            t = self.add((0, 1, 2, 3), kind=kind)
            lid = lines.add_line(self.g, self.p.id, [(self.p.outline[0].id, .5), (self.p.outline[2].id, .5)])
            old = self.length(t)
            shaping.cut(self.g, lid)
            self.assertAlmostEqual(self.length(t), old)
            shaping.join(self.g, self.g.seams[-1].id)
            self.assertAlmostEqual(self.length(t), old)
            d.validate(self.g)
            shaping.add_dart(self.g, self.g.pieces[0].outline[0].id, .5, .02, .04)
            shaping.offset_outline(self.g, self.g.pieces[0].id, .002)
            d.validate(self.g)
        g, a, b, seam = two_rectangles()
        t = trims.add_trim(g, spans=seam.a)
        result = shaping.join(g, seam.id)
        self.assertFalse(g.trims)
        self.assertTrue(any('piping' in m for m in result['messages']))
        g, a, b, seam = two_rectangles()
        trims.add_trim(g, spans=seam.a)
        shaping.join(g, seam.id, keep_line=True)
        d.validate(g)
        self.assertTrue(g.trims)
        for operation in ('spread', 'pleat'):
            g, p, lid = panel()
            trims.add_trim(g, [e.id for e in p.outline])
            if operation == 'spread':
                shaping.spread(g, lid, .01, .01)
            else:
                shaping.pleat(g, lid, .01)
            d.validate(g)
            self.assertGreater(len(g.trims[0].spans), 4)

    def test_internal_cut_line_cutout_and_hole(self):
        lid = lines.add_line(self.g, self.p.id, [(self.p.outline[0].id, .5), (self.p.outline[2].id, .5)])
        t = trims.add_trim(self.g, [self.p.lines[0].edges[0].id])
        shaping.cut(self.g, lid)
        d.validate(self.g)
        self.assertEqual(len(t.spans), 1)
        self.setUp()
        lid = lines.add_rectangle(self.g, self.p.id, (.05, .05), (.2, .3))
        trims.add_trim(self.g, [e.id for e in self.p.lines[0].edges])
        new = lines.line_to_piece(self.g, lid)
        self.assertEqual(len(self.g.trims), 2)
        editing.delete_line(self.g, lid)
        self.assertEqual(len(self.g.trims), 1)
        d.validate(self.g)
        trims.add_trim(self.g, [e.id for e in self.g.piece(new).outline], kind='binding')
        d.validate(self.g)

    def test_mirror_linked_topology_unlink_duplicate_and_unfold(self):
        t = self.add((0, 1), kind='binding')
        other, = mirroring.mirror_copy(self.g, [self.p.id])
        self.assertEqual(len(self.g.trims), 2)
        editing.split_edge(self.g, self.p.outline[0].id, .4)
        self.assertEqual(len(self.g.trims[0].spans), len(self.g.trims[1].spans))
        mirroring.unpair(self.g, [self.p.id])
        editing.duplicate_pieces(self.g, [self.p.id], (.5, 0))
        self.assertEqual(len(self.g.trims), 3)
        d.validate(self.g)
        self.setUp()
        t = self.add((0,))
        symmetry.unfold(self.g, self.p.id, self.p.outline[3].id)
        self.assertEqual(len(t.spans), 2)
        d.validate(self.g)

    def test_partial_seam_mapping_keeps_unsewn_lengths_and_deduplicates(self):
        a, b = self.p.outline[0].id, self.p.outline[2].id
        sewing.add_seam(self.g, [d.Span(a, .2, .8)], [d.Span(b, .8, .2)])
        spans = trims._cord_spans(self.g, [d.Span(a, .3, .5), d.Span(b)])
        self.assertAlmostEqual(sum(curves.length(editing.edge_curve(*self.g.edge_owners()[s.edge]))*abs(s.end-s.start) for s in spans), .3)
        self.assertTrue(any(s.edge == b for s in spans))
        d.validate(self.g)

    def test_closed_collar_has_no_caps_and_follows_front_in_any_pose(self):
        p = self.p
        sewing.add_seam(self.g, [d.Span(p.outline[1].id)], [d.Span(p.outline[3].id, 1, 0)])
        self.add((0, 2))
        rest = np.array([(x, y) for y in (-.2, .2) for x in np.linspace(-.15, .15, 33)])
        faces = np.array([f for i in range(32) for f in ((i, i+1, i+34), (i, i+34, i+33))])
        angle = (rest[:, 0]+.15)/.3*2*np.pi
        positions = np.column_stack((.05*np.cos(angle), .05*np.sin(angle), rest[:, 1]))
        surface = ([p.id], np.zeros(len(faces), int), rest[faces], positions[faces])
        mesh, slots = trims.on_surface(self.g, surface, {})
        self.assertTrue(all(len(f) == 4 for f in mesh.faces))
        SweepTest().check_closed(mesh)
        rotation = np.array(((0, 0, 1), (1, 0, 0), (0, 1, 0)))
        turned = (*surface[:3], surface[3] @ rotation.T + (3, -2, 1))
        other, _ = trims.on_surface(self.g, turned, {})
        np.testing.assert_allclose(other.positions, mesh.positions @ rotation.T + (3, -2, 1), atol=1e-10)

    def test_continuous_binding_changes_fabric_and_thickness_at_join(self):
        g = d.new_garment('Two fabrics')
        a = editing.add_rectangle(g, 'A', (0, 0), (.1, .1))
        b = editing.add_rectangle(g, 'B', (.1, 0), (.2, .1))
        extra = fabrics.add_fabric(g)
        extra.thickness = .001
        b.fabric = extra.id
        sewing.add_seam(g, [d.Span(a.outline[1].id)], [d.Span(b.outline[3].id, 1, 0)])
        trims.add_trim(g, [a.outline[0].id, b.outline[0].id], kind='binding')
        rest = np.array([(-.05, -.05), (.05, -.05), (.05, .05), (-.05, .05)])
        faces = np.array(((0, 1, 2), (0, 2, 3)))
        flat = np.concatenate((rest[faces], rest[faces]))
        xyz = np.column_stack((rest, np.zeros(4)))
        solid = np.concatenate((xyz[faces], (xyz+(.1, 0, 0))[faces]))
        mesh, slots = trims.on_surface(g, ([a.id, b.id], np.array([0, 0, 1, 1]), flat, solid), {})
        self.assertEqual({fid for _, fid in slots}, {g.default_fabric, extra.id})
        self.assertEqual(sum(len(face) != 4 for face in mesh.faces), 2)
        self.assertAlmostEqual(mesh.uv[:, 0].max(), .2)
        self.assertAlmostEqual(mesh.positions[-22:, 2].max(), .0015)
        SweepTest().check_closed(mesh)

    def test_seam_side_b_keeps_its_own_fabric_when_drawn_once_on_a(self):
        g, a, b, seam = two_rectangles()
        extra = fabrics.add_fabric(g)
        b.fabric = extra.id
        t = trims.add_trim(g, spans=seam.b)
        run, = trims.paths(g, t)
        self.assertEqual(run.piece, a.id)
        self.assertEqual(run.fabric_piece, b.id)

    def test_binding_corner_between_pieces_has_one_snug_mitre(self):
        g = d.new_garment('Joined corner')
        a = editing.add_polygon(g, 'A', [(0, 0), (.1, 0), (.05, .05)])
        b = editing.add_polygon(g, 'B', [(0, 0), (.05, .05), (0, .1)])
        sewing.add_seam(g, [d.Span(a.outline[2].id)], [d.Span(b.outline[0].id, 1, 0)])
        trims.add_trim(g, [a.outline[0].id, b.outline[2].id], kind='binding', width=.006)
        flat = np.array([[p.points[e.start] for e in p.outline] for p in (a, b)])
        world = np.array([editing.to_table(p, xy) for p, xy in zip((a, b), flat)])
        solid = np.concatenate((world, np.zeros((2, 3, 1))), axis=2)
        mesh, _ = trims.on_surface(g, ([a.id, b.id], np.array([0, 1]), flat, solid), {})
        rings = mesh.positions.reshape(-1, 22, 3)
        joint = np.linalg.norm(rings[:, 1, :2], axis=1).argmin()
        np.testing.assert_allclose(rings[joint, 21, :2], (.006, .006), atol=1e-10)
        SweepTest().check_closed(mesh)
        for face in mesh.faces[:-2:22]:
            x, y, z = mesh.positions[face[:3]]
            self.assertGreaterEqual(np.cross(y-x, z-x)[2], -1e-12)

    def test_deleted_fabric_returns_trim_to_piece_fabric(self):
        extra = fabrics.add_fabric(self.g)
        t = self.add(fabric=extra.id)
        fabrics.delete_fabric(self.g, extra.id)
        self.assertIsNone(t.fabric)
        d.validate(self.g)

    def test_edge_edits_keep_a_trim_that_no_longer_fits_and_report_it(self):
        t = self.add((0, 1, 2, 3))
        editing.scale_garment(self.g, .005)
        d.validate(self.g)
        self.assertEqual(len(t.spans), 4)
        self.assertIsNotNone(trims.geometry_problem(self.g, t))
        self.assertEqual(trims.paths(self.g, t), [])
        trims.set_trim(self.g, t.id, width=.00002)
        self.assertIsNone(trims.geometry_problem(self.g, t))
        self.assertTrue(trims.paths(self.g, t))

    def test_pattern_exports_keep_working_and_leave_trims_in_source(self):
        t = self.add(kind='binding')
        for codec in (pattern_dxf, pattern_svg):
            imported = codec.loads(codec.dumps(self.g))
            self.assertEqual(len(imported.pieces), 1)
            self.assertEqual(self.g.trims, [t])


class SweepTest(unittest.TestCase):
    def test_surface_border_is_smooth_through_mesh_points_with_exact_ends(self):
        x = np.linspace(-.12, .12, 9)
        rest = np.array([(u, v) for v in (0, .04) for u in x])
        triangles = np.array([f for i in range(8) for f in ((i, i+1, i+10), (i, i+10, i+9))])
        solid = np.column_stack((rest, .025*np.cos(rest[:, 0]*14)))
        corners = rest[[0, 8, 9, 17]]
        points = np.column_stack((x, np.zeros(9)))
        result, _, _ = trims._sample(rest[triangles], solid[triangles], points, np.tile((0, 1), (9, 1)), {}, corners)
        np.testing.assert_allclose(result, solid[:9], atol=1e-12)
        epsilon = 1e-6
        points = np.array([(u+d, 0) for u in x[1:-1] for d in (-epsilon, 0, epsilon)])
        p, _, _ = trims._sample(rest[triangles], solid[triangles], points, np.tile((0, 1), (len(points), 1)), {}, corners)
        p = p.reshape(-1, 3, 3)
        left, right = (p[:, 1]-p[:, 0])/epsilon, (p[:, 2]-p[:, 1])/epsilon
        np.testing.assert_allclose(left, right, atol=2e-5)

    def test_noisy_corner_attributes_weld_and_preserve_affine_maps(self):
        flat = np.array([[(0., 0), (.1, 0), (.1, .1)], [(0, 0), (.1, .1), (0, .1)]])
        flat[1, :2] += 2e-9
        transform = np.array([[.8, -.2], [.3, .9], [.5, .1]])
        solid = flat @ transform.T+(3, -2, 1)
        points = np.array([[0, 0], [.03, 0], [.1, 0], [.1, .04], [.1, .1]])
        cache = {}
        result, _, _ = trims._sample(flat, solid, points, np.tile((0, 1), (len(points), 1)), cache,
                                     np.array([[0, 0], [.1, 0], [.1, .1], [0, .1]]))
        self.assertEqual(len(cache['border'][2]), 4)
        np.testing.assert_allclose(result, points @ transform.T+(3, -2, 1), atol=1e-8)
        g = d.new_garment('Small true turn')
        p = editing.add_polygon(g, 'Panel', [(0, 0), (.1, 0), (.2, .02), (.2, .1), (0, .1)])
        point = p.points[p.outline[1].start]
        self.assertLess(np.linalg.norm(trims._pattern_corners(p)-point, axis=1).min(), 1e-12)

    def test_binding_uvs_split_on_the_diagonal_mitre(self):
        points = [(0, 0), (.1, 0), (.1, .1)]
        mesh = self.sweep(points, 'binding', width=.008)
        # One front profile edge runs from the cut lip to the outside fold.
        a, b = mesh.positions[[22, 23]]
        np.testing.assert_allclose(a[:2], (.092, .008))
        np.testing.assert_allclose(b[:2], (.1, 0), atol=1e-12)
        self.assertGreater(a[2], mesh.positions[0, 2])
        uvs = []
        offset = 0
        for face in mesh.faces:
            if 22 in face and 23 in face:
                uvs.append(mesh.uv[offset+face.index(22), 0])
            offset += len(face)
        self.assertGreater(np.ptp(uvs), .01)

    def sweep(self, points, kind='piping', closed=False, width=.004):
        path = np.column_stack((points, np.zeros(len(points))))
        normal = np.tile((0, 0, 1.), (len(path), 1))
        inward = np.tile((0, 1., 0), (len(path), 1))
        return trims.sweep(path, normal, inward, width, kind, closed=closed)

    def check_closed(self, mesh):
        edges = [tuple(sorted((a, b))) for face in mesh.faces for a, b in zip(face, face[1:]+face[:1])]
        _, counts = np.unique(edges, axis=0, return_counts=True)
        self.assertTrue((counts == 2).all())
        self.assertTrue(np.isfinite(mesh.positions).all())
        self.assertEqual(len(mesh.uv), sum(map(len, mesh.faces)))

    def test_closed_loops_corners_short_edges_both_profiles(self):
        for points in ([], [(0, 0)], [(0, 0), (0, 0)]):
            mesh = self.sweep(points)
            self.assertEqual(mesh.positions.shape, (0, 3))
            self.assertEqual(mesh.faces, [])
            self.assertTrue(np.isfinite(mesh.uv).all())
        for kind in ('piping', 'binding'):
            for points, closed in [([(0, 0), (.1, 0), (.1, .1), (0, .1), (0, 0)], True),
                                   ([(0, 0), (.1, 0), (.10001, .00001), (.2, .02)], False),
                                   ([(0, 0), (0, 0), (1e-10, 0)], False)]:
                mesh = self.sweep(points, kind, closed)
                self.check_closed(mesh)
                self.assertGreater(len(mesh.faces), 0)

    def test_binding_mitres_have_no_reversed_front_quads(self):
        g = d.new_garment('Corners')
        for coords in [[(0, 0), (.04, 0), (.04, .03), (0, .03)],
                       [(0, 0), (.16, 0), (.16, .14), (.093, .14), (.08, .065), (.067, .14), (0, .14)]]:
            g.pieces.clear(); g.trims.clear()
            p = editing.add_polygon(g, 'Panel', coords)
            t = trims.add_trim(g, [e.id for e in p.outline], kind='binding', width=.006)
            run, = trims.paths(g, t)
            path = np.column_stack((run.points, np.zeros(len(run.points))))
            inward = np.column_stack((run.inward, np.zeros(len(run.points))))
            mesh = trims.sweep(path, np.tile((0, 0, 1), (len(path), 1)), inward, t.width, 'binding', closed=True)
            for face in mesh.faces[::22]:
                a, b, c = mesh.positions[face[:3]]
                self.assertGreaterEqual(np.cross(b-a, c-a)[2], -1e-12)
            self.check_closed(mesh)

    def test_round_cords_and_mitred_binding_do_not_cross(self):
        coords = [(0, 0), (.16, 0), (.16, .14), (.093, .14), (.08, .065), (.067, .14), (0, .14)]
        for kind in ('piping', 'binding'):
            g = d.new_garment('Corner')
            p = editing.add_polygon(g, 'Panel', coords)
            t = trims.add_trim(g, [e.id for e in p.outline], kind=kind)
            run, = trims.paths(g, t)
            path = np.column_stack((run.points, np.zeros(len(run.points))))
            mesh = trims.sweep(path, np.tile((0, 0, 1), (len(path), 1)),
                np.column_stack((run.inward, np.zeros(len(path)))), t.width, kind, closed=True)
            triangles = np.array([[f[0], f[j], f[j+1]] for f in mesh.faces for j in range(1, len(f)-1)])
            self.assertEqual(crossings(mesh.positions, triangles), 0)
            self.check_closed(mesh)
        g = d.new_garment('Too little room')
        p = editing.add_polygon(g, 'Panel', [(0, 0), (.1, 0), (.1, .1), (.052, .1), (.051, .07), (.05, .1), (0, .1)])
        for kind in ('piping', 'binding'):
            before = d.dumps(g)
            with self.assertRaisesRegex(editing.EditError, 'corner'):
                trims.add_trim(g, [e.id for e in p.outline], kind=kind)
            self.assertEqual(d.dumps(g), before)

    def test_binding_both_faces_fold_and_thickness_and_uv_meters(self):
        mesh = self.sweep([(0, 0), (.123, 0)], 'binding', width=.008)
        self.assertAlmostEqual(mesh.positions[:, 1].max(), .008)
        self.assertLess(mesh.positions[:, 1].min(), 0)
        self.assertAlmostEqual(mesh.positions[:, 2].max(), .0009)
        self.assertAlmostEqual(mesh.positions[:, 2].min(), -.0009)
        self.assertAlmostEqual(mesh.uv[:, 0].max(), .123)
        self.assertGreater(np.ptp(mesh.uv[:, 1]), .016)
        self.check_closed(mesh)

    def test_piping_front_normals_and_frame_rotates_with_cloth(self):
        mesh = self.sweep([(0, 0), (.2, 0)])
        self.assertGreater(mesh.positions[:, 2].max(), .003)
        signed = 0
        for face in mesh.faces:
            for k in range(1, len(face)-1):
                a, b, c = mesh.positions[[face[0], face[k], face[k+1]]]
                signed += np.dot(a, np.cross(b, c))/6
        self.assertGreater(signed, 0)
        path = np.array([(0, 0, 0), (.2, 0, 0)])
        rotated = trims.sweep(path, np.tile((0, -1, 0), (2, 1)), np.tile((0, 0, 1), (2, 1)), .004)
        np.testing.assert_allclose(rotated.positions, mesh.positions[:, (0, 2, 1)]*(1, -1, 1), atol=1e-12)


if __name__ == '__main__':
    unittest.main()
