# SPDX-License-Identifier: Apache-2.0
"""Fastenings connect existing particles without cutting the pattern."""

import unittest

import numpy as np

from designblender.core import buttons, document, tacks
from designblender.core.meshing import GarmentMesh
from designblender.export import sansar_v2
from samples import add_rectangle


def panels(names=('Under', 'Over')):
    g = document.new_garment('Placket')
    for name in names:
        add_rectangle(g, name, .08, .16)
    flat = np.array([(x, y) for y in range(9) for x in range(5)]) * .02
    faces = []
    for v in range(40):
        if v % 5 != 4:
            faces.extend([(v, v+1, v+6), (v, v+6, v+5)])
    faces = np.asarray(faces)
    pieces = np.arange(len(names))
    mesh = GarmentMesh([p.id for p in g.pieces], np.tile(flat, (len(names), 1)),
                       np.repeat(pieces, len(flat)), np.vstack([faces + i * len(flat) for i in pieces]),
                       np.repeat(pieces, len(faces)), [], {})
    return g, mesh, np.column_stack((mesh.rest, mesh.vertex_piece * .003))


def fasten(g, point, other=None):
    a, b = g.pieces[:2]
    hole = buttons.add(g, b.id, other or point, buttonhole=True)
    return buttons.add(g, a.id, point, hole=hole.id, fastened=True)


class PointStitchTest(unittest.TestCase):
    def test_only_fastened_marks_on_vertices_edges_and_faces_add_pairs(self):
        g, mesh, pos = panels()
        marks = [(.04, .02), (.03, .07), (.034, .132)]
        fastened = [fasten(g, point).id for point in marks]
        undone = fasten(g, (.04, .1))
        buttons.unfasten(g, [undone.id])
        before = document.dumps(g), mesh.rest.copy(), mesh.triangles.copy(), pos.copy()
        # No preferred direction or position in space.
        result = sansar_v2.prepare(g, mesh, pos[:, [2, 0, 1]] + (.3, -.4, .1))
        self.assertEqual([s['id'] for s in result.extension['seams']], fastened)
        np.testing.assert_array_equal(result.triangles, mesh.triangles)
        np.testing.assert_allclose(result.corner_rest, mesh.rest[mesh.triangles])
        self.assertEqual(document.dumps(g), before[0])
        for actual, original in zip((mesh.rest, mesh.triangles, pos), before[1:]):
            np.testing.assert_array_equal(actual, original)

    def test_missing_panel_leaves_no_dangling_tack(self):
        g, mesh, pos = panels(('Under',))
        missing = add_rectangle(g, 'Over', .08, .16)
        tack = tacks.add(g, g.pieces[0].id, (.04, .08), missing.id, (.04, .08))
        for state in ('off', 'active'):
            missing.state = state
            tack.length = .004 if state == 'off' else 0
            result = sansar_v2.prepare(g, mesh, pos)
            self.assertNotIn('seams', result.extension)
            self.assertTrue(any(tack.id in w and 'left out' in w and 'missing' in w for w in result.warnings))

    def test_frozen_body_tack_reports_the_missing_attachment(self):
        g, mesh, pos = panels(('Tab',))
        body = document.BodyPoint('body', (0, 1, 2), (1., 0., 0.), (0., 0., 0.))
        tack = tacks.add(g, g.pieces[0].id, (.04, .08), body=body, length=.005)
        g.pieces[0].state = 'frozen'
        result = sansar_v2.prepare(g, mesh, pos)
        self.assertNotIn('attachments', result.extension)
        self.assertTrue(any(tack.id in w and 'left out' in w and 'frozen' in w for w in result.warnings))
        self.assertFalse(any('will hold' in w for w in result.warnings))

    def test_overlapping_tack_grips_do_not_collapse_a_cloth_edge(self):
        from designblender.solver.tacks import tack_holds
        g, mesh, pos = panels(('Tab',))
        piece = g.pieces[0].id
        tack = tacks.add(g, piece, (.04, .08), piece, (.04, .10))
        holds, warnings = tack_holds(g, mesh)
        self.assertFalse(holds)
        self.assertIn('too close', warnings[0])
        for length in (0., .004):
            tack.length = length
            result = sansar_v2.prepare(g, mesh, pos)
            self.assertNotIn('seams', result.extension)
            warning, = result.warnings
            self.assertIn(tack.id, warning)
            self.assertIn('overlap', warning)
            self.assertIn('particle distance', warning)

    def test_nearby_buttons_report_which_stitch_was_lost(self):
        g, mesh, pos = panels()
        first, second = [fasten(g, (.04, y)).id for y in (.071, .089)]
        result = sansar_v2.prepare(g, mesh, pos)
        self.assertEqual([s['id'] for s in result.extension['seams']], [first])
        lost = [w for w in result.warnings if 'stitch left out' in w]
        self.assertEqual(len(lost), 1)
        self.assertIn(second, lost[0])
        self.assertIn('smaller particle distance', lost[0])

    def test_two_points_on_one_piece_can_be_tacked_without_welding(self):
        g, mesh, pos = panels(('Fold',))
        piece = g.pieces[0].id
        tacks.add(g, piece, (.04, .04), piece, (.04, .12))
        result = sansar_v2.prepare(g, mesh, pos)
        seam, = result.extension['seams']
        self.assertEqual(seam['kind'], 'stitched')
        np.testing.assert_array_equal(result.lists[seam['pairs']][0], [[12, 32]])
        np.testing.assert_array_equal(result.triangles, mesh.triangles)
