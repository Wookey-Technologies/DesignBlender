# SPDX-License-Identifier: Apache-2.0
import copy
import json
import unittest

import numpy as np

from designblender.core import document, editing, lines, mirroring, shaping, sizes, starters, steam, symmetry
from designblender.core.fabric_metric import rest_metric
from designblender.core.steam_brush import Surface, falloff
from samples import add_rectangle
from steam_samples import fill, sheet


class SteamTest(unittest.TestCase):
    def test_empty_field_preserves_rest_bits_and_uniform_steam_multiplies_shrinkage(self):
        g, mesh, _ = sheet()
        p = g.pieces[0]
        p.grain, p.shrink_weft, p.shrink_warp = .7, 10, -5
        plain = rest_metric(g, mesh)
        p.steam = document.Steam()
        np.testing.assert_array_equal(rest_metric(g, mesh), plain)
        fill(p, 25)
        np.testing.assert_allclose(rest_metric(g, mesh), plain * .75, atol=1e-16)

    def test_bilinear_sampling_is_continuous_and_zero_outside_sparse_nodes(self):
        field = document.Steam(cell=.01, values={'0,0': 40})
        np.testing.assert_allclose(steam.sample(field, [(0, 0), (.005, 0), (.005, .005), (.02, 0)]), [40, 20, 10, 0])
        values = steam.sample(field, [(x, 0) for x in np.linspace(0, .02, 1001)])
        self.assertLess(np.abs(np.diff(values)).max(), .081)
        np.testing.assert_allclose(falloff([0, .5, 1, 2], 1), [1, .5, 0, 0])

    def test_paint_limits_stretch_smooth_and_clear(self):
        g, _, _ = sheet()
        pid = g.pieces[0].id
        def dab(amount, limit=40, smooth=False):
            steam.paint(g, {pid: (steam.grid(g.piece(pid)), {'0,0': 1, '1,0': .5})}, amount, limit, smooth)
        dab(100)
        self.assertEqual(g.piece(pid).steam.values['0,0'], 40)
        dab(-100)
        self.assertEqual(g.piece(pid).steam.values['0,0'], -20)
        dab(100, 12)
        self.assertEqual(g.piece(pid).steam.values['0,0'], 12)
        dab(4, smooth=True)
        self.assertEqual(g.piece(pid).steam.values['0,0'], 8)
        steam.clear(g, [])
        self.assertIsNotNone(g.piece(pid).steam)
        steam.clear(g, [pid])
        self.assertIsNone(g.piece(pid).steam)

    def test_invalid_fields_and_frozen_cloth_explain_the_problem(self):
        g, _, _ = sheet()
        p = g.pieces[0]
        for field in (document.Steam(cell=0), document.Steam(values={'x': 2}), document.Steam(values={'0,0': 41})):
            p.steam = field
            with self.assertRaises(document.DocumentError):
                document.dumps(g)
        p.steam, p.state = None, 'frozen'
        with self.assertRaisesRegex(editing.EditError, 'active'):
            steam.paint(g, {p.id: (steam.grid(p), {'0,0': 1})}, 5)

    def test_round_trip_compact_json_and_independent_17_migration(self):
        g, _, _ = sheet()
        fill(g.pieces[0], 20)
        text = document.dumps(g)
        self.assertEqual(document.dumps(document.loads(text)), text)
        self.assertIn('"values": {"', text)
        old = json.loads(text)
        old['schema_version'] = 17
        del old['garment']['pieces'][0]['steam']
        self.assertIsNone(document.loads(json.dumps(old)).pieces[0].steam)
        old['schema_version'] = 16
        self.assertIsNone(document.loads(json.dumps(old)).pieces[0].steam)

    def test_copy_mirror_and_starter_keep_independent_fields(self):
        g, _, _ = sheet()
        p = g.pieces[0]
        fill(p, 20, lambda xy: xy[0] / .1)
        copies = editing.duplicate_pieces(g, [p.id], (.2, 0))
        np.testing.assert_allclose(steam.sample(copies[0].steam, [[.05, .03]]), [10])
        mirrored = mirroring.mirror_copy(g, [p.id])[0]
        np.testing.assert_allclose(steam.sample(mirrored.steam, [[-.05, .03]]), [10])
        steam.clear(g, [copies[0].id])
        self.assertIsNotNone(g.piece(p.id).steam)
        saved = starters.prepare_for_save(g)
        self.assertEqual(saved.piece(p.id).steam, g.piece(p.id).steam)

    def test_scale_and_pattern_moves_preserve_the_field_on_existing_cloth(self):
        g, _, _ = sheet()
        p = g.pieces[0]
        fill(p, 20, lambda xy: xy[0] / .1)
        editing.scale_garment(g, 2)
        np.testing.assert_allclose(steam.sample(g.piece(p.id).steam, [[.1, .06]]), [10])
        editing.set_point_position(g, next(iter(p.points)), (-.01, -.01))
        np.testing.assert_allclose(steam.sample(g.piece(p.id).steam, [[.1, .06]]), [10])

    def test_cut_and_join_preserve_both_sides(self):
        g, _, _ = sheet()
        p = g.pieces[0]
        fill(p, 20, lambda xy: xy[0] / .1)
        line = lines.add_line(g, p.id, [(p.outline[0].id, .5), (p.outline[2].id, .5)])
        result = shaping.cut(g, line)
        for pid in result:
            piece = g.piece(pid)
            point = np.mean(list(piece.points.values()), axis=0)
            np.testing.assert_allclose(steam.sample(piece.steam, [point]), [point[0]*200], atol=1e-5)
        seam = g.seams[-1].id
        shaping.join(g, seam)
        values = steam.sample(g.pieces[0].steam, [[.025, .025], [.075, .025]])
        np.testing.assert_allclose(values, [5, 15], atol=1e-5)

    def test_named_sizes_share_one_base_field_even_after_switch_and_cut(self):
        g, mesh, _ = sheet()
        p = g.pieces[0]
        fill(p, 20, lambda xy: xy[0] / .1)
        original = copy.deepcopy(p.steam)
        sizes.from_percent(g, {'Large': 200})
        sizes.switch(g, 'Large')
        np.testing.assert_allclose(steam.base_points(g, g.piece(p.id), [[.1, .06]]), [[.05, .03]], atol=1e-14)
        np.testing.assert_allclose(steam.sample(g.piece(p.id).steam,
            steam.base_points(g, g.piece(p.id), [[.1, .06]])), [10])
        self.assertEqual(g.piece(p.id).steam, original)
        steam.clear(g)
        sizes.switch(g, g.base_size)
        self.assertIsNone(g.piece(p.id).steam)

    def test_symmetric_strokes_and_smoothing(self):
        g = document.new_garment('Back')
        p = editing.add_rectangle(g, 'Back', (-.1, -.1), (.1, .1))
        symmetry.make_symmetric(g, p.id)
        grid = document.Steam(cell=.01)
        steam.paint(g, {p.id: (grid, {'5,0': 1})}, 10)
        np.testing.assert_allclose(steam.sample(g.piece(p.id).steam, [[.05, 0], [-.05, 0]]), [10, 10])
        steam.paint(g, {p.id: (steam.grid(g.piece(p.id)), {'5,0': 1})}, 4, smooth=True)
        np.testing.assert_allclose(steam.sample(g.piece(p.id).steam, [[.05, 0], [-.05, 0]]), [6, 6])

    def test_brush_follows_surface_across_seam_and_excludes_unconnected_layer(self):
        g, mesh, pos = sheet(11)
        p = add_rectangle(g, 'Other layer', .1, .1)
        mesh.pieces.append(p.id)
        mesh.rest = np.concatenate([mesh.rest, mesh.rest])
        mesh.triangles = np.concatenate([mesh.triangles, mesh.triangles+121])
        mesh.vertex_piece = np.repeat([0, 1], 121)
        mesh.triangle_piece = np.repeat([0, 1], 200)
        pos = np.concatenate([pos, pos+(0, 0, -.001)])
        surface = Surface(g, mesh)
        stamps = surface.stamp(g, pos, 0, pos[0], .05)
        self.assertEqual(set(stamps), {mesh.pieces[0]})
        surface = Surface(g, mesh, [(np.array([0]), np.array([121]))])
        stamps = surface.stamp(g, pos, 0, pos[0], .05)
        self.assertEqual(set(stamps), set(mesh.pieces))
        mesh.triangles[200:] = mesh.triangles[200:, ::-1]
        stamps = surface.stamp(g, pos, 0, pos[0], .05, facing=(0, 0, -1))
        self.assertEqual(set(stamps), {mesh.pieces[0]})
        # Fold a remote half onto the brush. Its path along cloth is still long.
        g, mesh, pos = sheet(31, .3)
        pos[mesh.rest[:, 0] > .15, 0] -= .25
        stamps = Surface(g, mesh).stamp(g, pos, 0, pos[0], .04)
        indexes = [tuple(map(int, key.split(','))) for key in stamps[g.pieces[0].id][1]]
        self.assertLess(steam.nodes(stamps[g.pieces[0].id][0], indexes)[:, 0].max(), .05)

    def test_grid_and_radius_scale_for_doll_and_giraffe(self):
        for width in (.02, 10):
            g, mesh, pos = sheet(11, width)
            surface = Surface(g, mesh)
            cell = surface.fields[g.pieces[0].id].cell
            self.assertLess(cell, width / 10)
            stamps = surface.stamp(g, pos, 0, pos[0], width*.2)
            self.assertTrue(stamps)

    def test_size_preview_and_nonbase_geometry_edits_keep_the_shared_base_frame(self):
        g, _, _ = sheet()
        fill(g.pieces[0], 20)
        pid = g.pieces[0].id
        sizes.from_percent(g, {'Large': 150})
        original = copy.deepcopy(g.piece(pid).steam)
        view = sizes._view(g, 'Large')
        view.piece(pid).steam.values.clear()
        self.assertEqual(g.piece(pid).steam, original)
        sizes.switch(g, 'Large')
        editing.transform_points(g, list(g.piece(pid).points), matrix=np.eye(2)*1.1)
        self.assertEqual(g.piece(pid).steam, original)
        sizes.switch(g, g.base_size)
        self.assertEqual(g.piece(pid).steam, original)

    def test_changing_base_size_reframes_the_shared_field(self):
        g, _, _ = sheet()
        p = g.pieces[0]
        fill(p, 20, lambda xy: xy[0]/.1)
        sizes.from_percent(g, {'Large': 200})
        sizes.set_base(g, 'Large')
        sizes.switch(g, 'Large')
        np.testing.assert_allclose(steam.sample(g.piece(p.id).steam, [[.1, .06]]), [10], atol=1e-5)
        sizes.switch(g, 'Base')
        np.testing.assert_allclose(steam.sample(g.piece(p.id).steam,
            steam.base_points(g, g.piece(p.id), [[.05, .03]])), [10], atol=1e-5)

    def test_one_stroke_on_both_mirrored_halves_keeps_both_patches(self):
        g, _, _ = sheet()
        a = g.pieces[0]
        b = mirroring.mirror_copy(g, [a.id])[0]
        steam.paint(g, {a.id: (document.Steam(), {'2,3': 1}),
                        b.id: (document.Steam(), {'-7,3': 1})}, 10)
        np.testing.assert_allclose(steam.sample(g.piece(a.id).steam, [[.02, .03], [.07, .03]]), [10, 10])
        np.testing.assert_allclose(steam.sample(g.piece(b.id).steam, [[-.02, .03], [-.07, .03]]), [10, 10])
        # A linked half can acquire a new grid frame during the same stroke.
        g, mesh, positions = sheet()
        a = g.pieces[0]
        b = mirroring.mirror_copy(g, [a.id])[0]
        surface = Surface(g, mesh)
        steam.paint(g, {b.id: (document.Steam(), {'-2,3': 1})}, 10)
        stamps = surface.stamp(g, positions, 74, positions[40], .015)
        steam.paint(g, stamps, 10)
        self.assertGreater(steam.sample(g.piece(a.id).steam, [[.07, .03]])[0], 7)

    def test_cut_and_join_from_another_size_keep_the_base_field(self):
        g, _, _ = sheet()
        pid = g.pieces[0].id
        fill(g.piece(pid), 20, lambda p: p[0]/.1)
        sizes.from_percent(g, {'Large': 150})
        sizes.switch(g, 'Large')
        p = g.piece(pid)
        line = lines.add_line(g, pid, [(p.outline[0].id, .5), (p.outline[2].id, .5)])
        ids = shaping.cut(g, line)
        for pid in ids:
            piece = g.piece(pid)
            point = np.mean(list(piece.points.values()), axis=0)[None]
            point = steam.base_points(g, piece, point)
            np.testing.assert_allclose(steam.sample(piece.steam, point), point[:, 0]*200, atol=1e-5)
        shaping.join(g, g.seams[-1].id)
        sizes.switch(g, g.base_size)
        np.testing.assert_allclose(steam.sample(g.pieces[0].steam, [[.025, .025], [.075, .025]]), [5, 15], atol=1e-5)
