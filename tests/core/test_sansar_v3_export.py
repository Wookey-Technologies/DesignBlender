# SPDX-License-Identifier: Apache-2.0
import math
import unittest
from unittest.mock import patch

import numpy as np

from designblender import solver
from designblender.core import document as d
from designblender.core.meshing import SeamChain
from designblender.export import sansar, sansar_glb as glb, sansar_v3 as v3, sansar_v3_check
from core.test_sansar_export import _make_two_piece_garment, _two_piece_mesh
from core.test_sansar_v3_check import generator


def garment(gap=0):
    g = _make_two_piece_garment()
    mesh, pos = _two_piece_mesh(g, gap=gap)
    for i, p in enumerate(g.pieces):
        for edge, ids in zip(p.outline, ([0, 1], [1, 2], [2, 3], [3, 0])):
            mesh.edge_vertices[edge.id] = np.array(ids) + 4 * i
    return g, mesh, pos


def render(prepared, reverse=False):
    file = generator.GLB()
    for section in sorted(set(prepared.triangle_material), reverse=reverse):
        triangles = prepared.triangles[prepared.triangle_material == section]
        uv = prepared.corner_uvs[prepared.triangle_material == section]
        ids = triangles.ravel()
        attrs = dict(POSITION=file.accessor([glb.to_gltf(p) for p in prepared.positions[ids]], 'VEC3', bounds=True),
                     TEXCOORD_0=file.accessor(uv.reshape(-1, 2), 'VEC2'),
                     _SANSAR_PARTICLE=file.accessor(ids))
        if len(ids) <= 65535:
            indices = file.accessor(np.arange(len(ids)), component=5123)
        else:
            indices = v3._append(file.doc, file.binary, np.arange(len(ids)), 'SCALAR', 5125, target=34963)
        file.doc['meshes'][0]['primitives'].append(dict(attributes=attrs, indices=indices))
    file.doc['buffers'][0]['byteLength'] = len(file.binary)
    return file.doc, file.binary


def listing(prepared, item, field='particles'):
    return prepared.lists[item[field]][0]


class ExportTest(unittest.TestCase):
    def test_cloth_reader_parses_once_and_keeps_the_exported_coordinates(self):
        from sansar_file import Cloth
        prepared = v3.prepare(*garment())
        data = v3.finish_glb(prepared, *render(prepared))
        with patch.object(glb, 'read_glb', wraps=glb.read_glb) as read:
            cloth = Cloth(data)
        read.assert_called_once_with(data)
        np.testing.assert_allclose(cloth.positions, prepared.positions, atol=1e-7)

    def test_short_fold_keeps_the_shared_pair_in_either_seam_order(self):
        g, mesh, pos = garment(.015)
        front, back = g.pieces
        g.seams.append(d.Seam('end', [d.Span(front.outline[0].id)],
                               [d.Span(back.outline[0].id, 1, 0)], fold=d.Fold(.7, 'mountain')))
        mesh.chains.append(SeamChain('end', np.array([0, 1]), np.array([5, 4])))
        for _ in range(2):
            prepared = v3.prepare(g, mesh, pos)
            seams = {s['id']: s for s in prepared.extension['seams']}
            self.assertEqual(seams['end']['fold'], dict(angle=.7, direction='mountain'))
            np.testing.assert_array_equal(listing(prepared, seams['end'], 'pairs'), [[0, 5], [1, 4]])
            np.testing.assert_array_equal(listing(prepared, seams['seam-1'], 'pairs'), [[2, 7]])
            self.assertFalse(prepared.warnings)
            v3.finish_glb(prepared, *render(prepared))
            g.seams.reverse()
            mesh.chains.reverse()
        # Two one-edge folds cannot both use the same corner.
        g.seams[0].fold = d.Fold(.3, 'valley')
        prepared = v3.prepare(g, mesh, pos)
        lost, = [s for s in prepared.extension['seams'] if 'fold' not in s]
        self.assertTrue(any(lost['id'] in w and 'fold' in w for w in prepared.warnings))

    def test_facing_turns_only_the_drape_to_positive_y(self):
        g, mesh, pos = garment()
        kept = v3.prepare(g, mesh, pos, facing='+Y')
        x, y, z = kept.positions.T
        for facing, axes in [('+X', (-y, x, z)), ('-X', (y, -x, z)), ('-Y', (-x, -y, z))]:
            with self.subTest(facing=facing):
                turned = v3.prepare(g, mesh, pos, facing=facing)
                np.testing.assert_allclose(turned.positions, np.column_stack(axes))
                np.testing.assert_array_equal(turned.corner_rest, kept.corner_rest)

    def test_diagonal_facing_turns_the_drape_without_scaling_it(self):
        g, mesh, pos = garment()
        kept = v3.prepare(g, mesh, pos, facing='+Y')
        x, y, z = kept.positions.T
        turned = v3.prepare(g, mesh, pos, facing=(3, -4))
        np.testing.assert_allclose(turned.positions, np.column_stack(((-4*x - 3*y)/5, (3*x - 4*y)/5, z)),
                                   atol=1e-12)
        np.testing.assert_array_equal(turned.corner_rest, kept.corner_rest)
        for bad in ((0, 0), (1, float('nan'))):
            with self.assertRaisesRegex(ValueError, 'horizontal'):
                v3.prepare(g, mesh, pos, facing=bad)

    def test_piece_local_rest_shrink_grain_and_steam_are_independent(self):
        g, mesh, pos = garment()
        p = g.pieces[0]
        p.grain = math.pi / 2
        p.shrink_warp, p.shrink_weft = 10, 20
        # Constant 20% steam at all four vertices.
        p.steam = d.Steam(cell=1, values={'0,0': 20, '1,0': 20, '0,1': 20, '1,1': 20})
        prepared = v3.prepare(g, mesh, pos, facing='+Y')
        np.testing.assert_allclose(prepared.corner_rest[:2], mesh.rest[mesh.triangles[:2]] * (.9, .8), atol=1e-15)
        np.testing.assert_array_equal(prepared.corner_rest[2:], mesh.rest[mesh.triangles[2:]])
        np.testing.assert_allclose(prepared.scales, [.8, .8, 1, 1])
        self.assertEqual(prepared.extension['pieces'][0]['grain'], math.pi / 2)
        # Rest coordinates have no packed-piece translation or glTF axis rotation.
        np.testing.assert_array_equal(prepared.corner_rest[2, 0], [0, 0])
        doc, binary = render(prepared)
        data = v3.finish_glb(prepared, doc, binary)
        saved, binary = glb.read_glb(data)
        accessor = sansar_v3_check.Accessors(saved, binary)
        ext = saved['extensions']['SANSAR_cloth']
        np.testing.assert_allclose(accessor.read(ext['triangleRestScale']), [.8, .8, 1, 1])
        prim = saved['meshes'][0]['primitives'][0]
        np.testing.assert_allclose(accessor.read(prim['attributes']['_SANSAR_REST'])[:3], prepared.corner_rest[0])
        g.pieces[0].steam = None
        unsteamed = v3.prepare(g, mesh, pos)
        doc, binary = render(unsteamed)
        ext = sansar_v3_check.check(v3.finish_glb(unsteamed, doc, binary))['extensions']['SANSAR_cloth']
        self.assertNotIn('triangleRestScale', ext)

    def test_shrink_at_diagonal_grain_keeps_the_piece_frame(self):
        g, mesh, pos = garment()
        p = g.pieces[0]
        p.grain, p.shrink_warp, p.shrink_weft = math.pi / 4, 10, 20
        prepared = v3.prepare(g, mesh, pos)
        expected = [[0, 0], [.34, -.02], [.315, .405], [0, 0], [.315, .405], [-.025, .425]]
        np.testing.assert_allclose(prepared.corner_rest[:2].reshape(-1, 2), expected, atol=1e-15)

    def test_fabrics_interfacing_deduplication_and_poisson_exact_numbers(self):
        g, mesh, pos = garment()
        f = g.fabrics[0]
        f.stretch_warp, f.stretch_weft, f.shear = 6000, 3000, 40
        f.bend_warp, f.bend_weft = .001, .002
        g.pieces[1].interfacing = d.Interfacing(stretch=3, bending=4)
        prepared = v3.prepare(g, mesh, pos)
        a, b = prepared.extension['fabrics']
        self.assertEqual(a['poisson'], .4)
        for key, val in dict(stretchWarp=18000, stretchWeft=9000, shear=120, bendWarp=.004, bendWeft=.008, poisson=.4).items():
            self.assertAlmostEqual(b[key], val)
        self.assertEqual([p['fabric'] for p in prepared.extension['pieces']], [0, 1])
        self.assertAlmostEqual(math.exp(-a['damping'] / 120), .985, places=12)
        for key in ('density', 'friction', 'thickness', 'damping'):
            self.assertEqual(b[key], a[key])
        for omitted in ('preset', 'contactDistance'):
            self.assertNotIn(omitted, a)
        g.pieces[0].interfacing = d.Interfacing(stretch=3, bending=4)
        self.assertEqual(len(v3.prepare(g, mesh, pos).extension['fabrics']), 1)
        f.stretch_warp = 60000
        limited = v3.prepare(g, mesh, pos)
        self.assertEqual(limited.extension['fabrics'][0]['poisson'], .49)
        self.assertIn(f.name, limited.warnings[0])
        self.assertGreater(1 - .49**2 * 9000 / 180000, 0)

    def test_buckling_tracks_exported_fabrics_outside_the_closed_v3_schema(self):
        g, mesh, pos = garment()
        g.fabrics[0].bend_warp, g.fabrics[0].bend_weft = .001, .002
        g.pieces[0].interfacing = d.Interfacing(stretch=2, bending=3)
        g.fabrics.append(d.Fabric('other', 'Crisp', buckling=.95))
        g.pieces[1].fabric = 'other'
        prepared = v3.prepare(g, mesh, pos)
        doc, binary = render(prepared)
        doc['extras'] = {'author': 'Pattern maker'}
        saved = sansar_v3_check.check(v3.finish_glb(prepared, doc, binary))
        a, b = saved['extensions']['SANSAR_cloth']['fabrics']
        self.assertEqual((a['bendWarp'], a['bendWeft']), (.003, .006))
        self.assertNotIn('buckling', b)
        self.assertEqual(saved['extras'], {'author': 'Pattern maker', 'designBlenderBuckling': [0, .95]})
        self.assertFalse(prepared.warnings)

    def test_each_fabric_uses_the_solver_damping_rate(self):
        g, mesh, pos = garment()
        g.pieces[1].interfacing = d.Interfacing(stretch=3, bending=4)
        with patch.object(solver, 'free_motion_damping', return_value=2.5):
            fabrics = v3.prepare(g, mesh, pos).extension['fabrics']
        self.assertEqual([f['damping'] for f in fabrics], [2.5, 2.5])

    def test_default_interfacing_is_distinct_from_bare_fabric(self):
        g, mesh, pos = garment()
        g.pieces[1].interfacing = d.Interfacing(stretch=1, bending=1)
        self.assertEqual(len(v3.prepare(g, mesh, pos).extension['fabrics']), 2)

    def test_band_round_ends_and_curves_cover_real_area(self):
        g, mesh, pos = garment()
        p = g.pieces[0]
        # A fully interior capsule: rectangle plus two half circles.
        p.points.update(start=(.1, .2), end=(.3, .2))
        edge = d.Edge('inside', 'start', 'end')
        p.lines = [d.InternalLine('held', [edge])]
        band = d.Attachment('Interior hold', 'waist', [d.Span(edge.id)], width=.03)
        from designblender.export.sansar_v3_bands import coverage
        fractions = coverage(g, mesh, band)
        self.assertAlmostEqual(fractions[:2].sum() * .1, .2 * .06 + math.pi * .03**2, delta=2e-8)
        # Refining the cloth does not change the covered area.
        from dataclasses import replace
        center = mesh.rest[:4].mean(axis=0)
        finer = replace(mesh, rest=np.vstack((mesh.rest, center)), vertex_piece=np.r_[mesh.vertex_piece, 0],
            triangles=np.array([[0, 1, 8], [1, 2, 8], [2, 3, 8], [3, 0, 8], [4, 5, 6], [4, 6, 7]]),
            triangle_piece=np.array([0, 0, 0, 0, 1, 1]))
        self.assertAlmostEqual(coverage(g, finer, band)[:4].sum() * .05, fractions[:2].sum() * .1, places=10)
        # A straight cubic follows the same band and curved arcs also clip cleanly.
        edge.start_handle, edge.end_handle = (.05, 0), (-.05, 0)
        np.testing.assert_allclose(coverage(g, mesh, band), fractions, atol=1e-10)
        edge.start_handle, edge.end_handle = (.05, .02), (-.05, .02)
        curved = coverage(g, mesh, band)
        self.assertTrue((curved >= 0).all() and (curved <= 1).all())
        self.assertGreater(curved[:2].sum(), fractions[:2].sum())
        band.width = 1e9
        np.testing.assert_array_equal(coverage(g, mesh, band), [1, 1, 0, 0])

    def test_closed_seams_weld_open_seams_keep_order_and_fold(self):
        g, mesh, pos = garment()
        g.seams[0].fold = d.Fold(.4, 'valley')
        welded = v3.prepare(g, mesh, pos)
        seam = welded.extension['seams'][0]
        self.assertEqual(seam['id'], 'seam-1')
        self.assertEqual(seam['kind'], 'welded')
        np.testing.assert_array_equal(listing(welded, seam), [1, 2])
        self.assertEqual(seam['fold'], dict(angle=.4, direction='valley'))
        self.assertEqual(len(welded.positions), 6)
        g, mesh, pos = garment(.015)
        opened = v3.prepare(g, mesh, pos)
        seam = opened.extension['seams'][0]
        self.assertEqual(seam['kind'], 'stitched')
        np.testing.assert_array_equal(listing(opened, seam, 'pairs'), [[1, 4], [2, 7]])
        self.assertEqual(len(opened.positions), 8)
        doc, binary = render(opened)
        sansar_v3_check.check(v3.finish_glb(opened, doc, binary))

    def test_seams_split_at_breaks_and_keep_a_shared_tip(self):
        g, mesh, pos = garment(.015)
        # Two distinct runs retain the same document seam ID.
        mesh.chains = [SeamChain('seam-1', np.array([0, 1]), np.array([4, 5])),
                       SeamChain('seam-1', np.array([2, 3]), np.array([6, 7]))]
        p = v3.prepare(g, mesh, pos)
        self.assertEqual(len(p.extension['seams']), 2)
        self.assertEqual([s['id'] for s in p.extension['seams']], ['seam-1'] * 2)
        np.testing.assert_array_equal(listing(p, p.extension['seams'][1], 'pairs'), [[2, 6], [3, 7]])
        mesh.chains = [SeamChain('seam-1', np.array([0, 1]), np.array([0, 3]))]
        p = v3.prepare(g, mesh, pos)
        np.testing.assert_array_equal(listing(p, p.extension['seams'][0], 'pairs'), [[0, 0], [1, 3]])
        doc, binary = render(p)
        sansar_v3_check.check(v3.finish_glb(p, doc, binary))

    def test_internal_fold_preserves_id_and_order(self):
        g, mesh, pos = garment()
        p = g.pieces[0]
        edge = d.Edge('fold-edge', list(p.points)[0], list(p.points)[2])
        p.lines = [d.InternalLine('crease', [edge], fold=d.Fold(.6, 'mountain'))]
        mesh.edge_vertices[edge.id] = np.array([0, 2])
        prepared = v3.prepare(g, mesh, pos)
        line = prepared.extension['folds'][0]
        self.assertEqual(line['id'], 'crease')
        self.assertEqual(line['fold'], dict(angle=.6, direction='mountain'))
        np.testing.assert_array_equal(listing(prepared, line), [0, 2])
        doc, binary = render(prepared)
        sansar_v3_check.check(v3.finish_glb(prepared, doc, binary))

    def test_held_band_weights_measure_partial_area_after_welding(self):
        g, mesh, pos = garment()
        p = g.pieces[0]
        band = d.Attachment('Waist hold', 'waist', [d.Span(p.outline[0].id)], width=.1)
        g.attachments = [band]
        prepared = v3.prepare(g, mesh, pos)
        item = prepared.extension['attachments'][0]
        self.assertEqual(item['region'], 'waist')
        self.assertNotIn('stiffness', item)
        ids, weights = listing(prepared, item), listing(prepared, item, 'weights')
        # First triangle has .036 m² covered; the second has .004 m².
        # Each contribution is divided among its three corners. A welded
        # point's denominator also includes the back's incident rest area.
        np.testing.assert_array_equal(ids, [0, 1, 2, 3])
        expected_areas = np.array([.2 / 3, .2 / 6 + .15 / 3, .2 / 3 + .15 / 6, .2 / 6])
        np.testing.assert_allclose(weights * expected_areas, [.04 / 3, .036 / 3, .04 / 3, .004 / 3], atol=2e-9)
        self.assertAlmostEqual(np.dot(weights, expected_areas), .04, places=8)
        band.stiffness = 1234
        prepared = v3.prepare(g, mesh, pos)
        self.assertEqual(prepared.extension['attachments'][0]['stiffness'], 1234)
        # Repeated spans must not count area twice.
        band.spans *= 2
        again = v3.prepare(g, mesh, pos)
        np.testing.assert_allclose(listing(again, again.extension['attachments'][0], 'weights'), weights)
        # Grain shrink and steam alter covered rest area and total rest area equally.
        g.pieces[0].shrink_weft = 20
        p.steam = d.Steam(cell=1, values={'0,0': 20, '1,0': 20, '0,1': 20, '1,1': 20})
        scaled = v3.prepare(g, mesh, pos)
        item = scaled.extension['attachments'][0]
        ids, weights = listing(scaled, item), listing(scaled, item, 'weights')
        area = np.array([.2 / 3 * .8 * .64, .2 / 6 * .8 * .64 + .15 / 3,
                         .2 / 3 * .8 * .64 + .15 / 6, .2 / 6 * .8 * .64])
        self.assertAlmostEqual(np.dot(weights, area), .04 * .8 * .64, places=8)

    def test_pins_skip_disabled_and_frozen_and_body_pins_have_no_region(self):
        g, mesh, pos = garment()
        p = g.pieces[0]
        p.pins = [d.Pin('Space pin', (.1, .1)), d.Pin('Body pin', (.1, .1), hold='body'),
                  d.Pin('Disabled', (.1, .1), enabled=False)]
        g.pieces[1].state = 'frozen'
        g.pieces[1].pins = [d.Pin('Frozen', (.1, .1))]
        prepared = v3.prepare(g, mesh, pos)
        a, b = prepared.extension['attachments']
        self.assertEqual((a['name'], a['kind']), ('Space pin', 'pin'))
        self.assertEqual((b['name'], b['kind']), ('Body pin', 'body'))
        self.assertNotIn('region', b)
        self.assertNotIn('stiffness', b)
        np.testing.assert_array_equal(listing(prepared, a), [0, 1, 2])

    def test_elastic_sewn_sides_each_pull_closed_paths_and_limits(self):
        g, mesh, pos = garment()
        g.elastics = [d.Elastic('Elastic sides', [d.Span(g.pieces[0].outline[1].id),
                                               d.Span(g.pieces[1].outline[3].id)], relaxed=40, strength=6)]
        prepared = v3.prepare(g, mesh, pos)
        items = prepared.extension['attachments']
        self.assertEqual(len(items), 2)
        for item in items:
            self.assertEqual(item['relaxed'], .5)
            self.assertEqual(item['strength'], 6)
            np.testing.assert_array_equal(listing(prepared, item), [1, 2])
        self.assertEqual(len(prepared.warnings), 1)
        self.assertIn('Elastic sides', prepared.warnings[0])
        g.elastics[0].spans = [d.Span(e.id) for e in g.pieces[0].outline]
        prepared = v3.prepare(g, mesh, pos)
        item = prepared.extension['attachments'][0]
        self.assertTrue(item['closed'])
        np.testing.assert_array_equal(listing(prepared, item), [0, 1, 2, 3])
        # One mark spanning disconnected edges becomes two open runs.
        g.elastics[0].spans = [d.Span(g.pieces[0].outline[i].id) for i in (0, 2)]
        prepared = v3.prepare(g, mesh, pos)
        self.assertEqual(len(prepared.extension['attachments']), 2)

    def test_button_fastening_is_an_unfolded_nearest_particle_pair(self):
        g, mesh, pos = garment(.02)
        g.pieces[0].buttons = [d.Button('Gold button', (.01, .01), hole='Hole', fastened=True)]
        g.pieces[1].buttonholes = [d.Buttonhole('Hole', (.29, .49))]
        prepared = v3.prepare(g, mesh, pos)
        item = prepared.extension['seams'][-1]
        self.assertEqual(item['id'], 'Gold button')
        self.assertNotIn('fold', item)
        np.testing.assert_array_equal(listing(prepared, item, 'pairs'), [[0, 6]])
        self.assertTrue(any('Hole' in w and 'buttonhole thread' in w for w in prepared.warnings))
        self.assertFalse(any('leaves out button' in w for w in prepared.warnings))
        doc, binary = render(prepared)
        sansar_v3_check.check(v3.finish_glb(prepared, doc, binary))

    def test_fastened_button_sharing_sewing_does_not_repeat_a_pair(self):
        g, mesh, pos = garment(.02)
        g.pieces[0].buttons = [d.Button('Button', (.4, 0), hole='Hole', fastened=True)]
        g.pieces[1].buttonholes = [d.Buttonhole('Hole', (0, 0))]
        prepared = v3.prepare(g, mesh, pos)
        self.assertEqual(len(prepared.extension['seams']), 1)
        doc, binary = render(prepared)
        sansar_v3_check.check(v3.finish_glb(prepared, doc, binary))

    def test_piece_settings_body_and_named_omissions(self):
        g, mesh, pos = garment()
        p = g.pieces[0]
        p.layer, p.pressure = 3, -20
        p.hardware = [d.Hardware('hw', 'Bronze buckle', 'mesh', (.1, .1), weight=12)]
        g.seams[0].zipper = d.Zipper()
        g.trims = [d.Trim('trim-1', 'Blue binding', [d.Span(p.outline[0].id)])]
        record = dict(meshSha256='a' * 64, clearance=-.001, settled=True, kind='stock', id='ignored')
        prepared = v3.prepare(g, mesh, pos, body=record)
        self.assertEqual(prepared.extension['body'], dict(kind='custom', pose='bind', meshSha256='a' * 64, clearance=-.001))
        self.assertNotIn('layer', prepared.extension)
        self.assertEqual(prepared.extension['pieces'][0]['pressure'], -20)
        self.assertEqual(prepared.extension['pieces'][0]['layer'], 3)
        self.assertTrue(any('Bronze buckle' in w and '12 g' in w for w in prepared.warnings))
        self.assertTrue(any('Blue binding' in w for w in prepared.warnings))
        self.assertTrue(any('seam-1' in w and 'zipper' in w for w in prepared.warnings))
        self.assertNotIn('body', v3.prepare(g, mesh, pos).extension)

    def test_material_reordering_keeps_rest_scales_in_triangle_order(self):
        g, mesh, pos = garment()
        g.fabrics.append(d.Fabric('contrast', 'Contrast', color=(1, 0, 0)))
        g.pieces[1].fabric = 'contrast'
        prepared = v3.prepare(g, mesh, pos)
        prepared.scales = np.array([.7, .8, .9, 1], dtype=np.float32)
        doc, binary = render(prepared, reverse=True)
        data = v3.finish_glb(prepared, doc, binary)
        saved, binary = glb.read_glb(data)
        ext = saved['extensions']['SANSAR_cloth']
        np.testing.assert_allclose(sansar_v3_check.Accessors(saved, binary).read(ext['triangleRestScale']), [.9, 1, .7, .8])

    def test_uv_packing_does_not_restrict_valid_piece_local_rest_frames(self):
        from samples import add_rectangle
        from designblender.core.meshing import GarmentMesh
        from core.test_sansar_export import _quad_piece
        g = d.new_garment('Large flat pieces')
        for i in range(16):
            add_rectangle(g, str(i), 100, 100)
        rest, faces = _quad_piece(100, 100)
        mesh = GarmentMesh([p.id for p in g.pieces], np.tile(rest, (16, 1)), np.repeat(np.arange(16), 4),
            np.concatenate([faces + 4 * i for i in range(16)]), np.repeat(np.arange(16), 2), [], {})
        pos = np.column_stack((mesh.rest, np.zeros(len(mesh.rest))))
        prepared = v3.prepare(g, mesh, pos)
        np.testing.assert_array_equal(prepared.corner_rest, mesh.rest[mesh.triangles])
        self.assertTrue((prepared.corner_uvs >= .01).all() and (prepared.corner_uvs <= .99).all())
        doc, binary = render(prepared)
        sansar_v3_check.check(v3.finish_glb(prepared, doc, binary))

    def test_large_render_mesh_uses_unsigned_int_indices(self):
        from samples import add_rectangle
        from designblender.core.meshing import GarmentMesh
        g = d.new_garment('Many render corners')
        piece = add_rectangle(g, 'Panel', 2, 1)
        width, height = 200, 100
        x, y = np.meshgrid(np.arange(width), np.arange(height))
        rest = np.column_stack((x.ravel(), y.ravel())) * .01
        starts = (y[:-1, :-1] * width + x[:-1, :-1]).ravel()
        faces = np.concatenate((np.column_stack((starts, starts + 1, starts + width + 1)),
                                np.column_stack((starts, starts + width + 1, starts + width))))
        mesh = GarmentMesh([piece.id], rest, np.zeros(len(rest), dtype=int), faces, np.zeros(len(faces), dtype=int), [], {})
        prepared = v3.prepare(g, mesh, np.column_stack((rest, np.zeros(len(rest)))))
        doc, binary = render(prepared)
        data = v3.finish_glb(prepared, doc, binary)
        saved = sansar_v3_check.check(data)
        prim = saved['meshes'][0]['primitives'][0]
        self.assertGreater(saved['accessors'][prim['attributes']['POSITION']]['count'], 65535)
        self.assertEqual(saved['accessors'][prim['indices']]['componentType'], 5125)

    def test_render_export_cannot_drop_bindings_or_faces(self):
        g, mesh, pos = garment()
        prepared = v3.prepare(g, mesh, pos)
        doc, binary = render(prepared)
        del doc['meshes'][0]['primitives'][0]['attributes']['_SANSAR_PARTICLE']
        with self.assertRaisesRegex(sansar.ExportError, 'dropped the particle binding'):
            v3.finish_glb(prepared, doc, binary)
        doc, binary = render(prepared)
        prim = doc['meshes'][0]['primitives'][0]
        a = doc['accessors'][prim['indices']]
        a['byteOffset'], a['count'] = 6, a['count'] - 3
        with self.assertRaisesRegex(sansar.ExportError, 'changed.*triangles'):
            v3.finish_glb(prepared, doc, binary)

    def test_open_diamond_dart_keeps_both_shared_tips(self):
        g, mesh, pos = garment(.01)
        p = g.pieces[0]
        g.seams[0].a = [d.Span(p.outline[0].id), d.Span(p.outline[1].id)]
        g.seams[0].b = [d.Span(p.outline[3].id, 1, 0), d.Span(p.outline[2].id, 1, 0)]
        mesh.chains = [SeamChain('seam-1', np.array([1]), np.array([3]))]
        prepared = v3.prepare(g, mesh, pos)
        pairs = listing(prepared, prepared.extension['seams'][0], 'pairs')
        self.assertEqual(len(pairs), 3)
        self.assertEqual((pairs[:, 0] == pairs[:, 1]).tolist(), [True, False, True])
        self.assertNotEqual(pairs[0, 0], pairs[2, 0])
        doc, binary = render(prepared)
        sansar_v3_check.check(v3.finish_glb(prepared, doc, binary))
