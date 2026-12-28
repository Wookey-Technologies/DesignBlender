# SPDX-License-Identifier: Apache-2.0
"""Hold sewn-on facings and cloth tacks by shared points, and keep the body gap with the garment."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import bpy
import numpy as np

import designblender
from designblender.blender import sansar_export, shape_object, store
from designblender.blender.delaunay import cdt
from designblender.core import buttons, checks, meshing, sewing, tacks
from designblender.core.document import Fabric, Span, new_garment
from designblender.export import sansar_v3
from pockets import coupon, line
from samples import add_rectangle
from sansar_file import Cloth


def faced_hem(radius=None, spacing=.02):
    """A panel with a strip turned up behind its bottom edge and sewn to a line."""
    g = new_garment('Faced hem')
    g.particle_distance = spacing
    panel = add_rectangle(g, 'Shell', .4, .3)
    strip = add_rectangle(g, 'Facing', .4, .06)
    target = line(g, panel, [(0, .06), (.4, .06)])
    sewing.add_seam(g, [Span(strip.outline[2].id, 1, 0)], [Span(panel.outline[0].id)])
    inner = sewing.add_seam(g, [Span(strip.outline[0].id)], [Span(target.edges[0].id)])
    mesh = meshing.build(g, cdt)
    pos = np.column_stack((mesh.rest, np.zeros(len(mesh.rest))))
    back = mesh.vertex_piece == 1
    pos[back, 1] = .06 - mesh.rest[back, 1]
    pos[back, 2] = np.where(pos[back, 1] > 1e-6, -mesh.chains[1].gap, 0)
    if radius:
        angle, reach = (pos[:, 0] - .2) / radius, radius + pos[:, 2]
        pos = np.column_stack((reach * np.sin(angle), pos[:, 1], reach * np.cos(angle)))
    return g, mesh, pos, inner


def interlined(spacing, x, width):
    """The faced hem with a strip between its layers, right under the sewn line."""
    g, mesh, pos, inner = faced_hem(spacing=spacing)
    add_rectangle(g, 'Interlining', width, .02)
    mesh = meshing.build(g, cdt)
    own = mesh.vertex_piece == 2
    between = np.column_stack((mesh.rest[own] + (x, .045), np.full(own.sum(), -mesh.chains[1].gap / 2)))
    return g, mesh, np.concatenate((pos, between)), inner


def faced_tube(cover=0, spacing=.01):
    """The faced hem closed into a tube, maybe with a strip between its layers across the closing seam."""
    g, _, _, inner = faced_hem(spacing=spacing)
    for piece in g.pieces[:2]:
        sewing.add_seam(g, [Span(piece.outline[1].id)], [Span(piece.outline[3].id, 1, 0)])
    if cover:
        add_rectangle(g, 'Interlining', cover, .02)
    mesh = meshing.build(g, cdt)
    gap = next(c.gap for c in mesh.chains if c.gap)
    x, y = mesh.rest.T.copy()
    back, between = mesh.vertex_piece == 1, mesh.vertex_piece == 2
    y[back] = .06 - y[back]
    x[between] -= cover / 2
    y[between] += .045
    radius = .2 / np.pi - np.where(back & (y > 1e-6), gap, np.where(between, gap / 2, 0))
    angle = x * np.pi / .2
    return g, mesh, np.column_stack((radius * np.sin(angle), y, radius * np.cos(angle))), inner


def laid(kind, **options):
    """A pocket, loop or lining resting on its panel at the sewing distance."""
    g, mesh, pos = coupon(kind, **options)
    pos[mesh.vertex_piece == 1, 2] = 1 + mesh.chains[0].gap
    return g, mesh, pos


def stacked(spacing, mark, height=.0015, slip=0., seam=False):
    """Two panels lying over each other, joined by a tack without thread and maybe a seam along the bottom."""
    g = new_garment('Stack')
    g.particle_distance = spacing
    under, over = [add_rectangle(g, name, .08, .12) for name in ('Under', 'Over')]
    tack = tacks.add(g, under.id, mark, over.id, mark)
    if seam:
        sewing.add_seam(g, [Span(under.outline[0].id)], [Span(over.outline[0].id)])
        g.seams[-1].id, over.layer = g.new_id('layer'), 1  # Sewn the way Add Layer does it.
    mesh = meshing.build(g, cdt)
    pos = np.column_stack((mesh.rest, mesh.vertex_piece * height))
    pos[mesh.vertex_piece == 1, 0] += slip
    return g, mesh, pos, tack


def corners(cloth, key):
    """One attribute per triangle corner, in an order both files share."""
    result = {}
    for prim in cloth.doc['meshes'][0]['primitives']:
        attrs = prim['attributes']
        values, rest, piece = (cloth.read(attrs[k]) for k in (key, '_SANSAR_REST', '_SANSAR_PIECE'))
        for i, r, value in zip(piece, rest, values):
            result[int(i), *r.tolist()] = value
    return result


class JoinTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def show(self, g, mesh, pos):
        root = store.create(bpy.context, g)
        shape_object.show(root, mesh, pos)
        bpy.context.scene.designblender.garment = root
        return root

    def export(self, root, **options):
        path = self.folder / 'cloth.glb'
        self.warnings = sansar_export.export(bpy.context, root, str(path), facing='+Y', **options)
        self.data = path.read_bytes()
        return Cloth(self.data)

    def check_held(self, cloth, pieces=2):
        """Independent of the exporter: rules for a surface that shares only points."""
        faces = cloth.triangles
        self.assertTrue((np.diff(np.sort(faces, axis=1), axis=1) > 0).all())
        edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
        self.assertLessEqual(np.unique(edges, axis=0, return_counts=True)[1].max(), 2)
        self.assertEqual(checks.check_cloth_crossings(cloth.positions, faces).count, 0)
        self.assertFalse([s for s in cloth.extension.get('seams', ()) if s['kind'] == 'stitched'])
        owned = [set(faces[cloth.triangle_piece == i].ravel()) for i in range(pieces)]
        return owned

    def test_faced_hem_has_no_stitches_and_keeps_both_surfaces(self):
        for radius in (None, .15):
            with self.subTest(radius=radius):
                g, mesh, pos, inner = faced_hem(radius)
                root = self.show(g, mesh, pos)
                before = self.export(root)
                self.assertIn('stitched', {s['kind'] for s in before.extension['seams']})
                root.designblender_hold_without_stitches = True
                after = self.export(root)
                self.assertFalse([w for w in self.warnings if 'stitch' in w])
                shell, facing = self.check_held(after)
                self.assertNotIn(inner.id, [s['id'] for s in after.extension['seams']])
                # The hinge is a full weld. The inner edge shares about every second point.
                chain = next(c for c in mesh.chains if c.gap)
                hinge = len(next(c for c in mesh.chains if not c.gap).a)
                shared = len(shell & facing) - hinge
                self.assertGreaterEqual(shared, len(chain.a) // 2)
                self.assertEqual(before.extension['particleCount'] - after.extension['particleCount'], shared)
                # Flat pattern and texture coordinates do not move at all.
                for key in ('TEXCOORD_0', '_SANSAR_REST'):
                    old, new = corners(before, key), corners(after, key)
                    self.assertEqual(old.keys(), new.keys())
                    for corner in old:
                        np.testing.assert_array_equal(old[corner], new[corner])
                # The visible cloth keeps its shape and shading. The facing still points the other way.
                for key in ('POSITION', 'NORMAL'):
                    old, new = corners(before, key), corners(after, key)
                    for corner in old:
                        if corner[0] == 0:
                            np.testing.assert_array_equal(old[corner], new[corner])
                        elif key == 'NORMAL':
                            self.assertGreater(old[corner] @ new[corner], .8)
                bpy.data.objects.remove(root)

    def test_off_writes_the_same_file_as_before(self):
        for g, mesh, pos in (faced_hem()[:3], laid('pocket')):
            root = self.show(g, mesh, pos)
            self.export(root)
            original = self.data
            root.designblender_body_gap = 2
            root.designblender_hold_without_stitches = False
            self.export(root)
            self.assertEqual(self.data, original)
            with patch.object(sansar_v3.sansar_v3_joins, 'hold', side_effect=AssertionError):
                cloth = self.export(root)
            self.assertNotIn('contactDistance', cloth.extension['fabrics'][0])

    def test_pocket_loop_and_lining_line_hold_at_their_ends(self):
        for kind in ('pocket', 'loop', 'lining'):
            with self.subTest(kind=kind):
                g, mesh, pos = laid(kind, spacing=.01)
                cloth = self.export(self.show(g, mesh, pos), hold_without_stitches=True)
                panel, patch_ = self.check_held(cloth)
                places = cloth.positions[sorted(panel & patch_)]
                for chain in mesh.chains:
                    distance = np.linalg.norm(places[:, None] - pos[chain.b][None], axis=2).min(axis=0)
                    self.assertLess(distance[[0, -1]].max(), .011)
                    self.assertGreaterEqual((distance < 1e-6).mean(), 1/3)
                # The panel stays still while the sewn-on piece reaches down to it.
                np.testing.assert_allclose(cloth.positions[sorted(panel), 2], 1, atol=1e-6)

    def test_buttons_still_stitch_and_the_export_says_so(self):
        g, mesh, pos, _ = faced_hem()
        shell, strip = g.pieces
        hole = buttons.add(g, shell.id, (.21, .2), buttonhole=True)
        buttons.add(g, strip.id, (.2, .03), hole=hole.id, fastened=True)
        cloth = self.export(self.show(g, mesh, pos), hold_without_stitches=True)
        stitched = [s['name'] for s in cloth.extension['seams'] if s['kind'] == 'stitched']
        self.assertEqual(stitched, [strip.buttons[0].id])
        self.assertTrue(any('still has stitches at ' + stitched[0] in w for w in self.warnings), self.warnings)

    def test_tack_without_thread_shares_one_point_near_its_marks(self):
        for radius in (None, .15):
            with self.subTest(radius=radius):
                g, mesh, pos, _ = faced_hem(radius, .013)
                shell, strip = g.pieces
                mark = np.array((.2, .03))
                tack = tacks.add(g, shell.id, tuple(mark), strip.id, tuple(mark))
                root = self.show(g, mesh, pos)
                before = self.export(root)
                self.assertIn(tack.id, [s['name'] for s in before.extension['seams']])
                after = self.export(root, hold_without_stitches=True)
                self.assertFalse([w for w in self.warnings if 'stitch' in w])
                owned = self.check_held(after)
                places = [after.positions[i] for i in owned[0] & owned[1] if .005 < after.positions[i][1] < .055]
                self.assertEqual(len(places), 1)
                own = mesh.vertex_piece == 0
                nearest = np.argmin(np.linalg.norm(pos[own] - places[0], axis=1))
                self.assertLess(np.linalg.norm(mesh.rest[own][nearest] - mark), .02)
                # When nothing near the marks can be shared, the stitch stays and export says so.
                with patch.object(sansar_v3.sansar_v3_joins, '_join_tack', return_value=False):
                    kept = self.export(root, hold_without_stitches=True)
                self.assertEqual([s['name'] for s in kept.extension['seams'] if s['kind'] == 'stitched'], [tack.id])
                self.assertEqual(kept.extension['particleCount'] - after.extension['particleCount'], 1)
                self.assertTrue(any(tack.id in w and 'keeps its stitches' in w for w in self.warnings), self.warnings)
                bpy.data.objects.remove(root)

    def test_tacks_with_thread_or_still_open_keep_their_stitch(self):
        g, mesh, pos, _ = faced_hem()
        shell, strip = g.pieces
        thread = tacks.add(g, shell.id, (.1, .03), strip.id, (.3, .03), length=.004)
        far = tacks.add(g, shell.id, (.3, .2), strip.id, (.1, .03))
        cloth = self.export(self.show(g, mesh, pos), hold_without_stitches=True)
        stitched = {s['name']: s for s in cloth.extension['seams'] if s['kind'] == 'stitched'}
        self.assertEqual(set(stitched), {thread.id, far.id})
        self.assertIn('restLength', stitched[thread.id])
        self.assertTrue(any(far.id in w and 'still open' in w for w in self.warnings), self.warnings)
        self.assertFalse(any(thread.id in w and 'keeps its' in w for w in self.warnings), self.warnings)

    def test_open_facing_keeps_its_stitches(self):
        g, mesh, pos, inner = faced_hem()
        pos[mesh.vertex_piece == 1, 2] *= 4
        cloth = self.export(self.show(g, mesh, pos), hold_without_stitches=True)
        self.assertIn((inner.id, 'stitched'), [(s['id'], s['kind']) for s in cloth.extension['seams']])
        self.assertTrue(any('Shell' in w and 'still open' in w for w in self.warnings), self.warnings)

    def test_a_layer_in_the_way_drops_only_the_joins_beside_it(self):
        g, mesh, pos, _ = interlined(.01, .19, .02)
        cloth = self.export(self.show(g, mesh, pos), hold_without_stitches=True)
        shell, facing, _ = self.check_held(cloth, 3)
        x = cloth.positions[sorted(shell & facing)]
        x = np.sort(x[x[:, 1] > .05, 0])
        self.assertFalse(((x > .185) & (x < .215)).any(), x)
        self.assertGreater(len(x), 12)

    def test_tack_never_welds_through_the_body(self):
        g, mesh, pos, tack = stacked(.02, (.04, .06), height=.008)
        root = self.show(g, mesh, pos)
        bpy.ops.mesh.primitive_cube_add(size=1, location=(.04, .06, .004))
        solid = bpy.context.object
        solid.dimensions = (.07, .1, .003)
        bpy.context.scene.designblender.body = solid
        # The tack stays a stitch, so the export still stops for the usual reason.
        with self.assertRaisesRegex(sansar_export.ExportError, f'{tack.id}.*crosses the body'):
            self.export(root, hold_without_stitches=True)
        # A body beside the layers does not matter.
        solid.location.z = -.02
        self.check_held(self.export(root, hold_without_stitches=True))

    def test_facing_blocked_along_one_end_keeps_its_stitches(self):
        # The wide strip leaves over a quarter of the edge joined. The narrow one leaves few coarse steps loose.
        for spacing, width in ((.02, .15), (.02, .06), (.025, .06)):
            with self.subTest(spacing=spacing, width=width):
                g, mesh, pos, inner = interlined(spacing, .4 - width, width)
                cloth = self.export(self.show(g, mesh, pos), hold_without_stitches=True)
                self.assertIn((inner.id, 'stitched'), [(s['id'], s['kind']) for s in cloth.extension['seams']])
                self.assertTrue(any(inner.id in w and 'Too few points' in w for w in self.warnings), self.warnings)

    def test_closed_facing_counts_the_loose_stretch_across_its_joint_once(self):
        # Each side of the joint alone would pass, since an open edge may end that far from a shared point.
        for cover, stitched in ((0, False), (.02, False), (.05, True)):
            with self.subTest(cover=cover):
                g, mesh, pos, inner = faced_tube(cover)
                cloth = self.export(self.show(g, mesh, pos), hold_without_stitches=True)
                self.assertEqual((inner.id, 'stitched') in [(s['id'], s['kind']) for s in cloth.extension['seams']], stitched)
                self.assertEqual(any(inner.id in w and 'Too few points' in w for w in self.warnings), stitched, self.warnings)

    def test_tacks_close_together_each_get_their_own_point_or_stitch(self):
        # At 10 mm both tacks have the same nearest points.
        for spacing, x, y, apart, joined in ((.015, .04, .06, .012, 2), (.015, .02, .06, .012, 1),
                                             (.01, .046, .05, .008, 2)):
            with self.subTest(spacing=spacing, x=x):
                g, mesh, pos, _ = stacked(spacing, (x, y))
                under, over = g.pieces
                second = tacks.add(g, under.id, (x + apart, y), over.id, (x + apart, y))
                cloth = self.export(self.show(g, mesh, pos), hold_without_stitches=True)
                self.assertEqual(len(pos) - cloth.extension['particleCount'], joined)
                left = [s['name'] for s in cloth.extension.get('seams', ())]
                self.assertEqual(left, [second.id] * (2 - joined))
                self.assertEqual(any(second.id in w and 'keeps its stitches' in w for w in self.warnings), joined == 1)

    def test_a_closed_seam_close_by_replaces_a_tack_with_no_free_point(self):
        # The first row of points above the seam shares its neighbors on the seam. In the last case
        # the seam is over 15 mm away too, but has the point nearest both marks: nothing is left to stitch.
        for spacing, mark, reason in ((.02, (.04, .012), None), (.025, (.04, .018), 'keeps its stitches'),
                                      (.025, (.03, .016), 'already joined')):
            with self.subTest(mark=mark):
                stitched = reason == 'keeps its stitches'
                g, mesh, pos, tack = stacked(spacing, mark, seam=True)
                cloth = self.export(self.show(g, mesh, pos), hold_without_stitches=True)
                self.assertEqual(len(pos) - cloth.extension['particleCount'], len(mesh.chains[0].a))
                left = [s['name'] for s in cloth.extension['seams'] if s['kind'] == 'stitched']
                self.assertEqual(left, [tack.id] * stitched)
                about = [w for w in self.warnings if w.startswith(tack.id)]
                self.assertEqual(len(about), reason is not None, about)
                self.assertTrue(all(reason in w for w in about), about)
                self.assertEqual(any('still has stitches' in w for w in self.warnings), stitched)

    def test_tab_moves_onto_a_narrow_strap_in_either_sewing_order(self):
        for line_first in (True, False):
            with self.subTest(line_first=line_first):
                g = new_garment('Strap')
                g.particle_distance = .01
                strap = add_rectangle(g, 'Strap', .012, .1)
                tab = add_rectangle(g, 'Tab', .012, .04)
                across = line(g, strap, [(0, .05), (.012, .05)])
                sides = [Span(across.edges[0].id)], [Span(tab.outline[0].id)]
                sewing.add_seam(g, *(sides if line_first else sides[::-1]))
                mesh = meshing.build(g, cdt)
                pos = np.column_stack((mesh.rest, np.zeros(len(mesh.rest))))
                pos[mesh.vertex_piece == 1] += (0, .05, mesh.chains[0].gap)
                cloth = self.export(self.show(g, mesh, pos), hold_without_stitches=True)
                owned = self.check_held(cloth)
                self.assertTrue(owned[0] & owned[1])
                np.testing.assert_allclose(cloth.positions[sorted(owned[0]), 2], 0, atol=1e-7)

    def test_coarse_cloth_is_not_called_open_where_the_marks_meet(self):
        g = new_garment('Coarse')
        g.particle_distance = .02
        under, over = add_rectangle(g, 'Under', .08, .12), add_rectangle(g, 'Over', .083, .127)
        tack = tacks.add(g, under.id, (.03, .05), over.id, (.037, .057))
        mesh = meshing.build(g, cdt)
        pos = np.column_stack((mesh.rest, mesh.vertex_piece * .0015))
        pos[mesh.vertex_piece == 1, :2] -= .007
        cloth = self.export(self.show(g, mesh, pos), hold_without_stitches=True)
        self.assertEqual([s['name'] for s in cloth.extension['seams']], [tack.id])
        reason, = (w for w in self.warnings if w.startswith(tack.id))
        self.assertIn('smaller particle distance', reason)
        self.assertNotIn('open', reason)
        self.assertNotIn('imulate', reason)

    def test_tack_with_its_marks_apart_is_open_even_if_other_points_are_near(self):
        # Coarse panels that slid by one whole triangle still have points on top of each other.
        g, mesh, pos, tack = stacked(.02, (.04, .06), slip=.02)
        cloth = self.export(self.show(g, mesh, pos), hold_without_stitches=True)
        self.assertEqual([s['name'] for s in cloth.extension['seams']], [tack.id])
        self.assertTrue(any(tack.id in w and 'still open' in w for w in self.warnings), self.warnings)

    def test_tack_never_turns_a_triangle_over(self):
        # The corner of the upper panel is folded in until it almost lies on the line between its neighbors.
        g, mesh, pos, tack = stacked(.03, (.002, .002))
        over = np.flatnonzero(mesh.vertex_piece == 1)
        corner = over[np.argmin(np.linalg.norm(mesh.rest[over], axis=1))]
        ring = np.unique(mesh.triangles[(mesh.triangles == corner).any(axis=1)])
        a, b = pos[ring[(ring != corner) & (np.min(mesh.rest[ring], axis=1) < 1e-6)]]
        inward = np.array((1., 1., 0.)) / 2**.5
        pos[corner] = (a + b) / 2 - inward * .0005
        pos[over] -= (*(pos[corner] - inward * -.005)[:2], 0)
        self.assertGreater(np.cross(*(pos[mesh.triangles[:, k]] - pos[mesh.triangles[:, 0]] for k in (1, 2)))[:, 2].min(), 0)
        cloth = self.export(self.show(g, mesh, pos), hold_without_stitches=True)
        self.check_held(cloth)
        p = cloth.positions[cloth.triangles]
        self.assertGreater(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])[:, 2].min(), 0)

    def test_facing_that_slid_sideways_is_open(self):
        g, mesh, pos, inner = faced_hem()
        back = mesh.vertex_piece == 1
        slide = .003
        pos[back, 1] += slide * pos[back, 1] / .06
        chain = mesh.chains[1]
        # The straight distance alone looks closed.
        self.assertLess(np.linalg.norm(pos[chain.a] - pos[chain.b], axis=1).max(), chain.gap + .002)
        self.assertEqual(checks.check_open_seams(pos, mesh.chains, triangles=mesh.triangles).count, 1)
        cloth = self.export(self.show(g, mesh, pos), hold_without_stitches=True)
        self.assertIn((inner.id, 'stitched'), [(s['id'], s['kind']) for s in cloth.extension['seams']])
        self.assertTrue(any(inner.id in w and 'still open' in w for w in self.warnings), self.warnings)

    def test_every_remaining_stitch_is_named(self):
        g, mesh, pos, _ = stacked(.01, (.04, .11))
        under, over = g.pieces
        names = [tacks.add(g, under.id, (.01 + .02 * (i % 4), .01 + .03 * (i // 4)), over.id,
                           (.01 + .02 * (i % 4), .01 + .03 * (i // 4)), length=.004).id for i in range(12)]
        self.export(self.show(g, mesh, pos), hold_without_stitches=True)
        left = ' '.join(w for w in self.warnings if w.startswith('The file still has stitches at'))
        self.assertEqual([word.strip(',.') for word in left.split() if word.startswith('tack')], names)

    def test_panel_and_file_chooser_show_both_settings(self):
        g, mesh, pos, _ = faced_hem()
        root = self.show(g, mesh, pos)
        for cls in (sansar_export.DESIGNBLENDER_PT_sansar_export, sansar_export.DESIGNBLENDER_OT_export_sansar):
            window = MagicMock()
            cls.draw(window, bpy.context)
            shown = [c.args for c in window.layout.box.return_value.prop.call_args_list]
            for name in ('designblender_body_gap', 'designblender_hold_without_stitches'):
                self.assertIn((root, name), shown)
                self.assertTrue(root.bl_rna.properties[name].description)

    def test_body_gap_is_written_saved_and_undone(self):
        g, mesh, pos, _ = faced_hem()
        g.fabrics.append(Fabric(g.new_id('fabric'), 'Silk'))
        g.pieces[1].fabric = g.fabrics[-1].id
        root = self.show(g, mesh, pos)
        text = root[store.PROPERTY]
        self.assertEqual(root.designblender_body_gap, 2)
        bpy.ops.ed.undo_push(message='Before')
        root.designblender_body_gap = 4.2
        root.designblender_hold_without_stitches = True
        bpy.ops.ed.undo_push(message='Body Gap')
        cloth = self.export(root)
        self.assertEqual([f['contactDistance'] for f in cloth.extension['fabrics']], [.0042, .0042])
        self.assertEqual(root[store.PROPERTY], text)
        blend = str(self.folder / 'saved.blend')
        bpy.ops.wm.save_as_mainfile(filepath=blend)
        name = root.name
        bpy.ops.ed.undo()
        self.assertEqual(bpy.data.objects[name].designblender_body_gap, 2)
        self.assertFalse(bpy.data.objects[name].designblender_hold_without_stitches)
        bpy.ops.ed.redo()
        self.assertAlmostEqual(bpy.data.objects[name].designblender_body_gap, 4.2, places=5)
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.wm.open_mainfile(filepath=blend)
        root = bpy.data.objects[name]
        self.assertTrue(root.designblender_hold_without_stitches)
        self.assertNotIn('stitched', {s['kind'] for s in self.export(root).extension['seams']})
        off = self.export(root, hold_without_stitches=False)
        self.assertIn('stitched', {s['kind'] for s in off.extension['seams']})
        self.assertEqual(self.export(root).extension['fabrics'][0]['contactDistance'], .0042)
        # One export can use another gap without changing the garment's own.
        self.assertEqual(self.export(root, body_gap=.008).extension['fabrics'][0]['contactDistance'], .008)
        self.assertNotIn('contactDistance', self.export(root, body_gap=.002).extension['fabrics'][0])
        self.assertAlmostEqual(root.designblender_body_gap, 4.2, places=5)
        with self.assertRaisesRegex(sansar_export.ExportError, '0.1 to 50 mm'):
            self.export(root, body_gap=.06)
