# SPDX-License-Identifier: Apache-2.0
import unittest

import numpy as np

from designblender.core.document import Attachment, Fabric, Pin, Seam, Span, new_garment
from designblender.core.meshing import GarmentMesh, SeamChain
from designblender.export import sansar, sansar_glb, sansar_v3
from samples import add_rectangle


def _quad_piece(width=0.5, height=0.6):
    """Two CCW triangles covering [0, width] x [0, height]."""
    rest = np.array([[0.0, 0.0], [width, 0.0], [width, height], [0.0, height]], dtype=float)
    tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=int)
    return rest, tris


def _two_piece_mesh(garment, gap=0.0, sewn=True, flipped=False):
    """Two quads placed in a V shape along one shared seam (optional gap)."""
    r0, t0 = _quad_piece(0.4, 0.5)
    r1, t1 = _quad_piece(0.3, 0.5)
    rest = np.vstack([r0, r1])
    vertex_piece = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=int)
    triangles = np.vstack([t0, t1 + 4])
    triangle_piece = np.array([0, 0, 1, 1], dtype=int)
    # Piece 0 right edge: vertices 1 (bottom) -> 2 (top).
    # Piece 1 left edge: vertices 4 (bottom) -> 7 (top).
    if flipped:
        # Sew piece 0 right edge to piece 1 right edge so both traverse bottom->top.
        chains = [SeamChain("seam-1", np.array([1, 2]), np.array([5, 6]))]
    elif sewn:
        chains = [SeamChain("seam-1", np.array([1, 2]), np.array([4, 7]))]
    else:
        chains = []
    mesh = GarmentMesh(
        [p.id for p in garment.pieces[:2]],
        rest,
        vertex_piece,
        triangles,
        triangle_piece,
        chains,
        {},
    )
    # Place piece 0 on XY plane shifted left, piece 1 shifted right by `gap`.
    pos0 = np.column_stack([r0[:, 0] - 0.4, np.zeros(4), r0[:, 1]])
    pos1 = np.column_stack([r1[:, 0] + gap, np.zeros(4), r1[:, 1]])
    if flipped:
        pos1 = np.column_stack([0.3 - r1[:, 0] + gap, np.zeros(4), r1[:, 1]])
    positions = np.vstack([pos0, pos1])
    return mesh, positions


def _make_two_piece_garment():
    g = new_garment("TwoQuads")
    add_rectangle(g, "Front", 0.4, 0.5)
    add_rectangle(g, "Back", 0.3, 0.5)
    g.seams.append(Seam('seam-1', [Span(g.pieces[0].outline[1].id)],
                        [Span(g.pieces[1].outline[3].id, 1, 0)]))
    return g


class WeldingTest(unittest.TestCase):
    def test_small_seam_limits_agree_before_and_after_export(self):
        from types import SimpleNamespace
        from designblender.core import checks, editing, finish

        g = _make_two_piece_garment()
        editing.scale_garment(g, 1 / 64)
        mesh, pos = _two_piece_mesh(g, gap=.01)
        mesh.rest[:] /= 64
        pos /= 64
        shape = SimpleNamespace(**vars(mesh), positions=pos)
        self.assertEqual(next(f.count for f in checks.run_all(g, mesh, pos) if f.kind == 'open_seam'), 1)
        self.assertEqual(finish.build(g, shape, mesh.chains).open_seams, 1)
        opened = sansar_v3.prepare(g, mesh, pos)
        self.assertEqual(opened.extension['seams'][0]['kind'], 'stitched')
        pos[4:, 0] -= .01 / 64
        self.assertEqual(finish.build(g, shape, mesh.chains).open_seams, 0)
        welded = sansar_v3.prepare(g, mesh, pos)
        self.assertEqual(welded.extension['seams'][0]['kind'], 'welded')
        self.assertAlmostEqual(np.ptp(welded.positions[:, 0]), .7 / 64)
        g.fabrics[0].thickness /= 64
        with self.assertRaisesRegex(sansar.ExportError, '0.009375 mm thick.*at least 0.1 mm'):
            sansar_v3.prepare(g, mesh, pos)

    def test_pins_keep_the_draped_shape(self):
        g = _make_two_piece_garment()
        mesh, pos = _two_piece_mesh(g)
        ordinary = sansar_v3.prepare(g, mesh, pos)
        g.pieces[0].pins = [Pin('pin-200', (.1, .1)), Pin('pin-201', (.2, .1), hold='body')]
        pinned = sansar_v3.prepare(g, mesh, pos)
        self.assertEqual([item['kind'] for item in pinned.extension['attachments']], ['pin', 'body'])
        np.testing.assert_array_equal(pinned.positions, ordinary.positions)
        np.testing.assert_array_equal(pinned.triangles, ordinary.triangles)
        for pin in g.pieces[0].pins:
            pin.enabled = False
        self.assertNotIn('attachments', sansar_v3.prepare(g, mesh, pos).extension)
        g.pieces[0].pins[0].enabled = True
        g.pieces[0].state = 'off'
        self.assertNotIn('attachments', sansar_v3.prepare(g, mesh, pos).extension)

    def test_only_enabled_bands_on_exported_pieces_are_included_and_geometry_is_unchanged(self):
        g = _make_two_piece_garment()
        mesh, pos = _two_piece_mesh(g)
        ordinary = sansar_v3.prepare(g, mesh, pos)
        hold = Attachment(g.new_id("attachment"), "waist", [Span(g.pieces[0].outline[0].id)])
        g.attachments.append(hold)
        held = sansar_v3.prepare(g, mesh, pos)
        self.assertEqual(held.extension['attachments'][0]['name'], hold.id)
        for field in ("positions", "triangles", "corner_rest", "corner_uvs", "triangle_material"):
            np.testing.assert_array_equal(getattr(held, field), getattr(ordinary, field))
        hold.enabled = False
        self.assertNotIn('attachments', sansar_v3.prepare(g, mesh, pos).extension)
        hold.enabled = True
        g.pieces[0].state = "off"
        self.assertNotIn('attachments', sansar_v3.prepare(g, mesh, pos).extension)

    def test_welds_seam_pairs_to_mean_and_not_by_distance(self):
        g = _make_two_piece_garment()
        mesh, pos = _two_piece_mesh(g, gap=0.002, sewn=True)
        welded = sansar_v3.prepare(g, mesh, pos, facing="+Y")
        # 8 vertices minus 2 sewn pairs = 6 welded particles.
        self.assertEqual(len(welded.positions), 6)
        self.assertEqual(len(welded.triangles), 4)
        # Welded seam vertices sit at the mean x = 0.001 m.
        seam_particles = set(welded.triangles[:2].ravel()) & set(welded.triangles[2:].ravel())
        self.assertEqual(len(seam_particles), 2)
        for pid in seam_particles:
            self.assertAlmostEqual(welded.positions[pid, 0], 0.001, places=9)

        # Without a seam chain, coincident vertices at gap=0 are NOT welded.
        mesh_unsewn, pos_touching = _two_piece_mesh(g, gap=0.0, sewn=False)
        unwelded = sansar_v3.prepare(g, mesh_unsewn, pos_touching, facing="+Y")
        self.assertEqual(len(unwelded.positions), 8)

    def test_three_pieces_meeting_at_one_point_weld_into_one_particle(self):
        g = new_garment("Three")
        for name in ("Front", "Back", "Gusset"):
            add_rectangle(g, name, 0.2, 0.2)
        for i in (0, 1):
            g.seams.append(Seam(f'seam-{i+1}', [Span(g.pieces[i].outline[0].id)],
                                [Span(g.pieces[i+1].outline[0].id)]))
        r, t = _quad_piece(0.2, 0.2)
        rest = np.vstack([r, r, r])
        vp = np.repeat([0, 1, 2], 4)
        tris = np.vstack([t, t + 4, t + 8])
        tp = np.repeat([0, 1, 2], 2)
        # Vertex 1 of Front, vertex 4 of Back, and vertex 8 of Gusset all meet at one point.
        chains = [
            SeamChain("seam-1", np.array([1]), np.array([4])),
            SeamChain("seam-2", np.array([4]), np.array([8])),
        ]
        mesh = GarmentMesh([p.id for p in g.pieces], rest, vp, tris, tp, chains, {})
        # Place each piece in a different plane meeting cleanly at the origin corner.
        p0 = np.column_stack([r[:, 0] - 0.2, np.zeros(4), r[:, 1]])
        p1 = np.column_stack([r[:, 0], np.zeros(4), r[:, 1]])
        p2 = np.column_stack([np.zeros(4), r[:, 0], r[:, 1]])
        p0[1] = (0.0, 0.0, 0.0)
        # The two outer layers are too far apart even when each is within 2 mm of Back.
        p0[1] = (0.002, 0.0, 0.0)
        p2[0] = (0.0, 0.002, 0.0)
        with self.assertRaisesRegex(sansar.ExportError, 'Front, Back and Gusset.*2.8 mm.*maximum is 2 mm'):
            sansar_v3.prepare(g, mesh, np.vstack([p0, p1, p2]), facing="+Y")
        p0[1] = (0.0, 0.0, 0.0)
        # Bring all three within 2 mm pairwise -> welded to their mean.
        p1[0] = (0.001, 0.0, 0.0)
        p2[0] = (0.0, 0.001, 0.0)
        positions = np.vstack([p0, p1, p2])
        welded = sansar_v3.prepare(g, mesh, positions, facing="+Y")
        self.assertEqual(len(welded.positions), 10)  # 12 - 2
        expected_mean = np.mean([(0.0, 0.0, 0.0), (0.001, 0.0, 0.0), (0.0, 0.001, 0.0)], axis=0)
        # Vertex 1 -> particle shared by all three pieces.
        shared = set(welded.triangles[0]) & set(welded.triangles[2]) & set(welded.triangles[4])
        self.assertEqual(len(shared), 1)
        np.testing.assert_allclose(welded.positions[next(iter(shared))], expected_mean, atol=1e-12)

    def test_collapsed_triangle_after_welding_is_rejected(self):
        g = new_garment("Collapse")
        piece = add_rectangle(g, "Pocket", 0.2, 0.2)
        g.seams.append(Seam('seam-1', [Span(piece.outline[0].id)], [Span(piece.outline[1].id)]))
        r, t = _quad_piece(0.2, 0.2)
        # Sew two vertices of the same triangle together.
        mesh = GarmentMesh(
            [piece.id], r, np.zeros(4, int), t, np.zeros(2, int),
            [SeamChain("seam-1", np.array([0]), np.array([1]))], {},
        )
        pos = np.column_stack([r[:, 0], np.zeros(4), r[:, 1]])
        pos[1] = pos[0]
        with self.assertRaises(sansar.ExportError) as ctx:
            sansar_v3.prepare(g, mesh, pos)
        self.assertIn("Pocket", str(ctx.exception))
        self.assertIn("collapsed", str(ctx.exception).lower())

    def test_duplicate_triangle_after_welding_is_rejected(self):
        g = _make_two_piece_garment()
        r = np.array([[0.0, 0.0], [0.2, 0.0], [0.0, 0.2]], dtype=float)
        mesh = GarmentMesh(
            [p.id for p in g.pieces],
            np.vstack([r, r]),
            np.array([0, 0, 0, 1, 1, 1]),
            np.array([[0, 1, 2], [3, 4, 5]]),
            np.array([0, 1]),
            [SeamChain("seam-1", np.array([0, 1, 2]), np.array([3, 4, 5]))],
            {},
        )
        pos = np.vstack([
            np.column_stack([r[:, 0], np.zeros(3), r[:, 1]]),
            np.column_stack([r[:, 0], np.zeros(3), r[:, 1]]),
        ])
        with self.assertRaises(sansar.ExportError) as ctx:
            sansar_v3.prepare(g, mesh, pos)
        self.assertIn("duplicate", str(ctx.exception).lower())

    def test_flipped_seam_orientation_is_rejected(self):
        g = _make_two_piece_garment()
        mesh, pos = _two_piece_mesh(g, gap=0.0, sewn=True, flipped=True)
        with self.assertRaises(sansar.ExportError) as ctx:
            sansar_v3.prepare(g, mesh, pos)
        self.assertIn("inside out", str(ctx.exception))

    def test_welding_that_flattens_triangle_is_rejected(self):
        # Two pieces sewn with a 2 mm gap (at the shared limit). Before welding, Front's
        # triangle (0, 1, 2) has positive area, but welding vertex 1 to Back's
        # vertex 3 moves it to their mean on the line between 0 and 2.
        g = new_garment("Flattened")
        add_rectangle(g, "Front", 0.2, 0.2)
        add_rectangle(g, "Back", 0.2, 0.2)
        g.seams.append(Seam('seam-1', [Span(g.pieces[0].outline[0].id)],
                            [Span(g.pieces[1].outline[0].id)]))
        rest = np.array([
            [0.0, 0.0], [0.05, 0.1], [0.0, 0.2],  # Front: non-degenerate in pattern
            [0.0, 0.1], [0.2, 0.0], [0.2, 0.2],   # Back
        ], dtype=float)
        mesh = GarmentMesh(
            [p.id for p in g.pieces],
            rest,
            np.array([0, 0, 0, 1, 1, 1]),
            np.array([[0, 1, 2], [3, 4, 5]]),
            np.array([0, 1]),
            [SeamChain("seam-1", np.array([1]), np.array([3]))],
            {},
        )
        # Vertex 1 at y=+1 mm and vertex 3 at y=-1 mm (2 mm seam gap):
        # their welded mean is (0, 0, 0.1), collinear with (0, 0, 0) and (0, 0, 0.2).
        positions = np.array([
            [0.0, 0.0, 0.0],
            [0.0, 0.001, 0.1],
            [0.0, 0.0, 0.2],
            [0.0, -0.001, 0.1],
            [0.2, 0.0, 0.0],
            [0.2, 0.0, 0.2],
        ], dtype=float)
        with self.assertRaises(sansar.ExportError) as ctx:
            sansar_v3.prepare(g, mesh, positions, facing="+Y")
        msg = str(ctx.exception)
        self.assertIn("Front", msg)
        self.assertIn("degenerate", msg.lower())

    def test_sliver_triangle_rejected_by_relative_check(self):
        # Sliver with base 1.0 m and height 5e-7 m:
        # area^2 = (5e-7)^2 = 2.5e-13 >= 1e-15 (passes absolute check),
        # but < 1e-12 * longest_edge^4 = 1e-12 (fails native relative check).
        good = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.5, 0.5, 0.0)]

        g = new_garment("Sliver")
        front, sleeve = [add_rectangle(g, name, 1.0, 0.5) for name in ('Front', 'Sleeve')]
        rest = np.array(good)[:, :2]
        mesh = GarmentMesh(
            [front.id, sleeve.id], np.vstack([rest, rest]), np.repeat([0, 1], 3),
            np.arange(6).reshape(2, 3), np.arange(2), [], {},
        )
        pos = np.vstack([good, np.array(good) + (0, 0, .1)])
        mesh.rest[-1, 1] = 5e-7
        with self.assertRaisesRegex(sansar_glb.GlbError, 'Sleeve.*rest triangle is too flat') as caught:
            sansar_v3.prepare(g, mesh, pos, facing="+Y")
        self.assertNotIn('mm²', str(caught.exception))
        mesh.rest[-3:] = rest * .0001
        with self.assertRaisesRegex(sansar_glb.GlbError, 'Sleeve.*rest triangle is too small.*mm²'):
            sansar_v3.prepare(g, mesh, pos, facing="+Y")
        mesh.rest[-3:] = 0
        with self.assertRaisesRegex(sansar_glb.GlbError, 'Sleeve.*rest triangle is too flat'):
            sansar_v3.prepare(g, mesh, pos, facing="+Y")


class PatternLayoutTest(unittest.TestCase):
    def test_corner_rest_preserves_piece_local_metric(self):
        g = _make_two_piece_garment()
        mesh, pos = _two_piece_mesh(g, gap=0.0, sewn=True)
        welded = sansar_v3.prepare(g, mesh, pos, facing="+Y")

        np.testing.assert_array_equal(welded.corner_rest, mesh.rest[mesh.triangles])
        # Edge lengths and signed areas match original pattern mesh exactly.
        for t in range(len(mesh.triangles)):
            orig = mesh.rest[mesh.triangles[t]]
            cr = welded.corner_rest[t, :, :2]
            for k in range(3):
                d_orig = np.linalg.norm(orig[(k + 1) % 3] - orig[k])
                d_cr = np.linalg.norm(cr[(k + 1) % 3] - cr[k])
                self.assertAlmostEqual(d_cr, d_orig, places=12)
            u, v = cr[1] - cr[0], cr[2] - cr[0]
            self.assertGreater(u[0] * v[1] - u[1] * v[0], 0.0)

    def test_uv_packing_is_non_overlapping_uniform_scale_and_not_mirrored(self):
        g = new_garment("Packed")
        sizes = [(0.5, 0.6), (0.3, 0.4), (0.2, 0.7), (0.4, 0.2)]
        rest_parts, tri_parts, vp_parts, tp_parts = [], [], [], []
        offset = 0
        for idx, (w, h) in enumerate(sizes):
            add_rectangle(g, f"Piece{idx}", w, h)
            r, t = _quad_piece(w, h)
            rest_parts.append(r)
            tri_parts.append(t + offset)
            vp_parts.append(np.full(4, idx))
            tp_parts.append(np.full(2, idx))
            offset += 4
        rest = np.vstack(rest_parts)
        mesh = GarmentMesh(
            [p.id for p in g.pieces], rest, np.concatenate(vp_parts),
            np.vstack(tri_parts), np.concatenate(tp_parts), [], {},
        )
        pos = np.column_stack([rest[:, 0], np.zeros(len(rest)), rest[:, 1]])
        welded = sansar_v3.prepare(g, mesh, pos, facing="+Y")

        uvs = welded.corner_uvs
        self.assertGreaterEqual(uvs.min(), 0.0)
        self.assertLessEqual(uvs.max(), 1.0)

        # Every piece has the exact same positive uniform scale and no mirroring.
        scales = []
        boxes = []
        for idx, (w, h) in enumerate(sizes):
            piece_uv = uvs[mesh.triangle_piece == idx].reshape(-1, 2)
            lo, hi = piece_uv.min(axis=0), piece_uv.max(axis=0)
            boxes.append((lo, hi))
            sx = (hi[0] - lo[0]) / w
            sy = (hi[1] - lo[1]) / h
            self.assertAlmostEqual(sx, sy, places=10)
            scales.append(sx)
        for s in scales[1:]:
            self.assertAlmostEqual(s, scales[0], places=10)

        # Pairwise disjoint UV boxes.
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                lo_i, hi_i = boxes[i]
                lo_j, hi_j = boxes[j]
                disjoint = (hi_i[0] < lo_j[0] or hi_j[0] < lo_i[0]
                            or hi_i[1] < lo_j[1] or hi_j[1] < lo_i[1])
                self.assertTrue(disjoint, f"UV boxes {i} and {j} overlap")

        # Every triangle has positive signed area in UV space (front readable, not mirrored).
        for t in range(len(uvs)):
            u = uvs[t, 1] - uvs[t, 0]
            v = uvs[t, 2] - uvs[t, 0]
            self.assertGreater(u[0] * v[1] - u[1] * v[0], 0.0)

    def test_facing_orientation_rotates_around_z(self):
        g = _make_two_piece_garment()
        mesh, pos = _two_piece_mesh(g, gap=0.0, sewn=True)
        pos[:, 1] = -0.25  # garment sits at -Y
        rotated = sansar_v3.prepare(g, mesh, pos, facing="-Y")
        kept = sansar_v3.prepare(g, mesh, pos, facing="+Y")
        np.testing.assert_allclose(rotated.positions[:, 0], -kept.positions[:, 0])
        np.testing.assert_allclose(rotated.positions[:, 1], -kept.positions[:, 1])
        np.testing.assert_allclose(rotated.positions[:, 2], kept.positions[:, 2])


class LimitsTest(unittest.TestCase):
    def _grid_mesh(self, cols, rows):
        g = new_garment("Grid")
        piece = add_rectangle(g, "Sheet", 1.0, 1.0)
        xs = np.linspace(0.0, 1.0, cols)
        ys = np.linspace(0.0, 1.0, rows)
        gx, gy = np.meshgrid(xs, ys)
        rest = np.column_stack([gx.ravel(), gy.ravel()])
        # Build 2 triangles per cell.
        i0 = np.arange(rows - 1)[:, None] * cols + np.arange(cols - 1)[None, :]
        i0 = i0.ravel()
        t1 = np.column_stack([i0, i0 + 1, i0 + cols + 1])
        t2 = np.column_stack([i0, i0 + cols + 1, i0 + cols])
        tris = np.vstack([t1, t2])
        pos = np.column_stack([rest[:, 0], np.zeros(len(rest)), rest[:, 1]])
        mesh = GarmentMesh(
            [piece.id], rest, np.zeros(len(rest), int), tris, np.zeros(len(tris), int), [], {},
        )
        return g, mesh, pos

    def test_particle_limit_rejected(self):
        # 225 x 225 = 50,625 particles > 50,000.
        g, mesh, pos = self._grid_mesh(225, 225)
        with self.assertRaisesRegex(sansar.ExportError, "50,000"):
            sansar_v3.prepare(g, mesh, pos)

    def test_triangle_limit_rejected(self):
        g = new_garment("ManyTris")
        piece = add_rectangle(g, "Sheet", 1.0, 1.0)
        n = 50_000
        rest = np.column_stack([np.linspace(0.0, 1.0, n), np.zeros(n)])
        rest[1::2, 1] = 0.01
        t = np.column_stack([
            np.arange(0, n - 2) % n,
            np.arange(1, n - 1) % n,
            np.arange(2, n) % n,
        ])
        # Repeat with shifted indices to get 100,001 rows (particle count stays 50,000 <= limit).
        tris = np.vstack([t, t, t[:5]])
        self.assertGreater(len(tris), 100_000)
        pos = np.column_stack([rest[:, 0], np.zeros(n), rest[:, 1]])
        mesh = GarmentMesh(
            [piece.id], rest, np.zeros(n, int), tris, np.zeros(len(tris), int), [], {},
        )
        with self.assertRaisesRegex(sansar.ExportError, "100,000"):
            sansar_v3.prepare(g, mesh, pos)


class MaterialTest(unittest.TestCase):
    def test_mixed_fabrics_and_color_sections(self):
        g = _make_two_piece_garment()
        red = Fabric(g.new_id("fabric"), "Red Wool", color=(0.8, 0.1, 0.1))
        same_red = Fabric(g.new_id("fabric"), "Red Silk", color=(0.8, 0.1, 0.1))
        g.fabrics.extend([red, same_red])
        g.pieces[0].fabric = red.id
        g.pieces[1].fabric = same_red.id
        mesh, pos = _two_piece_mesh(g, gap=0.0, sewn=True)
        welded = sansar_v3.prepare(g, mesh, pos)
        self.assertEqual(len(welded.materials), 1)
        self.assertEqual(len(welded.extension['fabrics']), 2)
        self.assertEqual(welded.warnings, [])

        # Distinct color yields two ordered material sections.
        same_red.color = (0.1, 0.2, 0.9)
        welded2 = sansar_v3.prepare(g, mesh, pos)
        self.assertEqual(len(welded2.materials), 2)
        self.assertEqual(welded2.materials[0].color, (0.8, 0.1, 0.1))
        self.assertEqual(welded2.materials[1].color, (0.1, 0.2, 0.9))
