# SPDX-License-Identifier: Apache-2.0
import math
import struct
import unittest

import numpy as np

from designblender.core.document import Attachment, Fabric, Pin, Seam, Span, new_garment
from designblender.core.meshing import GarmentMesh, SeamChain
from designblender.export import sansar, sansar_glb, sansar_payload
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
        from designblender.export import sansar_v2

        g = _make_two_piece_garment()
        editing.scale_garment(g, 1 / 64)
        g.fabrics[0].thickness /= 64
        mesh, pos = _two_piece_mesh(g, gap=.01)
        mesh.rest[:] /= 64
        pos /= 64
        shape = SimpleNamespace(**vars(mesh), positions=pos)
        self.assertEqual(next(f.count for f in checks.run_all(g, mesh, pos) if f.kind == 'open_seam'), 1)
        self.assertEqual(finish.build(g, shape, mesh.chains).open_seams, 1)
        with self.assertRaisesRegex(sansar.ExportError, 'maximum is 0.03125 mm'):
            sansar.prepare(g, mesh, pos)
        pos[4:, 0] -= .01 / 64
        self.assertEqual(finish.build(g, shape, mesh.chains).open_seams, 0)
        welded = sansar.prepare(g, mesh, pos)
        self.assertAlmostEqual(np.ptp(welded.positions[:, 0]), .7 / 64)
        with self.assertRaisesRegex(sansar.ExportError, '0.009375 mm thick.*at least 0.1 mm'):
            sansar_v2.prepare(g, mesh, pos)

    def test_pins_warn_once_and_keep_the_draped_shape(self):
        g = _make_two_piece_garment()
        mesh, pos = _two_piece_mesh(g)
        ordinary = sansar.prepare(g, mesh, pos)
        g.pieces[0].pins = [Pin('pin-200', (.1, .1)), Pin('pin-201', (.2, .1), hold='body')]
        pinned = sansar.prepare(g, mesh, pos)
        self.assertEqual(len(pinned.warnings), 1)
        self.assertIn('Sansar v1 leaves out pins', pinned.warnings[0])
        np.testing.assert_array_equal(pinned.positions, ordinary.positions)
        np.testing.assert_array_equal(pinned.triangles, ordinary.triangles)
        for pin in g.pieces[0].pins:
            pin.enabled = False
        self.assertEqual(sansar.prepare(g, mesh, pos).warnings, [])
        g.pieces[0].pins[0].enabled = True
        g.pieces[0].state = 'off'
        self.assertEqual(sansar.prepare(g, mesh, pos).warnings, [])

    def test_only_enabled_bands_on_exported_pieces_warn_and_geometry_is_unchanged(self):
        g = _make_two_piece_garment()
        mesh, pos = _two_piece_mesh(g)
        ordinary = sansar.prepare(g, mesh, pos)
        hold = Attachment(g.new_id("attachment"), "waist", [Span(g.pieces[0].outline[0].id)])
        g.attachments.append(hold)
        held = sansar.prepare(g, mesh, pos)
        self.assertEqual(held.warnings, ["Sansar v1 leaves out held bands. The garment will need support when simulated there."])
        for field in ("positions", "triangles", "corner_rest", "corner_uvs", "triangle_material"):
            np.testing.assert_array_equal(getattr(held, field), getattr(ordinary, field))
        hold.enabled = False
        self.assertEqual(sansar.prepare(g, mesh, pos).warnings, [])
        hold.enabled = True
        g.pieces[0].state = "off"
        self.assertEqual(sansar.prepare(g, mesh, pos).warnings, [])

    def test_welds_seam_pairs_to_mean_and_not_by_distance(self):
        g = _make_two_piece_garment()
        mesh, pos = _two_piece_mesh(g, gap=0.002, sewn=True)
        welded = sansar.prepare(g, mesh, pos, facing="+Y")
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
        unwelded = sansar.prepare(g, mesh_unsewn, pos_touching, facing="+Y")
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
        p1[0] = (0.003, 0.0, 0.0)
        p2[0] = (0.0, 0.003, 0.0)
        positions = np.vstack([p0, p1, p2])
        # Distance between p1[0] and p2[0] is sqrt(2)*3 mm = 4.24 mm > 4 mm -> rejected!
        with self.assertRaises(sansar.ExportError) as ctx:
            sansar.prepare(g, mesh, positions, facing="+Y")
        msg = str(ctx.exception)
        self.assertIn("Front", msg)
        self.assertIn("Back", msg)
        self.assertIn("Gusset", msg)
        self.assertIn("4.2 mm", msg)

        # The shared 2 mm limit also rejects outside layers with a 2.8 mm gap.
        p1[0] = (0.002, 0.0, 0.0)
        p2[0] = (0.0, 0.002, 0.0)
        with self.assertRaisesRegex(sansar.ExportError, 'maximum is 2 mm'):
            sansar.prepare(g, mesh, np.vstack([p0, p1, p2]), facing="+Y")
        # Bring all three within 2 mm pairwise -> welded to their mean.
        p1[0] = (0.001, 0.0, 0.0)
        p2[0] = (0.0, 0.001, 0.0)
        positions = np.vstack([p0, p1, p2])
        welded = sansar.prepare(g, mesh, positions, facing="+Y")
        self.assertEqual(len(welded.positions), 10)  # 12 - 2
        expected_mean = np.mean([(0.0, 0.0, 0.0), (0.001, 0.0, 0.0), (0.0, 0.001, 0.0)], axis=0)
        # Vertex 1 -> particle shared by all three pieces.
        shared = set(welded.triangles[0]) & set(welded.triangles[2]) & set(welded.triangles[4])
        self.assertEqual(len(shared), 1)
        np.testing.assert_allclose(welded.positions[next(iter(shared))], expected_mean, atol=1e-12)

    def test_open_seam_reports_pieces_and_gap_in_mm(self):
        g = _make_two_piece_garment()
        mesh, pos = _two_piece_mesh(g, gap=0.0125, sewn=True)
        with self.assertRaises(sansar.ExportError) as ctx:
            sansar.prepare(g, mesh, pos)
        msg = str(ctx.exception)
        self.assertIn("Front", msg)
        self.assertIn("Back", msg)
        self.assertIn("12.5 mm", msg)
        self.assertIn("Simulate", msg)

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
            sansar.prepare(g, mesh, pos)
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
            sansar.prepare(g, mesh, pos)
        self.assertIn("duplicate", str(ctx.exception).lower())

    def test_flipped_seam_orientation_is_rejected(self):
        g = _make_two_piece_garment()
        mesh, pos = _two_piece_mesh(g, gap=0.0, sewn=True, flipped=True)
        with self.assertRaises(sansar.ExportError) as ctx:
            sansar.prepare(g, mesh, pos)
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
            sansar.prepare(g, mesh, positions, facing="+Y")
        msg = str(ctx.exception)
        self.assertIn("Front", msg)
        self.assertIn("degenerate", msg.lower())

    def test_sliver_triangle_rejected_by_relative_check(self):
        # Sliver with base 1.0 m and height 5e-7 m:
        # area^2 = (5e-7)^2 = 2.5e-13 >= 1e-15 (passes absolute check),
        # but < 1e-12 * longest_edge^4 = 1e-12 (fails native relative check).
        sliver = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.5, 5e-7, 0.0)]
        good = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.5, 0.5, 0.0)]

        # 1) Rejected in payload.rest when corner_rest is empty.
        pg = sansar_payload.Garment()
        pg.rest = list(sliver)
        pg.arranged = list(good)
        pg.pins = [0.0, 0.0, 0.0]
        pg.triangles = [0, 1, 2]
        pg.render_triangles = [0, 1, 2]
        pg.render_particles = [0, 1, 2]
        pg.uvs = [0.0, 0.0, 1.0, 0.0, 0.5, 1.0]
        with self.assertRaisesRegex(sansar_payload.GarmentError, "degenerate"):
            sansar_payload.validate(pg)

        # 2) Accepted when corner_rest is valid even if particle rest is a sliver
        #    (matches native PbdGarment::validate).
        pg.corner_rest = list(good)
        sansar_payload.validate(pg)

        # 3) Rejected when corner_rest itself is a sliver even if particle rest is valid.
        pg.rest = list(good)
        pg.corner_rest = list(sliver)
        with self.assertRaisesRegex(sansar_payload.GarmentError, "degenerate"):
            sansar_payload.validate(pg)

        # 4) Rejected in sansar.prepare when pattern rest contains a sliver.
        g = new_garment("Sliver")
        piece = add_rectangle(g, "Sleeve", 1.0, 0.5)
        rest_2d = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 5e-7]], dtype=float)
        mesh = GarmentMesh(
            [piece.id], rest_2d, np.zeros(3, int), np.array([[0, 1, 2]]), np.zeros(1, int), [], {},
        )
        pos = np.array(good, dtype=float)
        with self.assertRaises(sansar.ExportError) as ctx:
            sansar.prepare(g, mesh, pos, facing="+Y")
        self.assertIn("Sleeve", str(ctx.exception))


class PatternLayoutTest(unittest.TestCase):
    def test_corner_rest_preserves_metric_and_spreads_pieces_apart(self):
        g = _make_two_piece_garment()
        mesh, pos = _two_piece_mesh(g, gap=0.0, sewn=True)
        welded = sansar.prepare(g, mesh, pos, facing="+Y")

        self.assertEqual(welded.corner_rest.shape, (len(mesh.triangles), 3, 3))
        # Z is 0 for every corner rest point.
        np.testing.assert_array_equal(welded.corner_rest[..., 2], 0.0)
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

        # Piece bounding boxes in corner_rest do not overlap.
        b0 = welded.corner_rest[mesh.triangle_piece == 0, :, :2].reshape(-1, 2)
        b1 = welded.corner_rest[mesh.triangle_piece == 1, :, :2].reshape(-1, 2)
        separated = (
            b0[:, 0].max() < b1[:, 0].min()
            or b1[:, 0].max() < b0[:, 0].min()
            or b0[:, 1].max() < b1[:, 1].min()
            or b1[:, 1].max() < b0[:, 1].min()
        )
        self.assertTrue(separated)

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
        welded = sansar.prepare(g, mesh, pos, facing="+Y")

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
        rotated = sansar.prepare(g, mesh, pos, facing="-Y")
        kept = sansar.prepare(g, mesh, pos, facing="+Y")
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
            sansar.prepare(g, mesh, pos)

    def test_triangle_limit_rejected(self):
        # 224 x 224 = 50,176 particles is over 50k; use 224 x 223 = 49,952 particles,
        # and make triangles = 2 * 223 * 222 = 99,012. To exceed 100,000 triangles while
        # staying <= 50,000 particles, construct a closed torus of 224 x 223 = 49,952
        # vertices and 2 * 224 * 223 = 99,904? Use 225 x 223 = 50,175 -> try 200 x 250 = 50,000
        # closed torus -> 2 * 200 * 250 = 100,000. Adding 2 more triangles by wrapping is 100k;
        # easiest: mock MAX_TRIANGLES or build exact 50,000 particles with > 100,000 tris.
        # On a closed surface of genus 2 with 50,000 vertices, F = 2V + 4 = 100,004 > 100,000!
        # Even simpler: check directly against sansar_payload.MAX_TRIANGLES via prepare on a
        # synthetic 50,000-vertex mesh with 100,001 triangles.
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
        self.assertGreater(len(tris), sansar_payload.MAX_TRIANGLES)
        pos = np.column_stack([rest[:, 0], np.zeros(n), rest[:, 1]])
        mesh = GarmentMesh(
            [piece.id], rest, np.zeros(n, int), tris, np.zeros(len(tris), int), [], {},
        )
        with self.assertRaisesRegex(sansar.ExportError, "100,000"):
            sansar.prepare(g, mesh, pos)

    def test_render_vertex_and_payload_byte_limits(self):
        # Payload validator enforces 300,000 render vertices and 32 MB payload size.
        pg = sansar_payload.Garment()
        pg.rest = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)]
        pg.arranged = list(pg.rest)
        pg.pins = [0.0, 0.0, 0.0]
        pg.triangles = [0, 1, 2]
        pg.render_triangles = [0, 1, 2]
        pg.render_particles = [0] * (sansar_payload.MAX_RENDER_VERTICES + 1)
        pg.uvs = [0.0] * (2 * len(pg.render_particles))
        with self.assertRaisesRegex(sansar_payload.GarmentError, "300000"):
            sansar_payload.validate(pg)

        # Verify byte-size limit check on encode() (mocking MAX_PAYLOAD_BYTES to avoid allocating 32 MB).
        pg.render_particles = [0, 1, 2]
        pg.uvs = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0]
        original = sansar_payload.MAX_PAYLOAD_BYTES
        try:
            sansar_payload.MAX_PAYLOAD_BYTES = 100
            with self.assertRaisesRegex(sansar_payload.GarmentError, "limit is 100"):
                sansar_payload.encode(pg)
        finally:
            sansar_payload.MAX_PAYLOAD_BYTES = original


class PayloadAndGlbCodecTest(unittest.TestCase):
    def _sample_payload(self, corner_rest=False, sections=False):
        g = sansar_payload.Garment()
        g.set_fabric(sansar.FABRICS["DENIM"][2])
        g.rest = [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (0.5, 0.5, 0.0), (0.0, 0.5, 0.0)]
        g.arranged = [(0.0, 0.2, 1.0), (0.5, 0.2, 1.0), (0.5, 0.2, 1.5), (0.0, 0.2, 1.5)]
        g.pins = [0.0, 0.0, 0.0, 0.0]
        g.render_particles = [0, 1, 2, 3]
        g.uvs = [0.1, 0.1, 0.9, 0.1, 0.9, 0.9, 0.1, 0.9]
        g.triangles = [0, 1, 2, 0, 2, 3]
        g.render_triangles = [0, 1, 2, 0, 2, 3]
        if corner_rest:
            g.corner_rest = [g.rest[i] for i in g.triangles]
        if sections:
            g.section_index_counts = [3, 3]
        return g

    def test_payload_versions_1_2_3_4_round_trip(self):
        cases = [
            (False, False, 1),
            (True, False, 2),
            (False, True, 3),
            (True, True, 4),
        ]
        for corner_rest, sections, expected_version in cases:
            with self.subTest(version=expected_version):
                src = self._sample_payload(corner_rest=corner_rest, sections=sections)
                raw = sansar_payload.encode(src)
                self.assertTrue(sansar_payload.is_payload(raw))
                version = struct.unpack_from("<I", raw, 8)[0]
                self.assertEqual(version, expected_version)
                dst = sansar_payload.decode(raw)
                self.assertEqual(dst.triangles, src.triangles)
                self.assertEqual(dst.render_triangles, src.render_triangles)
                self.assertEqual(dst.render_particles, src.render_particles)
                self.assertEqual(dst.section_index_counts, src.section_index_counts)
                self.assertEqual(len(dst.corner_rest), len(src.corner_rest))
                for name, expected in sansar.FABRICS["DENIM"][2].items():
                    self.assertAlmostEqual(getattr(dst, name), sansar_payload.f32(expected), places=6)

    def test_all_five_fabric_presets_are_valid(self):
        self.assertEqual(set(sansar.FABRICS), {"COTTON", "SILK", "JERSEY", "DENIM", "LEATHER"})
        for key, (_, _, values) in sansar.FABRICS.items():
            with self.subTest(fabric=key):
                g = self._sample_payload(corner_rest=True)
                g.set_fabric(values)
                raw = sansar_payload.encode(g)
                decoded = sansar_payload.decode(raw)
                for field_name, val in values.items():
                    self.assertAlmostEqual(getattr(decoded, field_name), sansar_payload.f32(val), places=6)

    def test_mixed_fabrics_warning_and_color_sections(self):
        g = _make_two_piece_garment()
        red = Fabric(g.new_id("fabric"), "Red Wool", color=(0.8, 0.1, 0.1))
        same_red = Fabric(g.new_id("fabric"), "Red Silk", color=(0.8, 0.1, 0.1))
        g.fabrics.extend([red, same_red])
        g.pieces[0].fabric = red.id
        g.pieces[1].fabric = same_red.id
        mesh, pos = _two_piece_mesh(g, gap=0.0, sewn=True)
        welded = sansar.prepare(g, mesh, pos)
        self.assertEqual(len(welded.materials), 1)
        self.assertEqual(len(welded.warnings), 1)
        self.assertIn("Cotton", welded.warnings[0])

        # Distinct color yields two ordered material sections.
        same_red.color = (0.1, 0.2, 0.9)
        welded2 = sansar.prepare(g, mesh, pos)
        self.assertEqual(len(welded2.materials), 2)
        self.assertEqual(welded2.materials[0].color, (0.8, 0.1, 0.1))
        self.assertEqual(welded2.materials[1].color, (0.1, 0.2, 0.9))

    def test_glb_container_round_trip_and_tamper_rejected(self):
        # Build a minimal valid GLB containing one triangle, embed payload v2, verify.
        pg = self._sample_payload(corner_rest=True)
        encoded = sansar_payload.encode(pg)
        # Build buffers: POSITION (4*VEC3), TEXCOORD_0 (4*VEC2), _SANSAR_PARTICLE (4*SCALAR), indices (6*USHORT).
        pos_bytes = b"".join(struct.pack("<3f", *sansar_glb.to_gltf(p)) for p in pg.arranged)
        uv_bytes = b"".join(struct.pack("<2f", pg.uvs[2 * i], 1.0 - pg.uvs[2 * i + 1]) for i in range(4))
        id_bytes = struct.pack("<4f", 0.0, 1.0, 2.0, 3.0)
        ix_bytes = struct.pack("<6H", *pg.render_triangles)
        binary = pos_bytes + uv_bytes + id_bytes + ix_bytes
        gltf = {
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": len(binary)}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": len(pos_bytes)},
                {"buffer": 0, "byteOffset": len(pos_bytes), "byteLength": len(uv_bytes)},
                {"buffer": 0, "byteOffset": len(pos_bytes) + len(uv_bytes), "byteLength": len(id_bytes)},
                {"buffer": 0, "byteOffset": len(pos_bytes) + len(uv_bytes) + len(id_bytes), "byteLength": len(ix_bytes)},
            ],
            "accessors": [
                {"bufferView": 0, "componentType": sansar_glb.FLOAT, "count": 4, "type": "VEC3"},
                {"bufferView": 1, "componentType": sansar_glb.FLOAT, "count": 4, "type": "VEC2"},
                {"bufferView": 2, "componentType": sansar_glb.FLOAT, "count": 4, "type": "SCALAR"},
                {"bufferView": 3, "componentType": sansar_glb.UNSIGNED_SHORT, "count": 6, "type": "SCALAR"},
            ],
            "meshes": [{
                "primitives": [{
                    "attributes": {"POSITION": 0, "TEXCOORD_0": 1, sansar_glb.PARTICLE_ATTRIBUTE: 2},
                    "indices": 3,
                }]
            }],
            "nodes": [{"mesh": 0}],
            "scenes": [{"nodes": [0]}],
            "scene": 0,
        }
        info = {
            "particleCount": 4,
            "renderVertexCount": 4,
            "triangleCount": 2,
            "seamCount": 0,
        }
        gltf2, bin2 = sansar_glb.embed_garment(gltf, binary, encoded, info)
        data = sansar_glb.write_glb(gltf2, bin2)
        out_gltf, out_garment = sansar_glb.verify_garment_glb(data)
        self.assertEqual(out_gltf["extensions"]["SANSAR_cloth"]["particleCount"], 4)
        self.assertEqual(len(out_garment.corner_rest), 6)

        # Tampering with particleCount fails verification.
        gltf2["extensions"]["SANSAR_cloth"]["particleCount"] = 99
        with self.assertRaises(sansar_glb.GlbError):
            sansar_glb.verify_garment_glb(sansar_glb.write_glb(gltf2, bin2))


if __name__ == "__main__":
    unittest.main()
