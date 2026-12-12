# SPDX-License-Identifier: Apache-2.0
"""Meshing checks for core.shaping using Blender's constrained Delaunay."""
import math
import unittest

import numpy as np

from designblender import solver
from designblender.solver import sansar_clothfit
from designblender.blender.delaunay import cdt
from designblender.core import document as doc, editing, lines, meshing, shaping
from samples import add_rectangle, pair_up, two_panels
from small_details import pattern


def mesh_areas(mesh):
    a, b, c = (mesh.rest[mesh.triangles[:, k]] for k in range(3))
    return 0.5 * ((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])


def add_line(g, piece, coords, closed=False, hole=False, attach_ends=None):
    attach_ends = attach_ends or {}
    ids = []
    for idx, coord in enumerate(coords):
        if idx in attach_ends:
            ids.append(attach_ends[idx])
        elif idx == len(coords) - 1 and -1 in attach_ends:
            ids.append(attach_ends[-1])
        else:
            pid = g.new_id("point")
            piece.points[pid] = (float(coord[0]), float(coord[1]))
            ids.append(pid)
    ends = ids[1:] + ids[:1] if closed else ids[1:]
    edges = [doc.Edge(g.new_id("edge"), a, b) for a, b in zip(ids, ends)]
    line = doc.InternalLine(g.new_id("line"), edges, closed=closed, hole=hole)
    piece.lines.append(line)
    return line


class ShapingMeshingTest(unittest.TestCase):
    def check_mesh(self, garment):
        doc.validate(garment)
        mesh = meshing.build(garment, cdt)
        self.assertGreater(len(mesh.triangles), 0)
        self.assertGreater(mesh_areas(mesh).min(), 0.0)
        self.assertEqual(len(np.unique(mesh.triangles)), len(mesh.rest))
        for chain in mesh.chains:
            self.assertEqual(len(chain.a), len(chain.b))
            self.assertFalse((chain.a == chain.b).any())
        return mesh

    def test_dart_meshes_with_matched_legs_and_expected_area(self):
        g = two_panels()
        pair_up(g)
        editing._mirror_geometry(g, g.pieces[0])
        g.particle_distance = 0.02

        seam_id = shaping.add_dart(g, g.pieces[0].outline[0].id, 0.5, 0.06, 0.14)
        mesh = self.check_mesh(g)
        expected = 2 * (0.5 * 0.6 - 0.06 * 0.14 / 2.0)
        self.assertAlmostEqual(mesh_areas(mesh).sum(), expected, places=5)
        dart_chains = [c for c in mesh.chains if c.seam == seam_id]
        self.assertEqual(len(dart_chains), 1)
        self.assertGreater(len(dart_chains[0].a), 5)

    def test_diamond_dart_meshes_as_sewn_hole(self):
        g = doc.new_garment("DiamondMesh")
        g.particle_distance = 0.02
        piece = add_rectangle(g, "Front", 0.5, 0.6)
        shaping.add_diamond_dart(g, piece.id, (0.25, 0.3), 0.05, 0.18, angle=0.25)
        mesh = self.check_mesh(g)
        self.assertAlmostEqual(mesh_areas(mesh).sum(), 0.3 - 0.05 * 0.18 / 2.0, places=5)
        self.assertEqual(len(mesh.chains), 1)
        self.assertGreater(len(mesh.chains[0].a), 5)

    def test_open_and_closed_cut_mesh_with_seams(self):
        # Open cut along a curved line.
        g = two_panels()
        pair_up(g)
        editing._mirror_geometry(g, g.pieces[0])
        g.particle_distance = 0.02
        front = g.pieces[0]
        p_bot, _ = editing.split_edge(g, front.outline[0].id, 0.4)
        p_top, _ = editing.split_edge(g, front.outline[3].id, 0.6)
        pair, partner = editing.linked_partner(g, front)
        ids_map = editing._partner_ids(pair, front)
        line = add_line(g, front, [(0, 0), (0, 0)], attach_ends={0: p_bot, -1: p_top})
        p_line = add_line(
            g, partner, [(0, 0), (0, 0)],
            attach_ends={0: ids_map[p_bot], -1: ids_map[p_top]},
        )
        editing._match(pair, front, line.edges[0].id, p_line.edges[0].id)
        editing._match(pair, front, line.id, p_line.id)
        editing.set_curved(g, line.edges[0].id, True)
        editing.set_handles(g, line.edges[0].id, (0.04, 0.2), (-0.04, -0.2))

        shaping.cut(g, line.id, sew=True)
        mesh = self.check_mesh(g)
        self.assertEqual(len(mesh.pieces), 4)
        self.assertAlmostEqual(mesh_areas(mesh).sum(), 2 * 0.5 * 0.6, places=4)

        # Closed cut into hole + cutout sewn together.
        g2 = doc.new_garment("ClosedCutMesh")
        g2.particle_distance = 0.02
        piece = add_rectangle(g2, "Front", 0.5, 0.6)
        cut_line = add_line(
            g2, piece, [(0.12, 0.15), (0.38, 0.15), (0.38, 0.45), (0.12, 0.45)], closed=True
        )
        shaping.cut(g2, cut_line.id, sew=True)
        mesh2 = self.check_mesh(g2)
        self.assertEqual(len(mesh2.pieces), 2)
        self.assertAlmostEqual(mesh_areas(mesh2).sum(), 0.3, places=5)
        self.assertEqual(len(mesh2.chains), 1)

    def test_spread_meshes_with_extended_seam(self):
        g = two_panels()
        g.particle_distance = 0.02
        front, back = g.pieces
        g.seams.append(doc.Seam(g.new_id("seam"), [doc.Span(front.outline[2].id)], [doc.Span(back.outline[2].id)]))
        p_bot, _ = editing.split_edge(g, front.outline[0].id, 0.3)
        p_top, _ = editing.split_edge(g, front.outline[3].id, 0.7)
        slash = add_line(g, front, [(0, 0), (0, 0)], attach_ends={0: p_bot, -1: p_top})

        shaping.spread(g, slash.id, 0.02, 0.08)
        mesh = self.check_mesh(g)
        cos_half = math.sqrt(1.0 - (0.06 / 1.2) ** 2)
        expected = 2 * 0.3 + 0.05 * 0.6 * cos_half
        self.assertAlmostEqual(mesh_areas(mesh).sum(), expected, places=5)

    def test_offset_curves_and_combined_shaping_mesh_cleanly(self):
        for d in (0.015, -0.012):
            g = pattern("curves", 0.015)
            shaping.offset_outline(g, g.pieces[0].id, d)
            self.check_mesh(g)

        # Combined sequence on one bodice piece: offset -> dart -> diamond dart -> cut.
        g = pattern("curves", 0.015)
        piece = g.pieces[0]
        shaping.offset_outline(g, piece.id, 0.01)
        shaping.add_dart(g, piece.outline[0].id, 0.5, 0.03, 0.10)
        shaping.add_diamond_dart(g, piece.id, (0.08, 0.18), 0.025, 0.09)
        self.check_mesh(g)

    def test_offsets_mesh_at_particle_distance_with_curved_attachment_and_hole(self):
        for cw in (False, True):
            g = doc.new_garment("Offset mesh")
            g.particle_distance = .02
            p = add_rectangle(g, "Front", .5, .6)
            editing.set_curved(g, p.outline[2].id, True)
            editing.set_handles(g, p.outline[2].id, (-.15, .08), (.15, .08))
            if cw:
                p.outline = [shaping._reverse_edge(e, e.id) for e in reversed(p.outline)]
            bottom = next(e for e in p.outline if p.points[e.start][1] == p.points[e.end][1] == 0)
            top = next(e for e in p.outline if e.start_handle is not None)
            lid = lines.add_line(g, p.id, [(bottom.id, .5), (top.id, .5)])
            shaping.offset_line(g, lid, .04)
            self.check_mesh(g)
        g = doc.new_garment("Hem and hole")
        p = add_rectangle(g, "Front", .5, .6)
        shaping.offset_line(g, p.id, .03)
        hole = lines.add_rectangle(g, p.id, (.2, .25), (.3, .35))
        lines.set_hole(g, [hole], True)
        shaping.offset_line(g, hole, .02)
        self.check_mesh(g)

    @unittest.skipIf(sansar_clothfit.library_missing(), "solver library not built; run scripts/build_native.sh")
    def test_new_dart_sews_and_simulates_into_nonflat_cloth(self):
        g = doc.new_garment("Sewn dart")
        g.particle_distance = .015
        p = add_rectangle(g, "Front", .18, .2)
        seam = shaping.add_dart(g, p.outline[0].id, .5, .035, .10)
        mesh = self.check_mesh(g)
        start = np.column_stack([mesh.rest, np.zeros(len(mesh.rest))])
        # A tiny initial imperfection lets the unpressed cloth choose a buckling side.
        start[:, 2] = 1e-5 * np.sin(mesh.rest[:, 0] * 30) * np.sin(mesh.rest[:, 1] * 20)
        data, warnings = solver.cloth_input(g, mesh, start)
        self.assertEqual(warnings, [])
        sim = solver.backend().start(data, gravity=0)
        try:
            for _ in range(1800):
                sim.step(1 / 120)
            end = sim.positions()
            self.assertTrue(sim.sewn())
        finally:
            sim.close()
        self.assertTrue(np.isfinite(end).all())
        chain = next(c for c in mesh.chains if c.seam == seam)
        gap = np.linalg.norm(end[chain.a] - end[chain.b], axis=1).max()
        # Distance from the best-fit plane excludes a rigid tilt of flat cloth.
        centered = end - end.mean(axis=0)
        normal = np.linalg.svd(centered, full_matrices=False)[2][-1]
        thickness = np.ptp(centered @ normal)
        print(f"dart seam gap {gap * 1000:.4f} mm, nonflat span {thickness * 1000:.3f} mm ", end="")
        self.assertLess(gap, .001)
        self.assertGreater(thickness, .003)


if __name__ == "__main__":
    unittest.main()
