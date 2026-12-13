# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
import unittest

import numpy as np

from designblender import solver
from designblender.blender.delaunay import cdt
from designblender.core import editing, fabrics, lines, meshing
from designblender.core.document import Fabric, Seam, Span, new_garment
from designblender.solver import sansar_clothfit
from samples import add_rectangle
from test_solver import STEP, ellipsoid, largest_stretch
from test_folds import angle_at_fold, strip


def panels(fabrics, width, height, distance):
    garment = new_garment("Mixed cloth")
    garment.fabrics = fabrics
    garment.default_fabric = fabrics[0].id
    garment.particle_distance = distance
    for fabric in fabrics:
        add_rectangle(garment, fabric.name, width, height).fabric = fabric.id
    mesh = meshing.build(garment, cdt)
    start = np.column_stack([mesh.rest[:, 0] + .4 * mesh.vertex_piece,
                             np.zeros(len(mesh.rest)), 1 + mesh.rest[:, 1]])
    return mesh, solver.cloth_input(garment, mesh, start)[0]


def alone(data, mesh, piece):
    vertices = np.flatnonzero(mesh.vertex_piece == piece)
    faces = mesh.triangle_piece == piece
    remap = np.zeros(len(mesh.rest), dtype=int)
    remap[vertices] = np.arange(len(vertices))
    fabric = data.fabrics[data.triangle_fabric[faces][0]]
    return replace(data, positions=data.positions[vertices], rest=data.rest[vertices],
                   triangles=remap[data.triangles[faces]], metric=data.metric[faces],
                   locked=data.locked[vertices], fabrics=[fabric],
                   triangle_fabric=np.zeros(faces.sum(), dtype=int))


def run(data, steps=360, **options):
    sim = solver.backend().start(data, **options)
    try:
        for _ in range(steps):
            sim.step(STEP)
        return sim.positions()
    finally:
        sim.close()


@unittest.skipIf(sansar_clothfit.library_missing(), "solver library not built; run scripts/build_native.sh")
class FabricTest(unittest.TestCase):
    def test_heavy_stretchy_panel_matches_its_fabric_alone(self):
        fabrics = [Fabric("heavy", "Heavy knit", density=.6, stretch_weft=250, stretch_warp=400),
                   Fabric("stiff", "Stiff cloth", density=.15, stretch_weft=20000, stretch_warp=30000)]
        for grain in (0, np.pi / 2):
            with self.subTest(grain=grain):
                mesh, data = panels(fabrics, .08, .3, .02)
                if grain:
                    data.metric = data.metric[..., ::-1].copy()
                    data.metric[..., 1] *= -1
                data.locked = mesh.rest[:, 1] > .29999
                end = run(data, 600)
                stretch = []
                for i in range(2):
                    own = mesh.vertex_piece == i
                    separate = alone(data, mesh, i)
                    separate_end = run(separate, 600)
                    np.testing.assert_allclose(end[own, 2], separate_end[:, 2], atol=.0001, rtol=0)
                    bottom = own & (mesh.rest[:, 1] < 1e-6)
                    top = data.positions[bottom] + (0, 0, .3)
                    stretch.append(np.linalg.norm(end[bottom] - top, axis=1).mean() / .3)
                    alone_stretch = np.linalg.norm(separate_end[separate.rest[:, 1] < 1e-6] - top, axis=1).mean() / .3
                    self.assertAlmostEqual(stretch[-1], alone_stretch, delta=.0001)
                print(f"grain {grain:g}, knit/stiff stretch {stretch} ", end="")
                self.assertGreater(stretch[0] - 1, 5 * abs(stretch[1] - 1))
                self.assertGreater(stretch[0], 1.001)
                self.assertLess(abs(stretch[1] - 1), .0002)

    def _overhang(self, fabric, grain=0):
        # Clamp 20 mm of a 60 mm strip. Rows at 4 mm give the same
        # bend lines in every cut, including across the clamp.
        garment = new_garment("Overhang")
        garment.fabrics, garment.default_fabric = [fabric], fabric.id
        piece = add_rectangle(garment, "Strip", .06, .036)
        piece.grain = grain
        ids = np.arange(160).reshape(16, 10)
        rest = np.indices(ids.shape).reshape(2, -1).T * .004
        faces = []
        for i, j in np.ndindex(15, 9):
            a, b, c, d = ids[i, j], ids[i+1, j], ids[i+1, j+1], ids[i, j+1]
            faces.extend([(a, b, c), (a, c, d)] if (i+j) % 2 else [(a, b, d), (b, c, d)])
        mesh = meshing.GarmentMesh([piece.id], rest, np.zeros(len(rest), int), np.array(faces),
                                   np.zeros(len(faces), int), [], {})
        data, _ = solver.cloth_input(garment, mesh, np.column_stack([rest, np.zeros(len(rest))]))
        data.locked = rest[:, 0] <= .02
        points = solver.backend().settle_swatch(data)[ids].mean(axis=1)
        x, _, z = points[6] - points[5]
        return -points[-1, 2], np.degrees(np.arctan2(-z, x))

    def test_bias_cut_changes_sag_with_isotropic_stretch(self):
        fabric = Fabric("strip", "Strip", density=.18, shear=1250, bend_warp=.00018, bend_weft=3e-6)
        weft, bias, warp = [self._overhang(fabric, angle)[0] for angle in (0, np.pi/4, np.pi/2)]
        self.assertGreater(weft, bias + .015)
        self.assertGreater(bias, warp + .002)

    def test_turning_a_drafted_strip_and_its_grain_together_keeps_the_drape(self):
        def drop(angle, bias, clamp_line):
            g = new_garment("Turned cut")
            g.particle_distance = .004
            corners = np.array([(0, 0), (.06, 0), (.06, .036), (0, .036)])
            c, s = np.cos(angle), np.sin(angle)
            turn = np.array([[c, s], [-s, c]])
            piece = editing.add_polygon(g, "Strip", corners @ turn)
            if clamp_line:
                lines.add_line(g, piece.id, [(piece.outline[0].id, 1/3), (piece.outline[2].id, 2/3)])
            fabrics.set_fabric(g, g.default_fabric, density=.18, shear=1250,
                               bend_warp=.00018, bend_weft=3e-6)
            fabrics.set_piece(g, [piece.id], grain=angle+bias)
            mesh = meshing.build(g, cdt)
            xy = mesh.rest @ turn.T
            xy -= xy.min(axis=0)
            data, _ = solver.cloth_input(g, mesh, np.column_stack((xy, np.zeros(len(xy)))))
            data.locked = xy[:, 0] <= .0200001
            points = solver.backend().settle_swatch(data)
            return -points[xy[:, 0] > .0599999, 2].mean()

        for bias, clamp_line in ((0, False), (np.pi/4, True)):
            reference = drop(0, bias, clamp_line)
            for angle in (np.pi/6, np.pi/2):
                with self.subTest(bias=bias, angle=angle, clamp_line=clamp_line):
                    self.assertAlmostEqual(drop(angle, bias, clamp_line), reference, delta=.0001)

    def test_crisp_presets_turn_more_sharply_at_the_clamp(self):
        g = new_garment("Samples")
        soft = max(self._overhang(fabrics.add_fabric(g, name))[1] for name in ("Jersey Knit", "Silk Satin"))
        for name in ("Taffeta", "Denim"):
            fabric = fabrics.add_fabric(g, name)
            angle = self._overhang(fabric)[1]
            self.assertGreater(angle, soft + 8, name)
            self.assertGreater(angle, self._overhang(replace(fabric, buckling=0))[1] + 15, name)

    def test_stiff_and_limp_strips_bend_differently(self):
        fabrics = [Fabric("stiff", "Stiff strip", density=.2, bend_warp=.003, bend_weft=.003),
                   Fabric("limp", "Limp strip", density=.2, bend_warp=2e-6, bend_weft=2e-6)]
        mesh, data = panels(fabrics, .12, .04, .01)
        data.positions = np.column_stack([mesh.rest[:, 0] + .4 * mesh.vertex_piece,
                                          mesh.rest[:, 1], np.ones(len(mesh.rest))])
        data.locked = mesh.rest[:, 0] < .04001
        end = run(data, 3600)
        sag = []
        for i in range(2):
            tip = (mesh.vertex_piece == i) & (mesh.rest[:, 0] > .11999)
            sag.append(1 - end[tip, 2].mean())
        print(f"stiff/limp tip sag {sag} m ", end="")
        self.assertGreater(sag[1], sag[0] + .025)

    def test_thick_fabric_sets_the_search_radius_even_on_a_small_piece(self):
        fabrics = [Fabric("thin", "Thin", thickness=.0002), Fabric("thick", "Thick", thickness=.003)]
        mesh, data = panels(fabrics, .08, .08, .004)
        with self.assertRaisesRegex(solver.SolverError, "3.0 mm thick"):
            sansar_clothfit._search_radius(data)
        data.fabrics[1] = replace(fabrics[1], thickness=.0002)
        self.assertGreater(sansar_clothfit._search_radius(data), .0012)

    def test_missing_triangle_fabric_is_explained(self):
        mesh, data = panels([Fabric("one", "Cotton")], .08, .08, .02)
        data.triangle_fabric[0] = 5
        with self.assertRaisesRegex(solver.SolverError, "no fabric assigned"):
            solver.backend().start(data)

    def test_mixed_self_contact_uses_the_thickest_fabric(self):
        fabrics = [Fabric("thin", "Light cloth", thickness=.0004),
                   Fabric("thick", "Heavy cloth", thickness=.0012, density=.4)]
        mesh, data = panels(fabrics, .08, .08, .01)
        data.positions = np.column_stack([mesh.rest, 1 + .003 * mesh.vertex_piece])
        data.locked = mesh.vertex_piece == 0
        end = run(data, 240)
        np.testing.assert_allclose(end[data.locked], data.positions[data.locked], atol=1e-9)
        gap = end[~data.locked, 2] - 1
        self.assertGreater(gap.min(), .001)
        self.assertLess(gap.max(), .003)

    def test_fold_between_fabrics_keeps_its_angle_and_frozen_side(self):
        _, mesh, data = strip("seam", gap=.025, reverse=True)
        data.fabrics.append(replace(data.fabrics[0], id="denim", name="Denim", density=.4,
                                    bend_warp=3e-4, bend_weft=3e-4))
        data.triangle_fabric = mesh.triangle_piece.copy()
        sim = solver.backend().start(data, gravity=0)
        try:
            for _ in range(7200):
                sim.step(STEP)
            self.assertTrue(sim.sewn())
            end = sim.positions()
            np.testing.assert_allclose(end[data.locked], data.positions[data.locked], atol=1e-9)
            self.assertAlmostEqual(angle_at_fold(mesh, end, "seam"), 90, delta=5)
        finally:
            sim.close()

    def test_denim_waistband_and_light_skirt_settle_on_a_body(self):
        g = new_garment("Skirt with waistband")
        g.particle_distance = .025
        light = replace(g.fabrics[0], name="Light skirt", density=.08, bend_warp=2e-6, bend_weft=2e-6)
        denim = Fabric(g.new_id("fabric"), "Denim", density=.4, stretch_weft=80000,
                       stretch_warp=120000, shear=450, bend_warp=3e-4, bend_weft=3e-4,
                       friction=.4, thickness=.001)
        g.fabrics = [light, denim]
        bands = [add_rectangle(g, name, .5, .075) for name in ("Front waistband", "Back waistband")]
        skirts = [add_rectangle(g, name, .5, .35) for name in ("Front skirt", "Back skirt")]
        for band in bands:
            band.fabric = denim.id
        for pair in (bands, skirts):
            for side in (1, 3):
                g.seams.append(Seam(g.new_id("seam"), [Span(pair[0].outline[side].id)],
                                    [Span(pair[1].outline[side].id)]))
        for band, skirt in zip(bands, skirts):
            g.seams.append(Seam(g.new_id("seam"), [Span(band.outline[0].id)],
                                [Span(skirt.outline[2].id, 1, 0)]))
        mesh = meshing.build(g, cdt)
        radius = .21
        angle = .04 + mesh.rest[:, 0] / .5 * (np.pi - .08)
        angle = np.where(mesh.vertex_piece % 2 == 0, -angle, angle)
        start = np.column_stack([-radius * np.cos(angle), .85 * radius * np.sin(angle),
                                 .98 + mesh.rest[:, 1] - np.where(mesh.vertex_piece < 2, 0, .36)])
        center, radii = np.array([0, 0, .75]), np.array([.19, .16, .6])
        data, warnings = solver.cloth_input(g, mesh, start)
        self.assertEqual(len(warnings), 2)
        sim = solver.backend().start(data, [ellipsoid(radii, center)])
        try:
            for _ in range(900):
                sim.step(STEP)
            end = sim.positions()
            self.assertTrue(sim.sewn())
            self.assertGreater(np.linalg.norm((end - center) / radii, axis=1).min(), 1)
            self.assertLess(largest_stretch(mesh, end), 1.25)
            self.assertLess(sim.motion(), .001)
            self.assertGreater(end[:, 2].min(), .4)
            self.assertLess(end[:, 2].max(), 1.05)
        finally:
            sim.close()
