# SPDX-License-Identifier: Apache-2.0
"""Fold coupons: angles are measured from the simulated front normals."""
import math
import time
import unittest
from unittest import mock

import numpy as np

from designblender import solver
from designblender.blender import start_clearance
from designblender.blender.delaunay import cdt
from designblender.core import checks, document, editing, meshing, sewing
from designblender.core.document import Edge, Fold, InternalLine, Seam, Span, new_garment
from designblender.solver import outfit, sansar_clothfit
from designblender.solver.runner import Runner
from samples import add_rectangle
from small_details import pattern

STEP = 1 / 120


def strip(kind, angle=math.pi / 2, direction="mountain", reverse=False, gap=0.0, distance=0.01):
    garment = new_garment("Fold strip")
    garment.particle_distance = distance
    fold = Fold(angle, direction)
    if kind == "line":
        piece = add_rectangle(garment, "Strip", 0.08, 0.06)
        ends = [garment.new_id("point") for _ in range(2)]
        piece.points.update(zip(ends, [(0.04, 0), (0.04, 0.06)]))
        if reverse:
            ends.reverse()
        edge = Edge(garment.new_id("edge"), *ends)
        piece.lines.append(InternalLine(garment.new_id("line"), [edge], fold=fold))
    else:
        left, right = [add_rectangle(garment, name, 0.04, 0.06) for name in ("Left", "Right")]
        left.state = "frozen"
        a, b = Span(left.outline[1].id), Span(right.outline[3].id, 1.0, 0.0)
        if reverse:
            a.start, a.end, b.start, b.end = a.end, a.start, b.end, b.start
        garment.seams.append(Seam(garment.new_id("seam"), [a], [b], fold=fold))
    mesh = meshing.build(garment, cdt)
    start = np.column_stack([mesh.rest, np.zeros(len(mesh.rest))])
    if kind == "seam":
        start[mesh.vertex_piece == 1, 0] += 0.04 + gap
    data, warnings = solver.cloth_input(garment, mesh, start)
    if kind == "line":
        data.locked[:] = mesh.rest[:, 0] <= 0.04 + 1e-8
    assert warnings == []
    return garment, mesh, data


def fold_angles(mesh, positions, kind, x=0.04):
    """Signed angles across the crease, positive toward the cloth's back."""
    corners = positions[mesh.triangles]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    faces = {}
    for f, tri in enumerate(mesh.triangles):
        for a, b in zip(tri, np.roll(tri, -1)):
            faces.setdefault(tuple(sorted((a, b))), []).append(f)
    if kind == "line":
        ids = np.flatnonzero(np.abs(mesh.rest[:, 0] - x) < 1e-8)
        ids = ids[np.argsort(mesh.rest[ids, 1])]
        pairs = [(a, b, a, b) for a, b in zip(ids, ids[1:])]
    else:
        chain = mesh.chains[0]
        order = np.argsort(mesh.rest[chain.a, 1])
        a, b = chain.a[order], chain.b[order]
        pairs = list(zip(a, a[1:], b, b[1:]))
    angles = []
    for a, b, c, d in pairs:
        if kind == "line":
            adjacent = faces[tuple(sorted((a, b)))]
            left, right = sorted(adjacent, key=lambda f: mesh.rest[mesh.triangles[f], 0].mean())
        else:
            left, = faces[tuple(sorted((a, b)))]
            right, = faces[tuple(sorted((c, d)))]
        axis = positions[b] - positions[a]
        axis /= np.linalg.norm(axis)
        angles.append(math.atan2(np.dot(axis, np.cross(normals[left], normals[right])),
                                 np.dot(normals[left], normals[right])))
    return np.degrees(angles)


def angle_at_fold(mesh, positions, kind, x=0.04):
    angles = np.radians(fold_angles(mesh, positions, kind, x))
    return math.degrees(math.atan2(np.sin(angles).mean(), np.cos(angles).mean()))


def knife_pleat(distance=0.01):
    garment = new_garment("Knife pleat")
    garment.particle_distance = distance
    piece = add_rectangle(garment, "Strip", 0.1, 0.06)
    for x, direction in ((0.03, "mountain"), (0.06, "valley")):
        ends = [garment.new_id("point") for _ in range(2)]
        piece.points.update(zip(ends, [(x, 0), (x, 0.06)]))
        edge = Edge(garment.new_id("edge"), *ends)
        piece.lines.append(InternalLine(garment.new_id("line"), [edge], fold=Fold(math.pi, direction)))
    mesh = meshing.build(garment, cdt)
    data, warnings = solver.cloth_input(garment, mesh, np.column_stack([mesh.rest, np.zeros(len(mesh.rest))]))
    data.locked[:] = mesh.rest[:, 0] <= 0.03 + 1e-8
    assert warnings == []
    return mesh, data


def panels(edges, widths, seams, angle):
    """Two rows of points per panel. Edges are (x, z) pairs in mm."""
    positions = np.array([(x, y, z) for edge in edges for y in (0, 20) for x, z in edge]) * .001
    rest = np.array([(i + x * .001, y) for i, width in enumerate(widths)
                     for y in (0, .02) for x in (0, width)])
    faces = np.vstack([np.array([[0, 1, 2], [1, 3, 2]]) + i * 4 for i in range(len(edges))])
    return solver.ClothInput(positions, rest, faces, rest[faces], np.zeros(len(rest), bool),
                             [(np.array(a), np.array(b)) for a, b in seams],
                             [solver.Fabric("f", "Cotton")], np.zeros(len(faces), int),
                             seam_angles=[0, angle])


def covered_seam():
    return panels([((-80, 40), (-40, 40)), ((0, 0), (40, 0)), ((40, 1.2), (-28, 12))],
                  [40, 40, 68], [([1, 3], [4, 6]), ([5, 7], [8, 10])], -2.9)


def folded_band(angle, split=False, scale=1):
    """A raised edge has to pass a return flap on its way to the stand. Sizes in mm."""
    length, flap, spacing, height = (80, 50, 20, 30) if split else (30, 45, 30, 20)
    garment = new_garment("Folded band")
    garment.particle_distance = spacing / 1000
    for i, (name, width) in enumerate([("Edge", 20), ("Stand", 20), ("Flap", flap)]):
        editing.add_rectangle(garment, name, (i * .1, 0), (i * .1 + width / 1000, length / 1000))
    edge, stand, cover = garment.pieces

    def join(a, b, start=0., end=1.):
        return sewing.add_seam(garment, [Span(a.outline[1].id, start, end)],
                               [Span(b.outline[3].id, 1 - start, 1 - end)])

    if not split:
        join(edge, stand)
    sewing.set_fold(garment, [join(stand, cover).id], angle=2.9)
    if split:
        for start, end in [(0, .25), (.25, .75), (.75, 1)]:
            join(edge, stand, start, end)
    garment = document.loads(document.dumps(garment))
    mesh = meshing.build(garment, cdt)
    points = np.zeros((len(mesh.rest), 3))
    for i in range(3):
        own = mesh.vertex_piece == i
        xy = mesh.rest[own] * 1000
        x, y = (xy - xy.min(0)).T
        points[own, 0] = (x - 40, x, 20 - x)[i]
        points[own, 1] = y
        points[own, 2] = 20 + (height, 0, .6 + 5.4 * x / x.max())[i]
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    placed = (points / 1000) @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    if scale != 1:
        # Keep the same triangles and fabric when enlarging the band.
        editing.scale_garment(garment, scale)
        mesh.rest[:] *= scale
    return solver.cloth_input(garment, mesh, placed.astype(np.float32).astype(float) * scale)[0]


def settle(data, gravity=0.0, steps=7200):
    sim = solver.backend().start(data, gravity=gravity)
    try:
        for _ in range(steps):
            sim.step(STEP)
        return sim.positions(), sim.sewn(), sim.motion()
    finally:
        sim.close()


def observe(mesh, data, gravity=-9.81, steps=14400):
    """Measure every step, including the largest principal stretch and final second's motion."""
    metric = data.metric[:, 1:] - data.metric[:, :1]
    inverse = np.linalg.inv(metric.transpose(0, 2, 1))
    sim = solver.backend().start(data, gravity=gravity)
    stretch = motion = seconds = 0.0
    try:
        for step in range(steps):
            began = time.perf_counter()
            sim.step(STEP)
            seconds += time.perf_counter() - began
            end = sim.positions()
            corners = end[mesh.triangles]
            gradient = (corners[:, 1:] - corners[:, :1]).transpose(0, 2, 1) @ inverse
            stretch = max(stretch, np.linalg.svd(gradient, compute_uv=False).max())
            if step >= steps - 120:
                motion = max(motion, sim.motion())
        return end, sim.sewn(), stretch, motion, seconds / steps * 1000
    finally:
        sim.close()


class FoldInputTest(unittest.TestCase):
    def test_angle_measurement_wraps_at_half_turn(self):
        with mock.patch(__name__ + ".fold_angles", return_value=np.array([179.0, -179.0])):
            self.assertAlmostEqual(abs(angle_at_fold(None, None, None)), 180)

    def test_fold_samples_and_signs(self):
        for direction, sign in (("mountain", 1), ("valley", -1)):
            for kind in ("line", "seam"):
                with self.subTest(kind=kind, direction=direction):
                    _, mesh, data = strip(kind, direction=direction)
                    if kind == "line":
                        self.assertEqual(len(data.folds), 6)
                        self.assertEqual(set(data.folds.values()), {sign * math.pi / 2})
                        for a, b in data.folds:
                            np.testing.assert_allclose(mesh.rest[[a, b], 0], 0.04, atol=1e-8)
                    else:
                        self.assertEqual(data.seam_angles, [sign * math.pi / 2])

    def test_each_seam_chain_gets_its_fold(self):
        garment = new_garment("Divided seam")
        front = add_rectangle(garment, "Front", 0.04, 0.06)
        low, high = [add_rectangle(garment, name, 0.04, 0.03) for name in ("Low", "High")]
        garment.seams.append(Seam(garment.new_id("seam"), [Span(front.outline[1].id)],
                                  [Span(low.outline[3].id), Span(high.outline[3].id)],
                                  fold=Fold(math.pi / 2, "valley")))
        mesh = meshing.build(garment, cdt)
        data, _ = solver.cloth_input(garment, mesh, np.zeros((len(mesh.rest), 3)))
        self.assertEqual(data.seam_angles, [-math.pi / 2, -math.pi / 2])
        garment.seams[0].enabled = False
        mesh = meshing.build(garment, cdt)
        data, _ = solver.cloth_input(garment, mesh, np.zeros((len(mesh.rest), 3)))
        self.assertEqual(data.seam_angles, [])


@unittest.skipIf(sansar_clothfit.library_missing(), "solver library not built; run scripts/build_native.sh")
class FoldSimulationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # These coupons have only a few dozen points; thread dispatch dominates.
        library = sansar_clothfit._load()
        create = library.dbs_create
        worker = mock.patch.object(library, "dbs_create", side_effect=lambda _: create(1))
        worker.start()
        cls.addClassCleanup(worker.stop)

    def sew_band(self, data, bodies=(), floor=None, check_at=None):
        self.assertEqual(checks.check_cloth_crossings(data.positions, data.triangles).count, 0)
        sim = solver.backend().start(data, bodies, -9.81, floor)
        try:
            self.assertFalse(sim.sewn())
            for _ in range(check_at or 600):
                sim.step(STEP)
                if check_at is None and sim.sewn():
                    break
            self.assertTrue(sim.sewn())
            end = sim.positions()
            self.assertEqual(checks.check_cloth_crossings(end, data.triangles).count, 0)
            for body in bodies:
                self.assertEqual(checks.check_surface_crossings(end, data.triangles,
                                                               body.positions, body.triangles).count, 0)
            if floor is not None:
                self.assertGreaterEqual(end[:, 2].min(), floor)
            return end
        finally:
            sim.close()

    def band_box(self, scale=1):
        points = np.array([(x, y, z) for z in (-.1, 0) for y in (-.125, .125) for x in (-.125, .125)], np.float32)
        faces = np.array([[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [4, 1, 5],
                          [1, 3, 5], [5, 3, 7], [2, 6, 3], [6, 7, 3], [0, 4, 2], [2, 4, 6]])
        return solver.Body(points.astype(float) * scale, faces)

    def test_folded_band_sews_as_it_lands_on_a_box(self):
        box = self.band_box()
        for angle in (30, 180):
            with self.subTest(angle=angle):
                data = folded_band(angle)
                data._pattern_unit = 1.  # Keep the original unscaled comparison.
                self.sew_band(data, [box])

    def test_flap_clears_the_incoming_edge_on_small_and_large_bands(self):
        for angle, scale in ((30, 1), (210, 1), (270, 1), (30, 20)):
            with self.subTest(angle=angle, scale=scale):
                data = folded_band(angle, scale=scale)
                self.assertEqual(data.working_unit() < 1, scale == 1)
                end = self.sew_band(data, [self.band_box(scale)], check_at=210)
                # A flap released upright can double back after the join.
                tip = data.rest[:, 0] == data.rest[:, 0].max()
                hinge = data.seams[1][1]
                reach = np.linalg.norm(end[tip].mean(0) - end[hinge].mean(0))
                self.assertGreater(reach, .030 * scale)

    def land_band(self, data, flipped_clearance=None, scale=1):
        box = self.band_box(scale)
        if flipped_clearance is not None:
            data.positions *= (-1, 1, -1)
            data.positions[:, 2] += flipped_clearance - data.positions[:, 2].min()
            data.positions = data.positions.astype(np.float32).astype(float)
        start = data.positions.copy()
        self.assertIsNone(start_clearance.prepare([("Band", data, False)], [box], data))
        np.testing.assert_array_equal(data.positions, start)
        # Simulate puts the weight on after sewing and finishes with a hanging pass.
        runner = Runner(solver.backend(), data, [box], gravity=-9.81, stop_when_settled=True)
        try:
            while runner.state in ("starting", "running") and runner.steps < 10000:
                time.sleep(.005)
            self.assertEqual(runner.state, "settled", runner.error)
            end = runner.take_positions()
        finally:
            runner.stop()
        for a, b in data.seams:
            np.testing.assert_array_equal(end[a], end[b])
        self.assertEqual(checks.check_cloth_crossings(end, data.triangles).count, 0)
        self.assertEqual(checks.check_surface_crossings(end, data.triangles, box.positions, box.triangles).count, 0)
        # The flap must still reach over the stand onto the incoming panel.
        hinge = end[data.seams[1][1]]
        seam = end[data.seams[0][1]]
        tip = end[data.rest[:, 0] == data.rest[:, 0].max()]
        stand = (seam - hinge).mean(0)
        self.assertGreater(np.dot((tip - hinge).mean(0), stand) / np.linalg.norm(stand), .030 * scale)
        # The midpoint can pass even when one corner turns back over the seam.
        for h, s, t in zip(hinge, seam, tip, strict=True):
            self.assertGreater(np.dot(t - s, s - h), 0)

    def test_band_facing_the_box_welds_with_little_room_to_open(self):
        self.land_band(folded_band(120), flipped_clearance=.0016)

    def test_flap_against_the_box_does_not_fold_in_half(self):
        self.land_band(folded_band(30), flipped_clearance=.002)

    def test_band_keeps_its_reach_when_simulate_adds_gravity(self):
        for angle, scale in ((30, 1), (60, 1), (210, 1), (270, 1), (30, 20),
                             (90, 1.25), (210, .5), (120, 1.5), (30, .5)):
            with self.subTest(angle=angle, scale=scale):
                self.land_band(folded_band(angle, scale=scale), scale=scale)

    def test_band_sews_with_incoming_panel_closer_to_stand(self):
        data = folded_band(60)
        edge = data.positions[:4]
        width = edge[1] - edge[0]
        edge += .005 * width / np.linalg.norm(width)
        data.positions = data.positions.astype(np.float32).astype(float)
        self.land_band(data)

    def test_band_covers_a_lower_incoming_panel(self):
        data = folded_band(30)
        data.positions[:4, 2] -= .005
        data.positions = data.positions.astype(np.float32).astype(float)
        self.land_band(data)

    def test_small_placement_changes_keep_the_band_sewn_and_extended(self):
        # Some starts stopped just short of welding. Others buckled on landing.
        for angle, seed in ((30, 3), (30, 16), (60, 2), (60, 20)):
            with self.subTest(angle=angle, seed=seed):
                data = folded_band(angle)
                noise = np.random.default_rng(seed).uniform(-1e-7, 1e-7, data.positions.shape)
                data.positions = (data.positions + noise).astype(np.float32).astype(float)
                self.land_band(data)

    def test_folded_band_sews_across_two_splits_in_a_straight_edge(self):
        data = folded_band(90, split=True)
        for first, middle, last in zip(*data.seams[1:]):
            self.assertEqual(len(middle), 3)
            self.assertEqual((first[-1], last[0]), (middle[0], middle[-1]))
        self.sew_band(data, floor=0.)

    def test_right_angle_and_direction(self):
        for kind in ("line", "seam"):
            for direction, sign in (("mountain", 1), ("valley", -1)):
                with self.subTest(kind=kind, direction=direction):
                    _, mesh, data = strip(kind, direction=direction)
                    end, sewn, motion = settle(data)
                    angle = angle_at_fold(mesh, end, kind)
                    print(f"{kind} {direction}: {angle:.8f} degrees, motion {motion * 1000:.4f} mm ", end="")
                    self.assertAlmostEqual(angle, sign * 90, delta=1)
                    self.assertTrue(sewn)
                    self.assertLess(motion, 1e-5)
                    free = ~data.locked
                    self.assertLess(sign * end[free, 2].mean(), -0.01)

    def test_reversed_spans_keep_direction(self):
        for kind in ("line", "seam"):
            with self.subTest(kind=kind):
                _, mesh, data = strip(kind, reverse=True, gap=0.025 if kind == "seam" else 0)
                data.triangles = data.triangles[::-1]
                data.metric = data.metric[::-1]
                end, sewn, _ = settle(data)
                angle = angle_at_fold(mesh, end, kind)
                print(f"reversed {kind}: {angle:.2f} degrees ", end="")
                self.assertAlmostEqual(angle, 90, delta=1)
                self.assertTrue(sewn)

    def test_stitch_through_flat_flap_keeps_signed_fold_in_both_orders(self):
        # The flap starts coplanar with the frozen support. A second stitch
        # passes through it. The order of the hinge ends gives no lift direction.
        for angle in (2.9, -math.radians(135)):
            for reverse in (False, True):
                with self.subTest(angle=angle, reverse=reverse):
                    fold = ([11, 9], [14, 12]) if reverse else ([9, 11], [12, 14])
                    data = panels([((-20, 20), (0, 20)), ((60, -20), (80, -20)),
                                   ((-25, 0), (0, 0)), ((2, 0), (42, 0))],
                                  [20, 20, 25, 40], [([1, 3], [4, 6]), fold], angle)
                    data.locked[8:12] = True
                    end, sewn, _ = settle(data, steps=600)
                    self.assertTrue(sewn)
                    a, b, c = end[12:15]
                    front = np.cross(b - a, c - a)
                    self.assertAlmostEqual(math.atan2(front[0], front[2]), angle, delta=.02)

    def test_released_fold_keeps_free_garment_in_place(self):
        self.check_free_fold(covered_seam())

    def test_retracting_band_keeps_free_garment_in_place(self):
        for scale in (3, 20):
            with self.subTest(scale=scale):
                self.check_free_fold(folded_band(60, scale=scale))

    def check_free_fold(self, data):
        a, b, c = data.metric.transpose(1, 0, 2)
        areas = np.abs(np.linalg.det(np.stack((b - a, c - a), axis=1)))

        def center(points):
            return np.average(points[data.triangles].mean(axis=1), axis=0, weights=areas)

        start = center(data.positions)
        sim = solver.backend().start(data, gravity=0)
        self.addCleanup(sim.close)
        for step in range(1, 601):
            sim.step(STEP)
            if step in (210, 361, 600):
                self.assertTrue(sim.sewn())
                self.assertLess(np.linalg.norm(center(sim.positions()) - start), .001)

    def test_fold_does_not_straighten_another_garments_curved_seam(self):
        angles = np.radians(np.linspace(-75, 75, 9))
        xy = np.array([(r * math.cos(a), r * math.sin(a)) for inner in (.055, .08)
                       for a in angles for r in (inner, inner + .025)])
        half = len(xy) // 2
        rest = xy.copy()
        rest[half:, 0] += 1
        points = np.column_stack((xy, np.zeros(len(xy))))
        points[:, 0] += .7
        points[half:, 0] += .022
        faces = np.vstack([np.array([[0, 1, 2], [1, 3, 2]]) + i
                           for start in (0, half) for i in range(start, start + half - 2, 2)])
        bands = solver.ClothInput(points, rest, faces, rest[faces], np.zeros(len(xy), bool),
                                  [(np.arange(1, half, 2), np.arange(half, len(xy), 2))],
                                  [solver.Fabric("f", "Cotton")], np.zeros(len(faces), int))
        combined, regions = outfit.combine([("Bands", bands, False), ("Flap", covered_seam(), False)])
        alone, sewn, _ = settle(bands, steps=360)
        together, both_sewn, _ = settle(combined, steps=360)
        self.assertTrue(sewn and both_sewn)
        np.testing.assert_allclose(together[regions[0]].mean(0), alone.mean(0), atol=.001)

    def test_open_seam_folds_before_it_is_joined(self):
        for direction, sign in (("mountain", 1), ("valley", -1)):
            with self.subTest(direction=direction):
                _, mesh, data = strip("seam", direction=direction, reverse=True, gap=0.1)
                end, sewn, _ = settle(data, steps=120)
                self.assertFalse(sewn)
                self.assertGreater(sign * angle_at_fold(mesh, end, "seam"), 0.25)

    def test_default_crease_strength(self):
        for kind in ("line", "seam"):
            with self.subTest(kind=kind):
                _, mesh, data = strip(kind)
                end, _, _ = settle(data, steps=1200)
                self.assertGreater(angle_at_fold(mesh, end, kind), 45)

    def test_zero_is_flat_and_unchanged(self):
        for kind in ("line", "seam"):
            with self.subTest(kind=kind):
                _, mesh, data = strip(kind, angle=0, direction="valley")
                flat, _, _ = settle(data, steps=30)
                np.testing.assert_allclose(flat, data.positions, atol=1e-9)
                self.assertEqual(data.folds, {})
                _, _, folded = strip(kind)
                data.folds = dict.fromkeys(folded.folds, 0.0)
                explicit, _, _ = settle(data, steps=30)
                np.testing.assert_array_equal(flat, explicit)
                data.folds = {}
                data.seam_angles = []
                unchanged, _, _ = settle(data, steps=30)
                np.testing.assert_array_equal(flat, unchanged)
                data.locked[:] = False
                falling, _, _ = settle(data, gravity=-9.81, steps=30)
                data.seam_angles = [0.0] * len(data.seams)
                same, _, _ = settle(data, gravity=-9.81, steps=30)
                np.testing.assert_array_equal(falling, same)

    def test_zero_keeps_an_unpressed_bend(self):
        for kind in ("line", "seam"):
            with self.subTest(kind=kind):
                _, mesh, data = strip(kind)
                data.positions[~data.locked, 2] = -(data.positions[~data.locked, 0] - 0.04)
                data.positions[~data.locked, 0] = 0.04
                data.folds = dict.fromkeys(data.folds, 0.0)
                data.seam_angles = [0.0] * len(data.seams)
                end, _, _ = settle(data, steps=120)
                # A zero rest angle must still use the soft cloth, not a pressed crease.
                self.assertGreater(angle_at_fold(mesh, end, kind), 70)
                data.folds, data.seam_angles = {}, []
                omitted, _, _ = settle(data, steps=120)
                np.testing.assert_array_equal(end, omitted)

    def test_curved_line_and_dart(self):
        garment, mesh, data = strip("line")
        edge = garment.pieces[0].lines[0].edges[0]
        edge.start_handle, edge.end_handle = (0.01, 0.02), (0.01, -0.02)
        mesh = meshing.build(garment, cdt)
        data, _ = solver.cloth_input(garment, mesh, np.column_stack([mesh.rest, np.zeros(len(mesh.rest))]))
        end, _, _ = settle(data, steps=240)
        self.assertTrue(np.isfinite(end).all())
        self.assertGreater(np.abs(end[:, 2]).max(), 0.001)
        garment = pattern("dart20", 0.02)
        piece = garment.pieces[0]
        garment.seams.append(Seam(garment.new_id("seam"), [Span(piece.outline[1].id)],
                                  [Span(piece.outline[2].id, 1.0, 0.0)], fold=Fold(math.pi / 2)))
        mesh = meshing.build(garment, cdt)
        data, _ = solver.cloth_input(garment, mesh, np.column_stack([mesh.rest, np.zeros(len(mesh.rest))]))
        end, sewn, _ = settle(data, steps=600)
        self.assertTrue(np.isfinite(end).all())
        self.assertGreater(np.abs(end[:, 2]).max(), 0.001)
        self.assertTrue(sewn)

    def test_default_fabric_against_gravity(self):
        for kind in ("line", "seam"):
            for distance in (0.02, 0.01):  # FOLDS.md has 5 mm
                with self.subTest(kind=kind, distance=distance):
                    _, mesh, data = strip(kind, direction="valley", distance=distance)
                    end, sewn, stretch, motion, ms = observe(mesh, data)
                    angle = angle_at_fold(mesh, end, kind)
                    print(f"{kind} {distance * 1000:g} mm against gravity: {angle:.2f} degrees, "
                          f"stretch {stretch:.4f}, tail motion {motion * 1000:.4f} mm, "
                          f"{ms:.3f} ms/step ", end="", flush=True)
                    self.assertTrue(np.isfinite(end).all())
                    self.assertTrue(sewn)
                    self.assertLess(np.abs(fold_angles(mesh, end, kind) + 90).max(), 15)
                    self.assertLess(stretch, 1.12)
                    self.assertLess(motion, 5e-6)

    def test_knife_pleat(self):
        for gravity in (0.0, -9.81):
            with self.subTest(gravity=gravity):
                mesh, data = knife_pleat()
                end, sewn, stretch, motion, ms = observe(mesh, data, gravity=gravity)
                angles = [angle_at_fold(mesh, end, "line", x) for x in (0.03, 0.06)]
                print(f"knife pleat, gravity {gravity:g}: {angles[0]:.2f}, {angles[1]:.2f} degrees, "
                      f"stretch {stretch:.4f}, tail motion {motion * 1000:.4f} mm, "
                      f"{ms:.3f} ms/step ", end="", flush=True)
                self.assertTrue(np.isfinite(end).all())
                self.assertTrue(sewn)
                self.assertGreater(abs(angles[0]), 90)
                if gravity == 0:
                    self.assertGreater(abs(angles[1]), 90)
                self.assertLess(stretch, 1.12)

    def test_bad_fold_input_is_explained(self):
        for kind in ("line", "seam"):
            with self.subTest(kind=kind):
                _, _, data = strip(kind, angle=4)
                with self.assertRaisesRegex(solver.SolverError, "fold angle"):
                    solver.backend().start(data)
        _, _, data = strip("line")
        data.folds = {(0, len(data.positions)): math.pi / 2}
        with self.assertRaisesRegex(solver.SolverError, "fold line"):
            solver.backend().start(data)
        _, _, data = strip("line", angle=float("nan"))
        with self.assertRaisesRegex(ValueError, "cloth values must be finite"):
            solver.backend().start(data)
