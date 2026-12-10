# SPDX-License-Identifier: Apache-2.0
import copy
import math
import unittest

from designblender.core import document, editing, fabrics
from designblender.core.editing import EditError
from samples import add_rectangle, pair_up, two_panels


class PresetsTest(unittest.TestCase):
    def test_all_presets_produce_valid_fabrics(self):
        expected = {
            "Cotton Poplin", "Linen", "Silk Satin", "Chiffon",
            "Wool Suiting", "Denim", "Jersey Knit", "Leather",
        }
        self.assertEqual(set(fabrics.PRESETS), expected)
        g = document.new_garment("Presets")
        for name in fabrics.PRESETS:
            fab = fabrics.add_fabric(g, name)
            self.assertEqual(fab.name, name)
            self.assertEqual(len(fab.color), 3)
            self.assertTrue(all(0.0 <= c <= 1.0 for c in fab.color))
        document.validate(g)
        self.assertEqual(document.loads(document.dumps(g)), g)


class FabricOperationsTest(unittest.TestCase):
    def test_add_duplicate_and_unused_names(self):
        g = document.new_garment("Names")
        first = fabrics.add_fabric(g, "Denim")
        second = fabrics.add_fabric(g, "Denim")
        third = fabrics.duplicate_fabric(g, first.id)
        self.assertEqual([first.name, second.name, third.name], ["Denim", "Denim 2", "Denim 3"])
        self.assertEqual(third.density, first.density)
        self.assertNotEqual(third.id, first.id)
        document.validate(g)

    def test_apply_preset_keeps_id_and_name(self):
        g = document.new_garment("Apply")
        fab = g.fabrics[0]
        fab.name = "Main Shell"
        fabrics.apply_preset(g, fab.id, "Leather")
        self.assertEqual(fab.name, "Main Shell")
        self.assertEqual(fab.density, fabrics.PRESETS["Leather"]["density"])
        self.assertEqual(fab.shear, fabrics.PRESETS["Leather"]["shear"])
        self.assertEqual(fab.color, fabrics.PRESETS["Leather"]["color"])
        document.validate(g)

    def test_delete_fabric_reassigns_pieces_and_refuses_default(self):
        g = two_panels()
        silk = fabrics.add_fabric(g, "Silk Satin")
        fabrics.set_piece(g, [g.pieces[0].id], fabric=silk.id)
        self.assertEqual(g.pieces[0].fabric, silk.id)

        before = copy.deepcopy(g)
        with self.assertRaisesRegex(EditError, "default"):
            fabrics.delete_fabric(g, g.default_fabric)
        self.assertEqual(g, before)

        fabrics.delete_fabric(g, silk.id)
        self.assertIsNone(g.pieces[0].fabric)
        self.assertNotIn(silk.id, {f.id for f in g.fabrics})
        document.validate(g)

    def test_set_default_fabric(self):
        g = two_panels()
        linen = fabrics.add_fabric(g, "Linen")
        fabrics.set_default_fabric(g, linen.id)
        self.assertEqual(g.default_fabric, linen.id)
        # Now the original default can be deleted.
        fabrics.delete_fabric(g, g.fabrics[0].id)
        self.assertEqual([f.id for f in g.fabrics], [linen.id])
        document.validate(g)

    def test_set_fabric_and_limits(self):
        g = document.new_garment("Limits")
        fid = g.default_fabric
        fabrics.set_fabric(
            g, fid,
            name="Canvas", density=0.35, stretch_warp=5000, stretch_weft=4200,
            shear=70, bend_warp=0.0, bend_weft=2e-5, friction=0.0, thickness=0.0008,
            color=(0.5, 0.4, 0.3),
        )
        fab = g.fabrics[0]
        self.assertEqual(fab.name, "Canvas")
        self.assertEqual(fab.bend_warp, 0.0)
        self.assertEqual(fab.friction, 0.0)
        document.validate(g)

        bad_calls = [
            {"name": "   "},
            {"density": 0.0},
            {"density": -0.1},
            {"density": math.nan},
            {"stretch_warp": 0.0},
            {"stretch_weft": -10.0},
            {"shear": math.inf},
            {"thickness": 0.0},
            {"bend_warp": -1e-6},
            {"bend_weft": math.nan},
            {"friction": -0.1},
            {"color": (-0.1, 0.5, 0.5)},
            {"color": (0.5, 1.1, 0.5)},
            {"color": (0.5, math.nan, 0.5)},
            {"color": (0.5, 0.5)},
        ]
        for kwargs in bad_calls:
            before = copy.deepcopy(g)
            with self.subTest(kwargs=kwargs), self.assertRaises(EditError):
                fabrics.set_fabric(g, fid, **kwargs)
            self.assertEqual(g, before)

        before = copy.deepcopy(g)
        with self.assertRaises(EditError):
            fabrics.add_fabric(g, "No Such Cloth")
        with self.assertRaises(EditError):
            fabrics.apply_preset(g, fid, "No Such Cloth")
        with self.assertRaises(EditError):
            fabrics.set_fabric(g, "fabric-999", density=0.2)
        self.assertEqual(g, before)


class PieceOperationsTest(unittest.TestCase):
    def test_set_piece_properties_and_linked_partner(self):
        g = two_panels()
        pair_up(g)
        a, b = g.pieces
        denim = fabrics.add_fabric(g, "Denim")

        fabrics.set_piece(
            g, [a.id],
            name="Left Front",
            fabric=denim.id,
            grain=math.radians(30.0),
            particle_distance=0.015,
            state="frozen",
        )
        self.assertEqual(a.name, "Left Front")
        self.assertEqual(b.name, "Back")  # name stays per piece
        self.assertEqual(a.fabric, denim.id)
        self.assertEqual(b.fabric, denim.id)
        self.assertAlmostEqual(a.grain, math.radians(30.0))
        self.assertAlmostEqual(b.grain, math.radians(-30.0))
        self.assertEqual(a.particle_distance, 0.015)
        self.assertEqual(b.particle_distance, 0.015)
        self.assertEqual(a.state, "frozen")
        self.assertEqual(b.state, "active")  # state stays per piece

        # Passing both pieces of a pair lets the first decide grain, and sets state on both.
        fabrics.set_piece(g, [b.id, a.id], grain=math.radians(45.0), state="off", particle_distance=None)
        self.assertAlmostEqual(b.grain, math.radians(45.0))
        self.assertAlmostEqual(a.grain, math.radians(-45.0))
        self.assertEqual(a.state, "off")
        self.assertEqual(b.state, "off")
        self.assertIsNone(a.particle_distance)
        self.assertIsNone(b.particle_distance)
        document.validate(g)

    def test_unlinked_pair_does_not_mirror(self):
        g = two_panels()
        pair = pair_up(g)
        pair.shape = False
        pair.match = {}
        a, b = g.pieces
        denim = fabrics.add_fabric(g, "Denim")
        fabrics.set_piece(g, [a.id], fabric=denim.id, grain=0.5, particle_distance=0.02)
        self.assertIsNone(b.fabric)
        self.assertEqual(b.grain, 0.0)
        self.assertIsNone(b.particle_distance)

    def test_particle_distance_and_piece_limits_leave_garment_unchanged(self):
        g = two_panels()  # two 0.5 x 0.6 m rectangles -> area 0.3 m^2 each
        a, _ = g.pieces
        # 0.3 / (0.001)**2 = 300,000 > MAX_PIECE_VERTICES (200,000)
        bad_piece_calls = [
            {"name": ""},
            {"fabric": "fabric-999"},
            {"grain": math.nan},
            {"grain": math.inf},
            {"particle_distance": 0.0},
            {"particle_distance": -0.01},
            {"particle_distance": math.nan},
            {"particle_distance": 1e-5},
            {"particle_distance": 0.001},
            {"state": "asleep"},
            # Valid name combined with bad state must still leave everything unchanged.
            {"name": "Changed", "state": "bad"},
        ]
        for kwargs in bad_piece_calls:
            before = copy.deepcopy(g)
            with self.subTest(kwargs=kwargs), self.assertRaises(EditError):
                fabrics.set_piece(g, [a.id], **kwargs)
            self.assertEqual(g, before)

        for bad in (0.0, -0.01, math.nan, 1e-5, 0.001):
            before = copy.deepcopy(g)
            with self.subTest(garment_pd=bad), self.assertRaises(EditError):
                fabrics.set_garment_particle_distance(g, bad)
            self.assertEqual(g, before)

        # A piece with its own larger particle_distance allows a smaller garment default
        # when all other pieces are small enough.
        small = document.new_garment("Small")
        big = add_rectangle(small, "Big", 1.0, 1.0)
        big.particle_distance = 0.02
        add_rectangle(small, "Tiny", 0.05, 0.05)
        fabrics.set_garment_particle_distance(small, 0.001)
        self.assertEqual(small.particle_distance, 0.001)
        # Resetting Big back to garment default would exceed MAX_PIECE_VERTICES.
        before = copy.deepcopy(small)
        with self.assertRaises(EditError):
            fabrics.set_piece(small, [big.id], particle_distance=None)
        self.assertEqual(small, before)

    def test_simulated_fabric_matches_largest_non_off_area(self):
        g = two_panels()
        silk = fabrics.add_fabric(g, "Silk Satin")
        dominant, mixed = fabrics.simulated_fabric(g)
        self.assertEqual(dominant.id, g.default_fabric)
        self.assertFalse(mixed)

        # Make piece 0 twice as wide and give it silk.
        editing.scale_pieces(g, [g.pieces[0].id], (2.0, 1.0), (0.0, 0.0))
        fabrics.set_piece(g, [g.pieces[0].id], fabric=silk.id)
        dominant, mixed = fabrics.simulated_fabric(g)
        self.assertEqual(dominant.id, silk.id)
        self.assertTrue(mixed)

        # Turning off piece 1 leaves only silk active -> no longer mixed.
        fabrics.set_piece(g, [g.pieces[1].id], state="off")
        dominant, mixed = fabrics.simulated_fabric(g)
        self.assertEqual(dominant.id, silk.id)
        self.assertFalse(mixed)

    def test_simulated_fabric_excludes_holes(self):
        g = two_panels()
        silk = fabrics.add_fabric(g, "Silk Satin")
        g.pieces[0].fabric = silk.id
        # A hole leaves less silk than the other panel's default fabric.
        piece = g.pieces[0]
        ids = [g.new_id("point") for _ in range(4)]
        piece.points.update(zip(ids, [(0.1, 0.1), (0.4, 0.1), (0.4, 0.5), (0.1, 0.5)]))
        edges = [document.Edge(g.new_id("edge"), ids[i], ids[(i + 1) % 4]) for i in range(4)]
        piece.lines.append(document.InternalLine(g.new_id("line"), edges, closed=True, hole=True))
        # Put silk first in the area ranking before subtracting the hole.
        editing.scale_pieces(g, [piece.id], (1.1, 1.0), (0.0, 0.0))
        dominant, mixed = fabrics.simulated_fabric(g)
        self.assertEqual(dominant.id, g.default_fabric)
        self.assertTrue(mixed)
