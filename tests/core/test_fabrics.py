# SPDX-License-Identifier: Apache-2.0
import copy
import json
import math
import unittest

from designblender.core import document, fabric_presets, fabrics
from designblender.core.editing import EditError
from samples import add_rectangle, pair_up, two_panels


# The fabrics of the first release. Garments and the guide rely on them.
_FIRST = {
    "Cotton Poplin": (0.12, 3000, 3000, 25, 6e-6, 5e-6, 0.30, 0.0004, (0.82, 0.80, 0.76), 0.50),
    "Linen": (0.16, 4000, 3500, 25, 1.2e-5, 1e-5, 0.35, 0.0005, (0.64, 0.56, 0.42), 0.60),
    "Silk Satin": (0.09, 2500, 2000, 12, 3e-6, 2e-6, 0.20, 0.0003, (0.76, 0.66, 0.58), 0.00),
    "Chiffon": (0.04, 1500, 1500, 6, 1e-6, 1e-6, 0.25, 0.0003, (0.70, 0.65, 0.78), 0.05),
    "Wool Suiting": (0.26, 3000, 2500, 30, 1.2e-5, 9e-6, 0.35, 0.0006, (0.10, 0.11, 0.13), 0.10),
    "Denim": (0.40, 6000, 4500, 80, 4.5e-5, 3e-5, 0.40, 0.0010, (0.06, 0.11, 0.26), 0.95),
    "Jersey Knit": (0.18, 400, 250, 60, 3e-6, 2.5e-6, 0.35, 0.0006, (0.28, 0.36, 0.42), 0.00),
    "Leather": (0.70, 8000, 8000, 2000, 1.5e-4, 1.5e-4, 0.50, 0.0012, (0.18, 0.08, 0.04), 0.45),
}
_FIELDS = ("density", "stretch_warp", "stretch_weft", "shear", "bend_warp", "bend_weft",
           "friction", "thickness", "color", "buckling")


class PresetsTest(unittest.TestCase):
    def test_all_presets_produce_valid_fabrics(self):
        g = document.new_garment("Presets")
        for name in fabrics.PRESETS:
            fab = fabrics.add_fabric(g, name)
            self.assertEqual(fab.name, name)
            self.assertEqual(len(fab.color), 3)
            self.assertTrue(all(0.0 <= c <= 1.0 for c in fab.color))
        document.validate(g)
        self.assertEqual(document.loads(document.dumps(g)), g)

    def test_older_drapes_keep_the_original_mean_without_buckling(self):
        g = document.new_garment("Old denim")
        f = fabrics.add_fabric(g, "Denim")
        data = json.loads(document.dumps(g))
        self.assertEqual(data["schema_version"], 23)
        for row in data["garment"]["fabrics"]:
            del row["buckling"], row["legacy_bend"]
        with self.assertRaisesRegex(document.DocumentError, "buckling"):
            document.loads(json.dumps(data))
        for version in (1, 21, 22):
            data["schema_version"] = version
            opened = document.loads(json.dumps(data))
            old = opened.fabrics[1]
            mean = (f.bend_warp + f.bend_weft) / 2
            self.assertEqual((old.bend_warp, old.bend_weft, old.buckling), (mean, mean, 0))
            self.assertEqual(document.loads(document.dumps(opened)), opened)
        data["garment"]["fabrics"][1]["bend_weft"] = -1e-6
        with self.assertRaisesRegex(document.DocumentError, "bend_weft"):
            document.loads(json.dumps(data))

    def test_old_interfacing_keeps_the_order_of_operations_after_resaving(self):
        g = two_panels()
        fabrics.apply_preset(g, g.default_fabric, "Cotton Poplin")
        g.pieces[0].interfacing = document.Interfacing(bending=10)
        data = json.loads(document.dumps(g))
        data["schema_version"] = 22
        row = data["garment"]["fabrics"][0]
        del row["buckling"], row["legacy_bend"]
        opened = document.loads(document.dumps(document.loads(json.dumps(data))))
        f = opened.fabrics[0]
        mean = (6e-6 * 10 + 5e-6 * 10) / 2
        self.assertEqual(f.scaled_bend(10), (mean, mean))
        fabrics.set_fabric(opened, f.id, bend_weft=3e-6)
        self.assertEqual(f.scaled_bend(10), (f.bend_warp * 10, 3e-6 * 10))
        self.assertIsNone(f.legacy_bend)

    def test_first_fabrics_keep_their_values(self):
        for name, values in _FIRST.items():
            self.assertEqual(fabrics.PRESETS[name], dict(zip(_FIELDS, values)), name)

    def test_every_preset_is_in_one_group_and_has_a_shine(self):
        grouped = [name for names in fabric_presets.GROUPS.values() for name in names]
        self.assertEqual(grouped, list(fabrics.PRESETS))
        self.assertEqual(len(grouped), 30)
        self.assertEqual(set(fabric_presets.ROUGHNESS), set(grouped))
        self.assertTrue(all(0 < r <= 1 for r in fabric_presets.ROUGHNESS.values()))
        self.assertLessEqual(set(fabric_presets.METALLIC), set(grouped))
        self.assertTrue(all(0 < m <= 1 for m in fabric_presets.METALLIC.values()))


class FabricOperationsTest(unittest.TestCase):
    def test_saved_values_are_checked_before_the_garment_changes(self):
        g = document.new_garment("Saved fabric")
        for values in ({"density": -1}, {"friction": math.nan}, {"color": (2, 0, 0)}):
            before = copy.deepcopy(g)
            with self.subTest(values), self.assertRaises(EditError):
                fabrics.add_saved_fabric(g, "Mine", values)
            self.assertEqual(g, before)
        fabric = fabrics.add_saved_fabric(g, "Mine", fabrics.PRESETS["Suede"])
        self.assertEqual(fabric.density, .38)
        self.assertEqual(fabric.color, fabrics.PRESETS["Suede"]["color"])
        self.assertEqual(fabrics.add_saved_fabric(g, "Mine", {}).name, "Mine 2")
        document.validate(g)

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
            {"buckling": -.01},
            {"buckling": 1.01},
            {"buckling": True},
            {"buckling": None},
            {"buckling": math.nan},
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
