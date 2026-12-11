# SPDX-License-Identifier: Apache-2.0
import copy
import json
import math
import unittest

from designblender.core import document as doc
from samples import pair_up, two_panels


def full_garment():
    """A garment that uses every type in the schema."""
    g = two_panels()
    front, back = g.pieces
    pair_up(g)
    g.pairs[0].shape = False
    g.pairs[0].match = {}
    front.outline[2].start_handle = (-0.1, -0.05)
    front.outline[2].end_handle = (0.1, -0.05)
    ids = [g.new_id("point") for _ in range(3)]
    front.points.update(zip(ids, [(0.1, 0.1), (0.2, 0.1), (0.15, 0.2)]))
    front.lines.append(doc.InternalLine(
        g.new_id("line"),
        [doc.Edge(g.new_id("edge"), ids[i], ids[(i + 1) % 3]) for i in range(3)],
        closed=True, hole=True, fold=doc.Fold(1.0, "valley")))
    front.notches.append(doc.Notch(g.new_id("notch"), front.outline[0].id, 0.25))
    g.guides.append(doc.Guide(g.new_id("guide"), "Torso", (0, 0, 1.0), (1, 0, 0, 0), 0.5, 0.2, 0.15))
    front.placement = doc.Placement(guide=g.guides[0].id, around=1.5, height=0.1)
    back.placement = doc.Placement()
    back.fabric = g.default_fabric
    back.particle_distance = 0.005
    back.state = "frozen"
    g.seams[0].b = [doc.Span(back.outline[1].id, 1.0, 0.5), doc.Span(back.outline[0].id, 0.5, 0.0)]
    g.seams[0].fold.angle = math.pi
    g.attachments.append(doc.Attachment(g.new_id("attachment"), "waist",
                                        [doc.Span(front.outline[2].id, 0.1, 0.9)], stiffness=1234.5))
    return g


class JsonTest(unittest.TestCase):
    def test_round_trip_is_exact_and_deterministic(self):
        g = full_garment()
        text = doc.dumps(g)
        loaded = doc.loads(text)
        self.assertEqual(loaded, g)
        self.assertEqual(doc.dumps(loaded), text)
        self.assertIsInstance(loaded.pieces[0].points["point-2"], tuple)

    def test_point_order_does_not_change_the_text(self):
        g = two_panels()
        other = copy.deepcopy(g)
        other.pieces[0].points = dict(reversed(g.pieces[0].points.items()))
        self.assertEqual(doc.dumps(g), doc.dumps(other))

    def test_equal_numbers_give_equal_text(self):
        g, other = two_panels(), two_panels()
        g.pieces[0].grain = 0
        other.pieces[0].grain = -0.0
        self.assertEqual(doc.dumps(g), doc.dumps(other))

    def test_wrong_types_are_not_saved(self):
        g = two_panels()
        g.pieces[0].state = "asleep"
        with self.assertRaisesRegex(doc.DocumentError, "must be one of"):
            doc.dumps(g)

    def test_rejects_bad_text(self):
        good = json.loads(doc.dumps(full_garment()))

        def changed(change):
            data = copy.deepcopy(good)
            change(data)
            return json.dumps(data)

        piece = lambda d: d["garment"]["pieces"][0]
        cases = {
            "not valid JSON": "{",
            "not a DesignBlender": "[]",
            f"version {doc.SCHEMA_VERSION + 1} is not supported": changed(lambda d: d.update(schema_version=doc.SCHEMA_VERSION + 1)),
            "unknown fields: extra": changed(lambda d: piece(d).update(extra=1)),
            "unknown fields: name": changed(lambda d: piece(d).pop("name")),
            "must be one of": changed(lambda d: piece(d).update(state="asleep")),
            "grain has the wrong type": changed(lambda d: piece(d).update(grain=True)),
            "position has the wrong type": changed(lambda d: piece(d)["layout"].update(position=[1])),
            "garment must be an object": changed(lambda d: d.update(garment=None)),
        }
        for message, text in cases.items():
            with self.subTest(message), self.assertRaisesRegex(doc.DocumentError, message):
                doc.loads(text)


class ValidateTest(unittest.TestCase):
    def test_samples_are_valid(self):
        doc.validate(doc.new_garment("Empty"))
        doc.validate(full_garment())
        g = two_panels()
        pair_up(g)
        doc.validate(g)

    def test_reports_each_problem(self):
        def duplicate_id(g):
            g.pieces[1].id = g.pieces[0].id

        def open_outline(g):
            g.pieces[0].outline[0].end = g.pieces[0].outline[0].start

        def lone_point(g):
            g.pieces[0].points[g.new_id("point")] = (0.0, 0.0)

        cases = {
            "used by both": duplicate_id,
            "outline is not connected": open_outline,
            "is not used by any edge": lone_point,
            "malformed ID": lambda g: setattr(g.pieces[0], "id", "Front"),
            "not below next_id": lambda g: setattr(g, "next_id", 3),
            "both handles or neither": lambda g: setattr(g.pieces[0].outline[0], "start_handle", (1.0, 0.0)),
            "which is not a point of": lambda g: setattr(g.pieces[0].outline[0], "end", "point-999"),
            "too few edges": lambda g: g.pieces[0].lines[0].edges.__delitem__(slice(1, None)),
            "hole but is not closed": lambda g: setattr(g.pieces[0].lines[0], "closed", False),
            "position must be from 0 to 1": lambda g: setattr(g.pieces[0].notches[0], "position", 1.1),
            "missing edge": lambda g: setattr(g.seams[0].a[0], "edge", "edge-999"),
            "side b is empty": lambda g: g.seams[0].b.clear(),
            "has no length": lambda g: setattr(g.seams[0].a[0], "end", 0.0),
            "must stay within": lambda g: setattr(g.seams[0].a[0], "end", 2.0),
            "missing fabric": lambda g: setattr(g.pieces[0], "fabric", "fabric-999"),
            "default fabric": lambda g: setattr(g, "default_fabric", ""),
            "missing guide": lambda g: g.guides.clear(),
            "unit quaternion": lambda g: setattr(g.pieces[0].placement, "rotation", (0.0, 0.0, 0.0, 0.0)),
            "fold angle": lambda g: setattr(g.seams[0].fold, "angle", 4.0),
            "missing piece": lambda g: setattr(g.pairs[0], "b", "piece-999"),
            "with itself": lambda g: setattr(g.pairs[0], "b", g.pairs[0].a),
            "does not match every part": lambda g: setattr(g.pairs[0], "shape", True),
            "density must be positive": lambda g: setattr(g.fabrics[0], "density", 0.0),
            "not a finite number": lambda g: setattr(g.pieces[0], "grain", math.nan),
        }
        for message, spoil in cases.items():
            g = full_garment()
            spoil(g)
            with self.subTest(message), self.assertRaisesRegex(doc.DocumentError, message):
                doc.validate(g)

    def test_figure_eight_outline_is_rejected(self):
        g = two_panels()
        piece = g.pieces[0]
        a, b, c, d = piece.points
        extra = [g.new_id("edge") for _ in range(2)]
        piece.outline = [doc.Edge(piece.outline[0].id, a, b), doc.Edge(piece.outline[1].id, b, c),
                         doc.Edge(piece.outline[2].id, c, a), doc.Edge(piece.outline[3].id, a, d),
                         doc.Edge(extra[0], d, a)]
        with self.assertRaisesRegex(doc.DocumentError, "visits a point twice"):
            doc.validate(g)


class PairMatchTest(unittest.TestCase):
    """Pairs with two notches and two internal lines on each side."""

    def setUp(self):
        self.g = g = two_panels()
        for piece in g.pieces:
            for side in (0, 1):
                ids = [g.new_id("point") for _ in range(2)]
                piece.points.update(zip(ids, [(0.1, 0.1 + side / 10), (0.2, 0.1 + side / 10)]))
                piece.lines.append(doc.InternalLine(
                    g.new_id("line"), [doc.Edge(g.new_id("edge"), *ids)]))
                piece.notches.append(doc.Notch(g.new_id("notch"), piece.outline[side].id, 0.5))
        self.a, self.b = g.pieces
        self.match = pair_up(g).match

    def assertProblem(self, message):
        with self.assertRaisesRegex(doc.DocumentError, message):
            doc.validate(self.g)

    def test_correct_match(self):
        doc.validate(self.g)

    def test_kinds_must_agree(self):
        point, edge = next(iter(self.a.points)), self.a.outline[0].id
        self.match[point], self.match[edge] = self.match[edge], self.match[point]
        self.assertProblem("of the same kind")

    def test_incomplete_and_duplicate(self):
        first, second = [e.id for e in self.a.outline[:2]]
        self.match[first] = self.match[second]
        self.assertProblem("of the same kind")
        del self.match[first]
        self.assertProblem("of the same kind")

    def test_rotated_edges(self):
        for i, edge in enumerate(self.a.outline):
            self.match[edge.id] = self.b.outline[(i + 1) % 4].id
        self.assertProblem("end points do not match")

    def test_swapped_notches_and_lines(self):
        for parts in (self.a.notches, self.a.lines):
            x, y = parts[0].id, parts[1].id
            self.match[x], self.match[y] = self.match[y], self.match[x]
            self.assertProblem("their edges do not match")
            self.match[x], self.match[y] = self.match[y], self.match[x]


class LookupTest(unittest.TestCase):
    def test_ids_are_never_reused(self):
        g = two_panels()
        last = g.seams.pop().id
        self.assertNotEqual(g.new_id("seam"), last)

    def test_edge_owners_include_internal_lines(self):
        g = full_garment()
        edge = g.pieces[0].lines[0].edges[0]
        self.assertEqual(g.edge_owners()[edge.id], (g.pieces[0], edge))


if __name__ == "__main__":
    unittest.main()
