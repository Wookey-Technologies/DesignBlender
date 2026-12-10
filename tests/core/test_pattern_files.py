# SPDX-License-Identifier: Apache-2.0
"""Pattern interchange fixtures shared by both text codecs."""
import math
import unittest

import numpy as np

from designblender.core import curves, document, editing, lines, pattern_dxf, pattern_svg, polylines, symmetry
from designblender.core.pattern_files import MAX_TEXT, Path, PatternError, append_pieces, samples


def marked_garment():
    g = document.new_garment("Patterns")
    p = editing.add_rectangle(g, "Bödice 衣 & <front> 😀", (0, 0), (.4, .6))
    editing.bend_edge(g, p.outline[1].id, .5, (.055, 0))
    p.grain = .37
    p.layout.rotation = .21
    p.layout.position = (.1, .2)
    # Internal paths use local coordinates; add before turning the table frame.
    path = Path(editing.rectangle_curves((-.1, -.1), (0, 0)), True, "cutout")
    from designblender.core.pattern_files import add_path
    edges = add_path(g, p, path.curves, True)
    p.lines.append(document.InternalLine(g.new_id("line"), edges, True, True))
    edges = add_path(g, p, [np.array([[-.14, .12], [-.08, .15], [0, .18], [.1, .12]])], False)
    p.lines.append(document.InternalLine(g.new_id("line"), edges, False, False, document.Fold(.6, "valley")))
    p.notches = [document.Notch(g.new_id("notch"), p.outline[1].id, .37),
                 document.Notch(g.new_id("notch"), p.lines[1].edges[0].id, .6)]
    editing.add_rectangle(g, "Back", (.8, 0), (1.2, .6))
    return g


def shape(piece, edges=None):
    return samples([editing.edge_curve(piece, e) for e in (piece.outline if edges is None else edges)], 1e-7)


def dxf(entities, blocks="", header=""):
    return "0\nSECTION\n2\nHEADER\n" + header + "0\nENDSEC\n0\nSECTION\n2\nBLOCKS\n" + blocks + "0\nENDSEC\n0\nSECTION\n2\nENTITIES\n" + entities + "0\nENDSEC\n0\nEOF\n"


def lw(points, layer="0", closed=True):
    return "0\nLWPOLYLINE\n8\n" + layer + "\n90\n" + str(len(points)) + "\n70\n" + str(int(closed)) + "\n" + "".join(f"10\n{x}\n20\n{y}\n" for x, y in points)


class RoundTrips(unittest.TestCase):
    def test_marked_round_trips(self):
        for codec, tolerance in ((pattern_svg, 1e-6), (pattern_dxf, .00015)):
            with self.subTest(codec=codec.__name__):
                g = marked_garment()
                r = codec.loads(codec.dumps(g))
                self.assertEqual(len(r.pieces), 2, r.message())
                p, q = g.pieces[0], r.pieces[0]
                self.assertEqual(p.name, q.name)
                self.assertEqual(len(p.outline), len(q.outline))
                # SVG viewports translate to positive page coordinates; align the start.
                a = editing.to_table(p, shape(p))
                b = shape(q)
                delta = b[0] - a[0]
                a += delta
                self.assertLess(polylines.distance_to_segments(a, b[:-1], b[1:]).max(), tolerance)
                self.assertLess(polylines.distance_to_segments(b, a[:-1], a[1:]).max(), tolerance)
                self.assertAlmostEqual(q.grain, p.grain + p.layout.rotation, places=9)
                self.assertEqual([(l.closed, l.hole, l.fold) for l in q.lines], [(l.closed, l.hole, l.fold) for l in p.lines])
                self.assertEqual(len(q.notches), 2)
                for old, new in zip(p.notches, q.notches):
                    self.assertAlmostEqual(old.position, new.position, places=10)
                for old, new in zip(p.lines, q.lines):
                    a = editing.to_table(p, shape(p, old.edges)) + delta
                    b = shape(q, new.edges)
                    self.assertLess(polylines.distance_to_segments(a, b[:-1], b[1:]).max(), tolerance)
                target = document.new_garment("Imported")
                append_pieces(target, r.pieces)
                document.validate(target)

    def test_internal_order_and_marks_across_dxf_layers(self):
        from designblender.core.pattern_files import add_path
        g = marked_garment()
        p = g.pieces[0]
        p.lines.reverse()
        edges = add_path(g, p, [np.array([[-.15, -.2], [.1, -.2]])], False)
        p.lines.append(document.InternalLine(g.new_id("line"), edges))
        p.notches.append(document.Notch(g.new_id("notch"), edges[0].id, .4))
        q = pattern_dxf.loads(pattern_dxf.dumps(g)).pieces[0]
        self.assertEqual([l.hole for l in p.lines], [l.hole for l in q.lines])
        self.assertEqual([l.fold for l in p.lines], [l.fold for l in q.lines])
        for old, new in zip(p.notches, q.notches):
            old_index = next(i for i, l in enumerate(p.lines) if old.edge in {e.id for e in l.edges}) if old.edge not in {e.id for e in p.outline} else -1
            new_index = next(i for i, l in enumerate(q.lines) if new.edge in {e.id for e in l.edges}) if new.edge not in {e.id for e in q.outline} else -1
            self.assertEqual(old_index, new_index)
            self.assertAlmostEqual(old.position, new.position)

    def test_selection_and_no_selection(self):
        g = marked_garment()
        for codec in (pattern_svg, pattern_dxf):
            self.assertEqual([p.name for p in codec.loads(codec.dumps(g, [g.pieces[1].id])).pieces], ["Back"])
            with self.assertRaises(PatternError):
                codec.dumps(g, [])

    def test_symmetry_exports_whole_and_is_not_restored(self):
        g = document.new_garment("Symmetry")
        p = editing.add_rectangle(g, "Whole", (-.2, 0), (.2, .6))
        symmetry.make_symmetric(g, p.id)
        for codec in (pattern_svg, pattern_dxf):
            q = codec.loads(codec.dumps(g)).pieces[0]
            self.assertIsNone(q.symmetry)
            self.assertAlmostEqual(np.ptp(list(q.points.values()), axis=0)[0], .4, places=6)

    def test_import_remaps_ids_and_clears_existing(self):
        target = marked_garment()
        copies = append_pieces(target, pattern_svg.loads(pattern_svg.dumps(target)).pieces)
        document.validate(target)
        old_right = max(editing.to_table(p, list(p.points.values()))[:, 0].max() for p in target.pieces[:2])
        new_left = min(editing.to_table(p, list(p.points.values()))[:, 0].min() for p in copies)
        self.assertGreaterEqual(new_left - old_right, .049999)

    def test_empty_binary_huge(self):
        for codec in (pattern_svg, pattern_dxf):
            for text in ("", "\x00bad", "x" * (MAX_TEXT + 1)):
                with self.subTest(codec=codec.__name__, text=text[:10]):
                    with self.assertRaises(PatternError):
                        codec.loads(text)
