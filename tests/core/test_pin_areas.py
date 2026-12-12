# SPDX-License-Identifier: Apache-2.0
import json
import unittest

import numpy as np

from designblender.core import document as doc, editing, lines, pins, shaping, sizes, starters
from samples import add_rectangle


class AreaPinsTest(unittest.TestCase):
    def setUp(self):
        self.g = doc.new_garment('Cape')
        self.p = add_rectangle(self.g, 'Back', .5, .6)
        self.edge = self.p.outline[2].id
        self.line = lines.add_line(self.g, self.p.id, [(.1, .2), (.2, .3), (.4, .3)])
        self.area = doc.PinArea([[(.1, .2), (.2, .1), (.3, .3), (.1, .2)]],
                                {e.start: self.p.points[e.start] for e in self.p.outline})

    def test_migration_keeps_the_old_spot_and_its_target(self):
        pins.add(self.g, self.p.id, (.1, .5), hold='body', radius=.013, target=(1, 2, 3), enabled=False)
        for version in range(9, 21):
            data = json.loads(doc.dumps(self.g))
            data['schema_version'] = version
            pin = data['garment']['pieces'][0]['pins'][0]
            del pin['path'], pin['area']
            loaded = doc.loads(json.dumps(data))
            self.assertEqual(loaded.pieces[0].pins, self.p.pins)
            self.assertEqual(json.loads(doc.dumps(loaded))['schema_version'], 21)

    def test_split_delete_and_repin(self):
        a, b = pins.add_paths(self.g, [self.edge, self.line])
        pins.set(self.g, [b], enabled=False)
        self.assertEqual(pins.add_paths(self.g, [self.line], 'body'), [b])
        self.assertEqual([p.hold for p in self.p.pins], ['space', 'body'])
        point, second = editing.split_edge(self.g, self.edge, .6)
        self.assertEqual([p.path for p in self.p.pins], [self.edge, self.line, second])
        editing.delete_point(self.g, point)
        editing.delete_line(self.g, self.line)
        self.assertEqual([p.id for p in self.p.pins], [a])
        doc.validate(self.g)

    def test_area_grades_scales_and_imports_with_new_ids(self):
        sizes.add(self.g, 'Large')
        sizes.from_percent(self.g, {'Large': 110})
        pins.add_paths(self.g, [self.edge, self.line])
        pins.add_area(self.g, self.p.id, self.area)
        sizes.switch(self.g, 'Large')
        editing.scale_garment(self.g, .8)
        loaded = doc.loads(doc.dumps(self.g))
        self.assertEqual(loaded, self.g)
        g = starters.renew_ids(loaded)
        p = g.pieces[0]
        self.assertEqual([pin.path for pin in p.pins], [p.outline[2].id, p.lines[0].id, None])
        np.testing.assert_allclose(pins.contours(p.points, p.pins[-1].area)[0], np.array(self.area.loops[0]) * .88)
        pins.delete(g, [pin.id for pin in p.pins])
        self.assertFalse(g.pieces[0].pins)
        doc.validate(g)

    def test_invalid_combinations_missing_sources_and_open_areas(self):
        pins.add_paths(self.g, [self.edge])
        before = doc.dumps(self.g)
        with self.assertRaises(editing.EditError):
            pins.set(self.g, [self.p.pins[0].id], target=(0, 0, 0))
        with self.assertRaises(editing.EditError):
            pins.add_paths(self.g, [self.line, 'missing'])
        self.area.loops[0].pop()
        with self.assertRaises(editing.EditError):
            pins.add_area(self.g, self.p.id, self.area)
        self.assertEqual(doc.dumps(self.g), before)
        for key, value in [('path', 'missing'), ('position', [.2, .1]), ('path', None)]:
            data = json.loads(before)
            data['garment']['pieces'][0]['pins'][0][key] = value
            with self.assertRaises(doc.DocumentError):
                doc.loads(json.dumps(data))

    def test_cut_after_scaling_keeps_independent_area_on_its_piece(self):
        pins.add_area(self.g, self.p.id, self.area)
        cut = lines.add_line(self.g, self.p.id, [(self.p.outline[0].id, .9), (self.p.outline[2].id, .1)])
        pins.add_paths(self.g, [cut, self.line, self.p.outline[1].id])
        editing.scale_garment(self.g, .5)
        shaping.cut(self.g, cut)
        records = {pin.path: (self.g.piece(pid), pin) for pid, pin in pins.pins(self.g)}
        self.assertNotIn(cut, records)
        piece, area_pin = records[None]
        self.assertIs(piece, records[self.line][0])
        np.testing.assert_allclose(pins.contours(piece.points, area_pin.area)[0], np.array(self.area.loops[0]) * .5)
        doc.validate(self.g)


class EditPinnedClothTest(unittest.TestCase):
    def setUp(self):
        self.g = doc.new_garment('Panels')
        self.p = add_rectangle(self.g, 'Front', .4, .4)

    def box(self, left, bottom, right, top):
        return [(left, bottom), (right, bottom), (right, top), (left, top), (left, bottom)]

    def pin(self, *loops):
        return pins.add_area(self.g, self.p.id, doc.PinArea(list(loops), self.p.points), 'body')

    def test_cutting_out_an_unpinned_center_keeps_the_ring(self):
        outer = self.box(.03, .03, .37, .37)
        hole = self.box(.1, .1, .3, .3)
        pin = self.pin(outer, hole)
        cut = lines.add_rectangle(self.g, self.p.id, (.15, .15), (.25, .25))
        shaping.cut(self.g, cut, sew=False)
        panel, center = doc.loads(doc.dumps(self.g)).pieces
        self.assertFalse(center.pins)
        self.assertEqual(panel.pins[0].id, pin.id)
        self.assertEqual(len(panel.pins[0].area.loops), 2)
        self.assertEqual({frozenset(loop) for loop in panel.pins[0].area.loops},
                         {frozenset(outer), frozenset(hole)})

    def test_coarse_mesh_does_not_fall_back_to_the_hole(self):
        from types import SimpleNamespace
        pin = self.pin(self.box(.1, .1, .3, .3), self.box(.15, .15, .25, .25))
        mesh = SimpleNamespace(pieces=[self.p.id], vertex_piece=np.zeros(3, int),
                               rest=np.array([[.2, .2], [0., 0.], [.4, .4]]))
        self.assertEqual(len(pins.vertices(self.p, pin, mesh)), 0)

    def test_cut_between_patches_and_through_another_pin_keeps_both_sides(self):
        self.pin(self.box(.01, .1, .09, .3), self.box(.31, .1, .39, .3))
        self.pin(self.box(.1, .1, .3, .3))
        cut = lines.add_line(self.g, self.p.id, [(self.p.outline[0].id, .5), (self.p.outline[2].id, .5)])
        shaping.cut(self.g, cut)
        pieces = doc.loads(doc.dumps(self.g)).pieces
        self.assertEqual(len({pin.id for piece in pieces for pin in piece.pins}), 4)
        for piece in pieces:
            island, divided = piece.pins
            self.assertEqual((island.hold, divided.hold), ('body', 'body'))
            self.assertEqual(len(island.area.loops), 1)
            near_right = min(x for x, _ in piece.points.values()) >= .2
            for pin, expected in [(island, (.31, .39) if near_right else (.01, .09)),
                                  (divided, (.2, .3) if near_right else (.1, .2))]:
                x = np.asarray(pin.area.loops[0])[:, 0]
                np.testing.assert_allclose([x.min(), x.max()], expected)

    def test_cut_preserves_a_full_panel_pin_sampled_along_its_borders(self):
        corners = self.box(0, 0, .4, .4)
        path = [tuple(pt) for a, b in zip(corners, corners[1:]) for pt in np.linspace(a, b, 11)[:-1]]
        self.pin(path + path[:1])
        cut = lines.add_line(self.g, self.p.id, [(self.p.outline[0].id, .5), (self.p.outline[2].id, .5)])
        shaping.cut(self.g, cut)
        for piece in doc.loads(doc.dumps(self.g)).pieces:
            pin, = piece.pins
            loop, = pin.area.loops
            np.testing.assert_allclose(np.ptp(loop, axis=0), (.2, .4))

    def test_join_grades_each_box_from_its_own_panel(self):
        left = self.p
        self.pin(self.box(0, 0, .4, .4))
        right = self.p = add_rectangle(self.g, 'Side', .4, .4)
        self.pin(self.box(0, 0, .4, .4))
        seam = doc.Seam(self.g.new_id('seam'), [doc.Span(left.outline[1].id)],
                        [doc.Span(right.outline[3].id, 1, 0)])
        self.g.seams.append(seam)
        sizes.add(self.g, 'Wide')
        sizes.set_changes(self.g, [right.outline[3].start, right.outline[3].end], 0., 0., name='Wide')
        sizes.set_changes(self.g, [right.outline[1].start, right.outline[1].end], .12, 0., name='Wide')
        for current in ('Base', 'Wide'):
            for keep in (True, False):
                g = doc.loads(doc.dumps(self.g))
                sizes.switch(g, current)
                shaping.join(g, seam.id, keep)
                g = doc.loads(doc.dumps(g))
                for size, end in (('Base', .8), ('Wide', .92)):
                    piece, = sizes.at_size(g, size).pieces
                    frame = pins.frame(piece)
                    for pin, bounds in zip(piece.pins, [(0., .4), (.4, end)]):
                        loop, = pins.contours(frame, pin.area)
                        np.testing.assert_allclose([loop[:, 0].min(), loop[:, 0].max()], bounds, atol=1e-10)

    def test_join_keeps_samples_along_the_old_seam_when_one_corner_is_graded(self):
        self.pin(self.box(.25, .05, .4, .34))
        side = add_rectangle(self.g, 'Side', .4, .4)
        seam = doc.Seam(self.g.new_id('seam'), [doc.Span(self.p.outline[1].id)],
                        [doc.Span(side.outline[3].id, 1, 0)])
        self.g.seams.append(seam)
        sizes.add(self.g, 'Flared')
        sizes.set_changes(self.g, [self.p.outline[1].start, self.p.outline[1].end], 0., 0., name='Flared')
        sizes.set_changes(self.g, [self.p.outline[3].start], -.12, 0., name='Flared')

        def outline(g):
            p = sizes.at_size(g, 'Flared').pieces[0]
            return pins.contours(pins.frame(p), p.pins[0].area)[0]

        for keep in (True, False):
            g = doc.loads(doc.dumps(self.g))
            shaping.join(g, seam.id, keep)
            np.testing.assert_allclose(outline(g), outline(self.g), atol=1e-10)

    def test_removed_curved_join_still_scales_with_the_pin(self):
        cut = lines.add_line(self.g, self.p.id, [(self.p.outline[0].id, .5), (self.p.outline[2].id, .5)])
        edge = self.p.lines[0].edges[0]
        editing.set_curved(self.g, edge.id, True)
        editing.set_handles(self.g, edge.id, (.06, .1), (.06, -.1))
        shaping.cut(self.g, cut)
        self.p = self.g.edge_owners()[self.g.seams[0].a[0].edge][0]
        loop = self.box(.1, .1, .17, .3)
        self.pin(loop)
        sizes.from_percent(self.g, {'Large': 130})
        shaping.join(self.g, self.g.seams[0].id)
        piece, = sizes.at_size(self.g, 'Large').pieces
        actual, = pins.contours(pins.frame(piece), piece.pins[0].area)
        np.testing.assert_allclose(actual, np.array(loop) * 1.3, atol=1e-10)

    def test_join_rotates_the_patch_with_its_spot_before_removing_corners(self):
        first = self.p
        self.p = add_rectangle(self.g, 'Side', .4, .4)
        loop = self.box(.25, .08, .35, .12)
        self.pin(loop)
        pins.add(self.g, self.p.id, (.3, .1))
        seam = doc.Seam(self.g.new_id('seam'), [doc.Span(first.outline[1].id)],
                        [doc.Span(self.p.outline[0].id, 1, 0)])
        self.g.seams.append(seam)
        result = shaping.join(self.g, seam.id)
        rotation, shift = result['moves'][0][2:4]
        piece, = doc.loads(doc.dumps(self.g)).pieces
        area, spot = piece.pins
        path, = pins.contours(pins.frame(piece), area.area)
        np.testing.assert_allclose(path, loop @ rotation.T + shift)
        np.testing.assert_allclose(np.mean(path[:-1], axis=0), spot.position)

    def test_curved_gusset_patch_scales_in_both_directions_after_import(self):
        g = doc.new_garment('Gusset')
        p = editing._add_piece(g, 'Gusset', [np.array([[-.2, 0], [-.2, .16], [.2, .16], [.2, 0]]),
                                              np.array([[.2, 0], [.2, -.16], [-.2, -.16], [-.2, 0]])])
        loop = self.box(-.02, .10, .02, .115)
        pins.add_area(g, p.id, doc.PinArea([loop], p.points))
        g = starters.renew_ids(doc.loads(doc.dumps(g)))
        sizes.from_percent(g, {'Small': 80})
        sizes.switch(g, 'Small')
        p = g.pieces[0]
        np.testing.assert_allclose(pins.contours(pins.frame(p), p.pins[0].area)[0], np.array(loop) * .8)
        sizes.switch(g, g.base_size)
        editing.scale_garment(g, .8)
        p = g.pieces[0]
        np.testing.assert_allclose(pins.contours(pins.frame(p), p.pins[0].area)[0], np.array(loop) * .8)

    def test_bending_a_straight_edge_carries_its_patch(self):
        pin = self.pin(self.box(.18, 0, .22, .02))
        editing.bend_edge(self.g, self.p.outline[0].id, .5, (0, .03))
        moved, = pins.contours(pins.frame(self.p), pin.area)
        self.assertGreater(moved[:, 1].min(), .025)
        self.assertGreater(moved[:, 1].max(), .045)

    def test_dart_pins_both_waist_sections_and_neither_leg(self):
        edge = self.p.outline[0].id
        pins.add_paths(self.g, [edge], 'body')
        shaping.add_dart(self.g, edge, .5, .04, .08)
        p = doc.loads(doc.dumps(self.g)).pieces[0]
        self.assertEqual([(pin.path, pin.hold) for pin in p.pins],
                         [(edge, 'body'), (p.outline[3].id, 'body')])
