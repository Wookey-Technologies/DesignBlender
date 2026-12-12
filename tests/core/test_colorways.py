# SPDX-License-Identifier: Apache-2.0
import copy
import json
import unittest

from designblender.core import (buttons, colorways as cw, document as d, editing, fabrics, graphics,
                                hardware, mirroring, pins, shaping, sizes, starters)
from samples import two_panels


def garment():
    g = two_panels()
    a, b = g.pieces
    a.buttons.append(d.Button(g.new_id('button'), (.1, .1)))
    a.buttonholes.append(d.Buttonhole(g.new_id('buttonhole'), (.1, .2)))
    graphics.add_graphic(g, a.id, g.new_id('image'))
    g.seams[0].zipper = d.Zipper()
    g.stitches.append(d.Stitch(g.new_id('stitch'), 'Thread', [d.Span(a.outline[0].id)]))
    g.trims.append(d.Trim(g.new_id('trim'), 'Binding', [d.Span(b.outline[0].id)]))
    cw.sync(g)
    return g


class ColorwaysTest(unittest.TestCase):
    def test_live_copy_keeps_saved_inactive_outline_and_live_pins_in_each_size(self):
        saved = two_panels()
        piece = saved.pieces[0]
        sizes.from_percent(saved, {'Large': 110})
        live = copy.deepcopy(saved)
        pin = pins.add(live, piece.id, (.2, .3))
        sizes.switch(live, 'Large')
        pins.set(live, [pin.id], position=(.23, .34))
        sizes.switch(live, 'Base')
        point = piece.outline[1].start
        sizes.set_changes(saved, [point], .018, 0, name='Large')
        graphics.add_graphic(saved, piece.id)
        self.assertNotEqual(sizes.at_size(live, 'Large').piece(piece.id).points[point],
                            sizes.at_size(saved, 'Large').piece(piece.id).points[point])
        cw.copy_looks(live, saved)
        d.validate(live)
        for name, position in [('Base', (.2, .3)), ('Large', (.23, .34))]:
            actual = sizes.at_size(live, name).piece(piece.id)
            expected = sizes.at_size(saved, name).piece(piece.id)
            self.assertEqual(actual.points, expected.points)
            self.assertEqual(actual.graphics, expected.graphics)
            self.assertEqual(actual.pins[0].position, position)
            self.assertFalse(expected.pins)

    def test_only_weightless_mounts_ignore_a_flip_or_replacement_mesh(self):
        g = two_panels()
        stud = hardware.add(g, g.pieces[0].id, g.new_id('mesh'), (.1, .1))
        for field, value in [('side', 'back'), ('mesh', g.new_id('mesh'))]:
            with self.subTest(field=field):
                other = copy.deepcopy(g)
                hardware.set_part(other, stud.id, **{field: value})
                self.assertEqual(cw.physical_key(g), cw.physical_key(other))
                self.assertNotEqual(cw.physical_key(g, finished=True), cw.physical_key(other, finished=True))
                weighted = copy.deepcopy(g)
                hardware.set_part(weighted, stud.id, weight=10.)
                hardware.set_part(other, stud.id, weight=10.)
                self.assertNotEqual(cw.physical_key(weighted), cw.physical_key(other))
        before = cw.physical_key(g)
        hardware.set_part(g, stud.id, position=(.1, .2))
        self.assertNotEqual(before, cw.physical_key(g))

    def test_artwork_in_named_sizes_keeps_the_same_cloth_and_live_pins(self):
        g = garment()
        sizes.from_percent(g, {'Large': 110})
        sizes.switch(g, 'Large')
        live = copy.deepcopy(g)
        pin = pins.add(live, live.pieces[0].id, (.2, .3))
        original = cw.physical_key(g)
        art = graphics.add_graphic(g, g.pieces[0].id, g.new_id('image'))
        graphics.set_graphic(g, art.id, width=.12, rotation=.5, position=(.23, .26))
        graphics.reorder_graphic(g, art.id, 0)
        graphics.delete_graphic(g, g.pieces[0].graphics[1].id)
        graphics.transfer(g, art.id, g.pieces[1].id)
        self.assertEqual(original, cw.physical_key(g))
        cw.copy_looks(live, g)
        d.validate(live)
        for name in ('Base', 'Large'):
            saved = sizes.at_size(live, name)
            self.assertEqual(saved.pieces[0].pins[0].id, pin.id)
            self.assertFalse(saved.pieces[0].graphics)
            self.assertEqual(saved.pieces[1].graphics, sizes.at_size(g, name).pieces[1].graphics)

    def test_surface_details_and_physical_edits(self):
        g = garment()
        styled = copy.deepcopy(g)
        styled.seams[0].zipper.width *= 2
        styled.pieces[0].buttons[0].diameter *= 2
        styled.pieces[0].buttonholes[0].length *= 2
        styled.trims[0].width *= 2
        styled.stitches.clear()
        self.assertEqual(cw.physical_key(g), cw.physical_key(styled))
        self.assertNotEqual(cw.physical_key(g, finished=True), cw.physical_key(styled, finished=True))
        for obj, field, value in (
            (styled.seams[0].zipper, 'closed', .5), (styled.seams[1], 'enabled', False),
            (styled.pieces[0].buttons[0], 'position', (.2, .2)),
            (styled.fabrics[0], 'density', .37), (styled.pieces[0], 'grain', .4),
            (styled.pieces[0], 'layer', 2), (styled.pieces[0], 'pressure', 1.),
            (styled, 'particle_distance', .02),
        ):
            old = getattr(obj, field)
            setattr(obj, field, value)
            self.assertNotEqual(cw.physical_key(g), cw.physical_key(styled), field)
            setattr(obj, field, old)

    def test_mirrored_details_keep_anchors_fastenings_and_weighted_footprints(self):
        g = d.new_garment('Fronts')
        front = editing.add_rectangle(g, 'Left', (-.2, -.2), (.2, .2))
        mirroring.mirror_copy(g, [front.id])
        before = cw.physical_key(g)
        button = buttons.add(g, front.id, (.1, .1))
        buttons.add(g, front.id, (.1, -.1), buttonhole=True)
        stud = hardware.add(g, front.id, g.new_id('mesh'), (.05, .05))
        self.assertNotEqual(before, cw.physical_key(g))
        before = cw.physical_key(g)
        stud.lift = .001
        stud.rotation = .4
        stud.scale = (2., 1., 1.)
        self.assertEqual(before, cw.physical_key(g))
        stud.weight = 10.
        self.assertNotEqual(before, cw.physical_key(g))
        weighted = cw.physical_key(g)
        stud.rotation = .7
        self.assertNotEqual(weighted, cw.physical_key(g))
        stud.weight = 0.
        hole = g.pieces[1].buttonholes[0]
        buttons.fasten(g, [button.id], [hole.id])
        held = cw.physical_key(g)
        self.assertNotEqual(before, held)
        button.diameter *= 2
        self.assertEqual(held, cw.physical_key(g))
        hole.position = (-.1, .05)
        self.assertNotEqual(held, cw.physical_key(g))

    def test_cut_and_join_reconcile_looks_before_transaction_validation(self):
        from test_join import cut_fixture
        g, piece, line = cut_fixture()
        sizes.from_percent(g, {'Large': 110})
        cw.add(g, 'Red')
        cw.add(g, 'Winter')
        shaping.cut(g, line)
        d.validate(g)
        shaping.join(g, g.seams[-1].id)
        d.validate(g)
        present = {graphic.id for p in g.pieces for graphic in p.graphics}
        self.assertTrue(all(set(look.graphics) == present for look in g.colorways))
        for size in g.sizes:
            for look in g.colorways:
                d.validate(cw.at_colorway(sizes.at_size(g, size.name), look.id))

    def test_schema_15_file_with_hardware_opens_as_one_base_colorway(self):
        g = garment()
        hardware.add(g, g.pieces[0].id, g.new_id('mesh'), (.1, .15), 'Buckle', lift=.004)
        sizes.from_percent(g, {'Large': 110})
        data = json.loads(d.dumps(g))
        data['schema_version'] = 15
        del data['garment']['colorways'], data['garment']['current_colorway']
        for piece in data['garment']['pieces']:
            for graphic in piece['graphics']:
                graphic.pop('visible', None)
        opened = d.loads(json.dumps(data))
        self.assertEqual([c.name for c in opened.colorways], ['Base'])
        self.assertEqual(opened.pieces[0].hardware, g.pieces[0].hardware)
        self.assertEqual(cw.physical_key(opened), cw.physical_key(g))
        red = cw.add(opened, 'Red')
        cw.switch(opened, red.id)
        for size in ('Large', 'Base'):
            self.assertEqual(sizes.at_size(opened, size).pieces[0].hardware,
                             sizes.at_size(g, size).pieces[0].hardware)

    def test_switch_all_parts_and_sizes_in_both_orders(self):
        g = garment()
        sizes.from_percent(g, {'Large': 110})
        base = g.current_colorway
        red = cw.add(g, '赤い cloth')
        cw.switch(g, red.id)
        physical = cw.physical_key(g)
        for _, item in cw.color_items(g):
            item.color = (.7, .2, .1)
        g.pieces[0].graphics[0].image = g.new_id('image')
        g.pieces[0].graphics[0].visible = False
        cw.sync(g)
        red_look = copy.deepcopy(cw.find(g, red.id))
        before = copy.deepcopy(g)
        for size in ('Large', 'Base'):
            sizes.switch(g, size)
            geometry = sizes.capture(g)
            for cid in (base, red.id, base, red.id):
                cw.switch(g, cid)
                self.assertEqual(sizes.capture(g), geometry)
                if cid == red.id:
                    self.assertTrue(all(item.color == (.7, .2, .1) for _, item in cw.color_items(g)))
                    self.assertFalse(g.pieces[0].graphics[0].visible)
        self.assertEqual(cw.physical_key(g), physical)
        view = cw.at_colorway(before, base)
        view.fabrics[0].color = (0, 0, 0)
        self.assertEqual(cw.find(before, red.id), red_look)
        self.assertEqual(cw.at_colorway(before, red.id), before)
        self.assertEqual(d.loads(d.dumps(g)), g)

    def test_new_and_deleted_parts_and_names(self):
        g = garment()
        base = g.current_colorway
        second = cw.add(g, 'Night')
        cw.switch(g, second.id)
        f = fabrics.add_fabric(g, 'Denim')
        gr = graphics.add_graphic(g, g.pieces[1].id, None)
        cw.sync(g)
        for look in g.colorways:
            self.assertEqual(look.colors[f.id], f.color)
            self.assertEqual(look.graphics[gr.id], d.GraphicLook())
        fid = g.default_fabric
        g.fabrics[0].color = (.8, .1, .4)
        cw.use_fabric_in_all(g, fid)
        self.assertEqual(len({c.colors[fid] for c in g.colorways}), 1)
        fabrics.delete_fabric(g, f.id)
        graphics.delete_graphic(g, gr.id)
        cw.sync(g)
        self.assertTrue(all(f.id not in c.colors and gr.id not in c.graphics for c in g.colorways))
        cw.rename(g, second.id, '冬 ' * 25)
        cw.reorder(g, second.id, 0)
        self.assertEqual(g.colorways[0].id, second.id)
        for name in (' BASE ', '', 'x' * 81):
            with self.assertRaises(d.DocumentError):
                cw.add(g, name)
        cw.remove(g, second.id)
        self.assertEqual(g.current_colorway, base)
        with self.assertRaisesRegex(d.DocumentError, 'at least one'):
            cw.remove(g, base)

    def test_migration_and_clear_validation(self):
        g = garment()
        raw = json.loads(d.dumps(g))
        raw['schema_version'] = 13
        del raw['garment']['colorways'], raw['garment']['current_colorway']
        for p in raw['garment']['pieces']:
            for gr in p['graphics']:
                del gr['visible']
        old = d.loads(json.dumps(raw))
        self.assertEqual([c.name for c in old.colorways], ['Base'])
        self.assertEqual(old.current_colorway, 'colorway-base')
        for mutate, message in (
            (lambda g: g.colorways.clear(), 'at least one'),
            (lambda g: setattr(g, 'current_colorway', 'absent'), 'does not exist'),
            (lambda g: setattr(g.colorways[0], 'id', 'bad'), 'stable IDs'),
            (lambda g: g.colorways[0].colors.update({'missing': (1, 1, 1)}), 'deleted part'),
            (lambda g: g.colorways[0].colors.update({g.default_fabric: (2, 1, 1)}), 'linear RGB'),
        ):
            work = copy.deepcopy(g)
            mutate(work)
            with self.assertRaisesRegex(d.DocumentError, message):
                d.validate(work)

    def test_merge_and_renew_every_look_and_size_without_mutating_source(self):
        source = garment()
        sizes.from_percent(source, {'Large': 115})
        red = cw.add(source, 'Red')
        cw.switch(source, red.id)
        for _, item in cw.color_items(source):
            item.color = (.8, .2, .1)
        cw.add(source, 'Winter')
        text = d.dumps(source)
        target = two_panels()
        sizes.from_percent(target, {'Small': 95})
        target_current = target.current_colorway
        _, ids = starters.merge_garment(target, source)
        self.assertEqual(target.current_colorway, target_current)
        self.assertEqual([c.name for c in target.colorways], ['Base', 'Red', 'Winter'])
        self.assertEqual([s.name for s in target.sizes], ['Base', 'Small', 'Large'])
        self.assertEqual(d.dumps(source), text)
        for look in source.colorways:
            selected = next(c for c in target.colorways if c.name == look.name)
            av, bv = cw.at_colorway(source, look.id), cw.at_colorway(target, selected.id)
            actual = dict(cw.color_items(bv))
            for key, item in cw.color_items(av):
                self.assertEqual(actual[ids[key]].color, item.color)
        fresh = starters.renew_ids(starters.prepare_for_save(source))
        self.assertEqual([c.name for c in fresh.colorways], [c.name for c in source.colorways])
        self.assertEqual(cw.find(fresh, fresh.current_colorway).name, 'Red')
        d.validate(target)
        d.validate(fresh)
        ambiguous = copy.deepcopy(source)
        ambiguous.colorways[0].name = ' base '
        saved = d.dumps(target)
        with self.assertRaisesRegex(d.DocumentError, 'spaces or case'):
            starters.merge_garment(target, ambiguous)
        self.assertEqual(d.dumps(target), saved)
