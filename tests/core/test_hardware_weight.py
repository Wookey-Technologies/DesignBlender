# SPDX-License-Identifier: Apache-2.0
import copy
import json
import math
import unittest

import numpy as np

from designblender import solver
from designblender.core import buttons, document, editing, hardware, meshing, mirroring, sizes, starters
from designblender.solver.hardware_weight import MAX_RATIO
from samples import add_rectangle


def sheet(spacing=.01):
    g = document.new_garment('Weighted cloth')
    p = add_rectangle(g, 'Chiffon', .16, .24)
    g.fabrics[0].density = .04
    xs, ys = np.linspace(0, .16, round(.16/spacing)+1), np.linspace(0, .24, round(.24/spacing)+1)
    points = np.array([(x, y) for y in ys for x in xs])
    faces = []
    for row in range(len(ys)-1):
        for col in range(len(xs)-1):
            a = row*len(xs)+col
            faces += [(a, a+1, a+len(xs)), (a+1, a+len(xs)+1, a+len(xs))]
    mesh = meshing.GarmentMesh([p.id], points, np.zeros(len(points), int), np.array(faces),
                              np.zeros(len(faces), int), [], {})
    positions = np.column_stack((points, np.ones(len(points))))
    return g, p, mesh, positions


class HardwareWeightDocumentTest(unittest.TestCase):
    def test_round_trip_and_independent_migrations_from_15_and_16(self):
        g, p, _, _ = sheet()
        item = hardware.add(g, p.id, g.new_id('mesh'), (.08, .12), weight=123.4)
        self.assertEqual(document.loads(document.dumps(g)), g)
        self.assertEqual(json.loads(document.dumps(g))['schema_version'], document.SCHEMA_VERSION)
        for version in (15, 16):
            data = json.loads(document.dumps(g))
            data['schema_version'] = version
            del data['garment']['pieces'][0]['hardware'][0]['weight']
            migrated = document.loads(json.dumps(data))
            self.assertEqual(migrated.pieces[0].hardware[0].weight, 0)
            self.assertEqual(migrated.pieces[0].hardware[0].position, item.position)
        data['schema_version'] = 17
        with self.assertRaisesRegex(document.DocumentError, 'weight'):
            document.loads(json.dumps(data))

    def test_weight_validation_is_atomic(self):
        g, p, _, _ = sheet()
        item = hardware.add(g, p.id, g.new_id('mesh'), (.08, .12))
        self.assertEqual(item.weight, 0)
        for value in (-1, math.inf, math.nan, True, '2'):
            before = document.dumps(g)
            with self.assertRaisesRegex(editing.EditError, 'Weight'):
                hardware.set_part(g, item.id, weight=value)
            self.assertEqual(document.dumps(g), before)
            damaged = copy.deepcopy(g)
            damaged.pieces[0].hardware[0].weight = value
            with self.assertRaises(document.DocumentError):
                document.dumps(damaged)

    def test_duplicate_rows_piece_copy_starter_and_scaling_keep_grams(self):
        g, p, _, _ = sheet()
        item = hardware.add(g, p.id, g.new_id('mesh'), (.08, .12), weight=17)
        hardware.duplicate(g, item.id)
        hardware.copy_along(g, item.id, 3, (.02, .03), (.14, .03))
        editing.duplicate_pieces(g, [p.id], (.3, 0))
        editing.scale_garment(g, 2)
        target = document.new_garment('Starter')
        starters.merge_garment(target, g)
        self.assertEqual([x.weight for p in target.pieces for x in p.hardware], [17]*10)
        self.assertEqual(document.loads(document.dumps(target)), target)

    def test_mirror_and_named_size_edits_share_weight_but_keep_positions(self):
        g, p, _, _ = sheet()
        item = hardware.add(g, p.id, g.new_id('mesh'), (.08, .12), weight=.1)
        mirroring.mirror_copy(g, [p.id])
        image_id = buttons.image_ids(g)[item.id]
        sizes.from_percent(g, {'Large': 120})
        sizes.switch(g, 'Large')
        hardware.set_part(g, item.id, position=(.07, .13), weight=3.5)
        for name in ('Base', 'Large'):
            view = sizes.at_size(g, name)
            a, b = hardware.find(view, item.id)[1], hardware.find(view, image_id)[1]
            self.assertEqual((a.weight, b.weight), (3.5, 3.5))
            self.assertTrue(hardware.is_image(a, b))
            self.assertEqual(a.position, (.08, .12) if name == 'Base' else (.07, .13))
            b.weight = 0
            self.assertFalse(hardware.is_image(a, b))
        self.assertEqual(document.loads(document.dumps(g)), g)


class HardwareMassInputTest(unittest.TestCase):
    def test_no_weight_leaves_the_optional_input_empty(self):
        g, p, mesh, positions = sheet()
        before, _ = solver.cloth_input(g, mesh, positions)
        hardware.add(g, p.id, g.new_id('mesh'), (.08, .12))
        after, warnings = solver.cloth_input(g, mesh, positions)
        self.assertEqual(after.point_masses, [])
        self.assertEqual(warnings, [])
        for field in ('positions', 'rest', 'metric', 'locked', 'triangle_fabric'):
            self.assertEqual(getattr(before, field).tobytes(), getattr(after, field).tobytes())

    def test_small_part_and_missing_mesh_load_the_holding_triangle_with_exact_center(self):
        for spacing in (.01, .02, .04):
            g, p, mesh, positions = sheet(spacing)
            item = hardware.add(g, p.id, g.new_id('mesh'), (.073, .107), weight=.1)
            data, warnings = solver.cloth_input(g, mesh, positions)
            self.assertEqual(warnings, [])
            self.assertEqual(np.count_nonzero(data.point_masses), 3)
            self.assertAlmostEqual(sum(data.point_masses), .0001)
            np.testing.assert_allclose(data.point_masses @ mesh.rest, np.array(item.position)*.0001, atol=1e-16)

    def test_footprint_spreads_mass_keeps_center_at_edges_and_is_spacing_independent(self):
        moments = []
        for spacing in (.01, .02, .04):
            for center in ((.08, .12), (.00001, .12), (.001, .001)):
                g, p, mesh, positions = sheet(spacing)
                item = hardware.add(g, p.id, g.new_id('mesh'), center, weight=.01)
                footprint = np.array(center)+np.array([[-.06,-.08],[.06,-.08],[.06,.08],[-.06,.08]])
                data, warnings = solver.cloth_input(g, mesh, positions, hardware_footprints={item.id: footprint})
                self.assertEqual(warnings, [])
                self.assertAlmostEqual(sum(data.point_masses), .00001)
                np.testing.assert_allclose(data.point_masses @ mesh.rest, np.array(center)*.00001, atol=1e-15)
                if center == (.08, .12):
                    self.assertGreater(np.count_nonzero(data.point_masses), 3)
                    moments.append(np.sum(data.point_masses*np.sum((mesh.rest-center)**2, axis=1))/.00001)
        self.assertLess(max(moments)/min(moments), 1.35)

    def test_overlapping_heavy_parts_are_limited_together_without_changing_centers(self):
        g, p, mesh, positions = sheet()
        a = hardware.add(g, p.id, g.new_id('mesh'), (.073, .107), 'Buckle', weight=2000)
        b = hardware.add(g, p.id, a.mesh, (.074, .109), 'Stud', weight=.1)
        data, warnings = solver.cloth_input(g, mesh, positions)
        self.assertEqual(len(warnings), 1)
        self.assertIn('Chiffon', warnings[0])
        self.assertIn('for stability', warnings[0])
        self.assertLess(sum(data.point_masses), 2)
        np.testing.assert_allclose(data.point_masses @ mesh.rest / sum(data.point_masses),
                                   (np.array(a.position)*a.weight+np.array(b.position)*b.weight)/(a.weight+b.weight), atol=1e-12)
        base = np.zeros(len(mesh.rest))
        for tri in mesh.triangles:
            x, y = mesh.rest[tri[1:]]-mesh.rest[tri[0]]
            base[tri] += abs(x[0]*y[1]-x[1]*y[0])/6*.04
        self.assertLessEqual(np.max(data.point_masses/base), MAX_RATIO*(1+1e-12))
        self.assertEqual((a.weight, b.weight), (2000, .1))

    def test_frozen_cloth_retains_load_and_off_or_unplaced_cloth_adds_none(self):
        g, p, mesh, positions = sheet()
        hardware.add(g, p.id, g.new_id('mesh'), (.073, .107), weight=.1)
        p.state = 'frozen'
        data, _ = solver.cloth_input(g, mesh, positions)
        self.assertTrue(data.locked.all())
        self.assertAlmostEqual(sum(data.point_masses), .0001)
        other = add_rectangle(g, 'Off', .1, .1)
        other.state = 'off'
        hardware.add(g, other.id, g.new_id('mesh'), (.05, .05), weight=2000)
        again, warnings = solver.cloth_input(g, mesh, positions)
        np.testing.assert_array_equal(again.point_masses, data.point_masses)
        self.assertEqual(warnings, [])
