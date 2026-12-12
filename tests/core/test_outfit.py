# SPDX-License-Identifier: Apache-2.0
import copy
from dataclasses import make_dataclass
from unittest.mock import patch
import unittest

import numpy as np

from designblender import solver
from designblender.core.document import Fabric
from designblender.solver import outfit
from designblender.solver.holds import BodyHold
from designblender.solver.point_holds import ButtonHold, Patch, PinHold
from designblender.solver.moving import Motion
from designblender.solver.tacks import TackHold


def cloth():
    rest = np.array([[0., 0.], [.1, 0.], [0., .1]])
    positions = np.column_stack((rest, np.ones(3)))
    faces = np.array([[0, 1, 2]])
    patch = Patch(np.arange(3), np.ones(3), np.arange(3), np.ones(3)/3)
    return solver.ClothInput(positions, rest, faces, rest[faces], np.zeros(3, bool),
        [(np.array([0, 1]), np.array([1, 2]))], [Fabric('fabric-1', 'Cotton')], np.zeros(1, int),
        {(0, 1): .4}, [.2], [BodyHold(np.array([0]), np.ones(1), positions[:1], np.array([[1., 0, 0]]))],
        [PinHold('pin-1', patch, positions.mean(0), positions-positions.mean(0), False)],
        [ButtonHold(patch, patch, .002)], [(0, 1, .09, 12)], True, [800], [4.], [.01, 0., .02])


class OutfitInputTest(unittest.TestCase):
    def test_seam_diagnostics_keep_their_garment_names_lengths_and_separation(self):
        a, b = cloth(), cloth()
        a.seam_info = [solver.SeamInfo('seam-1', 'Waist and Band', (.279, .299), .0021)]
        b.seam_info = [solver.SeamInfo('seam-1', 'Front and Back', (.4, .4))]
        data, _ = outfit.combine([('Trousers', a, False), ('Coat', b, False)])
        self.assertEqual([s.id for s in data.seam_info], ['0/seam-1', '1/seam-1'])
        self.assertEqual(data.seam_info[0].name, 'Trousers: Waist and Band')
        self.assertEqual(data.seam_info[1].name, 'Coat: Front and Back')
        self.assertEqual(data.seam_info[0].lengths, (.279, .299))
        self.assertEqual(data.seam_info[0].gap, .0021)
        self.assertEqual(a.seam_info[0].name, 'Waist and Band')
        b.seam_info = []
        data, _ = outfit.combine([('Trousers', a, False), ('Coat', b, False)])
        self.assertEqual(len(data.seam_info), len(data.seams))
        self.assertEqual(data.seam_info[1].name, 'Coat: Cloth seam')
        b.fabrics[0].thickness = .0012
        data, _ = outfit.combine([('Trousers', a, False), ('Coat', b, False)])
        self.assertAlmostEqual(data.seam_info[0].gap, .0027)
        self.assertEqual(data.seam_info[1].gap, 0)
        self.assertEqual(a.seam_info[0].gap, .0021)

    def test_tack_grips_keep_their_own_garment_and_kept_garments_have_no_tack_force(self):
        a, b = cloth(), cloth()
        grip = a.buttons[0].a
        for data in (a, b):
            data.tacks = [TackHold('tack-1', grip, grip, None, .02, 1),
                          TackHold('tack-2', grip, None, np.array((1., 2., 3.)), 0)]
        combined, _ = outfit.combine([('Front', a, False), ('Back', b, False)])
        self.assertEqual(len({t.id for t in combined.tacks}), 4)
        for tack in combined.tacks[2:]:
            np.testing.assert_array_equal(tack.a.triangle, np.arange(3) + 3)
            np.testing.assert_array_equal(tack.a.vertices, np.arange(3) + 3)
        np.testing.assert_array_equal(combined.tacks[-1].target, (1., 2., 3.))
        np.testing.assert_array_equal(combined.tacks[2].b.vertices, np.arange(3) + 3)
        still, _ = outfit.combine([('Front', a, True), ('Back', b, False)])
        self.assertEqual(len(still.tacks), 2)
        np.testing.assert_array_equal(a.tacks[0].a.vertices, np.arange(3))

    def test_unused_fabrics_do_not_change_the_outfit_thickness_check(self):
        a, b = cloth(), cloth()
        a.surface_names = ['Pocket']
        b.fabrics.append(Fabric('unused', 'Unused heavy wool', thickness=.005))
        data, _ = outfit.combine([('Shirt', a, False), ('Coat', b, True)])
        self.assertEqual(data.surface_names, ['Shirt: Pocket'])
        b.triangle_fabric[:] = 1
        with self.assertRaisesRegex(solver.SolverError, 'Shirt: Pocket.*within 1 mm'):
            outfit.combine([('Shirt', a, False), ('Coat', b, True)])

    def test_single_garment_has_the_same_input_and_arrays(self):
        source = cloth()
        combined, regions = outfit.combine([('Shirt', source, False)])
        self.assertIs(combined, source)
        self.assertEqual(regions, [slice(0, 3)])
        self.assertEqual(combined.garments, [])

    def test_all_references_fabrics_and_forces_keep_their_garment(self):
        a, b, c = cloth(), cloth(), cloth()
        b.layers, c.layers = [-1000], [-999]
        b.fabrics[0].density = .9
        sources = [('Shirt', a, False), ('Jacket', b, False), ('Coat', c, False)]
        before = copy.deepcopy(sources)
        data, regions = outfit.combine(sources)
        self.assertEqual(regions, [slice(0, 3), slice(3, 6), slice(6, 9)])
        self.assertEqual(data.garments, regions)
        np.testing.assert_array_equal(data.triangles, [[0, 1, 2], [3, 4, 5], [6, 7, 8]])
        self.assertEqual(data.layers, [-1000, -999, -998])
        self.assertEqual(data.pressures, [4., 4., 4.])
        self.assertEqual(data.point_masses, [.01, 0., .02]*3)
        self.assertEqual(data.seam_angles, [.2]*3)
        self.assertEqual(data.folds[(3, 4)], .4)
        self.assertEqual(data.elastics[1], (3, 4, .09, 12))
        self.assertEqual(data.fabrics[1].density, .9)
        self.assertEqual(len({f.id for f in data.fabrics}), 3)
        self.assertEqual(len({p.id for p in data.pins}), 3)
        for index in range(3):
            offset = index*3
            np.testing.assert_array_equal(data.holds[index].vertices, [offset])
            np.testing.assert_array_equal(data.pins[index].patch.triangle, np.arange(3)+offset)
            np.testing.assert_array_equal(data.buttons[index].a.vertices, np.arange(3)+offset)
            np.testing.assert_array_equal(data.seams[index][0], np.array([0, 1])+offset)
            np.testing.assert_array_equal(sources[index][1].rest, before[index][1].rest)
            self.assertEqual(sources[index][1].fabrics[0].id, 'fabric-1')
        self.assertGreater(data.rest[3:, 0].min(), data.rest[:3, 0].max())

    def test_keep_still_removes_forces_and_locks_every_point_without_changing_source(self):
        source = cloth()
        data, regions = outfit.combine([('Shirt', source, True), ('Jacket', cloth(), False)])
        self.assertTrue(data.locked[:3].all())
        self.assertFalse(source.locked.any())
        self.assertEqual(data.pressures, [0., 4.])
        self.assertEqual(data.point_masses, [0., 0., 0., .01, 0., .02])
        self.assertEqual(len(data.pins), 1)
        self.assertEqual(len(data.holds), 1)
        self.assertEqual(len(data.buttons), 1)
        self.assertEqual(data.elastics, [(3, 4, .09, 12)])
        np.testing.assert_array_equal(data.positions[:3], source.positions)

    def test_thickness_rule_counts_only_fabrics_on_cloth(self):
        pocket, coat = cloth(), cloth()
        pocket.surface_names = ['Pocket']
        coat.fabrics.append(Fabric('fabric-2', 'Unused wool', thickness=.004))
        self.assertEqual(coat.thickness, coat.fabrics[0].thickness)
        outfit.combine([('Shirt', pocket, False), ('Coat', coat, False)])
        coat.triangle_fabric = np.ones(1, int)
        self.assertEqual(coat.thickness, .004)
        with self.assertRaisesRegex(solver.SolverError, 'Shirt: Pocket.*within 1 mm'):
            outfit.combine([('Shirt', pocket, False), ('Coat', coat, False)])

    def test_moving_holds_ignore_a_fabric_no_piece_uses(self):
        data = cloth()
        data.triangles = np.array([[0, 1, 2], [0, 2, 1]])
        data.triangle_fabric = np.zeros(2, int)
        data.layers = [0, 1]
        body = solver.Body(np.array([[-1., -1, 0], [1, -1, 0], [0, 1, 0]]), np.array([[0, 1, 2]]))
        before = Motion(data, [body], .001).holds.offsets
        data.fabrics.append(Fabric('fabric-2', 'Unused wool', thickness=.004))
        np.testing.assert_array_equal(Motion(data, [body], .001).holds.offsets, before)
        np.testing.assert_allclose(before[:, 2], .001+data.fabrics[0].thickness+.0015)

    def test_new_solver_fields_cannot_silently_disappear(self):
        future = make_dataclass('FutureCloth', [('new_force', list, None)], bases=(solver.ClothInput,))
        with patch.object(outfit, 'ClothInput', future):
            with self.assertRaisesRegex(RuntimeError, 'every ClothInput field'):
                outfit.combine([('Shirt', cloth(), False), ('Jacket', cloth(), False)])

    def test_missing_masses_are_zero_and_all_zero_masses_stay_optional(self):
        a, b = cloth(), cloth()
        a.point_masses = []
        data, _ = outfit.combine([('Shirt', a, False), ('Jacket', b, False)])
        self.assertEqual(data.point_masses, [0., 0., 0., .01, 0., .02])
        b.point_masses = []
        data, _ = outfit.combine([('Shirt', a, False), ('Jacket', b, False)])
        self.assertEqual(data.point_masses, [])

    def test_animation_uses_each_garments_own_transform_for_pins_and_frozen_cloth(self):
        data, regions = outfit.combine([('Shirt', cloth(), False), ('Jacket', cloth(), False)])
        data.frame_groups, data.frame_fraction = regions, .5
        data.frame_before = np.array([np.eye(4), np.eye(4)])
        data.frame_after = data.frame_before.copy()
        data.frame_after[0, :3, 3] = (1, 2, 3)
        data.frame_after[1, :3, 3] = (-2, 0, 1)
        motion = Motion(data, [], .001)
        ids, _, targets, frozen = motion.targets([], np.eye(4))
        np.testing.assert_array_equal(ids, np.arange(6))
        np.testing.assert_allclose(targets[:3], data.positions[:3]+(.5, 1, 1.5))
        np.testing.assert_allclose(targets[3:], data.positions[3:]+(-1, 0, .5))
        np.testing.assert_array_equal(frozen, targets)

    def test_recovery_refusal_names_the_garments(self):
        class Backend:
            def start(self, *args):
                raise solver.SolverError('Spread the layered pieces apart. seed crossing faces 20 / 34')
        backend = outfit.Backend(Backend(), ['Shirt', 'Jacket'])
        with self.assertRaises(solver.SolverError) as caught:
            backend.start()
        self.assertEqual(str(caught.exception), 'Shirt and Jacket: Move these garments apart.')

    def test_cached_cloth_targets_override_the_empty_only_in_the_kept_garment(self):
        data, regions = outfit.combine([('Shirt', cloth(), True), ('Jacket', cloth(), False)])
        data.cached_regions, data.frame_fraction = regions[:1], .25
        data.cached_before = data.positions.copy()
        data.cached_after = data.positions+(0, 0, 4)
        matrix = np.eye(4)
        matrix[:3, 3] = (2, 0, 0)
        _, _, _, frozen = Motion(data, [], .001).targets([], matrix)
        np.testing.assert_array_equal(frozen[:3], data.positions[:3]+(0, 0, 1))
        np.testing.assert_array_equal(frozen[3:], data.positions[3:]+(2, 0, 0))
