# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
import unittest

import numpy as np

from designblender.core import checks, sewing
from designblender.core.meshing import SeamChain
from designblender.core.seam_gaps import MAX_SEAM_GAP, SeamGaps, StallHistory
from designblender.export import sansar
from samples import two_panels


def chain(sid, a, b, fractions=None):
    return SeamChain(sid, np.array(a), np.array(b), np.array(fractions) if fractions is not None else None)


class SeamGapsTest(unittest.TestCase):
    def test_stall_clock_agrees_for_elapsed_time_and_displayed_steps(self):
        from designblender.solver.sewing import cloth_ticks
        for rate in (60, 110, 120, 150, 240):
            seconds = 0.
            for step in range(1, 30 * rate + 1):
                seconds += 1 / rate
                expected = step * 120 // rate
                self.assertEqual(cloth_ticks(seconds), expected)
                self.assertEqual(cloth_ticks(step / rate), expected)

    def test_live_sewing_waits_for_edges_but_keeps_surface_clearance(self):
        pocket = chain('pocket', [2], [3])
        pocket.gap = .0021
        measure = SeamGaps([chain('side', [0], [1]), pocket])
        positions = np.zeros((4, 3))
        positions[1, 2], positions[3, 2] = .0002, .0026
        self.assertFalse(measure.measure(positions).open.any())
        gaps = measure.measure(positions, sewing=True)
        self.assertEqual(measure.open_seams(gaps), {'side': .0002})
        history = StallHistory()
        for step in range(0, 601, 15):
            history.update(step, gaps)
        self.assertEqual(history.stalled.tolist(), [True, False])
        positions[1] = positions[0]
        self.assertFalse(history.update(615, measure.measure(positions, sewing=True)).any())

    def test_empty_surface_runs_have_no_seams_or_gaps(self):
        c = chain('empty', [], [])
        c.gap = .0021
        measure = SeamGaps([c], [[0, 1, 2]])
        self.assertEqual(measure.seams, [])
        self.assertEqual(measure.measure(np.zeros((3, 3))).widest, 0)

    def test_surface_gaps_follow_both_supporting_faces_and_count_sideways_slip(self):
        c = chain('pocket', [0, 1], [2, 3])
        c.gap = .0021
        triangles = np.array([[2, 3, 4], [3, 2, 5]])
        for side in (1, -1):
            with self.subTest(side=side):
                positions = np.array([[0., 0, 0], [1, 0, 0], [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 1]])
                normal = np.array([0, np.sin(np.pi/8), np.cos(np.pi/8)])
                positions[:2] = positions[2:4] + side*c.gap*normal
                measure = SeamGaps([c], triangles)
                self.assertFalse(measure.measure(positions).open.any())
                # A changed fold and rotation use the current supporting surface.
                positions[5, 2] = 0
                positions[:2] = positions[2:4] + (0, 0, side*c.gap)
                rotation = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
                positions = positions @ rotation.T
                self.assertFalse(measure.measure(positions).open.any())
                positions[:2] = positions[2:4] + np.array([.00204, 0, side*.0005]) @ rotation.T
                gaps = measure.measure(positions)
                self.assertTrue(gaps.open.all())
                self.assertAlmostEqual(gaps.widest, np.hypot(.00204, .0016))

    def test_two_internal_lines_use_the_lower_layer_as_the_support(self):
        c = chain('lining', [0, 1], [4, 5])
        c.gap = .0021
        positions = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0],
                              [0, 0, c.gap], [1, 0, c.gap], [0, 1, .5], [0, -1, -.5]])
        triangles = np.array([[0, 1, 2], [1, 0, 3], [4, 5, 6], [5, 4, 7]])
        layers = np.array([0]*4+[1]*4)
        measure = SeamGaps([c], triangles, layers)
        self.assertFalse(measure.measure(positions).open.any())
        positions[4:6, 2] *= -1
        self.assertTrue(measure.measure(positions).open.all(), 'The lining must stay on its chosen side')

    def test_surface_join_leaves_a_corner_held_by_ordinary_sewing_closed(self):
        for welded in (False, True):
            with self.subTest(welded=welded):
                c = chain('pocket', [2 if welded else 0, 1], [2, 3])
                c.gap = .0021
                positions = np.array([[0., 0, 0], [1, 0, c.gap], [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0]])
                triangles = np.array([[2, 3, 4], [3, 2, 5]])
                runs = [c] if welded else [chain('corner', [0], [2]), c]
                measure = SeamGaps(runs, triangles)
                self.assertFalse(measure.measure(positions).open.any())

    def test_the_shared_end_of_a_sewn_cuff_is_measured_over_its_first_edge(self):
        # A line round a six-sided sleeve. Both of its ends lie on one corner.
        count, radius, gap = 6, .04, .0045
        turn = 2*np.pi*(np.arange(count+1) % count)/count
        ring = np.column_stack((np.cos(turn), np.sin(turn), np.zeros(count+1)))
        sleeve = np.concatenate([radius*ring+(0, 0, z) for z in (-.02, 0, .02)])
        n = count+1
        triangles = np.array([t for y in range(2) for x in range(count) for v in [y*n+x]
                              for t in ((v, v+1, v+n+1), (v, v+n+1, v+n))])
        edges = np.arange(count)
        normals = np.column_stack((np.cos(turn[:-1]+np.pi/count), np.sin(turn[:-1]+np.pi/count), 0*edges))
        base = np.arange(n, 2*n)
        cuff = 3*n+np.arange(n)
        line = chain('cuff', cuff, base)
        line.gap = gap
        # Each point stands off the edge before it. Both ends share the first edge.
        points = np.concatenate((sleeve, sleeve[base]+gap*normals[np.r_[0, edges[:-1], 0]]))
        side, short = chain('sleeve', [0, n, 2*n], [count, n+count, 2*n+count]), chain('cuff ends', cuff[:1], cuff[-1:])
        for order in ([side, short, line], [line, side, short]):
            gaps = SeamGaps(order, triangles).measure(points)
            self.assertFalse(gaps.open.any())
            self.assertLess(gaps.widest, 1e-9)
        # The end can still slip off the sleeve.
        slipped = points.copy()
        slipped[cuff[[0, -1]], 2] += .003
        measure = SeamGaps([side, short, line], triangles)
        self.assertEqual(measure.open_seams(measure.measure(slipped)), {'cuff': measure.measure(slipped).widest})
        self.assertAlmostEqual(measure.measure(slipped).widest, .003)
        # Ends that are apart, or that nothing sews together, each keep their own edge.
        off = gap*np.linalg.norm(normals[0]-normals[-1])
        self.assertGreater(off, MAX_SEAM_GAP)
        loose = SeamGaps([line], triangles).measure(points)
        self.assertAlmostEqual(loose.widest, off)
        apart = points.copy()
        apart[cuff[-1]] = sleeve[base[-1]]+gap*normals[-1]
        self.assertNotIn('cuff', measure.open_seams(measure.measure(apart)))

    def test_two_pockets_do_not_become_a_shared_line_through_the_support(self):
        a, b = chain('outside', [0, 1], [2, 3]), chain('inside', [4, 5], [2, 3])
        a.gap = b.gap = .0065
        positions = np.array([[0, 0, .0065], [1, 0, .0065], [0, 0, 0], [1, 0, 0],
                              [0, 0, -.0065], [1, 0, -.0065]])
        measure = SeamGaps([a, b])
        self.assertFalse(measure.measure(positions).open.any())
        self.assertEqual(len(measure.pairs), 4)
        positions[0, 2] += .003
        self.assertEqual(set(measure.open_seams(measure.measure(positions))), {'outside'})

    def test_count_runs_once_and_share_the_exact_limit_with_checks_and_export(self):
        measure = SeamGaps([chain('seam-1', [0], [1]), chain('seam-1', [2], [3]),
                            chain('seam-2', [4], [5])])
        positions = np.zeros((6, 3))
        positions[1, 0], positions[3, 0], positions[5, 0] = .032, .001, MAX_SEAM_GAP
        gaps = measure.measure(positions)
        self.assertEqual(measure.summary(gaps), 'Sewing: 1 of 2 seams open, 32.0 mm')
        self.assertEqual(measure.open_seams(gaps), {'seam-1': .032})
        self.assertEqual(checks.MAX_SEAM_GAP, sansar.MAX_SEAM_GAP)
        self.assertFalse(gaps.open[1], 'A gap exactly at the limit is closed')
        positions[1, 0] = MAX_SEAM_GAP
        self.assertEqual(measure.summary(measure.measure(positions)), 'All seams are closed')
        positions[5, 0] = np.nextafter(MAX_SEAM_GAP, np.inf)
        self.assertTrue(measure.measure(positions).open[1])
        self.assertEqual(SeamGaps([]).summary(SeamGaps([]).measure(positions)), 'No seams to sew')

    def test_sewn_runs_exclude_disabled_unplaced_and_open_zipper_parts(self):
        garment = two_panels()
        first, second = garment.seams
        first.zipper = sewing.Zipper(closed=.3)
        second.enabled = False
        mesh = SimpleNamespace(chains=[chain(first.id, [0, 1, 2, 3], [4, 5, 6, 7], [0, .3, .6, 1]),
                                       chain(second.id, [8, 9], [10, 11])])
        # A seam with no meshed/placed pieces has no chain.
        garment.seams.append(type(first)('seam-999', first.a, first.b))
        measure = SeamGaps(sewing.sewn_runs(garment, mesh))
        positions = np.zeros((12, 3))
        positions[6:, 0] = 1
        self.assertEqual(measure.seams, [first.id])
        self.assertEqual(measure.summary(measure.measure(positions)), 'All seams are closed')
        first.zipper.closed = 0
        self.assertEqual(SeamGaps(sewing.sewn_runs(garment, mesh)).seams, [])

    def test_partial_and_gathered_runs_measure_pairs_instead_of_whole_edges(self):
        # Unequal sampling can pair several vertices to one on the short side.
        chains = [chain('seam-1', [1, 2, 3], [5, 5, 6]), chain('seam-1', [3, 4], [6, 7])]
        measure = SeamGaps(chains)
        positions = np.zeros((9, 3))
        positions[[0, 8], 0] = 10  # the unsewn ends do not count
        self.assertFalse(measure.measure(positions).open.any())
        positions[2, 1] = .004
        gaps = measure.measure(positions)
        finding = checks.check_open_seams(positions, chains)
        self.assertEqual(finding.count, 1)
        self.assertEqual(finding.detail['seams'], measure.open_seams(gaps))
        self.assertAlmostEqual(gaps.widest, .004)
        self.assertTrue(any(set(pair) == {1, 2} for pair in measure.pairs), 'Gathered points meet as one group')

    def test_frozen_targets_can_conflict_through_a_free_corner_but_not_a_surface_stitch(self):
        pocket = chain('pocket', [2], [3])
        pocket.gap = .0021
        measure = SeamGaps([chain('top', [0], [1]), chain('side', [1], [2]), pocket])
        points = np.zeros((4, 3))
        points[:, 2] = [0., .001, .002, .0041]
        locked = np.array([True, False, True, True])
        self.assertTrue(measure.conflicting_locks(points, locked, 2e-7))
        points[0] = points[2] + 1e-8
        self.assertFalse(measure.conflicting_locks(points, locked, 2e-7))

    def test_three_layers_check_the_outside_pair_and_attribute_both_seams(self):
        chains = [chain('seam-1', [0], [1]), chain('seam-2', [1], [2])]
        positions = np.array([[0, 0, 0], [.0015, 0, 0], [.003, 0, 0]])
        measure = SeamGaps(chains)
        gaps = measure.measure(positions)
        self.assertEqual(measure.open_seams(gaps), {'seam-1': .003, 'seam-2': .003})
        self.assertEqual(measure.pairs[gaps.distances > MAX_SEAM_GAP].tolist(), [[0, 2]])
        self.assertEqual(measure.drawing.tolist(), [[0, 0], [0, 1], [1, 1]])
        finding = checks.check_open_seams(positions, chains)
        self.assertEqual(finding.detail['seams'], measure.open_seams(gaps))
        self.assertEqual(finding.vertices.tolist(), [0, 2])
        self.assertEqual(checks.check_open_seams(positions, chains, max_gap=.003).count, 0)


class StallTest(unittest.TestCase):
    def setUp(self):
        self.measure = SeamGaps([chain('seam-1', [0, 1], [2, 3])])
        self.history = StallHistory()

    def update(self, step, gap, other=None, **kwargs):
        positions = np.zeros((4, 3))
        positions[2, 0], positions[3, 0] = gap, gap if other is None else other
        return bool(self.history.update(step, self.measure.measure(positions), **kwargs)[0])

    def test_stopped_then_moving_again_and_closed(self):
        for step in range(0, 601, 15):
            warned = self.update(step, .032)
            self.assertEqual(warned, step >= 600)
        self.assertTrue(self.update(601, .0319), 'Creeping is not closing')
        self.assertFalse(self.update(615, .031))
        self.assertFalse(self.update(630, .001))

    def test_slow_closing_and_a_stuck_widest_point_do_not_warn(self):
        for step in range(0, 1501, 15):
            self.assertFalse(self.update(step, .05 - step * 1e-5), step)
        self.history.reset()
        for step in range(0, 1501, 15):
            self.assertFalse(self.update(step, .05, .04 - step * 1e-5), step)

    def test_moving_apart_clears_without_flickering_then_can_warn_again(self):
        for step in range(0, 601, 15):
            self.update(step, .032)
        self.assertTrue(self.history.stalled[0])
        for step in range(615, 916, 15):
            self.assertFalse(self.update(step, .032 + (step - 600) * 1e-4), step)
        for step in range(930, 1501, 15):
            self.update(step, .0635)
        self.assertTrue(self.history.stalled[0])

    def test_creeping_warns(self):
        for step in range(0, 601, 15):
            warned = self.update(step, .04 - step * 1e-7)
        self.assertTrue(warned)

    def test_oscillating_without_net_closure_warns(self):
        for step in range(0, 601, 15):
            warned = self.update(step, .032 + .0001 * np.sin(2 * np.pi * step / 120))
        self.assertTrue(warned)

    def test_drag_fit_gravity_and_pin_epochs_restart_the_observation(self):
        for revision in range(5):
            start = revision * 1000
            for step in range(start, start + 601, 15):
                warned = self.update(step, .032, revision=revision)
                self.assertEqual(warned, step == start + 600)
            self.assertFalse(self.update(start + 615, .032, revision=revision, busy=True))

    def test_irregular_polls_use_steps_and_duplicate_polls_do_not_age_history(self):
        for step in range(0, 1000, 31):
            self.update(step, .032)
        self.assertTrue(self.update(1000, .032))
        for _ in range(50):
            self.assertFalse(self.update(1001, .032, revision=1))
        self.history.reset()
        for step in (0, 300, 700, 1100):
            self.assertFalse(self.update(step, .032), 'Too few observations')
