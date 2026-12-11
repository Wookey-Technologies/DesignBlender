# SPDX-License-Identifier: Apache-2.0
import unittest

import numpy as np

from designblender.core import cloth_strokes as strokes, document, editing, lines, mirroring, shaping, sizes, symmetry
from samples import two_panels


def sheet(x=(0, .5), y=(0, .6), shift=(0, 0, 0)):
    flat = np.array([[(x[0], y[0]), (x[1], y[0]), (x[1], y[1])],
                     [(x[0], y[0]), (x[1], y[1]), (x[0], y[1])]])
    return flat, np.dstack((flat, np.zeros(flat.shape[:2]))) + shift


def projection(pieces, flats, corners, owners=None, matrix=None):
    return strokes.Projection(pieces, np.array(owners if owners is not None else [0]*len(flats)),
                              flats, corners, np.eye(4) if matrix is None else matrix)


class ClothStrokesTest(unittest.TestCase):
    def test_perspective_correct_flat_coordinates(self):
        flat = np.array([[(0, 0), (.4, 0), (0, .6)]])
        world = np.array([[(0, 0, 1), (1, 0, 3), (0, 1, 2)]])
        matrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, -.1], [0, 0, 1, 0]], float)
        weights = np.array([[.6, .2, .2], [.2, .4, .4]])
        points = weights @ world[0]
        screen = points[:, :2] / points[:, 2:]
        path, = projection(['piece'], flat, world, matrix=matrix).trace(*screen)
        np.testing.assert_allclose(path.flat, weights @ flat[0], atol=1e-12)
        np.testing.assert_allclose(path.world, points, atol=1e-12)

    def test_subpixel_fold_keeps_the_flat_bends_within_half_a_millimeter(self):
        flat, world = [], []
        screen_x, flat_x, bend = [0, .2, .20001, .4], [0, .1, .3, .4], [0, .02, -.02, 0]
        for i in range(3):
            a, b = sheet((screen_x[i], screen_x[i+1]), (-.1, .1))
            b[:, :, 2] = np.where(b[:, :, 0] == screen_x[i], i*.01, (i+1)*.01)
            a[:, :, 0] = np.where(a[:, :, 0] == screen_x[i], flat_x[i], flat_x[i+1])
            a[:, :, 1] += np.where(a[:, :, 0] == flat_x[i], bend[i], bend[i+1])
            flat.extend(a)
            world.extend(b)
        path, = projection(['piece'], np.array(flat), np.array(world)).trace((0, 0), (.4, 0))
        expected = np.column_stack((flat_x, bend))
        simple = strokes._simplify(path.flat)
        for point in expected:
            a, step = simple[:-1], np.diff(simple, axis=0)
            t = np.clip(((point-a)*step).sum(axis=1) / (step*step).sum(axis=1), 0, 1)
            self.assertLess(np.linalg.norm(a+t[:, None]*step-point, axis=1).min(), .0005)
        self.assertGreater(len(simple), 2, 'the fold was flattened between clicks')

    def test_sewn_crossing_makes_one_attached_line_per_piece_ready_to_cut(self):
        g = two_panels()
        a, b = g.pieces
        g.seams[:] = g.seams[:1]
        g.seams[0].b[0] = document.Span(b.outline[3].id, 1, 0)
        f, w = sheet()
        p = projection([a.id, b.id], np.concatenate((f, f)), np.concatenate((w, w + (.5, 0, 0))), [0, 0, 1, 1])
        paths = p.trace((-.1, .3), (1.1, .3))
        self.assertEqual([path.piece for path in paths], [a.id, b.id])
        plans = strokes.pattern_paths(g, paths)
        chosen = [strokes.add_line(g, pid, places) for pid, places in plans]
        self.assertEqual(len(chosen), 2)
        for piece, line in zip(g.pieces, chosen):
            internal = next(l for l in piece.lines if l.id == line)
            self.assertIn(internal.edges[0].start, {e.start for e in piece.outline})
            self.assertIn(internal.edges[-1].end, {e.start for e in piece.outline})
        for line in chosen:
            shaping.cut(g, line)
        self.assertEqual(len(g.pieces), 4)
        document.validate(g)

    def test_unsewn_and_disabled_seams_cannot_connect_separate_pieces(self):
        g = two_panels()
        a, b = g.pieces
        paths = [strokes.Path(a.id, np.array([[.2, .3], [.5, .3]]), np.zeros((2, 3))),
                 strokes.Path(b.id, np.array([[0, .3], [.2, .3]]), np.zeros((2, 3)))]
        for sewn in (False, True):
            g.seams[:] = [document.Seam('seam', [document.Span(a.outline[1].id)], [document.Span(b.outline[3].id)], enabled=sewn)]
            if sewn:
                self.assertEqual(len(strokes.pattern_paths(g, paths)), 2)
            else:
                with self.assertRaisesRegex(editing.EditError, 'unsewn'):
                    strokes.pattern_paths(g, paths)
        g.seams.clear()
        with self.assertRaisesRegex(editing.EditError, 'unsewn'):
            strokes.pattern_paths(g, paths)

    def test_sewn_panels_must_meet_on_the_cloth_before_a_stroke_can_cross(self):
        g = two_panels()
        a, b = g.pieces
        g.seams[:] = [document.Seam('seam', [document.Span(a.outline[1].id)], [document.Span(b.outline[3].id)])]
        f, w = sheet()
        for gap in (.0015, .3):
            with self.subTest(gap=gap):
                project = projection([a.id, b.id], np.concatenate((f, f)),
                                     np.concatenate((w, w + (.5 + gap, 0, 0))), [0, 0, 1, 1])
                paths = project.trace((.1, .3), (1.2, .3))
                if gap < .002:
                    self.assertEqual(len(strokes.pattern_paths(g, paths)), 2)
                else:
                    with self.assertRaisesRegex(editing.EditError, 'open seam'):
                        strokes.pattern_paths(g, paths)

    def test_symmetric_internal_junction_stays_on_its_intended_path(self):
        g = document.new_garment('Symmetric back')
        p = editing.add_rectangle(g, 'Back', (-.3, -.4), (.3, .4))
        symmetry.make_symmetric(g, p.id)
        existing = lines.add_line(g, p.id, [(.1, -.2), (.1, .2)])
        edge = next(l for l in p.lines if l.id == existing).edges[0].id
        drawn = strokes.add_line(g, p.id, [(edge, .5), (.2, .1)])
        line = next(l for l in p.lines if l.id == drawn)
        np.testing.assert_allclose(p.points[line.edges[0].start], (.1, 0), atol=1e-12)
        self.assertEqual(len(next(l for l in p.lines if l.id == existing).edges), 2)
        image = next(l for l in p.lines if l.id == p.symmetry[drawn])
        np.testing.assert_allclose(p.points[image.edges[-1].end], (-.1, 0), atol=1e-12)
        document.validate(g)

    def test_mirror_equivalent_stroke_plans_apply_once_in_every_size(self):
        g = document.new_garment('Linked fronts')
        a = editing.add_rectangle(g, 'Left front', (-.2, -.3), (.2, .3))
        b, = mirroring.mirror_copy(g, [a.id])
        pair = g.pairs[0]
        edge = a.outline[1].id
        g.seams.append(document.Seam(g.new_id('seam'), [document.Span(edge)], [document.Span(pair.match[edge])]))
        sizes.from_percent(g, {'Small': 90, 'Large': 110})
        paths = [strokes.Path(a.id, np.array([[-.2, 0], [.2, 0]]), np.array([[-.4, 0, 0], [0, 0, 0]])),
                 strokes.Path(b.id, np.array([[-.2, 0], [.2, 0]]), np.array([[0, 0, 0], [.4, 0, 0]]))]
        plans = strokes.pattern_paths(g, paths)
        for pid, places in plans:
            strokes.add_line(g, pid, places)
        for name in ('Base', 'Small', 'Large'):
            view = sizes.at_size(g, name)
            self.assertEqual([len(p.lines) for p in view.pieces], [1, 1])
            document.validate(view)
        sizes.validate(g)

    def test_a_body_or_other_cloth_in_front_leaves_a_gap(self):
        flat, world = sheet()
        cover, solid = sheet((.2, .3), shift=(0, 0, -.1))
        p = projection(['piece', None], np.concatenate((flat, cover)), np.concatenate((world, solid)), [0, 0, 1, 1])
        paths = p.trace((.1, .3), (.4, .3))
        self.assertEqual(len(paths), 2)
        np.testing.assert_allclose(paths[0].flat[-1], (.2, .3), atol=1e-10)
        np.testing.assert_allclose(paths[1].flat[0], (.3, .3), atol=1e-10)

    def test_depth_order_changes_inside_a_triangle_where_a_body_crosses_cloth(self):
        flat, world = sheet()
        cover = world.copy()
        cover[:, :, 2] = cover[:, :, 0] - .25
        p = projection(['piece', None], np.concatenate((flat, flat)), np.concatenate((world, cover)), [0, 0, 1, 1])
        path, = p.trace((.1, .3), (.4, .3))
        np.testing.assert_allclose(path.flat[[0, -1]], ((.25, .3), (.4, .3)), atol=1e-10)

    def test_joining_preview_does_not_change_committed_paths(self):
        path = strokes.Path('piece', np.array([[0, 0], [.1, 0]]), np.array([[0, 0, 0], [.1, 0, 0]]))
        next_path = strokes.Path('piece', np.array([[.1, 0], [.2, .1]]), np.array([[.1, 0, 0], [.2, .1, 0]]))
        preview = strokes.join(strokes.join([], [path]), [next_path])
        self.assertEqual(len(preview), 1)
        self.assertEqual(len(preview[0].flat), 3)
        self.assertEqual(len(path.flat), 2)

    def test_roundoff_gaps_in_a_pocket_do_not_leave_fragments_on_the_front(self):
        base, base_world = sheet()
        left, left_world = sheet((.1, .2), shift=(0, 0, -.01))
        right, right_world = sheet((.200000002, .3), shift=(0, 0, -.01))
        p = projection(['front', 'pocket'], np.concatenate((base, left, right)),
                       np.concatenate((base_world, left_world, right_world)), [0, 0, 1, 1, 1, 1])
        paths = p.trace((.05, .3), (.4, .3))
        self.assertEqual([p.piece for p in paths], ['front', 'pocket', 'front'])
        np.testing.assert_allclose(paths[1].flat[[0, -1]], ((.1, .3), (.3, .3)), atol=1e-8)

    def test_internal_sewing_line_junction_and_shared_sizes(self):
        g = two_panels()
        p = g.pieces[0]
        existing = lines.add_line(g, p.id, [(.1, .1), (.1, .5)])
        edge = next(l for l in p.lines if l.id == existing).edges[0].id
        sizes.from_percent(g, {'Small': 90, 'Large': 110})
        drawn = strokes.add_line(g, p.id, [(edge, .5), (.3, .3)])
        for name in ('Base', 'Small', 'Large'):
            view = sizes.at_size(g, name)
            piece = view.piece(p.id)
            old = next(l for l in piece.lines if l.id == existing)
            new = next(l for l in piece.lines if l.id == drawn)
            self.assertEqual(new.edges[0].start, old.edges[0].end)
            self.assertEqual(len(old.edges), 2)
            document.validate(view)
        sizes.validate(g)

    def test_degenerate_behind_camera_and_empty_strokes_are_ignored(self):
        flat, world = sheet()
        world[:] = 0
        self.assertEqual(projection(['piece'], flat, world).trace((0, .3), (.5, .3)), [])
        self.assertEqual(projection(['piece'], flat, world).trace((0, 0), (0, 0)), [])
        camera = np.eye(4)
        camera[3, 3] = -1
        self.assertEqual(projection(['piece'], flat, world, matrix=camera).trace((0, 0), (.5, .3)), [])
        with self.assertRaisesRegex(editing.EditError, 'visible cloth'):
            strokes.pattern_paths(two_panels(), [])


if __name__ == '__main__':
    unittest.main()
