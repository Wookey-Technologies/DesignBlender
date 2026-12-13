# SPDX-License-Identifier: Apache-2.0
import copy
from collections import Counter
import unittest

import bpy
import numpy as np

import designblender
from designblender.blender import pattern_editor, state, store
from designblender.core import document, editing, mirror_sewing, mirroring, sewing, starters, stitches, symmetry
from designblender.core.document import Span
from test_starters import _make_shoulder_form, _simulate_short


def seam_key(seam):
    a, b = (tuple((s.edge, round(s.start, 9), round(s.end, 9)) for s in side) for side in (seam.a, seam.b))
    ar, br = (tuple((edge, end, start) for edge, start, end in reversed(side)) for side in (a, b))
    return min((a, b), (b, a), (ar, br), (br, ar))


class MirrorSewingTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        state.selection.clear()
        self.area = bpy.context.screen.areas[0]
        self.area.ui_type = pattern_editor.TREE_TYPE
        self.region = next(r for r in self.area.regions if r.type == "WINDOW")

    def call(self, name, **args):
        with bpy.context.temp_override(area=self.area, region=self.region):
            return getattr(bpy.ops.designblender, name)(**args)

    def garment(self, sewn=True):
        """A left front and a symmetric back with one shoulder sewn."""
        g = document.new_garment("g")
        self.fl = editing.add_rectangle(g, "Left Front", (0, 0), (.25, .6))
        self.back = editing.add_rectangle(g, "Back", (1, 0), (1.5, .6))
        symmetry.make_symmetric(g, self.back.id)
        sewing.add_seam(g, [Span(self.fl.outline[3].id)], [Span(self.back.outline[1].id, 1, 0)])
        self.root = store.create(bpy.context, g)
        bpy.context.scene.designblender.garment = self.root
        state.selection.clear()

    def select(self, *ids):
        state.garment(bpy.context)
        state.selection.clear()
        state.selection.update(ids)

    def load(self):
        return store.load(self.root)

    def test_whole_shirt_sewn_from_one_side_drapes_like_one_sewn_by_hand(self):
        form = _make_shoulder_form()
        by_hand = starters.draft("tshirt")
        for piece in by_hand.pieces:
            x, y, z = piece.placement.location
            piece.placement.location = x, y, z + 1.15
        root = store.create(bpy.context, by_hand)
        bpy.context.scene.designblender.garment = root
        one_side = copy.deepcopy(by_hand)
        one_side.seams.clear()
        sewn = 0
        for seam in by_hand.seams:
            if seam_key(seam) not in {seam_key(s) for s in one_side.seams}:
                mirror_sewing.sew(one_side, seam.a, seam.b)
                sewn += 1
        self.assertEqual((sewn, len(one_side.seams), len(by_hand.seams)), (6, 12, 12))
        self.assertEqual(Counter(map(seam_key, by_hand.seams)), Counter(map(seam_key, one_side.seams)))

        draped, sewing_gaps = [], []
        for garment in (by_hand, one_side):
            # Click order and which end was first do not change the sewing.
            garment.seams.sort(key=seam_key)
            for seam in garment.seams:
                seam.a, seam.b = ([Span(*span) for span in side] for side in seam_key(seam))
            store.save(root, garment)
            closed_at, positions, findings, _ = _simulate_short(form, root, close_steps=400, particle_distance=.032)
            print(f"shirt {len(draped)}: closed at {closed_at}; {[(f.label, f.count, f.message) for f in findings]}", flush=True)
            for finding in findings:
                if finding.label == "Open seams":
                    sewing_gaps.append(finding.detail['max_gap'])
                else:
                    self.assertEqual(finding.count, 0, f"{finding.label}: {finding.message}")
            draped.append(positions)
        distance = np.linalg.norm(draped[0] - draped[1], axis=1)
        print(f"shirt drapes differ by at most {distance.max() * 1000:.2f} mm, {distance.mean() * 1000:.2f} mm on average")
        self.assertLess(distance.max(), .03)
        self.assertLess(sewing_gaps[0], .004)
        self.assertLessEqual(sewing_gaps[1], sewing_gaps[0] + .002)

    def test_mirror_copy_sews_the_copy_and_undoing_the_switch_does_not(self):
        for on, count in ((True, 2), (False, 1)):
            self.garment()
            bpy.context.scene.designblender_mirror_sewing = on
            self.select(self.fl.id)
            self.assertEqual(self.call("mirror_copy"), {"FINISHED"})
            self.assertEqual(len(self.load().seams), count)

    def sewn_pair(self, on=True):
        self.garment()
        bpy.context.scene.designblender_mirror_sewing = True
        self.select(self.fl.id)
        self.call("mirror_copy")
        bpy.context.scene.designblender_mirror_sewing = on
        seam = self.load().seams[0]
        self.select(seam.id)
        return seam

    def test_commands_change_both_or_only_the_selected_seam(self):
        for on in (True, False):
            with self.subTest(on=on):
                seam = self.sewn_pair(on)
                self.call("toggle_seam")
                self.assertEqual([s.enabled for s in self.load().seams], [False, not on])
                self.call("toggle_seam")
                self.assertEqual([s.enabled for s in self.load().seams], [True, True])
                self.call("reverse_seam")
                self.assertEqual([s.b[0].start for s in self.load().seams], [0, 1 if on else 0])
                self.call("reverse_seam")
                with bpy.context.temp_override(area=self.area, region=self.region):
                    bpy.context.scene.designblender_seam.angle = 1.2
                    bpy.context.scene.designblender_seam.direction = 'valley'
                np.testing.assert_allclose([s.fold.angle for s in self.load().seams], [1.2, 1.2 if on else 0])
                self.assertEqual([s.fold.direction for s in self.load().seams], ['valley', 'valley' if on else 'mountain'])
                self.call("toggle_zipper")
                self.assertEqual([s.zipper is not None for s in self.load().seams], [True, on])
                with bpy.context.temp_override(area=self.area, region=self.region):
                    bpy.context.scene.designblender_zipper.closed = .5
                self.assertEqual([s.zipper and s.zipper.closed for s in self.load().seams], [.5, .5 if on else None])
                self.call("flip_zipper")
                self.assertEqual([s.a[0].start for s in self.load().seams], [1, 1 if on else 0])
                self.assertEqual(state.selection, {seam.id})
                self.call("delete")
                self.assertEqual(len(self.load().seams), 0 if on else 1)

    def test_toggle_follows_the_selected_seam_when_the_image_differs(self):
        self.sewn_pair()
        g = self.load()
        g.seams[1].enabled = False
        store.save(self.root, g)
        self.call("toggle_seam")
        self.assertEqual([s.enabled for s in self.load().seams], [False, False])

    def test_mirrored_seam_controls_work_in_the_3d_selection_view(self):
        seam = self.sewn_pair()
        self.area.ui_type = 'VIEW_3D'
        self.region = next(r for r in self.area.regions if r.type == 'WINDOW')
        self.assertEqual(self.call('toggle_zipper'), {'FINISHED'})
        with bpy.context.temp_override(area=self.area, region=self.region):
            bpy.context.scene.designblender_zipper.closed = .4
            bpy.context.scene.designblender_seam.angle = .7
        garment = self.load()
        self.assertEqual(garment.seams[0].zipper, garment.seams[1].zipper)
        self.assertAlmostEqual(garment.seams[0].zipper.closed, .4)
        np.testing.assert_allclose([s.fold.angle for s in garment.seams], [.7, .7])
        self.assertEqual(self.call('add_stitch'), {'FINISHED'})
        self.assertEqual([len(row.spans) for row in self.load().stitches], [2, 2])
        self.select(seam.id)
        self.assertEqual(self.call('toggle_seam'), {'FINISHED'})
        self.assertEqual([s.enabled for s in self.load().seams], [False, False])

    def test_topstitching_and_attachments(self):
        for on in (True, False):
            with self.subTest(on=on):
                self.sewn_pair(on)
                self.call("add_stitch")  # both sides of the selected seam
                rows = self.load().stitches
                self.assertEqual([len(s.spans) for s in rows], [2, 2] if on else [1, 1])
                hem = self.fl.outline[0].id
                self.select(hem)
                self.call("add_attachment", region="waist")
                held, = self.load().attachments
                self.assertEqual(len(held.spans), 2 if on else 1)
                self.call("delete")
                self.assertEqual(self.load().attachments, [])

    def test_both_seams_and_their_images_get_one_row_per_side(self):
        self.sewn_pair()
        self.select(*(s.id for s in self.load().seams))
        self.call("add_stitch")
        self.assertEqual([len(s.spans) for s in self.load().stitches], [2, 2])

    def test_marks_copied_separately_change_together(self):
        self.garment()
        g = self.load()
        row = stitches.add_stitch(g, [self.fl.outline[0].id])
        from designblender.core import attachments
        held = attachments.add_attachment(g, [self.fl.outline[0].id], "waist")
        mirroring.mirror_copy(g, [self.fl.id])
        store.save(self.root, g)
        for on in (True, False):
            bpy.context.scene.designblender_mirror_sewing = on
            with bpy.context.temp_override(area=self.area, region=self.region):
                self.select(row.id)
                bpy.context.scene.designblender_stitch.offset = 8 if on else 9
                self.select(held.id)
                bpy.context.scene.designblender_attachment.width = 40 if on else 50
            g = self.load()
            np.testing.assert_allclose([s.offset for s in g.stitches], [.008, .008] if on else [.009, .008])
            np.testing.assert_allclose([a.width for a in g.attachments], [.04, .04] if on else [.05, .04])

    def test_highlight(self):
        seam = self.sewn_pair()
        g = self.load()
        self.assertEqual(len({s.id for s in g.seams} - {seam.id}), 1)
        from designblender.blender import mirror_sewing as tool
        self.assertEqual(tool.highlighted(g), {s.id for s in g.seams} - {seam.id})
        image = g.seams[1]
        drawing = pattern_editor.build(g, {seam.id}, None, mirrored=tool.highlighted(g))
        color = pattern_editor.seam_color(image)
        self.assertEqual([width for _, width, shown in drawing.lines if shown == color], [5, 2, 5, 2])
        bpy.context.scene.designblender_mirror_sewing = False
        self.assertEqual(tool.highlighted(g), set())
        drawing = pattern_editor.build(g, {seam.id}, None, mirrored=tool.highlighted(g))
        self.assertEqual([width for _, width, shown in drawing.lines if shown == color], [3, 2, 3, 2])

    def test_fold_in_3d_uses_the_mirror_sewing_switch(self):
        from designblender.blender import fold_tools, shape_object
        from designblender.core.document import Placement
        seam = self.sewn_pair()
        g = self.load()
        for i, piece in enumerate(g.pieces):
            piece.placement = Placement(location=(0, 0, i))
        store.save(self.root, g)
        shape_object.sync(self.root, g)
        for on in (True, False):
            bpy.context.scene.designblender_mirror_sewing = on
            self.assertEqual(set(fold_tools._with_images(self.root, g, [seam.id])),
                             {s.id for s in g.seams} if on else {seam.id})

    def test_typing_a_self_mirrored_side_length_moves_both_ends(self):
        from types import SimpleNamespace
        from designblender.blender import sew_tools
        from designblender.core.picking import Hit
        self.garment()
        g = self.load()
        collar = editing.add_rectangle(g, "Collar", (2, 0), (2.5, .1))
        symmetry.make_symmetric(g, collar.id)
        seam = mirror_sewing.sew(g, [Span(collar.outline[0].id)], [Span(self.back.outline[2].id)])
        end = sewing.place_position(g, (collar.outline[0].id, 1))
        action = sew_tools.SeamEndDrag(g, Hit("a_end_handle", seam.id, collar.id, end))
        tool = SimpleNamespace(typed_length=lambda context: .3, ctrl=True)
        changed = action.apply(bpy.context, tool)
        moved = next(s for s in changed.seams if s.id == seam.id)
        self.assertAlmostEqual(sewing.side_length(changed, moved.a), .3)
        np.testing.assert_allclose([(s.start, s.end) for s in moved.a], [(.2, .8)])


if __name__ == "__main__":
    unittest.main()
