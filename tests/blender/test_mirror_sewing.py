# SPDX-License-Identifier: Apache-2.0
import copy
import unittest

import bpy
import numpy as np

import designblender
from designblender.blender import pattern_editor, state, store
from designblender.core import document, editing, mirror_sewing, mirroring, sewing, stitches, symmetry
from designblender.core.document import Span
from test_placement_tools import make_standing_body
from test_starters import _simulate_short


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
        human = make_standing_body("Human")
        human.select_set(True)
        bpy.context.view_layer.objects.active = human
        human.data.remesh_voxel_size = .025
        bpy.ops.object.voxel_remesh()
        bpy.context.scene.designblender.body = human
        self.assertEqual(bpy.ops.designblender.add_starter(kind="tshirt"), {"FINISHED"})
        root = state.root(bpy.context)
        by_hand = store.load(root)
        one_side = copy.deepcopy(by_hand)
        one_side.seams.clear()
        sewn = 0
        for seam in by_hand.seams:
            if not any(mirror_sewing._relation(seam.a, seam.b, s) for s in one_side.seams):
                mirror_sewing.sew(one_side, seam.a, seam.b)
                sewn += 1
        self.assertEqual((sewn, len(one_side.seams), len(by_hand.seams)), (6, 12, 12))
        for seam in by_hand.seams:
            self.assertEqual(sum(mirror_sewing._relation(seam.a, seam.b, s) is not None for s in one_side.seams), 1)

        draped = []
        for garment in (by_hand, one_side):
            store.save(root, garment)
            closed_at, positions, findings = _simulate_short(human, root, particle_distance=.032)
            self.assertIsNotNone(closed_at)
            for finding in findings:
                self.assertEqual(finding.count, 0, f"{finding.label}: {finding.message}")
            draped.append(positions)
        distance = np.linalg.norm(draped[0] - draped[1], axis=1)
        print(f"shirt drapes differ by at most {distance.max() * 1000:.2f} mm, {distance.mean() * 1000:.2f} mm on average")
        self.assertLess(distance.max(), .03)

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
        bpy.context.scene.designblender_mirror_sewing = False
        self.assertEqual(tool.highlighted(g), set())


if __name__ == "__main__":
    unittest.main()
