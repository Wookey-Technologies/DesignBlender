# SPDX-License-Identifier: Apache-2.0
import copy
import unittest

import bpy
import numpy as np

import designblender
from designblender.blender import mirror_tools, pattern_editor, shape_object, state, store
from designblender.core import document, editing, mirroring, placement


class MirrorToolsTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        self.area = bpy.context.screen.areas[0]
        self.area.ui_type = pattern_editor.TREE_TYPE
        self.region = next(r for r in self.area.regions if r.type == "WINDOW")
        self.g = document.new_garment("Mirror")
        self.a = editing.add_polygon(self.g, "Left Front", [(0, 0), (.3, .02), (.25, .4), (.04, .35)])
        self.a.placement = document.Placement(location=(.25, 0, 1))

    def save(self):
        self.root = store.create(bpy.context, self.g)
        bpy.context.scene.designblender.garment = self.root
        state.selection.clear()
        state.selection.add(self.a.id)
        return self.root

    def call(self, name, **args):
        with bpy.context.temp_override(area=self.area, region=self.region):
            return getattr(bpy.ops.designblender, name)(**args)

    def independent(self, move_frame):
        self.b = mirroring.mirror_copy(self.g, [self.a.id])[0]
        self.b.placement = document.Placement(location=(-.25, 0, 1))
        mirroring.unpair(self.g, [self.a.id])
        if move_frame:
            rotation = editing._rotation(.6)
            self.b.points = {i: editing._vec(rotation @ p + (.1, -.05)) for i, p in self.b.points.items()}
        self.save()
        obj = shape_object.sync(self.root, self.g)
        shape_object.move(obj, shape_object.read(obj).positions + (0, 0, .3))
        return shape_object.read(obj)

    def test_copy_placement_selection_and_drape(self):
        self.save()
        obj = shape_object.sync(self.root, self.g)
        shape_object.move(obj, shape_object.read(obj).positions + (0, 0, .2))
        before = shape_object.read(obj)
        self.assertEqual(self.call("mirror_copy"), {"FINISHED"})
        g = store.load(self.root)
        b = g.pieces[1]
        self.assertEqual(state.selection, {b.id})
        self.assertEqual(b.placement.location, (-.25, 0, 1))
        after = shape_object.read(shape_object.find(self.root))
        own = after.vertex_piece == after.pieces.index(self.a.id)
        np.testing.assert_array_equal(after.positions[own], before.positions)
        other = after.vertex_piece == after.pieces.index(b.id)
        np.testing.assert_allclose(after.positions[other], placement.positions(g, b, after.rest[other]), atol=1e-7)
        document.validate(g)

    def test_pair_resets_only_changed_frame(self):
        for move_frame in (False, True):
            with self.subTest(move_frame=move_frame):
                before = self.independent(move_frame)
                state.selection.add(self.b.id)
                self.assertEqual(self.call("pair_pieces", source_id=self.a.id), {"FINISHED"})
                g = store.load(self.root)
                after = shape_object.read(shape_object.find(self.root))
                for piece in g.pieces:
                    own = after.vertex_piece == after.pieces.index(piece.id)
                    if piece.id == self.b.id and move_frame:
                        expected = placement.positions(g, piece, after.rest[own])
                    else:
                        expected = before.positions[before.vertex_piece == before.pieces.index(piece.id)]
                    np.testing.assert_allclose(after.positions[own], expected, atol=1e-7)

    def test_fields_rematch_selected_source_and_copy_placement(self):
        self.independent(False)
        state.selection.add(self.b.id)
        self.call("pair_pieces", source_id=self.a.id)
        state.selection.clear()
        state.selection.add(self.b.id)
        with bpy.context.temp_override(area=self.area, region=self.region):
            settings = bpy.context.scene.designblender_mirror
            self.assertTrue(settings.shape)
            settings.shape = False
            g = store.load(self.root)
            self.assertEqual(g.pairs[0].match, {})
            editing.transform_points(g, [g.piece(self.b.id).outline[0].start], (.015, .01))
            store.save(self.root, g)
            settings.shape = True
            g = store.load(self.root)
            self.assertTrue(g.pairs[0].shape)
            pair = g.pairs[0]
            for a, b in pair.match.items():
                if a in g.piece(self.a.id).points:
                    np.testing.assert_allclose(g.piece(self.a.id).points[a],
                                               np.array(g.piece(self.b.id).points[b]) * (-1, 1))
            settings.placement = False
            g = store.load(self.root)
            g.piece(self.b.id).placement.location = (-.5, .2, 1.1)
            store.save(self.root, g)
            settings.placement = True
            g = store.load(self.root)
            self.assertEqual(g.piece(self.a.id).placement.location, (.5, .2, 1.1))
            settings.shape = False
            settings.placement = False
            settings.shape = True
            pair, = store.load(self.root).pairs
            self.assertEqual((pair.shape, pair.placement), (True, False))

    def test_edit_mode_refuses_without_changing_document_or_shape(self):
        self.independent(True)
        obj = shape_object.find(self.root)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        before = self.root[store.PROPERTY]
        shape = shape_object.read(obj)
        bpy.ops.object.mode_set(mode="EDIT")
        try:
            self.assertEqual(self.call("mirror_copy"), {"CANCELLED"})
            state.selection.add(self.b.id)
            self.assertEqual(self.call("pair_pieces", source_id=self.a.id), {"CANCELLED"})
            self.assertEqual(self.root[store.PROPERTY], before)
        finally:
            bpy.ops.object.mode_set(mode="OBJECT")
        np.testing.assert_array_equal(shape_object.read(obj).positions, shape.positions)

    def test_edit_mode_refuses_relink_fields(self):
        self.independent(True)
        state.selection.add(self.b.id)
        self.call("pair_pieces", source_id=self.a.id)
        state.selection.clear()
        state.selection.add(self.a.id)
        with bpy.context.temp_override(area=self.area, region=self.region):
            settings = bpy.context.scene.designblender_mirror
            settings.shape = False
            before = self.root[store.PROPERTY]
            obj = shape_object.find(self.root)
            bpy.context.view_layer.objects.active = obj
            obj.select_set(True)
            bpy.ops.object.mode_set(mode="EDIT")
            try:
                settings.shape = True
                self.assertEqual(self.root[store.PROPERTY], before)
            finally:
                bpy.ops.object.mode_set(mode="OBJECT")
            settings.shape = True
            settings.placement = False
            before = self.root[store.PROPERTY]
            bpy.ops.object.mode_set(mode="EDIT")
            try:
                settings.placement = True
                self.assertEqual(self.root[store.PROPERTY], before)
            finally:
                bpy.ops.object.mode_set(mode="OBJECT")

    def test_refusal_and_unpair(self):
        self.independent(False)
        g = store.load(self.root)
        editing.split_edge(g, self.b.outline[0].id, .5)
        store.save(self.root, g)
        state.selection.add(self.b.id)
        before = self.root[store.PROPERTY]
        self.assertEqual(self.call("pair_pieces", source_id=self.a.id), {"CANCELLED"})
        self.assertEqual(self.root[store.PROPERTY], before)
        store.save(self.root, self.g)
        self.call("pair_pieces", source_id=self.a.id)
        before = copy.deepcopy(store.load(self.root).pieces)
        self.assertEqual(self.call("unpair"), {"FINISHED"})
        self.assertEqual(store.load(self.root).pairs, [])
        self.assertEqual(store.load(self.root).pieces, before)

    def test_partner_tint_only_for_one_selected_side(self):
        self.b = mirroring.mirror_copy(self.g, [self.a.id])[0]
        for selection, count in (({self.a.id}, 1), ({self.b.id}, 1),
                                 ({self.a.id, self.b.id}, 0), (set(), 0)):
            drawing = pattern_editor.build(self.g, selection, None)
            self.assertEqual(sum(color == pattern_editor._PARTNER for _, _, color in drawing.lines), count)

    def test_alt_d_binding_is_unique_and_panel_follows_piece(self):
        keys = bpy.context.window_manager.keyconfigs
        for config in (keys.default, keys.addon):
            for keymap in config.keymaps:
                if keymap.name == "Node Editor":
                    matches = [k.idname for k in keymap.keymap_items if k.type == "D" and k.alt
                               and not (k.shift or k.ctrl or k.oskey)]
                    self.assertEqual(matches, ["designblender.mirror_copy"] if config == keys.addon else [])
        inspector = bpy.types.DESIGNBLENDER_PT_selected_item
        self.assertEqual(inspector.bl_parent_id, "DESIGNBLENDER_PT_garment")
        self.assertLess(bpy.types.DESIGNBLENDER_PT_garment.bl_order, mirror_tools.DESIGNBLENDER_PT_mirror.bl_order)
        self.assertLess(mirror_tools.DESIGNBLENDER_PT_mirror.bl_order, bpy.types.DESIGNBLENDER_PT_fabric.bl_order)
