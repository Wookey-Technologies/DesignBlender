# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import bpy
import numpy as np
from mathutils import Matrix

import designblender
from designblender.blender import fit, line_tools, pin_tools, select_panels, shape_object, state, store
from designblender.core import buttons, document as doc, editing, pins, shaping


class PinsBlenderTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        g = doc.new_garment('Pins')
        g.particle_distance = .04
        p = editing.add_rectangle(g, 'Panel', (-.1, -.15), (.1, .15))
        p.placement = doc.Placement(location=(.2, .1, .8))
        pins.add(g, p.id, (.02, .03), target=(.2, .3, .8))
        pins.add(g, p.id, (-.02, .03), hold='body', target=(-.2, .3, .8), enabled=False)
        pins.add(g, p.id, (0, -.05))
        self.expected = g
        self.created = store.create(bpy.context, g)
        bpy.context.scene.designblender.garment = self.created

    def root(self):
        return store.roots(bpy.context.scene)[0]

    def test_selection_pin_panel_reuses_line_and_edge_choices(self):
        from designblender.core import lines
        g = store.load(self.root())
        line = lines.add_line(g, g.pieces[0].id, [(0, 0), (.05, .05)])
        store.save(self.root(), g)
        state.selection.clear()
        state.selection.add(line)
        self.addCleanup(state.selection.clear)
        panel = next(cls for cls in select_panels._CLASSES if 'pattern_pins' in cls.__name__)
        layout = mock.Mock()
        edges, internal = mock.Mock(), mock.Mock()
        layout.row.side_effect = [edges, internal]
        with mock.patch.object(pin_tools, '_paths', wraps=pin_tools._paths) as paths, \
             mock.patch.object(line_tools, '_selected_lines', wraps=line_tools._selected_lines) as selected:
            self.assertTrue(panel.poll(bpy.context))
            panel.draw(mock.Mock(layout=layout), bpy.context)
            self.assertEqual(paths.call_count, 2)
            selected.assert_called_once()
        self.assertFalse(edges.enabled)
        self.assertTrue(internal.enabled)
        state.selection.clear()
        self.assertFalse(panel.poll(bpy.context))

    def world_targets(self):
        matrix = np.array(shape_object.world_matrix(self.root()))
        return {pin.id: np.array(pin.target) @ matrix[:3, :3].T + matrix[:3, 3]
                for p in store.load(self.root()).pieces for pin in p.pins if pin.target is not None}

    def test_apply_size_preserves_scene_targets_under_moved_rotated_parent(self):
        for factor in (.3, 3):
            root = self.root()
            parent = root.parent
            if parent is None:
                parent = bpy.data.objects.new('Rig', None)
                bpy.context.collection.objects.link(parent)
                root.parent = parent
                root.matrix_parent_inverse = Matrix.Translation((.3, -.2, .5)) @ Matrix.Rotation(.2, 4, 'X')
            parent.matrix_world = Matrix.Translation((2, -1, .4)) @ Matrix.Rotation(.7, 4, 'Z')
            root.rotation_euler = (.2, -.5, .3)
            root.location = (-.3, .2, 1)
            root.scale = (factor, factor * (1 + 1e-8), factor)
            bpy.context.view_layer.update()
            g = store.load(root)
            obj = shape_object.sync(root, g)
            shape_object.move(obj, shape_object.read(obj).positions + (.02, -.03, .04))
            bpy.context.view_layer.update()
            cloth, targets = shape_object.read(obj).positions, self.world_targets()
            shape_object.apply_size(root)
            for pin_id, target in self.world_targets().items():
                np.testing.assert_allclose(target, targets[pin_id], atol=1e-6)
            np.testing.assert_allclose(shape_object.read(obj).positions, cloth, atol=1e-6)
            after = store.load(root)
            np.testing.assert_allclose(after.pieces[0].pins[0].position,
                                       np.array(g.pieces[0].pins[0].position) * factor, atol=1e-9)
            self.assertEqual([pin.radius for pin in after.pieces[0].pins], [.01] * 3)
            self.assertIsNone(after.pieces[0].pins[2].target)
            self.assertEqual(after.pieces[0].pins[1].hold, 'body')
            self.assertFalse(after.pieces[0].pins[1].enabled)

    def test_apply_size_without_mesh_and_invalid_size_are_atomic(self):
        root = self.root()
        root.location = (2, -3, 1)
        root.rotation_euler = (.4, .5, .6)
        root.scale = (2, 2, 2)
        bpy.context.view_layer.update()
        targets = self.world_targets()
        shape_object.apply_size(root)
        for pin_id, target in self.world_targets().items():
            np.testing.assert_allclose(target, targets[pin_id], atol=1e-6)
        self.assertIsNone(shape_object.find(root))
        before = root[store.PROPERTY]
        shape_object.apply_size(root)
        self.assertEqual(root[store.PROPERTY], before)
        root.scale = (1, 2, 1)
        bpy.context.view_layer.update()
        with self.assertRaises(ValueError):
            shape_object.apply_size(root)
        self.assertEqual(root[store.PROPERTY], before)

    def test_fit_keeps_targets_in_scene_under_rotated_empty(self):
        root = self.root()
        root.location = (2, -3, 1)
        root.rotation_euler = (.4, .5, .6)
        bpy.context.view_layer.update()
        obj = shape_object.sync(root, store.load(root))
        shape = shape_object.read(obj)
        targets = self.world_targets()
        _, after, _ = fit.keep(root, 1.2)
        for before, pin in zip(self.expected.pieces[0].pins, after.pieces[0].pins):
            if before.target is None:
                self.assertIsNone(pin.target)
            else:
                np.testing.assert_allclose(pin.target, before.target)
            self.assertEqual(pin.radius, .01)
        for pin_id, target in self.world_targets().items():
            np.testing.assert_allclose(target, targets[pin_id], atol=1e-6)
        np.testing.assert_allclose(shape_object.read(obj).positions, shape.positions, atol=1e-6)

    def test_save_load_and_blend_reopen(self):
        self.assertEqual(store.load(self.root()), self.expected)
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder, 'pins.blend'))
            bpy.ops.wm.save_as_mainfile(filepath=path)
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.wm.open_mainfile(filepath=path)
            self.assertEqual(store.load(self.root()), self.expected)

    def test_undo_redo_add_edit_delete_and_apply_size(self):
        bpy.ops.ed.undo_push(message='Pins')
        g = store.load(self.root())
        extra = pins.add(g, g.pieces[0].id, (.04, -.04), target=(1, 2, 3))
        store.save(self.root(), g, 'Add pin')
        added = doc.dumps(g)
        pins.set(g, [extra.id, g.pieces[0].pins[0].id], radius=.02, hold='body', enabled=False)
        store.save(self.root(), g, 'Change pins')
        changed = doc.dumps(g)
        pins.delete(g, [extra.id])
        store.save(self.root(), g, 'Delete pin')
        deleted = doc.dumps(g)
        self.root().scale = (.3,) * 3
        bpy.context.view_layer.update()
        bpy.ops.ed.undo_push(message='Size')
        shape_object.apply_size(self.root())
        bpy.ops.ed.undo_push(message='Apply size')
        applied = self.root()[store.PROPERTY]
        for expected in (deleted, deleted, changed, added, doc.dumps(self.expected)):
            self.assertEqual(bpy.ops.ed.undo(), {'FINISHED'})
            self.assertEqual(self.root()[store.PROPERTY], expected)
        for expected in (added, changed, deleted, deleted, applied):
            self.assertEqual(bpy.ops.ed.redo(), {'FINISHED'})
            self.assertEqual(self.root()[store.PROPERTY], expected)

    def test_save_reports_removed_pins_buttons_and_released_buttons(self):
        root = self.root()
        g = store.load(root)
        p = g.pieces[0]
        other = editing.add_rectangle(g, 'Other', (.3, -.15), (.5, .15))
        hole = buttons.add(g, other.id, (0, 0), buttonhole=True)
        button = buttons.add(g, p.id, (0, 0))
        buttons.fasten(g, [button.id], [hole.id])
        gone = buttons.add(g, other.id, (.08, 0))
        pin = pins.add(g, other.id, (.08, 0))
        store.save(root, g)
        with mock.patch.object(store, 'bpy') as blender:
            report = blender.ops.designblender._fabric_report
            shaping.offset_outline(g, other.id, -.06)
            store.save(root, g)
            messages = [call.kwargs['message'] for call in report.call_args_list]
        self.assertIn(f'Removed pins: {pin.id}', messages)
        self.assertIn(f'Removed buttons and buttonholes: {gone.id}', messages)
        with mock.patch.object(store, 'bpy') as blender:
            report = blender.ops.designblender._fabric_report
            editing.delete_pieces(g, [other.id])
            store.save(root, g)
            messages = [call.kwargs['message'] for call in report.call_args_list]
        self.assertIn(f'Removed buttons and buttonholes: {hole.id}', messages)
        self.assertIn(f'Unfastened buttons: {button.id}', messages)


if __name__ == '__main__':
    unittest.main()
