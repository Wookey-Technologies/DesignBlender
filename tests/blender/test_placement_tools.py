# SPDX-License-Identifier: Apache-2.0
import math
import os
import tempfile
import unittest
from unittest.mock import Mock, patch

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix

import designblender
from designblender.blender import body, drape_record, placement_tools, shape_object, state, store
from designblender.core import body_guides, document, editing, placement
from designblender.core.document import Guide, Pair, Placement


def _add_capsule(bm, p0, p1, r0, r1, segments=16):
    """Append a closed tapered cylinder with hemispherical-ish caps to `bm`."""
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    vec = p1 - p0
    length = float(np.linalg.norm(vec))
    z_axis = vec / length
    ref = np.array([1.0, 0.0, 0.0]) if abs(z_axis[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    x_axis = np.cross(ref, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    rot = np.column_stack([x_axis, y_axis, z_axis])
    mid = 0.5 * (p0 + p1)
    mat = Matrix.Identity(4)
    for r in range(3):
        for c in range(3):
            mat[r][c] = float(rot[r, c])
        mat[r][3] = float(mid[r])
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=True,
        segments=segments,
        radius1=r0,
        radius2=r1,
        depth=length,
        matrix=mat,
    )


def make_standing_body(name="Body", facing_y=1, *, wrist_x=.44):
    """Build a closed standing mannequin mesh facing +Y or -Y (meters, Z up)."""
    bm = bmesh.new()
    # Torso (crotch z=0.84 to shoulders z=1.46)
    _add_capsule(bm, (0, 0, 0.82), (0, 0, 1.46), 0.16, 0.19)
    # Shoulders bar so arms connect cleanly
    _add_capsule(bm, (-0.23, 0, 1.40), (0.23, 0, 1.40), 0.07, 0.07)
    # Neck and head
    _add_capsule(bm, (0, 0, 1.45), (0, 0, 1.56), 0.06, 0.055)
    bmesh.ops.create_uvsphere(
        bm, u_segments=16, v_segments=10, radius=0.105,
        matrix=Matrix.Translation((0, 0, 1.66)),
    )
    # Arms angled down in A-pose
    for side in (-1, 1):
        _add_capsule(bm, (side * 0.21, 0, 1.41), (side * wrist_x, 0, 0.88), 0.055, 0.04)
    # Legs from hip to ankle
    for side in (-1, 1):
        _add_capsule(bm, (side * 0.09, 0, 0.88), (side * 0.09, 0, 0.05), 0.075, 0.045)
        # Feet: toes reach further from ankle (y=0) in facing_y direction than heels
        toe_center_y = facing_y * 0.06
        mat = Matrix.Translation((side * 0.09, toe_center_y, 0.025)) @ Matrix.Diagonal((0.08, 0.22, 0.05, 1.0))
        bmesh.ops.create_cube(bm, size=1.0, matrix=mat)

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.update()
    return obj


def make_remeshed_body(scale=1., degrees=0., location=(.4, -.2, 0.), wrist_x=.44):
    human = make_standing_body('Mannequin', facing_y=-1, wrist_x=wrist_x)
    human.data.remesh_voxel_size = .018
    bpy.context.view_layer.objects.active = human
    human.select_set(True)
    bpy.ops.object.voxel_remesh()
    human.rotation_euler.z = math.radians(degrees)
    human.scale = (scale,) * 3
    human.location = location
    bpy.context.view_layer.update()
    bpy.context.scene.designblender.body = human
    return human


def make_garment_with_two_rectangles():
    garment = document.new_garment("Shirt")
    garment.particle_distance = 0.04
    front = editing.add_rectangle(garment, "Front", (-0.15, -0.20), (0.15, 0.20))
    back = editing.add_rectangle(garment, "Back", (0.25, -0.20), (0.55, 0.20))
    root = store.create(bpy.context, garment)
    bpy.context.scene.designblender.garment = root
    return root, front.id, back.id


def make_paired_garment():
    """Garment with two shape- and placement-linked mirrored sleeves."""
    garment = document.new_garment("Paired")
    garment.particle_distance = 0.04
    left = editing.add_polygon(
        garment, "Left", [(-0.08, -0.12), (0.10, -0.10), (0.06, 0.12), (-0.08, 0.12)])
    right = editing.duplicate_pieces(garment, [left.id], (0.3, 0.0))[0]
    right.name = "Right"
    match = {}
    for a_id, b_id in zip(left.points, right.points):
        match[a_id] = b_id
        x, y = left.points[a_id]
        right.points[b_id] = (-x, y)
    for ea, eb in zip(left.outline, right.outline):
        match[ea.id] = eb.id
    garment.pairs.append(Pair(garment.new_id("pair"), left.id, right.id, True, True, match))
    root = store.create(bpy.context, garment)
    bpy.context.scene.designblender.garment = root
    return root, left.id, right.id


class PlacementToolsTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        state.selection.clear()
        state.set_preview(None)
        bpy.context.scene.designblender_placement.facing = "AUTO"
        bpy.context.scene.designblender_placement.show_guides = True

    def test_select_whole_garment_respects_outliner_restrictions(self):
        root, _, _ = make_garment_with_two_rectangles()
        other = bpy.data.objects.new('Keep selected', None)
        bpy.context.scene.collection.objects.link(other)
        group = bpy.data.collections.new('Garment group')
        bpy.context.scene.collection.children.link(group)
        group.objects.link(root)
        for old in list(root.users_collection):
            if old != group:
                old.objects.unlink(root)
        layer = bpy.context.view_layer.layer_collection.children[group.name]
        for obj in bpy.context.selected_objects:
            obj.select_set(False)
        other.select_set(True)
        bpy.context.view_layer.objects.active = other
        for owner, field in ((root, 'hide_select'), (layer, 'exclude'), (layer, 'hide_viewport'),
                             (group, 'hide_select'), (group, 'hide_viewport'), (root, 'hide_viewport')):
            with self.subTest(field=field, owner=owner.name):
                setattr(owner, field, True)
                bpy.context.view_layer.update()
                self.assertFalse(bpy.ops.designblender.select_whole_garment.poll())
                with self.assertRaisesRegex(RuntimeError, 'poll'):
                    bpy.ops.designblender.select_whole_garment()
                self.assertEqual(list(bpy.context.selected_objects), [other])
                self.assertEqual(bpy.context.view_layer.objects.active, other)
                setattr(owner, field, False)
        bpy.context.view_layer.update()
        self.assertTrue(bpy.ops.designblender.select_whole_garment.poll())
        self.assertEqual(bpy.ops.designblender.select_whole_garment(), {'FINISHED'})
        self.assertEqual(list(bpy.context.selected_objects), [root])
        self.assertEqual(bpy.context.view_layer.objects.active, root)

    def placed_scene(self):
        bpy.context.scene.designblender.body = make_standing_body()
        root, front, back = make_garment_with_two_rectangles()
        bpy.ops.designblender.fit_guides()
        guide = next(g for g in store.load(root).guides if g.name == "Torso")
        for piece, side in ((front, "FRONT"), (back, "BACK")):
            state.selection.clear()
            state.selection.add(piece)
            bpy.ops.designblender.place_on_guide(guide_id=guide.id, side=side)
        state.selection.clear()
        state.selection.add(front)
        return root, front, back

    def test_whole_garment_keeps_cloth_selected_when_root_is_not_selectable(self):
        root, _, _ = self.placed_scene()
        cloth = shape_object.find(root)
        for obj in bpy.context.selected_objects:
            obj.select_set(False)
        cloth.select_set(True)
        bpy.context.view_layer.objects.active = cloth
        root.hide_select = True
        area = next(a for a in bpy.context.screen.areas if a.type == "VIEW_3D")
        with bpy.context.temp_override(area=area):
            self.assertFalse(bpy.ops.designblender.select_whole_garment.poll())
            # A lock applied after poll must still cancel without deselecting cloth.
            op = placement_tools.DESIGNBLENDER_OT_select_whole_garment
            self.assertEqual(op.execute(Mock(), bpy.context), {"CANCELLED"})
            self.assertEqual(bpy.context.selected_objects, [cloth])
            self.assertEqual(bpy.context.view_layer.objects.active, cloth)

    def test_numeric_cancel_restores_document_and_deformed_cloth(self):
        root, _, _ = self.placed_scene()
        settings = bpy.context.scene.designblender_placement
        for field in ("around", "height", "tilt", "wrap", "distance", "guide"):
            with self.subTest(field=field):
                obj = shape_object.find(root)
                original = shape_object.read(obj).positions + (0, 0, 0.5)
                shape_object.move(obj, original)
                snapshot = body.read(bpy.context, bpy.context.scene.designblender.body)
                drape_record.write(obj.data, snapshot, original, True)
                record = drape_record.read(obj.data)
                text = root[store.PROPERTY]
                value = getattr(settings, field)
                setattr(settings, field, "NONE" if field == "guide" else value - 0.05)
                self.assertNotEqual(root[store.PROPERTY], text)
                self.assertIsNone(drape_record.read(shape_object.find(root).data))
                setattr(settings, field, value)
                self.assertEqual(root[store.PROPERTY], text)
                np.testing.assert_array_equal(shape_object.read(obj).positions, original.astype(np.float32))
                self.assertEqual(drape_record.read(obj.data), record)

    def test_cancel_linked_placement_restores_the_painted_mesh(self):
        root, left, right = make_paired_garment()
        state.selection.add(left)
        bpy.ops.designblender.place_free()
        state.selection.clear()
        state.selection.add(right)
        bpy.ops.designblender.remove_placement()
        state.selection.clear()
        state.selection.add(left)
        cloth = shape_object.find(root)
        mesh = cloth.data
        group = cloth.vertex_groups.new(name='Paint')
        group.add([0], .75, 'REPLACE')
        mesh.attributes.new('Brush', 'FLOAT', 'POINT').data[0].value = .5
        count = len(bpy.data.meshes)
        settings = bpy.context.scene.designblender_placement
        original = tuple(settings.location)
        settings.location = (-.3, 0., .4)
        self.assertIn(right, shape_object.piece_ids(root))
        settings.location = original
        self.assertEqual(cloth.data, mesh)
        self.assertEqual(cloth.vertex_groups['Paint'].weight(0), .75)
        self.assertEqual(mesh.attributes['Brush'].data[0].value, .5)
        self.assertEqual(len(bpy.data.meshes), count)

    def test_cancel_in_weight_paint_restores_the_same_painted_drape(self):
        root, front, _ = make_garment_with_two_rectangles()
        state.selection.add(front)
        bpy.ops.designblender.place_free()
        cloth = shape_object.find(root)
        shape_object.move(cloth, shape_object.read(cloth).positions - (0, 0, .035))
        cloth.vertex_groups.new(name='Paint').add([0], .75, 'REPLACE')
        bpy.context.view_layer.objects.active = cloth
        cloth.select_set(True)
        mesh, text = cloth.data, root[store.PROPERTY]
        before = shape_object.local_positions(cloth)
        settings = bpy.context.scene.designblender_placement
        bpy.ops.object.mode_set(mode='WEIGHT_PAINT')
        try:
            original = settings.location.z
            settings.location.z += .4
            self.assertFalse(np.array_equal(shape_object.local_positions(cloth), before))
            settings.location.z = original
            self.assertEqual((cloth.mode, cloth.data, root[store.PROPERTY]), ('WEIGHT_PAINT', mesh, text))
            np.testing.assert_array_equal(shape_object.local_positions(cloth), before)
            self.assertEqual(cloth.vertex_groups['Paint'].weight(0), .75)
        finally:
            bpy.ops.object.mode_set(mode='OBJECT')

    def test_cancel_after_turning_off_the_last_panel_keeps_its_paint(self):
        from designblender.blender import field_edit
        root, front, _ = make_garment_with_two_rectangles()
        state.selection.add(front)
        bpy.ops.designblender.place_free()
        cloth = shape_object.find(root)
        cloth.data.attributes.new('Brush', 'FLOAT', 'POINT').data[0].value = .5
        g = store.load(root)
        g.piece(front).state = 'off'
        editing.scale_pieces(g, [front], (1.2, 1), (0, 0))
        store.save(root, g)
        mesh, text = cloth.data, root[store.PROPERTY]
        settings = bpy.context.scene.designblender_placement
        original = tuple(settings.location)
        settings.location.x += .1
        self.assertNotEqual(root[store.PROPERTY], text)
        settings.location = original
        self.assertNotIn(root, field_edit.pending)
        self.assertEqual((shape_object.find(root), cloth.data, root[store.PROPERTY]), (cloth, mesh, text))
        self.assertEqual(mesh.attributes['Brush'].data[0].value, .5)
        settings.location.x += .1
        placement_tools._forget_field_edit()
        self.assertIsNone(shape_object.find(root))

    def test_cancel_linked_placement_restores_the_graphic_piece_index(self):
        from designblender.blender import graphic_look, surface_parts
        from designblender.core import graphics
        root, left, right = make_paired_garment()
        state.selection.add(left)
        bpy.ops.designblender.place_free()
        g = store.load(root)
        image = graphic_look.link_image(root, g, bpy.data.images.new('Logo', 4, 4))
        graphics.add_graphic(g, right, image)
        store.save(root, g)
        bpy.ops.designblender.remove_placement()
        state.selection.clear()
        state.selection.add(right)
        cloth = shape_object.find(root)

        def signature():
            group = cloth.data.materials[0].node_tree.nodes[graphic_look.GROUP].node_tree
            return group[graphic_look._SIGNATURE]

        original = signature()
        settings = bpy.context.scene.designblender_placement
        start = tuple(settings.location)
        settings.location.x += .3
        self.assertNotEqual(signature(), original)
        settings.location = start
        surface_parts._tick()
        self.assertEqual(shape_object.read(cloth).pieces, [right])
        self.assertEqual(signature(), original)

    def test_placement_updates_spacing_and_pieces_turned_off_and_back_on(self):
        root, front, back = self.placed_scene()
        settings = bpy.context.scene.designblender_placement
        for state_name, spacing in (('off', .04), ('off', .02), ('active', .02)):
            g = store.load(root)
            g.piece(back).state = state_name
            g.piece(front).particle_distance = spacing
            store.save(root, g)
            settings.height += .01
            placement_tools._forget_field_edit()
            actual = shape_object.read(shape_object.find(root))
            expected, _, _ = shape_object.starting_shape(root, store.load(root))
            self.assertEqual(actual.pieces, expected.pieces)
            np.testing.assert_array_equal(actual.rest, expected.rest.astype(np.float32))

    def test_placement_reuses_the_mesh_built_for_a_spacing_change(self):
        root, front, _ = self.placed_scene()
        garment = store.load(root)
        garment.piece(front).particle_distance = .01
        store.save(root, garment)
        settings = bpy.context.scene.designblender_placement
        meshing = shape_object.meshing
        with patch.object(meshing, 'build', wraps=meshing.build) as build:
            settings.height += .01
            settings.height += .01
            self.assertEqual(build.call_count, 1)
        placement_tools._forget_field_edit()

    def test_unchanged_numeric_value_preserves_cloth(self):
        root, _, _ = self.placed_scene()
        obj = shape_object.find(root)
        shape_object.move(obj, shape_object.read(obj).positions + (0, 0, 0.5))
        original = shape_object.read(obj).positions
        text = root[store.PROPERTY]
        settings = bpy.context.scene.designblender_placement
        settings.around = settings.around
        self.assertEqual(root[store.PROPERTY], text)
        np.testing.assert_array_equal(shape_object.read(obj).positions, original)

    def test_numeric_cancel_memory_does_not_overwrite_other_edits(self):
        root, _, back = self.placed_scene()
        settings = bpy.context.scene.designblender_placement
        for change in ("document", "cloth", "rest", "topology"):
            with self.subTest(change=change):
                original = settings.around
                settings.around += 0.2
                obj = shape_object.find(root)
                if change == "document":
                    g = store.load(root)
                    g.name = "Edited while using the fields"
                    store.save(root, g)
                elif change == "cloth":
                    shape = shape_object.read(obj)
                    shape.positions[shape.vertex_piece == shape.pieces.index(back)] += (0, 0, 0.3)
                    shape_object.move(obj, shape.positions)
                elif change == "rest":
                    attribute = obj.data.attributes["designblender_rest"].data
                    index = next(i for i, p in enumerate(obj.data.attributes["designblender_piece"].data)
                                 if p.value == 0)
                    attribute[index].vector.x += 0.001
                else:
                    bm = bmesh.new()
                    bm.from_mesh(obj.data)
                    edge = next(e for e in bm.edges if len(e.link_faces) == 2)
                    bmesh.ops.dissolve_edges(bm, edges=[edge], use_verts=False, use_face_split=False)
                    bm.to_mesh(obj.data)
                    bm.free()
                settings.around = original
                self.assertEqual(store.load(root).name, "Edited while using the fields")
                if change == "cloth":
                    actual = shape_object.read(obj)
                    np.testing.assert_array_equal(
                        actual.positions[actual.vertex_piece == actual.pieces.index(back)],
                        shape.positions[shape.vertex_piece == shape.pieces.index(back)].astype(np.float32))
                self.assertEqual(placement_tools._field_edit[1], float(np.float32(original + 0.2)))

    def test_numeric_cancel_memory_is_cleared_on_file_load(self):
        self.placed_scene()
        bpy.context.scene.designblender_placement.around += 0.2
        self.assertIsNotNone(placement_tools._field_edit)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "placement.blend")
            bpy.ops.wm.save_as_mainfile(filepath=path, check_existing=False)
            bpy.ops.wm.open_mainfile(filepath=path, load_ui=False)
        self.assertIsNone(placement_tools._field_edit)

    def test_unchanged_refit_preserves_cloth_including_roundoff(self):
        root, _, _ = self.placed_scene()
        obj = shape_object.find(root)
        shape_object.move(obj, shape_object.read(obj).positions + (0, 0, 0.5))
        original = shape_object.read(obj).positions
        text = root[store.PROPERTY]
        mesh = body.read(bpy.context, bpy.context.scene.designblender.body, require_closed=False)
        fitted = body_guides.fit(mesh.positions, mesh.triangles)
        rounded = [(n, tuple(np.asarray(loc) + 1e-10), rot, length + 1e-10, r0, r1)
                   for n, loc, rot, length, r0, r1 in fitted]
        for values in (fitted, rounded):
            with self.subTest(roundoff=values is rounded):
                with patch.object(body_guides, "fit", return_value=values):
                    self.assertEqual(bpy.ops.designblender.fit_guides(), {"FINISHED"})
                np.testing.assert_array_equal(shape_object.read(obj).positions, original)
                self.assertEqual(root[store.PROPERTY], text)

    def test_piece_choice_survives_deleting_another_piece(self):
        root, first, chosen = make_garment_with_two_rectangles()
        g = store.load(root)
        editing.add_rectangle(g, "Third", (0, 0), (0.1, 0.1))
        store.save(root, g)
        settings = bpy.context.scene.designblender_placement
        settings.piece = chosen
        editing.delete_pieces(g, [first])
        store.save(root, g)
        self.assertEqual(settings.piece, chosen)
        self.assertEqual([p.id for p in placement_tools._target_pieces(bpy.context, g)], [chosen])

    def test_fields_refresh_changed_pattern_and_preserve_other_cloth(self):
        root, front, back = self.placed_scene()
        obj = shape_object.find(root)
        shape_object.move(obj, shape_object.read(obj).positions + (0, 0, 0.5))
        original = shape_object.read(obj)
        g = store.load(root)
        editing.scale_pieces(g, [front], (2, 1), (0, 0))
        store.save(root, g)
        bpy.context.scene.designblender_placement.height += 0.1
        actual = shape_object.read(shape_object.find(root))
        mesh, expected, _ = shape_object.starting_shape(root, store.load(root), reset=[front])
        np.testing.assert_allclose(actual.rest, mesh.rest, atol=1e-7)
        own = actual.vertex_piece == actual.pieces.index(front)
        np.testing.assert_allclose(actual.positions[own], expected[own], atol=1e-6)
        np.testing.assert_array_equal(
            actual.positions[actual.vertex_piece == actual.pieces.index(back)],
            original.positions[original.vertex_piece == original.pieces.index(back)])

    def test_mirror_plane_with_sheared_body(self):
        obj = make_standing_body()
        parent = bpy.data.objects.new("Scaled parent", None)
        bpy.context.collection.objects.link(parent)
        obj.parent = parent
        parent.scale = (2, 1, 1)
        obj.rotation_euler.z = 0.5
        obj.location = (0.7, -0.3, 0.2)
        bpy.context.view_layer.update()
        origin, normal = placement_tools.mirror_plane(obj)
        matrix = np.array(obj.matrix_world)
        local = np.array([(0, 0, 0), (0, 0.3, 0.1), (0, -0.2, 0.7)])
        on_plane = local @ matrix[:3, :3].T + matrix[:3, 3]
        np.testing.assert_allclose((on_plane - origin) @ normal, 0, atol=1e-7)
        root, left, right = make_paired_garment()
        bpy.context.scene.designblender.body = obj
        g = store.load(root)
        g.piece(left).placement = Placement(location=(0.8, 0.2, 1.0))
        placement_tools.mirror_placement(g, g.piece(left), origin, normal)
        probe = np.array([(0, 0), (0.1, 0.2), (-0.1, 0.3)])
        a = placement.positions(g, g.piece(left), probe)
        b = placement.positions(g, g.piece(right), probe * (-1, 1))
        expected = a - 2 * ((a - origin) @ normal)[:, None] * normal
        np.testing.assert_allclose(b, expected, atol=1e-6)
        bpy.ops.designblender.fit_guides()
        torso = next(g for g in store.load(root).guides if g.name == "Torso")
        state.selection.add(left)
        bpy.ops.designblender.place_on_guide(guide_id=torso.id)
        bpy.context.scene.designblender_placement.around = 0.5
        g = store.load(root)
        a = placement.positions(g, g.piece(left), probe)
        b = placement.positions(g, g.piece(right), probe * (-1, 1))
        np.testing.assert_allclose(b, a - 2 * ((a - origin) @ normal)[:, None] * normal, atol=1e-6)

    def test_loose_body_vertex_does_not_reverse_front(self):
        root, front, _ = self.placed_scene()
        obj = bpy.context.scene.designblender.body
        obj.data.vertices.add(1)
        obj.data.vertices[-1].co = (0, -0.3, 0)
        bpy.context.view_layer.update()
        self.assertEqual(bpy.ops.designblender.fit_guides(), {"FINISHED"})
        guide = next(g for g in store.load(root).guides if g.name == "Torso")
        self.assertEqual(bpy.ops.designblender.place_on_guide(guide_id=guide.id), {"FINISHED"})
        g = store.load(root)
        point = placement.positions(g, g.piece(front), np.array([[0, 0]]))[0]
        self.assertGreater(point[1], 0)
        self.assertEqual(bpy.context.scene.designblender_placement.detected_facing, "POS_Y")

    def test_starting_shape_reset_keeps_other_pieces(self):
        root, front_id, back_id = make_garment_with_two_rectangles()
        g = store.load(root)
        g.pieces[0].placement = Placement(location=(0.0, 0.0, 1.0))
        g.pieces[1].placement = Placement(location=(0.0, 0.0, 2.0))
        store.save(root, g)

        mesh, positions, _ = shape_object.starting_shape(root, g)
        # Perturb both pieces as if simulated.
        shape_object.show(root, mesh, positions + (0.0, 0.0, 0.5))

        # Reset only front: front goes back to z=1.0, back stays at z=2.5.
        mesh, positions, _ = shape_object.starting_shape(root, g, reset={front_id})
        np.testing.assert_allclose(positions[mesh.vertex_piece == 0][:, 2], 1.0, atol=1e-5)
        np.testing.assert_allclose(positions[mesh.vertex_piece == 1][:, 2], 2.5, atol=1e-5)

        # Remove front (placement=None and in reset): only back remains at z=2.5.
        g.pieces[0].placement = None
        mesh, positions, left_out = shape_object.starting_shape(root, g, reset={front_id})
        self.assertEqual(mesh.pieces, [back_id])
        self.assertEqual([p.id for p in left_out], [front_id])
        np.testing.assert_allclose(positions[:, 2], 2.5, atol=1e-5)

    def test_body_facing_from_feet(self):
        body_pos = make_standing_body("PosY", facing_y=1)
        b_pos = body.read(bpy.context, body_pos)
        self.assertEqual(body.facing(b_pos.positions, b_pos.triangles), 1)

        body_neg = make_standing_body("NegY", facing_y=-1)
        b_neg = body.read(bpy.context, body_neg)
        self.assertEqual(body.facing(b_neg.positions, b_neg.triangles), -1)

    def test_fit_guides_keeps_ids_updates_placed_and_prunes_unused(self):
        body_obj = make_standing_body("Avatar", facing_y=1)
        bpy.context.scene.designblender.body = body_obj
        root, front_id, back_id = make_garment_with_two_rectangles()

        self.assertEqual(bpy.ops.designblender.fit_guides(), {"FINISHED"})
        g = store.load(root)
        names = [guide.name for guide in g.guides]
        self.assertEqual(names, ["Torso", "Neck", "Left Arm", "Right Arm", "Left Leg", "Right Leg"])
        torso_id = next(guide.id for guide in g.guides if guide.name == "Torso")

        # Add two extra guides: one used by back, one unused.
        extra_used = Guide(g.new_id("guide"), "CustomUsed", (0, 0, 1), (1, 0, 0, 0), 0.3, 0.2, 0.2)
        extra_unused = Guide(g.new_id("guide"), "CustomUnused", (0, 0, 1), (1, 0, 0, 0), 0.3, 0.2, 0.2)
        g.guides.extend([extra_used, extra_unused])
        g.piece(back_id).placement = Placement(guide=extra_used.id, around=0.0, height=0.15)
        store.save(root, g)

        # Place front on Torso and perturb back's 3D shape.
        state.selection.add(front_id)
        self.assertEqual(
            bpy.ops.designblender.place_on_guide(guide_id=torso_id, side="FRONT"), {"FINISHED"})
        obj = shape_object.find(root)
        before = shape_object.read(obj)
        front_idx = before.pieces.index(front_id)
        back_idx = before.pieces.index(back_id)
        front_x_before = before.positions[before.vertex_piece == front_idx, 0].mean()
        perturbed = before.positions.copy()
        perturbed[before.vertex_piece == back_idx] += (0.0, 0.0, 0.4)
        shape_object.move(obj, perturbed)

        # Move body by +0.5 m in X and re-fit guides.
        body_obj.location.x = 0.5
        bpy.context.view_layer.update()
        self.assertEqual(bpy.ops.designblender.fit_guides(), {"FINISHED"})

        g2 = store.load(root)
        torso_after = next(guide for guide in g2.guides if guide.name == "Torso")
        self.assertEqual(torso_after.id, torso_id)
        kept_names = {guide.name for guide in g2.guides}
        self.assertIn("CustomUsed", kept_names)
        self.assertNotIn("CustomUnused", kept_names)

        # Front followed the updated Torso (+0.5 m in X); back kept its perturbed shape.
        after = shape_object.read(shape_object.find(root))
        front_x_after = after.positions[after.vertex_piece == after.pieces.index(front_id), 0].mean()
        self.assertAlmostEqual(front_x_after - front_x_before, 0.5, places=3)
        np.testing.assert_allclose(
            after.positions[after.vertex_piece == after.pieces.index(back_id)],
            perturbed[before.vertex_piece == back_idx],
            atol=1e-5,
        )

    def test_place_front_and_back_with_facing_override_and_piece_list(self):
        body_obj = make_standing_body("Avatar", facing_y=1)
        bpy.context.scene.designblender.body = body_obj
        root, front_id, back_id = make_garment_with_two_rectangles()
        bpy.ops.designblender.fit_guides()
        g = store.load(root)
        torso = next(guide for guide in g.guides if guide.name == "Torso")
        leg = next(guide for guide in g.guides if guide.name == "Left Leg")

        # With nothing in state.selection, panel piece list chooses the target piece.
        settings = bpy.context.scene.designblender_placement
        settings.piece = front_id
        self.assertEqual(
            bpy.ops.designblender.place_on_guide(guide_id=torso.id, side="FRONT"), {"FINISHED"})
        settings.piece = back_id
        self.assertEqual(
            bpy.ops.designblender.place_on_guide(guide_id=torso.id, side="BACK"), {"FINISHED"})

        g = store.load(root)
        eps = 1e-4
        probe = np.array([(0.0, 0.0), (eps, 0.0), (0.0, eps)])
        for pid, expected_y in ((front_id, 1.0), (back_id, -1.0)):
            piece = g.piece(pid)
            self.assertAlmostEqual(piece.placement.height, 0.5 * torso.length, places=6)
            pts = placement.positions(g, piece, probe)
            dx = (pts[1] - pts[0]) / eps
            dy = (pts[2] - pts[0]) / eps
            normal = np.cross(dx, dy)
            normal /= np.linalg.norm(normal)
            self.assertGreater(normal[1] * expected_y, 0.9)  # outward, front at +Y, back at -Y
            self.assertGreater(dy[2], 0.9)  # upright

        # Downward-axis guide (Left Leg) must also place upright.
        state.selection.add(front_id)
        self.assertEqual(
            bpy.ops.designblender.place_on_guide(guide_id=leg.id, side="FRONT"), {"FINISHED"})
        g = store.load(root)
        pts = placement.positions(g, g.piece(front_id), probe)
        dy = (pts[2] - pts[0]) / eps
        normal = np.cross((pts[1] - pts[0]) / eps, dy)
        normal /= np.linalg.norm(normal)
        self.assertGreater(normal[1], 0.9)
        self.assertGreater(dy[2], 0.9)

        # Manual facing override to -Y flips Front to -Y.
        settings.facing = "NEG_Y"
        self.assertEqual(
            bpy.ops.designblender.place_on_guide(guide_id=torso.id, side="FRONT"), {"FINISHED"})
        g = store.load(root)
        pts = placement.positions(g, g.piece(front_id), probe)
        normal = np.cross((pts[1] - pts[0]) / eps, (pts[2] - pts[0]) / eps)
        self.assertLess(normal[1], 0.0)

    def test_panel_fields_read_write_and_preserve_distance(self):
        body_obj = make_standing_body("Avatar", facing_y=1)
        bpy.context.scene.designblender.body = body_obj
        root, front_id, back_id = make_garment_with_two_rectangles()
        bpy.ops.designblender.fit_guides()
        g = store.load(root)
        torso = next(guide for guide in g.guides if guide.name == "Torso")
        neck = next(guide for guide in g.guides if guide.name == "Neck")

        state.selection.add(front_id)
        bpy.ops.designblender.place_on_guide(guide_id=torso.id, side="FRONT")
        state.selection.clear()
        state.selection.add(back_id)
        bpy.ops.designblender.place_on_guide(guide_id=torso.id, side="BACK")

        # Perturb back so we verify editing front keeps back's shape.
        obj = shape_object.find(root)
        before = shape_object.read(obj)
        back_idx = before.pieces.index(back_id)
        perturbed = before.positions.copy()
        perturbed[before.vertex_piece == back_idx] += (0.0, 0.0, 0.3)
        shape_object.move(obj, perturbed)

        state.selection.clear()
        state.selection.add(front_id)
        settings = bpy.context.scene.designblender_placement
        self.assertEqual(settings.guide, torso.id)

        settings.distance = 0.05
        settings.around = math.radians(30.0)
        settings.height = 0.4
        settings.tilt = math.radians(20.0)
        settings.wrap = 0.5

        g = store.load(root)
        place = g.piece(front_id).placement
        self.assertAlmostEqual(place.around, math.radians(30.0), places=6)
        self.assertAlmostEqual(place.height, 0.4, places=6)
        self.assertAlmostEqual(place.tilt, math.radians(20.0), places=6)
        self.assertAlmostEqual(place.wrap, 0.5, places=6)
        self.assertAlmostEqual(placement_tools.distance_out(torso, place), 0.05, places=6)
        self.assertAlmostEqual(settings.distance, 0.05, places=6)

        # Back kept its perturbed shape.
        after = shape_object.read(shape_object.find(root))
        np.testing.assert_allclose(
            after.positions[after.vertex_piece == after.pieces.index(back_id)],
            perturbed[before.vertex_piece == back_idx],
            atol=1e-5,
        )

        # Switch guide to Neck, then to NONE, and back to Torso.
        settings.guide = neck.id
        self.assertEqual(store.load(root).piece(front_id).placement.guide, neck.id)
        settings.guide = "NONE"
        self.assertIsNone(store.load(root).piece(front_id).placement.guide)
        settings.guide = torso.id
        self.assertEqual(store.load(root).piece(front_id).placement.guide, torso.id)

    def test_reset_and_remove(self):
        body_obj = make_standing_body("Avatar", facing_y=1)
        bpy.context.scene.designblender.body = body_obj
        root, front_id, back_id = make_garment_with_two_rectangles()
        bpy.ops.designblender.fit_guides()
        torso_id = next(g.id for g in store.load(root).guides if g.name == "Torso")

        state.selection.add(front_id)
        bpy.ops.designblender.place_on_guide(guide_id=torso_id, side="FRONT")
        state.selection.clear()
        state.selection.add(back_id)
        bpy.ops.designblender.place_on_guide(guide_id=torso_id, side="BACK")

        obj = shape_object.find(root)
        placed = shape_object.read(obj)
        shape_object.move(obj, placed.positions + (0.0, 0.0, 0.5))

        # Reset only front: front returns to placed position, back stays shifted.
        state.selection.clear()
        state.selection.add(front_id)
        self.assertEqual(bpy.ops.designblender.reset_placement(), {"FINISHED"})
        after_reset = shape_object.read(shape_object.find(root))
        np.testing.assert_allclose(
            after_reset.positions[after_reset.vertex_piece == after_reset.pieces.index(front_id)],
            placed.positions[placed.vertex_piece == placed.pieces.index(front_id)],
            atol=1e-5,
        )
        np.testing.assert_allclose(
            after_reset.positions[after_reset.vertex_piece == after_reset.pieces.index(back_id)],
            placed.positions[placed.vertex_piece == placed.pieces.index(back_id)] + (0.0, 0.0, 0.5),
            atol=1e-5,
        )

        # Remove front: front leaves document placement and 3D mesh; back stays shifted.
        self.assertEqual(bpy.ops.designblender.remove_placement(), {"FINISHED"})
        self.assertIsNone(store.load(root).piece(front_id).placement)
        after_remove = shape_object.read(shape_object.find(root))
        self.assertEqual(after_remove.pieces, [back_id])
        np.testing.assert_allclose(
            after_remove.positions,
            placed.positions[placed.vertex_piece == placed.pieces.index(back_id)] + (0.0, 0.0, 0.5),
            atol=1e-5,
        )

        # Remove back: no pieces left -> 3D object removed.
        state.selection.clear()
        state.selection.add(back_id)
        self.assertEqual(bpy.ops.designblender.remove_placement(), {"FINISHED"})
        self.assertIsNone(shape_object.find(root))

    def test_pair_placement_mirrors_across_body_middle(self):
        body_obj = make_standing_body("Avatar", facing_y=1)
        # Move and rotate the body to verify mirroring uses X = 0 in the body's frame.
        body_obj.location = (0.7, -0.3, 0.2)
        body_obj.rotation_euler = Euler((0.0, 0.0, 0.4), "XYZ")
        bpy.context.view_layer.update()
        bpy.context.scene.designblender.body = body_obj

        root, left_id, right_id = make_paired_garment()
        # Add exact symmetric guides in the body's frame.
        g = store.load(root)
        mat = np.array(body_obj.matrix_world, dtype=float)
        rot_b = mat[:3, :3]
        orig_b = mat[:3, 3]

        def add_body_guide(name, loc_local, axis_local, length, r0, r1):
            z_w = rot_b @ np.asarray(axis_local, dtype=float)
            z_w /= np.linalg.norm(z_w)
            ref = rot_b @ np.array([0.0, 1.0, 0.0])
            x_w = ref - np.dot(ref, z_w) * z_w
            x_w /= np.linalg.norm(x_w)
            y_w = np.cross(z_w, x_w)
            quat = body_guides.matrix_to_quat(np.column_stack([x_w, y_w, z_w]))
            loc_w = tuple(float(v) for v in (rot_b @ np.asarray(loc_local, dtype=float) + orig_b))
            guide = Guide(g.new_id("guide"), name, loc_w, quat, length, r0, r1)
            g.guides.append(guide)
            return guide

        torso = add_body_guide("Torso", (0.0, 0.0, 0.9), (0.0, 0.0, 1.0), 0.6, 0.2, 0.24)
        left_arm = add_body_guide("Left Arm", (0.2, 0.0, 1.4), (0.6, 0.1, -0.8), 0.5, 0.11, 0.08)
        right_arm = add_body_guide("Right Arm", (-0.2, 0.0, 1.4), (-0.6, 0.1, -0.8), 0.5, 0.11, 0.08)
        store.save(root, g)

        plane_origin, plane_normal = placement_tools.mirror_plane(body_obj)
        mirror_dir = np.eye(3) - 2.0 * np.outer(plane_normal, plane_normal)
        sample_left = np.array([(0.0, 0.0), (0.06, 0.04), (-0.05, 0.08), (0.03, -0.07)])
        sample_right = np.column_stack([-sample_left[:, 0], sample_left[:, 1]])

        def assert_mirrored(garment):
            pts_l = placement.positions(garment, garment.piece(left_id), sample_left)
            pts_r = placement.positions(garment, garment.piece(right_id), sample_right)
            expected_r = (pts_l - plane_origin) @ mirror_dir.T + plane_origin
            np.testing.assert_allclose(pts_r, expected_r, atol=1e-6)

        # 1. Central guide (Torso) with arbitrary around, height, tilt, wrap, distance.
        state.selection.add(left_id)
        bpy.ops.designblender.place_on_guide(guide_id=torso.id, side="FRONT")
        settings = bpy.context.scene.designblender_placement
        settings.around = math.radians(55.0)
        settings.height = 0.25
        settings.tilt = math.radians(18.0)
        settings.wrap = 0.7
        settings.distance = 0.03
        g = store.load(root)
        self.assertEqual(g.piece(right_id).placement.guide, torso.id)
        assert_mirrored(g)

        # 2. Limb guide (Left Arm -> Right Arm).
        bpy.ops.designblender.place_on_guide(guide_id=left_arm.id, side="FRONT")
        settings.around = math.radians(25.0)
        settings.height = 0.2
        settings.tilt = math.radians(-165.0)
        settings.wrap = 0.85
        settings.distance = 0.02
        g = store.load(root)
        self.assertEqual(g.piece(right_id).placement.guide, right_arm.id)
        assert_mirrored(g)

        # 3. Flat placement (guide=None).
        settings.guide = "NONE"
        g = store.load(root)
        self.assertIsNone(g.piece(right_id).placement.guide)
        assert_mirrored(g)

    def test_errors_are_reported_without_tracebacks(self):
        root, front_id, _ = make_garment_with_two_rectangles()

        # BodyError: missing body.
        with self.assertRaisesRegex(RuntimeError, "Choose a body first"):
            bpy.ops.designblender.fit_guides()

        # An open sheet is usable for collision, but is not a standing human.
        bpy.ops.mesh.primitive_grid_add()
        bpy.context.scene.designblender.body = bpy.context.object
        with self.assertRaises(RuntimeError) as ctx:
            bpy.ops.designblender.fit_guides()
        self.assertNotIn("Traceback", str(ctx.exception))

        # GuideError: closed sphere is not a standing body.
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.5)
        bpy.context.scene.designblender.body = bpy.context.object
        with self.assertRaises(RuntimeError) as ctx:
            bpy.ops.designblender.fit_guides()
        self.assertNotIn("Traceback", str(ctx.exception))

        # PlacementError via property setter (cone apex): no traceback, document unchanged.
        g = store.load(root)
        cone = Guide(g.new_id("guide"), "Cone", (0, 0, 0), (1, 0, 0, 0), 0.5, 0.2, 0.1)  # apex at z=1.0
        g.guides.append(cone)
        g.piece(front_id).placement = Placement(guide=cone.id, around=0.0, height=0.25)
        store.save(root, g)
        state.selection.add(front_id)
        settings = bpy.context.scene.designblender_placement
        settings.height = 1.2  # past apex -> must report error and keep 0.25
        self.assertAlmostEqual(store.load(root).piece(front_id).placement.height, 0.25, places=6)

    def test_ray_to_guide_and_wireframe(self):
        guide = Guide("guide-1", "Cone", (0.0, 0.0, 1.0), (1.0, 0.0, 0.0, 0.0), 0.6, 0.25, 0.15)
        # Ray from +Y looking toward -Y at z=1.3 hits front of cone at y = +0.20.
        pt = placement_tools.ray_to_guide_point((0.0, 2.0, 1.3), (0.0, -1.0, 0.0), guide)
        around, height = placement.closest_on_guide(guide, pt)
        self.assertAlmostEqual(around, math.pi / 2.0, places=6)
        self.assertAlmostEqual(height, 0.3, places=2)

        # Ray missing the silhouette falls back near the silhouette (around ~ 0).
        pt_miss = placement_tools.ray_to_guide_point((1.0, 2.0, 1.3), (0.0, -1.0, 0.0), guide)
        around_miss, _ = placement.closest_on_guide(guide, pt_miss)
        self.assertAlmostEqual(around_miss, 0.0, places=6)

        # Wireframe returns valid 3D line segments matching guide bounds.
        wire = placement_tools.guide_wireframe(guide, segments=16)
        self.assertEqual(wire.shape, (2 * (16 + 16 + 4), 3))
        self.assertAlmostEqual(float(wire[:, 2].min()), 1.0, places=5)
        self.assertAlmostEqual(float(wire[:, 2].max()), 1.6, places=5)
        bottom = wire[wire[:, 2] < 1.01]
        np.testing.assert_allclose(np.hypot(bottom[:, 0], bottom[:, 1]), 0.25, atol=1e-5)

    def test_placement_panel_heading_and_field_precision(self):
        root, front_id, back_id = make_garment_with_two_rectangles()
        rna = placement_tools.PlacementSettings.bl_rna.properties
        for prop_name in ("location", "rotation", "around", "height", "tilt", "distance"):
            self.assertGreaterEqual(rna[prop_name].precision, 4, prop_name)
        self.assertEqual(bpy.utils.units.to_string("METRIC", "LENGTH", 1.23, precision=rna["location"].precision),
                         "1.23 m")
        self.assertEqual(bpy.utils.units.to_string("METRIC", "LENGTH", 1.234, precision=rna["location"].precision),
                         "1.234 m")
        self.assertEqual(
            bpy.utils.units.to_string("METRIC", "ROTATION", math.radians(45.25), precision=rna["rotation"].precision),
            "45.25°")

        class _FakeLayout:
            def __init__(self):
                self.labels = []
                self.props = []

            def label(self, text="", **_kwargs):
                self.labels.append(text)

            def prop(self, _data, prop, **_kwargs):
                self.props.append(prop)

            def operator(self, *_args, **_kwargs):
                return type("_Op", (), {})()

            def row(self, **_kwargs):
                return self

            def column(self, **_kwargs):
                return self

            def box(self):
                return self

            def separator(self):
                pass

            def panel(self, *_args, **_kwargs):
                return self, None

        def draw_labels():
            fake = _FakeLayout()
            placement_tools.DESIGNBLENDER_PT_placement.draw(type("_P", (), {"layout": fake})(), bpy.context)
            return fake.labels, fake.props

        # Nothing selected: clear heading and Piece dropdown.
        state.selection.clear()
        labels, props = draw_labels()
        self.assertIn("Piece Placement", labels)
        self.assertIn("G move · R rotate", labels)
        self.assertIn("Uniform S size", labels)
        self.assertIn("Choose piece", labels)
        self.assertIn("piece", props)

        # One piece selected.
        state.selection.add(front_id)
        labels, props = draw_labels()
        self.assertIn("Selected pieces (1): Front", " ".join(labels))
        self.assertNotIn("piece", props)

        # Two pieces selected.
        state.selection.add(back_id)
        labels, props = draw_labels()
        self.assertIn("Selected pieces (2): Front, Back", " ".join(labels))
        self.assertNotIn("piece", props)

        # Four pieces selected: summarized cleanly without overflowing.
        g = store.load(root)
        p3 = editing.add_rectangle(g, "Sleeve L", (1.0, 0.0), (1.3, 0.4))
        p4 = editing.add_rectangle(g, "Sleeve R", (1.4, 0.0), (1.7, 0.4))
        store.save(root, g)
        state.selection.update([p3.id, p4.id])
        labels, _ = draw_labels()
        self.assertIn("Selected pieces (4): Front, Back (+2 more)", " ".join(labels))


if __name__ == "__main__":
    unittest.main()
