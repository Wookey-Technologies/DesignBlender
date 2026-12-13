# SPDX-License-Identifier: Apache-2.0
import math
from pathlib import Path
import threading
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import bmesh
import bpy
import numpy as np
from mathutils import Matrix
from mathutils.bvhtree import BVHTree

import designblender
from designblender.blender import fabric_look, finish_armature, finished_mesh, fold_tools, game_asset, game_bake, game_job, game_mesh, hardware_mesh, shape_object, store, surface_parts
from designblender.core import hardware
from blender.test_finished_mesh import flat_panels
from blender.test_finish_armature import rigged_tubes, evaluated
from blender.test_check_tools import _make_draped_tube
from designblender.export import texture_bake
from test_fold_tools import make_fold


def make(root, targets=(400, 180, 80), size=64, ao=False):
    for step in game_asset.make(root, size, targets, ao):
        if isinstance(step, game_bake.Bake):
            with bpy.context.temp_override(**step.context):
                bpy.ops.object.bake(**step.options)
    return game_asset.levels(root)


def pixels(image):
    values = np.empty(image.size[0]*image.size[1]*4, np.float32)
    image.pixels.foreach_get(values)
    return values.reshape(image.size[1], image.size[0], 4)


def world(obj):
    points = evaluated(obj)
    matrix = np.array(obj.matrix_world)
    return points @ matrix[:3, :3].T + matrix[:3, 3]


class GameAssetTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)

    def fixture(self):
        g, root, cloth = flat_panels(.035)
        root.designblender_finish.density = 0
        finished, _ = finished_mesh.create(root, g)
        return root, cloth, finished

    def check_clean(self):
        self.assertFalse(any(s.get(game_bake.MARK) for s in bpy.data.scenes))
        self.assertFalse(any(m.get(game_bake.MARK) for m in bpy.data.meshes))
        self.assertFalse(any(m.name.startswith(game_bake.SCENE) for m in bpy.data.materials))
        self.assertFalse(any(m.name.startswith(game_bake.SCENE) for m in bpy.data.images))

    def test_layout_material_thickness_levels_and_source_are_preserved(self):
        root, cloth, finished = self.fixture()
        before = root[store.PROPERTY], finished.data, cloth.data
        source_uv = np.array([u.vector[:] for u in finished.data.uv_layers['Pattern'].uv])
        objects = make(root, ao=True)
        self.assertEqual(len(objects), 3)
        material = objects[0].data.materials[0]
        for obj, count in zip(objects, (400, 180, 80)):
            self.assertLessEqual(len(obj.data.polygons), count)
            self.assertEqual(list(obj.data.materials), [material])
            self.assertEqual(obj.data.uv_layers.active.name, 'UVMap')
            self.assertEqual(obj.data.uv_layers.active_render.name, 'UVMap')
            uv = np.array([u.vector[:] for u in obj.data.uv_layers['UVMap'].uv])
            self.assertGreaterEqual(uv.min(), -1e-6)
            self.assertLessEqual(uv.max(), 1+1e-6)
            fabric = np.array([u.vector[:] for u in obj.data.uv_layers['Pattern'].uv]).reshape(-1, 3, 2)
            atlas = uv.reshape(-1, 3, 2)
            def area(p):
                a, b = p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]
                return np.abs(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0])
            source_area, atlas_area = area(fabric), area(atlas)
            faces = source_area > 1e-10  # the thickness has no area in fabric space
            ratio = atlas_area[faces]/source_area[faces]
            np.testing.assert_allclose(ratio, ratio.mean(), rtol=2e-4)
            bm = bmesh.new()
            bm.from_mesh(obj.data)
            self.assertTrue(all(e.is_manifold for e in bm.edges))
            self.assertGreater(bm.calc_volume(signed=True), 0)
            bm.free()
        self.assertEqual((root[store.PROPERTY], finished.data, cloth.data), before)
        np.testing.assert_array_equal(source_uv, np.array([u.vector[:] for u in finished.data.uv_layers['Pattern'].uv]))
        self.assertTrue(finished.hide_render)
        self.assertFalse(objects[0].hide_render)
        self.assertTrue(objects[1].hide_render and objects[2].hide_render)
        self.assertFalse(game_asset.stale(root))
        self.assertGreater(game_asset.collection(root)[game_asset._DENSITY], 0)
        normal = next(n.image for n in material.node_tree.nodes if n.type == 'TEX_IMAGE' and n.label == 'Normal')
        # Flat fronts and backs must not acquire an object-space gradient.
        self.assertGreater(np.mean(pixels(normal)[..., 2]), .9)
        self.check_clean()
        finished_mesh.show(root, True)
        self.assertTrue(all(o.hide_render for o in objects))
        self.assertFalse(finished.hide_render)
        root.designblender_finish.thickness = False
        self.assertTrue(game_asset.stale(root))

    def test_cancel_pin_radius_returns_to_the_game_level(self):
        from animation_samples import playback
        from designblender.blender import fabric_panels, finish_animation, pin_tools
        from designblender.core import pins
        g, root, cloth = flat_panels(.04)
        pin = pins.add(g, g.pieces[0].id, (.1, .15))
        store.save(root, g)
        pin_tools.select(bpy.context, pin.id)
        playback(root, cloth)
        finish, _ = finish_animation.follow(root)
        level, = make(root, (100,))
        settings = bpy.context.scene.designblender_pin
        radius = settings.radius
        settings.radius = radius + 5
        settings.radius = radius
        fabric_panels._forget_field_edit()
        bpy.context.scene.frame_set(2)
        self.assertTrue(finish_animation.active(root))
        for obj in (level, finish, cloth):
            self.assertEqual(obj.visible_get(), obj == level)
            self.assertEqual(not obj.hide_render, obj == level)

    def test_escape_from_fold_preview_restores_the_shown_level_for_view_and_render(self):
        root, item = make_fold()
        root.designblender_finish.density = 0
        self.assertEqual(bpy.ops.designblender.create_finished_mesh(), {'FINISHED'})
        cloth, finished = shape_object.find(root), finished_mesh.find(root)
        levels = make(root, (100, 60))
        game_asset.show(root, 2)
        turn, mesh = fold_tools._turn(bpy.context, root, store.load(root), [item])
        fold_tools._check_preview(cloth, mesh)
        preview = fold_tools._Preview(cloth)
        turn.to(math.pi / 2, max_steps=1)
        preview.move(turn.positions)
        self.assertEqual(game_asset.shown(root), 0)
        operator = fold_tools.DESIGNBLENDER_OT_fold
        op = SimpleNamespace(preview=preview, _clean_up=lambda context: None)
        op.cancel = lambda context: operator.cancel(op, context)
        event = SimpleNamespace(type='ESC', value='PRESS')
        self.assertEqual(operator.modal(op, bpy.context, event), {'CANCELLED'})
        bpy.context.view_layer.update()
        self.assertEqual(game_asset.shown(root), 2)
        np.testing.assert_array_equal(shape_object.read(cloth).positions, preview.before)
        for obj in (cloth, finished, *levels):
            self.assertEqual(obj.visible_get(), obj == levels[1])
            self.assertEqual(not obj.hide_render, obj == levels[1])

    def test_cancel_and_failed_rebuild_keep_previous_result_and_clean_up(self):
        root, _, _ = self.fixture()
        old = make(root)
        old_names = [o.name for o in old]
        counts = tuple(len(c) for c in (bpy.data.meshes, bpy.data.materials, bpy.data.images))
        steps = game_asset.make(root, 64, [300, 100], False)
        for step in steps:
            if isinstance(step, game_bake.Bake):
                break
        steps.close()
        self.check_clean()
        self.assertEqual([o.name for o in game_asset.levels(root)], old_names)
        real_image = game_asset._image
        def broken(name, *args):
            if 'Normal' in name:
                raise ValueError('texture failure')
            return real_image(name, *args)
        with patch.object(game_asset, '_image', side_effect=broken):
            with self.assertRaisesRegex(ValueError, 'texture failure'):
                make(root)
        self.assertEqual(game_asset.levels(root), old)
        self.assertEqual(tuple(len(c) for c in (bpy.data.meshes, bpy.data.materials, bpy.data.images)), counts)
        self.check_clean()
        new = make(root, (300, 100))
        self.assertEqual([o.name for o in new], old_names[:2])
        self.check_clean()

    def test_bake_reads_both_fabrics_front_back_opacity_and_surface_values(self):
        root, _, finished = self.fixture()
        expected = [((.04, .2, .6), .23, .7, .6), ((.8, .1, .03), .8, 0, 1)]
        for slot, (color, roughness, metal, alpha) in enumerate(expected):
            material = bpy.data.materials.new('Test surface')
            material.use_nodes = True
            shader = material.node_tree.nodes['Principled BSDF']
            shader.inputs['Base Color'].default_value = (*color, 1)
            shader.inputs['Roughness'].default_value = roughness
            shader.inputs['Metallic'].default_value = metal
            shader.inputs['Alpha'].default_value = alpha
            finished.data.materials[slot] = material
        obj, = make(root, (500,), size=128)
        maps = {n.label: pixels(n.image) for n in obj.data.materials[0].node_tree.nodes if n.type == 'TEX_IMAGE'}
        uv = np.array([u.vector[:] for u in obj.data.uv_layers['UVMap'].uv]).reshape(-1, 3, 2).mean(axis=1)
        faces = np.array([p.vertices[:] for p in obj.data.polygons])
        xyz = np.array([v.co[:] for v in obj.data.vertices])[faces].mean(axis=1)
        normals = np.array([p.normal[:] for p in obj.data.polygons])
        xy = np.clip((uv*128).astype(int), 0, 127)
        for slot, (color, roughness, metal, alpha) in enumerate(expected):
            for back in (False, True):
                own = (xyz[:, 0] < .18 if slot == 0 else xyz[:, 0] > .22) & (normals[:, 2] < -.9 if back else normals[:, 2] > .9)
                self.assertTrue(own.any())
                x, y = xy[own].T
                np.testing.assert_allclose(texture_bake.to_linear(maps['BaseColor'][y, x, :3]), np.broadcast_to(color, (len(x), 3)), atol=.012)
                np.testing.assert_allclose(maps['BaseColor'][y, x, 3], alpha, atol=.012)
                np.testing.assert_allclose(maps['Roughness'][y, x, 0], roughness, atol=.012)
                np.testing.assert_allclose(maps['Metallic'][y, x, 0], metal, atol=.012)
        self.check_clean()

    def test_rigged_transformed_nonhuman_shell_weights_and_both_exporters(self):
        root, _, finished = self.fixture()
        rig, body = rigged_tubes(((-.15, 0), (.15, 0)), rings=5, sides=8)
        rig.matrix_world = Matrix.Translation((.04, -.1, .02)) @ Matrix.Rotation(.3, 4, 'X')
        finish_armature.attach(finished, body)
        rig.pose.bones[1].rotation_mode = 'XYZ'
        rig.pose.bones[1].rotation_euler.x = .3
        objects = make(root, (260, 120))
        for obj in objects:
            self.assertEqual(obj.find_armature(), rig)
            self.assertFalse(obj.modifiers[0].use_deform_preserve_volume)
            for vertex in obj.data.vertices:
                self.assertLessEqual(len(vertex.groups), 4)
                self.assertAlmostEqual(sum(g.weight for g in vertex.groups), 1, places=6)
        wanted = evaluated(objects[0])
        self.assertTrue(np.isfinite(wanted).all())
        # Export from a posed frame; each import gets an empty scene and the same bone pose.
        pose = {b.name: b.matrix_basis.copy() for b in rig.pose.bones}
        scene = bpy.context.scene
        with tempfile.TemporaryDirectory(dir='.') as folder:
            for kind, ext in (('GLTF', 'glb'), ('FBX', 'fbx')):
                path = str(Path(folder, 'asset.'+ext).resolve())
                files = game_asset.export(bpy.context, root, path, kind, True)
                empty = bpy.data.scenes.new('Import check')
                bpy.context.window.scene = empty
                try:
                    if kind == 'GLTF':
                        bpy.ops.import_scene.gltf(filepath=files[0])
                    else:
                        bpy.ops.import_scene.fbx(filepath=files[0])
                    imported = next(o for o in empty.objects if o.type == 'MESH' and 'LOD0' in o.name)
                    self.assertEqual(len(imported.data.materials), 1)
                    images = [n.image for n in imported.data.materials[0].node_tree.nodes if n.type == 'TEX_IMAGE' and n.image]
                    self.assertTrue(images)
                    self.assertTrue(all(i.size[0] == 64 and i.has_data for i in images))
                    arm = imported.find_armature()
                    self.assertIsNotNone(arm)
                    for bone in arm.pose.bones:
                        if bone.name in pose:
                            bone.matrix_basis = pose[bone.name]
                    actual = evaluated(imported)
                    # glTF splits the vertices at chart borders, so compare point sets in world space.
                    def world(obj, points):
                        m = np.array(obj.matrix_world)
                        return points @ m[:3, :3].T + m[:3, 3]
                    a, b = world(objects[0], wanted), world(imported, actual)
                    distance = np.linalg.norm(a[:, None]-b[None], axis=2)
                    self.assertLess(distance.min(axis=0).max(), .0002)
                    self.assertLess(distance.min(axis=1).max(), .0002)
                finally:
                    bpy.context.window.scene = scene
                    for obj in list(empty.objects):
                        bpy.data.objects.remove(obj, do_unlink=True)
                    bpy.data.scenes.remove(empty)
        self.assertEqual(game_asset.shown(root), 1)

    def test_low_level_stays_outside_a_close_body(self):
        root, _, _ = _make_draped_tube(radius=.105)
        _, body = rigged_tubes(rings=9, sides=32)
        root.designblender_finish.density = 1
        finished_mesh.create(root, store.load(root))
        collision = game_mesh.collision(root)
        tree = BVHTree.FromPolygons(collision.positions.tolist(), collision.triangles.tolist(), all_triangles=True)
        def crossings(obj):
            obj.data.calc_loop_triangles()
            faces = [t.vertices[:] for t in obj.data.loop_triangles]
            points = evaluated(obj)
            m = np.array(obj.matrix_world)
            points = points @ m[:3, :3].T + m[:3, 3]
            return len(BVHTree.FromPolygons(points.tolist(), faces, all_triangles=True).overlap(tree))
        with patch.object(game_mesh, 'body_intersections', return_value=np.empty(0, int)):
            coarse, = make(root, (160,))
            self.assertGreater(crossings(coarse), 0, 'fixture must exercise triangles cutting into the body')
        coarse, = make(root, (160,))
        self.assertEqual(crossings(coarse), 0)
        self.check_clean()

    def test_save_load_visibility_settings_and_invalid_targets(self):
        root, _, _ = self.fixture()
        with self.assertRaisesRegex(ValueError, 'fewer triangles'):
            make(root, (100, 200))
        make(root, (240, 100))
        name = root.name
        game_asset.show(root, 2)
        with tempfile.TemporaryDirectory(dir='.') as folder:
            path = str(Path(folder, 'game.blend').resolve())
            bpy.ops.wm.save_as_mainfile(filepath=path)
            bpy.ops.wm.open_mainfile(filepath=path)
        root = bpy.data.objects[name]
        self.assertEqual(game_asset.shown(root), 2)
        self.assertFalse(game_asset.levels(root)[1].hide_render)
        self.assertTrue(finished_mesh.find(root).hide_render)
        self.assertEqual(root.designblender_game.size, '2048')
        self.check_clean()

    def test_duplicate_budgets_keep_one_level_and_show_clamps_to_it(self):
        root, _, _ = self.fixture()
        objects = make(root, (500, 500, 500))
        self.assertEqual(len(objects), 1)
        game_asset.show(root, 4)
        self.assertEqual(game_asset.shown(root), 1)
        self.assertFalse(objects[0].hide_render)
        self.check_clean()

    def test_export_warns_about_the_hidden_finish_and_crossing_level_by_name(self):
        from blender.test_check_tools import _make_cylinder_object
        root, _, _ = _make_draped_tube(radius=.21)
        finished, _ = finished_mesh.create(root, store.load(root))
        level, = make(root, (5000,))
        self.assertTrue(finished.hide_viewport)
        target = _make_cylinder_object('New body')
        bpy.context.scene.designblender.body = target
        target.location.x = .06
        messages = []
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder, 'asset.glb'))
            game_asset.export(bpy.context, root, path, 'GLTF', False,
                              report=lambda level, text: messages.append(text))
        for obj in (finished, level):
            self.assertTrue(any(obj.name in text and target.name in text and 'near' in text
                                for text in messages), messages)
        self.assertTrue(finished.hide_viewport)
        self.assertFalse(level.hide_viewport)

    def test_gltf_checks_the_level_without_an_unapplied_correction(self):
        from blender.test_check_tools import _make_cylinder_object
        from blender.test_finish_clearance import surface
        from designblender.blender import body
        from designblender.core import checks
        root, _, _ = _make_draped_tube()
        finished_mesh.create(root, store.load(root))
        level, = make(root, (5000,))
        target = _make_cylinder_object()
        bpy.context.scene.designblender.body = target
        collision = body.read(bpy.context, target)
        level.keyframe_insert(data_path='location', frame=1)
        level.location.x += .05
        level.keyframe_insert(data_path='location', frame=2)
        bpy.context.scene.frame_set(2, subframe=.25)
        modifier = level.modifiers.new('Fit to body', 'DISPLACE')
        modifier.direction = 'X'
        modifier.mid_level = 0
        modifier.strength = -.05

        def crossings(obj):
            return checks.check_surface_crossings(*surface(obj), collision.positions, collision.triangles).count

        self.assertEqual(crossings(level), 0)
        messages = []
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder, 'level.glb'))
            game_asset.export(bpy.context, root, path, 'GLTF', False,
                              report=lambda level, text: messages.append(text))
            self.assertEqual(bpy.context.scene.frame_current_final, 2.25)
            before = set(bpy.context.scene.objects)
            bpy.ops.import_scene.gltf(filepath=path)
            imported, = [o for o in bpy.context.scene.objects if o not in before and o.type == 'MESH']
            self.assertGreater(crossings(imported), 0)
        self.assertTrue(any(level.name + ' crosses ' + target.name in w for w in messages), messages)
        self.assertTrue(any(modifier.name in w and level.name in w for w in messages), messages)
        self.assertTrue(modifier.show_viewport)
        self.assertEqual(crossings(level), 0)

    def test_export_checks_all_actual_destinations_before_writing(self):
        root, _, _ = self.fixture()
        objects = make(root, (260, 120))
        with tempfile.TemporaryDirectory() as folder:
            for kind, ext in (('GLTF', 'glb'), ('FBX', 'fbx')):
                for separate in (False, True):
                    with self.subTest(kind=kind, separate=separate):
                        path = Path(folder, 'asset.' + ext)
                        existing = path.with_name('asset_LOD1.' + ext) if separate else path
                        existing.write_bytes(b'Previous export')
                        before = game_asset.shown(root), [o.select_get() for o in objects]
                        with patch.object(bpy.ops.export_scene, 'gltf') as gltf, patch.object(bpy.ops.export_scene, 'fbx') as fbx:
                            with self.assertRaisesRegex(FileExistsError, existing.name):
                                game_asset.export(bpy.context, root, str(path), kind, separate)
                            gltf.assert_not_called()
                            fbx.assert_not_called()
                        self.assertEqual(existing.read_bytes(), b'Previous export')
                        self.assertFalse(path.with_name('asset_LOD0.' + ext).exists())
                        self.assertEqual((game_asset.shown(root), [o.select_get() for o in objects]), before)
                        existing.unlink()

    def test_mirrored_cloth_keeps_fronts_with_and_without_thickness(self):
        root, _, finished = self.fixture()
        root.matrix_world = Matrix.Translation((1, 2, 3)) @ Matrix.Rotation(.7, 4, 'Y') @ Matrix.Diagonal((-2, 3, 4, 1))
        for thickness in (False, True):
            with self.subTest(thickness=thickness):
                finished_mesh.show(root, True)
                root.designblender_finish.thickness = thickness
                source = world(finished)
                obj, = make(root, (5000,))
                actual = world(obj)
                distance = np.linalg.norm(actual[:, None]-source[None], axis=2)
                self.assertLess(distance.min(axis=0).max(), 2e-6)
                self.assertLess(distance.min(axis=1).max(), 2e-6)
                self.assertGreater(len(obj.data.polygons), 0)
                bm = bmesh.new()
                bm.from_mesh(obj.data)
                if thickness:
                    self.assertTrue(all(edge.is_manifold for edge in bm.edges))
                    self.assertGreater(bm.calc_volume(signed=True), 0)
                else:
                    self.assertTrue(any(edge.is_boundary for edge in bm.edges))
                bm.free()
        self.check_clean()

    def test_disconnected_hardware_shares_its_anchor_weights_at_every_level(self):
        root, cloth, _ = self.fixture()
        garment = store.load(root)
        points, faces = [], []
        for center in (-.035, .035):
            start = len(points)
            points.extend((x+center, y, z) for x, y, z in (
                (-.008, -.006, 0), (.008, -.006, 0), (.008, .006, 0), (-.008, .006, 0),
                (-.008, -.006, .006), (.008, -.006, .006), (.008, .006, .006), (-.008, .006, .006)))
            faces.extend([start+i for i in face] for face in (
                (0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)))
        mesh = bpy.data.meshes.new('Buckle and pin')
        mesh.from_pydata(points, [], faces)
        key = hardware_mesh.link_mesh(root, garment, mesh)
        hardware.add(garment, garment.pieces[0].id, key, (.1, .15), 'Buckle and pin', lift=.006)
        store.save(root, garment)
        positions = shape_object.read(cloth).positions
        shape_object.move(cloth, np.column_stack((np.full(len(positions), .13), positions[:, 1]-.15, .4+positions[:, 0])))
        rig, body = rigged_tubes()
        finished_mesh.create(root, garment)
        finish_armature.attach(finished_mesh.find(root), body)
        bpy.context.view_layer.update()
        surface_parts.refresh(root)
        source = world(hardware_mesh.instances(root)[0])
        probe = hardware_mesh._probe(root)
        names = [bone.name for bone in rig.data.bones]
        expected = np.zeros(len(names))
        for group in probe.data.vertices[0].groups:
            expected[names.index(probe.vertex_groups[group.group].name)] = group.weight
        self.assertTrue((expected > .1).all(), 'anchor must blend both bones')
        objects = make(root, (5000, 600))
        samples = []
        for obj in objects:
            before = world(obj)
            used = np.flatnonzero(np.linalg.norm(before[:, None]-source[None], axis=2).min(axis=1) < 1e-6)
            self.assertEqual(len(used), len(source))
            actual = np.zeros((len(used), len(names)))
            for row, index in enumerate(used):
                for group in obj.data.vertices[index].groups:
                    actual[row, names.index(obj.vertex_groups[group.group].name)] = group.weight
            np.testing.assert_allclose(actual, np.broadcast_to(expected, actual.shape), atol=1e-6)
            samples.append((obj, used, before[used]))
        rig.pose.bones[1].rotation_mode = 'XYZ'
        rig.pose.bones[1].rotation_euler.y = .8
        bpy.context.view_layer.update()
        transform = sum(weight*np.array(bone.matrix @ bone.bone.matrix_local.inverted())
                        for weight, bone in zip(expected, rig.pose.bones))
        for obj, used, before in samples:
            np.testing.assert_allclose(world(obj)[used], before @ transform[:3, :3].T + transform[:3, 3], atol=2e-6)
        self.check_clean()

    def test_progress_is_replaced_while_blender_reads_the_old_file(self):
        # Windows refuses to replace a file that another process has open.
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            game_job._write(path, progress=.1, text='First')
            reader = (path / 'progress.json').open()
            closing = threading.Timer(.2, reader.close)
            closing.start()
            try:
                game_job._write(path, progress=.2, text='Second')
            finally:
                closing.join()
            self.assertIn('Second', (path / 'progress.json').read_text())

    def test_background_copy_preserves_transformed_unattached_geometry(self):
        root, cloth, finished = self.fixture()
        root.matrix_world = Matrix.Translation((1, 2, 3)) @ Matrix.Rotation(.7, 4, 'Y') @ Matrix.Diagonal((2, 3, 4, 1))
        settings = root.designblender_game
        settings.size, settings.levels, settings.occlusion = '1024', 1, False
        settings.triangles = (260, 120, 80, 40)
        old, = make(root, (260,), size=1024)
        expected = world(old)
        before = root[store.PROPERTY], cloth.data, finished.data, root.matrix_world.copy()
        job = game_job.Job(root)
        try:
            self.assertEqual(job.process.wait(), 0, job.error())
            job.adopt(root)
            obj, = game_asset.levels(root)
            self.assertEqual(obj.parent, root)
            self.assertIsNone(obj.find_armature())
            np.testing.assert_allclose(world(obj), expected, atol=2e-6)
            self.assertEqual((root[store.PROPERTY], cloth.data, finished.data, root.matrix_world), before)
            self.assertFalse(game_asset.stale(root))
        finally:
            job.close()
        self.check_clean()

    def test_background_bake_includes_unsaved_unpacked_print_pixels(self):
        root, _, _ = self.fixture()
        garment = store.load(root)
        for fabric in garment.fabrics:
            fabric.color = (1, 1, 1)
        store.save(root, garment)
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder, 'print.png'))
            image = bpy.data.images.new('Painted print', 8, 8)
            image.pixels.foreach_set(np.tile([1., 0, 0, 1], 64).astype(np.float32))
            image.filepath_raw, image.file_format = path, 'PNG'
            image.save()
            bpy.data.images.remove(image)
            image = bpy.data.images.load(path)
            image.pixels.foreach_set(np.tile([0., 0, 1, 1], 64).astype(np.float32))
            image.update()
            for fabric in garment.fabrics:
                fabric_look.set_image(fabric_look.material(root, fabric.id), image)
            finished_mesh.create(root, garment)
            settings = root.designblender_game
            settings.size, settings.levels, settings.occlusion = '1024', 1, False
            settings.triangles = (260, 120, 80, 40)
            before = pixels(image).copy(), Path(path).read_bytes(), image.filepath
            job = game_job.Job(root)
            try:
                self.assertEqual(job.process.wait(), 0, job.error())
                job.adopt(root)
                obj, = game_asset.levels(root)
                baked = next(n.image for n in obj.data.materials[0].node_tree.nodes if n.type == 'TEX_IMAGE' and n.label == 'BaseColor')
                color = pixels(baked)[..., :3].mean(axis=(0, 1))
                np.testing.assert_allclose(color, [0, 0, 1], atol=.01)
                np.testing.assert_array_equal(pixels(image), before[0])
                self.assertEqual((Path(path).read_bytes(), image.filepath), before[1:])
                self.assertTrue(image.is_dirty)
                self.assertFalse(image.packed_file)
            finally:
                job.close()
        self.check_clean()

    def test_background_copy_keeps_the_original_rig_pose_and_source(self):
        root, cloth, finished = self.fixture()
        make(root, (260,))
        rig, body = rigged_tubes(rings=5, sides=8)
        rig.matrix_world = Matrix.Translation((.05, -.1, .02)) @ Matrix.Rotation(.3, 4, 'X')
        finish_armature.attach(finished, body)
        self.assertTrue(game_asset.stale(root))
        rig.pose.bones[1].rotation_mode = 'XYZ'
        rig.pose.bones[1].rotation_euler.x = .3
        old, = make(root, (260,))
        self.assertFalse(game_asset.stale(root))
        expected = evaluated(old)
        matrix = old.matrix_world.copy()
        settings = root.designblender_game
        settings.size, settings.levels, settings.occlusion = '1024', 1, False
        settings.triangles = (260, 120, 80, 40)
        before = root[store.PROPERTY], cloth.data, finished.data, bpy.data.filepath
        job = game_job.Job(root)
        try:
            self.assertEqual(job.process.wait(), 0, job.error())
            job.adopt(root)
            obj, = game_asset.levels(root)
            self.assertEqual(obj.find_armature(), rig)
            self.assertEqual([o for o in bpy.data.objects if o.type == 'ARMATURE'], [rig])
            np.testing.assert_allclose(np.array(obj.matrix_world), np.array(matrix), atol=1e-6)
            np.testing.assert_allclose(evaluated(obj), expected, atol=2e-6)
            self.assertEqual((root[store.PROPERTY], cloth.data, finished.data, bpy.data.filepath), before)
            for node in obj.data.materials[0].node_tree.nodes:
                if node.type == 'TEX_IMAGE' and node.image:
                    self.assertTrue(node.image.packed_file)
                    self.assertTrue(node.image.filepath.startswith('//'))
        finally:
            job.close()
        self.check_clean()
