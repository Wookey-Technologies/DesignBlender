# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import tempfile
import unittest

import bpy
import numpy as np

import designblender
from designblender.blender import (
    button_mesh, finish_armature, finished_mesh, graphic_look, sansar_export,
    shape_object, stitch_mesh, store, surface_parts, zipper_mesh,
)
from designblender.core import buttons, fabrics, graphics, stitches
from blender.test_check_tools import _make_draped_tube
from blender.test_finish_armature import rigged_tubes
from blender.test_finish_clearance import cylinder, ring, create, surface, tree
from blender.test_zipper_mesh import panels
from graphic_samples import arrow_image


class QuadFinishTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)

    def test_uv_fabrics_graphics_thread_zipper_and_buttons_stay_on_their_pattern_points(self):
        g = panels(width=.08, spacing=.015)
        g.pieces[0].grain = .4
        denim = fabrics.add_fabric(g, 'Denim')
        g.pieces[1].fabric = denim.id
        stitches.add_stitch(g, [g.pieces[0].outline[0].id], offset=.008)
        buttons.add(g, g.pieces[0].id, (.04, .12))
        root = store.create(bpy.context, g)
        bpy.context.scene.designblender.garment = root
        key = graphic_look.link_image(root, g, arrow_image())
        graphics.add_graphic(g, g.pieces[0].id, key)
        store.save(root, g)
        cloth = shape_object.sync(root, g)
        surface_parts.refresh(root, g)
        parts = (stitch_mesh, zipper_mesh, button_mesh)
        before = [np.array([v.co[:] for v in kind.find(root).data.vertices]) for kind in parts]
        root.designblender_finish.topology = 'QUADS'
        root.designblender_finish.quad_size = .012
        root.designblender_finish.density = 0
        root.designblender_finish.thickness = False
        obj, _ = finished_mesh.create(root, g)
        for kind, expected in zip(parts, before):
            actual = np.array([v.co[:] for v in kind.find(root).data.vertices])
            np.testing.assert_allclose(actual, expected, atol=2e-7)
        self.assertEqual(list(obj.data.materials), list(cloth.data.materials))
        rest = np.empty(len(obj.data.loops)*2, np.float32)
        uv = np.empty_like(rest)
        obj.data.attributes[shape_object._REST].data.foreach_get('vector', rest)
        obj.data.uv_layers['Pattern'].uv.foreach_get('vector', uv)
        piece = np.empty(len(obj.data.polygons), np.int32)
        obj.data.attributes[shape_object._PIECE].data.foreach_get('value', piece)
        for face, own in zip(obj.data.polygons, piece):
            ids = face.loop_indices
            np.testing.assert_allclose(uv.reshape(-1, 2)[ids],
                                       fabrics.pattern_uv(rest.reshape(-1, 2)[ids], g.pieces[own].grain), atol=1e-7)
        self.assertIn(graphic_look.GROUP, obj.data.materials[0].node_tree.nodes)
        root.designblender_finish.density = 1
        self.assertTrue(all(kind.find(root) for kind in parts))

    def test_quads_clear_body_with_subdivision_thickness_and_attachment(self):
        target = cylinder()
        rig, other = rigged_tubes()
        bpy.data.objects.remove(other, do_unlink=True)
        names = [b.name for b in rig.data.bones]
        value = np.zeros((len(target.data.vertices), 2))
        value[:, 0] = 1
        finish_armature._write_weights(target, names, value)
        finish_armature._modifier(target, rig, True)
        bpy.context.scene.designblender.body = target
        sample = ring()
        root = sample[0]
        root.designblender_finish.topology = 'QUADS'
        root.designblender_finish.quad_size = .025
        obj = create(sample)
        finish_armature.attach(obj, target)
        from designblender.blender import body
        for density, thickness in ((1, True), (2, True), (2, False), (0, True)):
            rig.pose.bones[0].rotation_mode = 'XYZ'
            rig.pose.bones[0].rotation_euler.x = density*.12
            root.designblender_finish.density = density
            root.designblender_finish.thickness = thickness
            collision = body.read(bpy.context, target)
            p, t = surface(obj)
            self.assertEqual(len(tree(p, t).overlap(tree(collision.positions, collision.triangles))), 0,
                             (density, thickness))
            self.assertTrue(np.isfinite(p).all())

    def test_sansar_still_exports_exact_simulation_mesh(self):
        root, _, _ = _make_draped_tube()
        root.designblender_finish.topology = 'QUADS'
        with tempfile.TemporaryDirectory(dir='.') as folder:
            before, after = (str(Path(folder, name).resolve()) for name in ('before.glb', 'after.glb'))
            sansar_export.export(bpy.context, root, before)
            finished_mesh.create(root, store.load(root))
            sansar_export.export(bpy.context, root, after)
            self.assertEqual(Path(before).read_bytes(), Path(after).read_bytes())
