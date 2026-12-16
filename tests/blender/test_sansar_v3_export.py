# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import bpy
import numpy as np

import designblender
from designblender import solver
from designblender.blender import drape_record, sansar_export, shape_object, store
from designblender.blender.delaunay import cdt
from designblender.core import colorways, document as d, elastic, lines, meshing, sewing, shaping, sizes, stitches
from designblender.export import sansar_glb as glb, sansar_v3, sansar_v3_check
from designblender.solver.runner import STEP
from blender.test_sansar_export import _closed_tube_garment, _tube_positions, _datablock_counts
from samples import add_rectangle


def full_garment():
    g = _closed_tube_garment(.07)
    front, back = g.pieces
    crease = lines.add_line(g, front.id, [(.05, .3), (.45, .3)])
    lines.set_fold(g, [crease], .3, 'valley')
    placket = add_rectangle(g, 'Dart panel', .5, .3)
    dart = shaping.add_dart(g, placket.outline[2].id, .5, .06, .12)
    front, back, placket = g.pieces
    next(s for s in g.seams if s.id == dart).fold = d.Fold(.25, 'mountain')
    # Open sewing with a fold and a partial zipper.
    g.seams.append(d.Seam(g.new_id('seam'), [d.Span(front.outline[0].id)],
                         [d.Span(placket.outline[0].id)], fold=d.Fold(.1, 'valley'), zipper=d.Zipper(closed=.5)))
    front.grain = .25
    front.shrink_warp, front.shrink_weft = 10, 5
    front.interfacing = d.Interfacing(stretch=2, bending=3)
    front.layer, front.pressure = 2, -12
    front.steam = d.Steam(cell=1, values={'0,0': 20, '1,0': 20, '0,1': 20, '1,1': 20})
    front.hardware.append(d.Hardware(g.new_id('hardware'), 'Silver buckle', 'mesh-1', (.1, .1), weight=8))
    front.pins = [d.Pin(g.new_id('pin'), (.2, .2)), d.Pin(g.new_id('pin'), (.3, .4), hold='body'),
                  d.Pin(g.new_id('pin'), (.4, .4), enabled=False)]
    hole = d.Buttonhole(g.new_id('buttonhole'), (.2, .2))
    back.buttonholes = [hole]
    front.buttons = [d.Button(g.new_id('button'), (.2, .2), hole=hole.id, fastened=True)]
    g.attachments = [d.Attachment(g.new_id('attachment'), 'waist', [d.Span(front.outline[2].id)], width=.025),
                     d.Attachment(g.new_id('attachment'), 'hips', [d.Span(back.outline[2].id)], stiffness=123456)]
    g.elastics = [d.Elastic(g.new_id('elastic'), [d.Span(front.outline[1].id), d.Span(back.outline[3].id)], relaxed=40)]
    g.trims = [d.Trim(g.new_id('trim'), 'Neck piping', [d.Span(front.outline[2].id)])]
    stitches.add_stitch(g, [front.outline[2].id])
    frozen = add_rectangle(g, 'Frozen facing', .2, .1)
    frozen.state = 'frozen'
    frozen.pins = [d.Pin(g.new_id('pin'), (.1, .05))]
    g.fabrics.append(d.Fabric(g.new_id('fabric'), 'Silk contrast', color=(.1, .3, .8)))
    back.fabric = g.fabrics[-1].id
    look = colorways.add(g, 'Gold').id
    colorways.switch(g, look)
    g.fabrics[0].color = (.8, .4, .02)
    colorways.sync(g)
    colorways.switch(g, g.colorways[0].id)
    sizes.from_percent(g, {'Large': 110})
    return g, look


def show(g):
    mesh = meshing.build(g, cdt)
    # Use the tube for the first two pieces; put other panels clear of it.
    positions = np.zeros((len(mesh.rest), 3))
    own = mesh.vertex_piece < 2
    from dataclasses import replace
    tube = replace(mesh, rest=mesh.rest[own], vertex_piece=mesh.vertex_piece[own])
    positions[own] = _tube_positions(tube)
    for i in range(2, len(mesh.pieces)):
        selected = mesh.vertex_piece == i
        rest = mesh.rest[selected]
        positions[selected] = np.column_stack((rest[:, 0] + i, np.full(len(rest), -.3), rest[:, 1] + .7))
    root = store.create(bpy.context, g)
    shape_object.show(root, mesh, positions)
    bpy.context.scene.designblender.garment = root
    # This record remains provenance, independent of the live body selection.
    drape_record.restore(shape_object.find(root).data, dict(kind='custom', pose='bind', meshSha256='a' * 64, clearance=.002, settled=True))
    return root, mesh


class BlenderExportTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)

    def read(self, path):
        access = sansar_v3_check.read_checked(path.read_bytes())
        return access.doc, access.doc['extensions']['SANSAR_cloth'], access

    def test_welded_cuff_keeps_the_elastic_rim_and_the_sewn_side(self):
        g = d.new_garment('Cuff')
        g.particle_distance = .02
        panel = add_rectangle(g, 'Wrap', .24, .16)
        side, rim, other = panel.outline[1:]
        sewing.add_seam(g, [d.Span(side.id)], [d.Span(other.id, 1, 0)])
        elastic.set_edges(g, [rim.id, side.id])
        mesh = meshing.build(g, cdt)
        angle = mesh.rest[:, 0] * 2 * np.pi / .24
        points = np.column_stack((.038 * np.cos(angle), .038 * np.sin(angle), mesh.rest[:, 1]))
        root = store.create(bpy.context, g)
        shape_object.show(root, mesh, points)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, 'cuff.glb')
            sansar_export.export(bpy.context, root, str(path))
            _, ext, access = self.read(path)
        self.assertEqual(len(ext['attachments']), 2)
        loop, run = sorted(ext['attachments'], key=lambda item: not item['closed'])
        self.assertEqual([item['kind'] for item in (loop, run)], ['elastic', 'elastic'])
        self.assertTrue(loop['closed'])
        self.assertFalse(run['closed'])
        top, down = [access.read(item['particles']) for item in (loop, run)]
        self.assertEqual(len(top), len(mesh.edge_vertices[rim.id]) - 1)
        self.assertEqual(len(down), len(mesh.edge_vertices[side.id]))
        self.assertEqual(set(down), set(access.read(ext['seams'][0]['particles'])))
        self.assertEqual(len(set(top) & set(down)), 1)

    def test_damping_matches_free_cloth(self):
        g = d.new_garment('Free cloth')
        add_rectangle(g, 'Sheet', .2, .2)
        mesh = meshing.build(g, cdt)
        start = np.column_stack((mesh.rest, np.ones(len(mesh.rest))))
        sim = solver.backend().start(solver.cloth_input(g, mesh, start)[0])
        self.addCleanup(sim.close)
        # Get moving well above the settling range, then coast without gravity.
        for _ in range(12):
            sim.step(STEP)
        distance = sim.motion()
        sim.set_gravity(0)
        sim.step(STEP)
        retained = sim.motion() / distance
        root = store.create(bpy.context, g)
        shape_object.show(root, mesh, sim.positions())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, 'sheet.glb')
            sansar_export.export(bpy.context, root, str(path))
            damping = self.read(path)[1]['fabrics'][0]['damping']
            self.assertAlmostEqual(np.exp(-damping * STEP), retained)

    def test_free_drag_matches_export_at_each_quality_and_the_substep_limits(self):
        g = d.new_garment('Free cloth')
        g.particle_distance = .02
        add_rectangle(g, 'Sheet', .2, .2)
        mesh = meshing.build(g, cdt)
        start = np.column_stack((mesh.rest, np.ones(len(mesh.rest))))
        damping = sansar_v3.prepare(g, mesh, start).extension['fabrics'][0]['damping']
        for rate in (60, 110, 120, 150, 240):
            with self.subTest(rate=rate):
                sim = solver.backend().start(solver.cloth_input(g, mesh, start)[0])
                self.addCleanup(sim.close)
                # Coast well above the settling range for half a second.
                for _ in range(rate // 2):
                    sim.step(1 / rate)
                sim.set_gravity(0)
                sim.step(1 / rate)
                initial = sim.motion()
                for _ in range(rate // 2):
                    sim.step(1 / rate)
                self.assertAlmostEqual(sim.motion() / initial, np.exp(-damping / 2), delta=1e-4)

    def test_complete_garment_exports_checks_and_imports_as_ordinary_glb(self):
        g, look = full_garment()
        root, mesh = show(g)
        before = _datablock_counts()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, 'all.glb')
            warnings = sansar_export.export(bpy.context, root, str(path), texture_size=1024)
            self.assertEqual(_datablock_counts(), before)
            saved, ext, access = self.read(path)
            self.assertEqual(ext['schemaVersion'], 3)
            self.assertEqual(len(ext['pieces']), 4)
            used = {image['bufferView'] for image in saved.get('images', [])} | {a['bufferView'] for a in saved['accessors']}
            self.assertEqual(used, set(range(len(saved['bufferViews']))))
            referenced = set(ext.get(k) for k in ('triangleRestScale',)) | {
                item[k] for key in ('seams', 'folds', 'attachments') for item in ext[key]
                for k in ('particles', 'pairs', 'weights', 'restLength') if k in item}
            for prim in (p for m in saved['meshes'] for p in m['primitives']):
                referenced |= set(prim['attributes'].values()) | {prim['indices']}
            self.assertEqual(referenced - {None}, set(range(len(saved['accessors']))), 'No unused geometry')
            self.assertEqual(len(ext['fabrics']), 3)
            self.assertEqual(ext['body'], dict(kind='custom', pose='bind', meshSha256='a' * 64, clearance=.002))
            self.assertNotIn('layer', ext)
            self.assertEqual(ext['pieces'][0]['layer'], 2)
            self.assertEqual(ext['pieces'][0]['pressure'], -12)
            self.assertEqual({s['kind'] for s in ext['seams']}, {'welded', 'stitched'})
            self.assertTrue(any('fold' not in s for s in ext['seams']))
            self.assertTrue(any((access.read(s['pairs'])[-1, 0] == access.read(s['pairs'])[-1, 1])
                                for s in ext['seams'] if s['kind'] == 'stitched' and 'fold' in s))
            self.assertTrue(ext['folds'])
            self.assertEqual({a['kind'] for a in ext['attachments']}, {'body', 'pin', 'elastic'})
            self.assertEqual(sum(a['kind'] == 'elastic' for a in ext['attachments']), 2)
            self.assertTrue(any('weights' in a for a in ext['attachments'] if 'region' in a))
            self.assertTrue(any('stiffness' not in a for a in ext['attachments'] if 'region' in a))
            self.assertTrue(any(a.get('stiffness') == 123456 for a in ext['attachments']))
            pins = [pin for p in g.pieces for pin in p.pins if not pin.enabled or p.state == 'frozen']
            self.assertFalse({pin.id for pin in pins} & {a['name'] for a in ext['attachments']})
            self.assertEqual(len(access.read(ext['triangleRestScale'])), len(mesh.triangles))
            self.assertTrue(saved.get('images'))
            self.assertTrue(any('Silver buckle' in w and '8 g' in w for w in warnings))
            self.assertTrue(any('zipper' in w for w in warnings))
            self.assertTrue(any('binding' in w for w in warnings))
            self.assertTrue(any('button' in w for w in warnings))
            imported_before = set(bpy.data.objects)
            self.assertEqual(bpy.ops.import_scene.gltf(filepath=str(path)), {'FINISHED'})
            imported = [o for o in bpy.data.objects if o not in imported_before and o.type == 'MESH']
            self.assertEqual(len(imported), 2)
            cloth, button = sorted(imported, key=lambda o: o.name.startswith('button'))
            self.assertEqual(len(cloth.data.loop_triangles), len(mesh.triangles))
            self.assertEqual(len(button.data.loop_triangles), 148)
            self.assertEqual(ext['parts'][0]['name'], button.name)

    def test_same_garment_mirrored_scaled_two_sizes_and_colorway(self):
        original, look = full_garment()
        with tempfile.TemporaryDirectory() as folder:
            rest_widths = []
            for size in ('Base', 'Large'):
                g = sizes.at_size(original, size)
                root, mesh = show(g)
                path = Path(folder, size + '.glb')
                sansar_export.export(bpy.context, root, str(path), texture_size=1024)
                saved, ext, access = self.read(path)
                base_rest = access.read(saved['meshes'][0]['primitives'][0]['attributes']['_SANSAR_REST'])
                rest_widths.append(np.ptp(base_rest[:, 0]))
                shape_object.find(root).scale = (-1.5, 1.5, 1.5)
                mirror_path = path.with_stem(size + '-mirror')
                sansar_export.export(bpy.context, root, str(mirror_path), texture_size=1024, colorway=look)
                mirrored, changed, read = self.read(mirror_path)
                self.assertEqual(changed['pieces'], ext['pieces'])
                self.assertNotEqual(glb.buffer_view_bytes(saved, access.binary, saved['images'][0]['bufferView']),
                                    glb.buffer_view_bytes(mirrored, read.binary, mirrored['images'][0]['bufferView']))
                self.assertEqual(changed['fabrics'], ext['fabrics'])
                self.assertEqual(store.load(root).current_colorway, original.current_colorway)
                self.assertEqual(mirrored['nodes'][0].get('scale', [1, 1, 1]), [1, 1, 1])
                # Reflection keeps front winding and each piece's local rest size.
                p0 = access.read(saved['meshes'][0]['primitives'][0]['attributes']['POSITION'])
                p1 = read.read(mirrored['meshes'][0]['primitives'][0]['attributes']['POSITION'])
                expected = p0 * (-1.5, 1.5, 1.5)
                np.testing.assert_allclose(np.sort(p1, axis=0), np.sort(expected, axis=0), atol=1e-6)
                mirrored_rest = read.read(mirrored['meshes'][0]['primitives'][0]['attributes']['_SANSAR_REST'])
                np.testing.assert_allclose(np.sort(mirrored_rest, axis=0), np.sort(base_rest, axis=0), atol=1e-6)
                self.assertNotEqual(saved['images'], [])
                self.assertNotEqual(saved['buffers'][0]['byteLength'], 0)
            self.assertAlmostEqual(rest_widths[1] / rest_widths[0], 1.1, places=5)

    def test_invalid_finished_bytes_and_limits_leave_existing_target_untouched(self):
        g = _closed_tube_garment(.1)
        root, _ = show(g)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, 'keep.glb')
            path.write_bytes(b'existing garment')
            with patch.object(sansar_v3_check, 'check', side_effect=glb.GlbError('forced final check')) as validate:
                with self.assertRaisesRegex(sansar_export.ExportError, 'forced final check'):
                    sansar_export.export(bpy.context, root, str(path))
                validate.assert_called_once()
            self.assertEqual(path.read_bytes(), b'existing garment')
            shape_object.find(root).location = (101, 0, 0)
            with self.assertRaisesRegex(sansar_export.ExportError, '100 m'):
                sansar_export.export(bpy.context, root, str(path))
            self.assertEqual(path.read_bytes(), b'existing garment')
            self.assertEqual(list(Path(folder).iterdir()), [path])

    def test_point_entry_and_flat_triangle_errors_preserve_the_target(self):
        root, _ = show(_closed_tube_garment(.1))
        prepare = sansar_v3.prepare
        def too_many_points(result):
            result.extension['particleCount'] = 50001
        def flat_triangle(result):
            result.corner_rest[0] = 0
        def too_many_entries(result):
            result.lists.append((np.tile(result.triangles[0, :2], 500), 'SCALAR', 5123))
            result.extension['seams'] = [dict(name='Long sewing', kind='welded', particles=len(result.lists) - 1)] * 1001
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, 'keep.glb')
            path.write_bytes(b'original')
            for mutate, message in ((too_many_points, 'particle distance'), (flat_triangle, 'flat'),
                                    (too_many_entries, '1,000,000')):
                def changed(*args, **kwargs):
                    result = prepare(*args, **kwargs)
                    mutate(result)
                    return result
                with self.subTest(message=message), patch.object(sansar_v3, 'prepare', side_effect=changed):
                    with self.assertRaisesRegex(sansar_export.ExportError, message):
                        sansar_export.export(bpy.context, root, str(path))
                self.assertEqual(path.read_bytes(), b'original')

    def test_operator_ignores_old_scene_settings_and_body_is_optional(self):
        root, _ = show(_closed_tube_garment(.1))
        settings = bpy.context.scene.designblender_sansar
        # Blender stores enum items by number in saved scenes.
        settings['format'] = 0
        settings['fabric'] = 3
        for props in (settings.bl_rna.properties, bpy.ops.designblender.export_sansar.get_rna_type().properties):
            self.assertNotIn('format', props)
            self.assertNotIn('fabric', props)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, 'operator.glb')
            self.assertEqual(bpy.ops.designblender.export_sansar(filepath=str(path)), {'FINISHED'})
            ext = self.read(path)[1]
            self.assertEqual(ext['schemaVersion'], 3)
            self.assertEqual(ext['fabrics'][0]['density'], store.load(root).fabrics[0].density)
            self.assertIn('body', ext)
            drape_record.clear(shape_object.find(root).data)
            sansar_export.export(bpy.context, root, str(path))
            self.assertNotIn('body', self.read(path)[1])
