# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import bmesh
import bpy
import numpy as np

import designblender
from designblender import solver
from designblender.blender import finished_mesh, pattern_editor, sansar_export, shape_object, simulate, state, store, zipper_mesh
from designblender.blender.delaunay import cdt
from designblender.core import checks, document as doc, drape, editing, finish, meshing, sewing, zippers
from designblender.export import sansar, sansar_glb
from samples import add_rectangle


def panels(length=.2, spacing=.01, closed=.5, width=.04):
    g = doc.new_garment('Zipper panels')
    g.particle_distance = spacing
    a, b = [add_rectangle(g, name, width, length) for name in ('Left', 'Right')]
    a.placement, b.placement = doc.Placement(), doc.Placement(location=(width, 0, 0))
    seam = sewing.add_seam(g, [doc.Span(a.outline[1].id)], [doc.Span(b.outline[3].id, 1, 0)])
    sewing.set_zipper(g, [seam.id], closed=closed, color=(.8, .35, .04))
    return g


def band_zip(back_length=.18260):
    """Just the cloth on either side of a skirt opening, laid flat."""
    g = doc.new_garment('Side zip')
    g.particle_distance = .028
    front = add_rectangle(g, 'Front', .08, .18278)
    back = add_rectangle(g, 'Back', .08, back_length)
    bands = [add_rectangle(g, name, .08, .05) for name in ('Front band', 'Back band')]
    for panel, band in zip((front, back), bands):
        sewing.add_seam(g, [doc.Span(panel.outline[2].id)], [doc.Span(band.outline[0].id, 1, 0)])
    seam = sewing.add_seam(g, [doc.Span(p.outline[1].id) for p in (front, bands[0])],
                           [doc.Span(p.outline[3].id, 1, 0) for p in (back, bands[1])])
    sewing.set_zipper(g, [seam.id])
    return g


def arranged(g, mesh):
    width = max(g.pieces[0].points.values())[0]
    return np.column_stack((mesh.rest[:, 0] + mesh.vertex_piece * width, mesh.rest[:, 1], np.zeros(len(mesh.rest))))


def shape(mesh, positions):
    return drape.Shape(mesh.pieces, mesh.vertex_piece, mesh.rest, mesh.triangles, positions)


def simulate_panels(g, mesh, positions, steps=240):
    data, _ = solver.cloth_input(g, mesh, positions)
    width = max(g.pieces[0].points.values())[0]
    x = mesh.rest[:, 0] - np.where(mesh.vertex_piece == 0, width, 0)
    data.locked = (mesh.rest[:, 1] < g.particle_distance * .6) & (abs(x) > width*.475)
    sim = solver.backend().start(data, [], gravity=-9.81, floor=None)
    try:
        for _ in range(steps):
            sim.step(1/120)
        return sim.positions()
    finally:
        sim.close()


def hanging(g, mesh):
    width = max(g.pieces[0].points.values())[0]
    height = max(p[1] for p in g.pieces[0].points.values())
    left = mesh.vertex_piece == 0
    return np.column_stack((mesh.rest[:, 0]-np.where(left, width, 0),
                            np.where(left, -.012, .012), height-mesh.rest[:, 1]))


class ZipperMeshTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)

    def root(self, g):
        root = store.create(bpy.context, g)
        bpy.context.scene.designblender.garment = root
        cloth = shape_object.sync(root, g)
        return root, cloth

    def assert_shell(self, obj):
        bpy.context.view_layer.update()
        evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        mesh = evaluated.to_mesh()
        bm = bmesh.new()
        try:
            bm.from_mesh(mesh)
            self.assertTrue(all(e.is_manifold for e in bm.edges))
            self.assertTrue(np.isfinite([v.co[:] for v in mesh.vertices]).all())
        finally:
            bm.free()
            evaluated.to_mesh_clear()

    def test_every_vertex_stop_solver_finish_thickness_and_export(self):
        g = panels(length=.1)
        mesh = meshing.build(g, cdt)
        positions = arranged(g, mesh)
        root, cloth = self.root(g)
        root.designblender_finish.density = 0
        chain = mesh.chains[0]
        for fraction in np.r_[.0001, chain.fractions]:
            with self.subTest(fraction=fraction):
                g.seams[0].zipper.closed = float(fraction)
                runs = sewing.sewn_runs(g, mesh)
                self.assertTrue(all(len(c.a) > 1 for c in runs))
                data, _ = solver.cloth_input(g, mesh, positions)
                self.assertEqual([len(a) for a, _ in data.seams], [len(c.a) for c in runs])
                sim = solver.backend().start(data, [], gravity=0, floor=None)
                try:
                    sim.step(1/120)
                finally:
                    sim.close()
                result = finish.build(g, shape(mesh, positions), mesh.chains)
                self.assertEqual(finish._invalid(result.faces), set())
                store.save(root, g)
                obj, _ = finished_mesh.create(root, g)
                self.assert_shell(obj)
                welded = sansar.prepare(g, mesh, positions)
                self.assertEqual(len(welded.positions), len(result.positions))
                again = meshing.build(g, cdt)
                np.testing.assert_array_equal(again.rest, mesh.rest)
                np.testing.assert_array_equal(again.triangles, mesh.triangles)
        self.assertIs(shape_object.find(root), cloth)

    def test_several_spans_and_two_chains_have_one_global_stop(self):
        g = doc.new_garment('Two chains')
        a = add_rectangle(g, 'Long', .04, .1)
        b, c = [add_rectangle(g, name, .04, .05) for name in ('Lower', 'Upper')]
        sewing.add_seam(g, [doc.Span(a.outline[1].id)],
                        [doc.Span(b.outline[3].id, 1, 0), doc.Span(c.outline[3].id, 1, 0)])
        sewing.set_zipper(g, [g.seams[0].id])
        mesh = meshing.build(g, cdt)
        self.assertEqual(len(mesh.chains), 2)
        positions = np.column_stack((mesh.rest[:, 0]+np.where(mesh.vertex_piece == 0, 0, .04),
                                     mesh.rest[:, 1]+np.where(mesh.vertex_piece == 2, .05, 0),
                                     np.zeros(len(mesh.rest))))
        for fraction in np.unique(np.concatenate([c.fractions for c in mesh.chains])):
            g.seams[0].zipper.closed = float(fraction)
            runs = sewing.sewn_runs(g, mesh)
            result = finish.build(g, shape(mesh, positions), runs)
            self.assertEqual(finish._invalid(result.faces), set())
            welded = sansar.prepare(g, mesh, positions)
            self.assertEqual(len(welded.positions), len(result.positions))
            self.assertTrue(all(len(c.a) > 1 for c in runs))
            # Keep the two unsewn panel hems apart in the solver's starting shape.
            start = positions.copy()
            start[mesh.vertex_piece == 1, 1] -= .001
            start[mesh.vertex_piece == 2, 1] += .001
            data, _ = solver.cloth_input(g, mesh, start)
            sim = solver.backend().start(data, [], gravity=0, floor=None)
            try:
                sim.step(1/120)
            finally:
                sim.close()
        # A split on one side introduces more spans without altering closure.
        editing.split_edge(g, a.outline[1].id, .3)
        sewing.flip_zipper(g, [g.seams[0].id])
        g.seams[0].zipper.closed = .2
        mesh = meshing.build(g, cdt)
        runs = sewing.sewn_runs(g, mesh)
        self.assertTrue(all((c.fractions <= .2 + 1e-10).all() for c in runs))

    def test_zipper_crosses_both_waist_seams_at_one_stop(self):
        g = band_zip()
        seam, front = g.seams[-1], g.pieces[0]
        editing.split_edge(g, front.outline[1].id, .35)
        for flipped in (False, True):
            if flipped:
                sewing.flip_zipper(g, [seam.id])
            mesh = meshing.build(g, cdt)
            runs = [c for c in mesh.chains if c.seam == seam.id]
            pairs = [(mesh.vertex_piece[c.a[0]], mesh.vertex_piece[c.b[0]]) for c in runs]
            self.assertEqual(pairs, [(2, 3), (0, 1)] if flipped else [(0, 1), (2, 3)])
            self.assertAlmostEqual(runs[0].fractions[-1], runs[1].fractions[0])
            for chain in runs:
                for side in (chain.a, chain.b):
                    self.assertGreater(np.linalg.norm(np.diff(mesh.rest[side], axis=0), axis=1).min(), .01)
            seam.zipper.closed = runs[0].fractions[-1]
            self.assertEqual([c.seam for c in sewing.sewn_runs(g, mesh)].count(seam.id), 1)
            seam.zipper.closed = 1.
            self.assertEqual([c.seam for c in sewing.sewn_runs(g, mesh)].count(seam.id), 2)

    def test_offset_bands_still_change_piece_at_different_places(self):
        mesh = meshing.build(band_zip(back_length=.16), cdt)
        runs = mesh.chains[2:]
        self.assertEqual([(mesh.vertex_piece[c.a[0]], mesh.vertex_piece[c.b[0]]) for c in runs],
                         [(0, 1), (0, 3), (2, 3)])

    def test_one_zip_sews_through_the_band_with_or_without_lining(self):
        for lined in (False, True):
            g = band_zip()
            for i, piece in enumerate(g.pieces):
                piece.placement = doc.Placement(location=(.095 * (i % 2), .195 * (i // 2), 0.))
            root, _ = self.root(g)
            if lined:
                state.selection.update(p.id for p in g.pieces)
                area = next(a for a in bpy.context.screen.areas if a.type == 'VIEW_3D')
                with bpy.context.temp_override(area=area):
                    self.assertEqual(bpy.ops.designblender.add_layer_inside(), {'FINISHED'})
                g = store.load(root)
                self.assertEqual(len(g.pieces), 8)
                self.assertEqual(sum(s.zipper is not None for s in g.seams), 1)
            mesh, start, _ = shape_object.starting_shape(root, g)
            data, _ = solver.cloth_input(g, mesh, start)
            sim = solver.backend().start(data, [], gravity=0)
            try:
                for _ in range(200):
                    sim.step(1/120)
                self.assertTrue(sim.sewn())
                self.assertEqual(checks.check_open_seams(sim.positions(), mesh.chains).count, 0)
            finally:
                sim.close()

    def test_shared_four_way_corner_at_every_stop(self):
        g = doc.new_garment('Corner')
        ps = [add_rectangle(g, str(i), .04, .04) for i in range(4)]
        pairs = ((0, 1, 1, 3), (2, 3, 1, 3), (0, 2, 2, 0), (1, 3, 2, 0))
        for a, b, ea, eb in pairs:
            sewing.add_seam(g, [doc.Span(ps[a].outline[ea].id)], [doc.Span(ps[b].outline[eb].id, 1, 0)])
        sewing.set_zipper(g, [g.seams[0].id, g.seams[1].id])
        mesh = meshing.build(g, cdt)
        offsets = np.array([(0, 0), (.04, 0), (0, .04), (.04, .04)])
        positions = np.column_stack((mesh.rest+offsets[mesh.vertex_piece], np.zeros(len(mesh.rest))))
        for closed in np.linspace(0, 1, 5):
            sewing.set_zipper(g, [g.seams[0].id, g.seams[1].id], closed=float(closed))
            result = finish.build(g, shape(mesh, positions), sewing.sewn_runs(g, mesh))
            self.assertEqual(finish._invalid(result.faces), set())
            self.assertEqual(len(sansar.prepare(g, mesh, positions).positions), len(result.positions))

    def test_flip_keeps_all_pairings_and_moves_closed_start(self):
        g = panels(length=.1, closed=.3)
        before = meshing.build(g, cdt)
        pairs = lambda m: {(int(a), int(b)) for c in m.chains for a, b in zip(c.a, c.b)}
        sewn = sewing.sewn_runs(g, before)[0]
        sewing.flip_zipper(g, [g.seams[0].id])
        after = meshing.build(g, cdt)
        self.assertEqual(pairs(before), pairs(after))
        np.testing.assert_array_equal(before.rest, after.rest)
        np.testing.assert_array_equal(before.triangles, after.triangles)
        self.assertNotEqual(int(sewn.a[0]), int(sewing.sewn_runs(g, after)[0].a[0]))

    def test_half_closed_slider_tracks_sewn_pairs_when_spacing_changes(self):
        g = panels(length=.2, spacing=.02)
        root, cloth = self.root(g)
        cache = {}
        stops = []
        for spacing in (1., 1.1, .9):
            mesh = meshing.build(g, cdt, spacing_scale=spacing)
            shape_object.show(root, mesh, arranged(g, mesh))
            stop = sewing.sewn_runs(g, mesh)[0].fractions[-1]
            stops.append(stop)
            finished, _ = finished_mesh.create(root, g)
            for source in (cloth, finished):
                surface = zipper_mesh._surface(source, bpy.context.evaluated_depsgraph_get())
                actual = zipper_mesh.geometry(g, surface, cache)[0]
                expected = zippers.hardware(g, surface, {g.seams[0].id: stop}, mesh.seam_ends)[0]
                np.testing.assert_allclose(actual, expected, atol=1e-8)
        self.assertEqual(len(set(stops)), 3)

    def test_hardware_front_edges_material_and_current_positions(self):
        g = panels(length=.1, closed=.5)
        root, cloth = self.root(g)
        obj = zipper_mesh.find(root)
        self.assertIsNotNone(obj)
        self.assertTrue(obj.hide_select)
        self.assertEqual(obj.parent, root)
        before = shape_object.read(cloth)
        vertices = np.array([v.co[:] for v in obj.data.vertices])
        # Every block is on the front, including rows along open edges.
        self.assertGreater(vertices[:, 2].min(), 0)
        self.assertGreater(len(obj.data.polygons), 50)
        replacement = bpy.data.materials.new('User zipper metal')
        obj.data.materials[0] = replacement
        zipper_mesh.refresh(root, g)
        self.assertIs(obj.data.materials[0], replacement)
        moved = before.positions + (0, 0, .1)
        shape_object.move(cloth, moved)
        zipper_mesh.refresh(root, g)
        np.testing.assert_allclose(np.array([v.co[:] for v in obj.data.vertices]), vertices+(0, 0, .1), atol=1e-6)
        np.testing.assert_array_equal(shape_object.read(cloth).rest, before.rest)
        g.seams[0].zipper.color = (.1, .2, .8)
        store.save(root, g)
        np.testing.assert_allclose(replacement.diffuse_color[:3], g.seams[0].zipper.color)

    def test_closed_teeth_meet_and_open_teeth_stay_on_their_edges(self):
        g = panels(length=.1, closed=.5)
        mesh = meshing.build(g, cdt)
        positions = arranged(g, mesh)
        positions[mesh.vertex_piece == 1, 0] += .02
        surface = (mesh.pieces, mesh.triangle_piece, mesh.rest[mesh.triangles], positions[mesh.triangles])
        vertices, _, _ = zippers.hardware(g, surface)
        count = int(np.ceil(.1/(g.seams[0].zipper.width*.65)))
        blocks = vertices[:16*count].reshape(2, count, 8, 3)
        closed = (np.arange(count)+.5)/count <= .5
        # Closed rows meet at the midpoint of the paired edges, x = .05.
        np.testing.assert_allclose(blocks[0, closed, :, 0].max(axis=1), .05)
        np.testing.assert_allclose(blocks[1, closed, :, 0].min(axis=1), .05)
        # Open rows end at their own cloth edge, with their whole width inward.
        np.testing.assert_allclose(blocks[0, ~closed, :, 0].max(axis=1), .04)
        np.testing.assert_allclose(blocks[1, ~closed, :, 0].min(axis=1), .06)
        self.assertGreater(vertices[:, 2].min(), 0)
        # Rows still meet when the two cloth fronts have different normals.
        positions[mesh.vertex_piece == 1, 2] = mesh.rest[mesh.vertex_piece == 1, 0] * .3
        surface = (*surface[:3], positions[mesh.triangles])
        vertices, _, _ = zippers.hardware(g, surface)
        blocks = vertices[:16*count].reshape(2, count, 8, 3)
        distances = np.linalg.norm(blocks[0, closed, :, None]-blocks[1, closed, None, :], axis=-1)
        self.assertTrue(((distances.min(axis=2) < 1e-10).sum(axis=1) >= 4).all())

    def test_mirrored_hardware_and_duplicate_materials_are_independent(self):
        from designblender.core import mirroring
        g = panels(length=.1)
        mirroring.mirror_copy(g, [p.id for p in g.pieces])
        for p in g.pieces[2:]:
            p.placement = doc.Placement(location=(.2, 0, 0))
        root, cloth = self.root(g)
        hardware = zipper_mesh.find(root)
        vertices = np.array([v.co[:] for v in hardware.data.vertices])
        self.assertGreater(vertices[:, 2].min(), 0)
        self.assertEqual(len(hardware.data.materials), 2)
        duplicate = root.copy()
        bpy.context.collection.objects.link(duplicate)
        for child in root.children:
            other = child.copy()
            other.parent = duplicate
            bpy.context.collection.objects.link(other)
        zipper_mesh.refresh(duplicate, g)
        copied = zipper_mesh.find(duplicate)
        self.assertIsNot(copied.data, hardware.data)
        self.assertIsNot(copied.data.materials[0], hardware.data.materials[0])
        self.assertIs(shape_object.find(root), cloth)

    def test_applying_garment_size_keeps_hardware_width_in_world_meters(self):
        g = panels(length=.1)
        root, _ = self.root(g)
        root.scale = (2, 2, 2)
        bpy.context.view_layer.update()
        shape_object.apply_size(root)
        self.assertEqual(store.load(root).seams[0].zipper.width, .005)
        obj = zipper_mesh.find(root)
        matrix = np.array(shape_object.world_matrix(obj))
        local = np.array([v.co[:] for v in obj.data.vertices[:8]])
        world = local @ matrix[:3, :3].T + matrix[:3, 3]
        self.assertAlmostEqual(float(np.ptp(world[:, 0])), .0025, places=7)

    def test_hardware_finished_visibility_and_no_cost_without_zippers(self):
        g = panels()
        root, cloth = self.root(g)
        obj = zipper_mesh.find(root)
        with mock.patch.object(simulate, 'participates', return_value=True):
            zipper_mesh.moved(root)
            self.assertTrue(obj.hide_viewport and obj.hide_render)
        zipper_mesh.refresh(root, g)
        self.assertFalse(obj.hide_viewport or obj.hide_render)
        result, _ = finished_mesh.create(root, g)
        self.assertFalse(obj.hide_viewport)
        self.assertTrue(np.isfinite([v.co[:] for v in obj.data.vertices]).all())
        result.hide_render = True
        zipper_mesh._tick()
        self.assertTrue(obj.hide_render)
        result.hide_render = False
        finished_mesh.show(root, False)
        zipper_mesh.moved(root)
        zipper_mesh._tick()
        self.assertFalse(obj.hide_render)
        sewing.set_zipper(g, [g.seams[0].id], enabled=False)
        store.save(root, g)
        self.assertIsNone(zipper_mesh.find(root))
        self.assertNotIn(root.name, zipper_mesh._active)
        self.assertIsNone(zipper_mesh._tick())

    def test_save_reload_preserves_zipper_and_hardware(self):
        g = panels()
        root, _ = self.root(g)
        name = root.name
        finished_mesh.create(root, g)
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder, 'zipper.blend'))
            bpy.ops.wm.save_as_mainfile(filepath=path)
            bpy.ops.wm.open_mainfile(filepath=path)
        root = bpy.data.objects[name]
        self.assertEqual(store.load(root), g)
        zipper_mesh._tick()
        self.assertIsNotNone(zipper_mesh.find(root))
        self.assertTrue(zipper_mesh.find(root).hide_select)

    def test_open_and_closed_sansar_glb_exclude_selected_hardware(self):
        for closed in (0, .5, 1):
            g = panels(length=.1, closed=closed)
            root, cloth = self.root(g)
            shape_now = shape_object.read(cloth)
            positions = shape_now.positions.copy()
            opening = np.maximum(0, positions[:, 1] / .1 - closed) * .03
            positions[shape_now.vertex_piece == 1, 0] += opening[shape_now.vertex_piece == 1]
            shape_object.move(cloth, positions)
            zipper_mesh.refresh(root, g)
            obj = zipper_mesh.find(root)
            obj.hide_select = False
            obj.select_set(True)
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder, 'zipper.glb')
                warnings = sansar_export.export(bpy.context, root, str(path))
                self.assertIn('Sansar export leaves out zipper teeth and slider pulls.', warnings)
                gltf, binary = sansar_glb.read_glb(path.read_bytes())
                sansar_glb.verify_garment_glb(path.read_bytes())
                self.assertEqual(len(gltf['meshes']), 1)
                self.assertNotIn('Zippers', str(gltf))
            self.assertTrue(obj.select_get())

    def test_checks_ignore_open_part_and_pattern_marks_show_slider(self):
        g = panels(length=.1)
        mesh = meshing.build(g, cdt)
        positions = arranged(g, mesh)
        open_ids = mesh.chains[0].b[mesh.chains[0].fractions > .5]
        positions[open_ids, 2] += .02
        findings = checks.run_all(g, mesh, positions)
        self.assertEqual(next(f.count for f in findings if f.kind == 'open_seam'), 0)
        drawing = pattern_editor.build(g, {g.seams[0].id}, None)
        self.assertEqual(sum(text == 'Zipper' for _, text in drawing.labels), 2)
        self.assertEqual(sum(size == 12 for _, size, _ in drawing.points), 2)

    def test_simulates_half_closed_then_closed_then_open(self):
        g = panels(length=.1, spacing=.005)
        mesh = meshing.build(g, cdt)
        initial = hanging(g, mesh)
        half = simulate_panels(g, mesh, initial)
        chain = mesh.chains[0]
        gaps = np.linalg.norm(half[chain.a]-half[chain.b], axis=1)
        self.assertLess(gaps[chain.fractions <= .5].max(), .004)
        self.assertGreater(gaps[chain.fractions > .5].max(), .008)
        g.seams[0].zipper.closed = 1
        # Closed alone changes neither starting coordinates nor the mesh.
        data, _ = solver.cloth_input(g, mesh, half)
        np.testing.assert_array_equal(data.positions, half)
        closed = simulate_panels(g, mesh, half)
        self.assertLess(np.linalg.norm(closed[chain.a]-closed[chain.b], axis=1).max(), .004)
        self.assertGreater(np.linalg.norm(half-initial, axis=1).max(), .001)
        # Edges that met exactly come apart again, whether unzipped or turned off.
        g.seams[0].zipper.closed = 0
        data, _ = solver.cloth_input(g, mesh, closed)
        self.assertLess(np.abs(data.positions-closed).max(), .0005)
        opened = simulate_panels(g, mesh, closed, 60)
        self.assertGreater(np.linalg.norm(opened[chain.a]-opened[chain.b], axis=1).min(), .0001)
