# SPDX-License-Identifier: Apache-2.0
"""Exact private cuts and sewn cloth on bodies drawn entirely in code."""
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import unittest
import tempfile
from unittest.mock import patch

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

import designblender
from designblender import solver
from designblender.blender import body, body_lines, shape_object, state, store
from designblender.blender.delaunay import cdt
from designblender.core import body_lines as lines, body_pattern, checks, document, measure, sewing, surface_pattern
from designblender.core.body_surface import Surface, cut, label_faces
from body_shapes import Pen, four_legged, human, human_top, human_wrap, low_poly, saddle, winged, winged_bands

BUILD = Path(__file__).resolve().parents[2] / 'build' / 'bodydraw'


def digest(obj):
    result = hashlib.sha256()
    for collection, field, width, dtype in ((obj.data.vertices, 'co', 3, np.float32),
                                           (obj.data.edges, 'vertices', 2, np.int32),
                                           (obj.data.loops, 'vertex_index', 1, np.int32)):
        values = np.empty(len(collection) * width, dtype)
        collection.foreach_get(field, values)
        result.update(values.tobytes())
    result.update(str([(p.loop_start, p.loop_total, p.select, p.hide) for p in obj.data.polygons]).encode())
    return result.hexdigest()


def render(obj, drawing, mesh, positions, label):
    """Render the surface drawing beside the simulated cloth."""
    BUILD.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    scene.render.engine = 'BLENDER_WORKBENCH'
    scene.render.resolution_x, scene.render.resolution_y = 1100, 800
    scene.render.resolution_percentage = 100
    scene.display.shading.light = 'STUDIO'
    scene.display.shading.color_type = 'OBJECT'
    scene.display.shading.show_shadows = True
    scene.display.shading.show_cavity = True
    obj.color = (.42, .48, .52, 1)
    surface = body_lines.surface(bpy.context, obj)
    delta = surface.size * .8
    for runs in lines.traces(body_lines.load(drawing), surface, body_lines.plane(drawing)).values():
        for run in runs:
            data = bpy.data.curves.new('Drawn line', 'CURVE')
            data.dimensions, data.bevel_depth = '3D', surface.size * .0014
            spline = data.splines.new('POLY')
            spline.points.add(len(run.trace.points) - 1)
            for point, position in zip(spline.points, run.trace.points):
                point.co = (*position, 1)
            line = bpy.data.objects.new('Drawn line', data)
            scene.collection.objects.link(line)
            line.color = (1, .42, .04, 1)
    copy = obj.copy()
    scene.collection.objects.link(copy)
    copy.location.x += delta
    cloth = bpy.data.meshes.new('Simulated cloth')
    cloth.from_pydata((positions + (delta, 0, 0)).tolist(), [], mesh.triangles.tolist())
    shown = bpy.data.objects.new('Simulated cloth', cloth)
    scene.collection.objects.link(shown)
    shown.color = (.08, .6, .42, 1)
    current = state.root(bpy.context)
    if current is not None:
        shape_object.find(current).hide_render = True
    center = surface.vertices.mean(axis=0) + (delta / 2, 0, 0)
    camera = bpy.data.objects.new('Camera', bpy.data.cameras.new('Camera'))
    scene.collection.objects.link(camera)
    camera.location = Vector(center) + Vector((surface.size * .6, -surface.size * 2, surface.size * .8))
    camera.rotation_euler = (Vector(center) - camera.location).to_track_quat('-Z', 'Y').to_euler()
    camera.data.type, camera.data.ortho_scale = 'ORTHO', surface.size * 2
    scene.camera = camera
    scene.render.filepath = str(BUILD / (label + '.png'))
    bpy.ops.render.render(write_still=True)


class BodyLinesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        designblender.register()

    @classmethod
    def tearDownClass(cls):
        designblender.unregister()

    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        body_lines._forget()
        state.selection.clear()

    def test_exact_cut_crossing_curves_inside_one_coarse_face(self):
        surface = Surface([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
        traces = [surface.line([surface.nearest(p) for p in pair]) for pair in
                  (((.1, 0, 0), (.1, .9, 0)), ((0, .2, 0), (.8, .2, 0)))]
        before = surface.vertices.tobytes(), surface.triangles.tobytes()
        result = cut(surface, traces, cdt)
        self.assertTrue(any(np.linalg.norm(p - (.1, .2, 0)) < 1e-7 for p in result.vertices))
        self.assertEqual(len(result.edges), 4)
        area = sum(np.linalg.norm(np.cross(p[1]-p[0], p[2]-p[0])) / 2 for p in result.vertices[result.triangles])
        self.assertAlmostEqual(area, .5, places=6)
        self.assertEqual(before, (surface.vertices.tobytes(), surface.triangles.tobytes()))

    def test_turning_a_drawn_t_junction_keeps_all_three_regions(self):
        mesh = bpy.data.meshes.new('Sheet')
        mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)], [], [(0, 1, 2), (1, 3, 2)])
        obj = bpy.data.objects.new('Sheet', mesh)
        bpy.context.scene.collection.objects.link(obj)
        bpy.context.view_layer.update()
        pen = Pen(obj, mirror=False)
        # The two lines meet without sharing an editable point.
        pen.line((.25, 0, 0), (.25, .3, 0))
        pen.line((0, .3, 0), (1, .3, 0))
        for point in ((.1, .1, 0), (.4, .1, 0), (.2, .5, 0)):
            pen.choose(point)
        drawn = pen.save()
        obj.location, obj.rotation_euler = (1, -2, 3), (.92, -.44, .35)
        bpy.context.view_layer.update()
        found = body_lines.found(bpy.context, drawn)
        self.assertEqual(len(found.chosen), 3)
        self.assertEqual(set(found.regions.labels), set(found.chosen))
        self.assertEqual(bpy.ops.designblender.body_make_pattern(), {'FINISHED'})
        garment = store.load(state.root(bpy.context))
        self.assertEqual((len(garment.pieces), len(garment.seams)), (3, 3))

    def test_isolated_line_inside_chosen_cloth_warns_about_missing_sewing(self):
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4, size=.4)
        pen = Pen(bpy.context.object, mirror=False)
        pen.line((0, -.1, 0), (0, 0, 0))
        pen.choose((-.15, -.15, 0))
        pen.save()
        with redirect_stdout(io.StringIO()) as report:
            self.assertEqual(bpy.ops.designblender.body_make_pattern(), {'FINISHED'})
        self.assertIn('Made 1 piece with 0 seams.', report.getvalue())
        self.assertIn('Warning: Some internal lines were not sewn', report.getvalue())

    def test_tube_without_side_line_has_clear_message(self):
        bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=.2, depth=.6)
        obj = bpy.context.object
        pen = Pen(obj, mirror=False)
        pen.ring((0, 0, -.15), (0, 0, 1), .2)
        pen.ring((0, 0, .15), (0, 0, 1), .2)
        pen.choose((0, -.2, 0))
        with self.assertRaisesRegex(ValueError, 'side line'):
            body_pattern.make(pen.surface, pen.drawing, None, cdt, .015, .1)
        self.assertFalse(store.roots(bpy.context.scene))

    def test_one_drawn_side_sews_a_single_piece_on_a_turned_tube(self):
        bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=.2, depth=.6)
        obj = bpy.context.object
        pen = Pen(obj, mirror=False)
        first = pen.ring((0, 0, -.15), (0, 0, 1), .2)
        last = pen.ring((0, 0, .15), (0, 0, 1), .2)
        pen.line(pen.join(first, (.2, 0, -.15)), pen.join(last, (.2, 0, .15)))
        pen.choose((0, -.2, 0))
        pen.save()
        obj.location, obj.rotation_euler = (1, 2, 3), (.7, .4, -.5)
        bpy.context.view_layer.update()
        with redirect_stdout(io.StringIO()) as report:
            self.assertEqual(bpy.ops.designblender.body_make_pattern(), {'FINISHED'})
        self.assertIn('Made 1 piece with 1 seam.', report.getvalue())
        root = state.root(bpy.context)
        garment = store.load(root)
        self.assertEqual(len(garment.pieces), 1)
        self.assertEqual(len(garment.seams), 1)
        mesh, positions, _ = shape_object.starting_shape(root, garment)
        chain, = mesh.chains
        np.testing.assert_allclose(positions[chain.a], positions[chain.b], atol=1e-6)
        local = np.array([obj.matrix_world.inverted() @ Vector(p) for p in positions[chain.a]])
        self.assertGreater(local[:, 0].min(), .2)
        self.assertLess(np.abs(local[:, 1]).max(), .001)
        self.assertGreater(np.ptp(local[:, 2]), .29)

    def test_evaluated_transform_modifier_pose_cache_and_separate_storage(self):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8)
        obj = bpy.context.object
        before = digest(obj)
        obj.location, obj.rotation_euler, obj.scale = (2, -1, .3), (.2, .3, .4), (.5, .7, .8)
        obj.modifiers.new('Visible rounding', 'SUBSURF').levels = 1
        bend = obj.modifiers.new('Pose', 'SIMPLE_DEFORM')
        bend.deform_method = 'BEND'
        bend.angle = .2
        bpy.context.view_layer.update()
        pen = Pen(obj)
        pen.line((2, -1.6, .4), (2.2, -1.5, .6))
        drawn = pen.save()
        first = body_lines.found(bpy.context, drawn)
        self.assertGreater(len(first.surface.triangles), len(obj.data.polygons) * 2)
        text = drawn[body_lines.PROPERTY]
        obj.location.z += .4
        bpy.context.view_layer.update()
        second = body_lines.found(bpy.context, drawn)
        self.assertIsNot(first.surface, second.surface)
        self.assertAlmostEqual(second.surface.vertices[:, 2].mean() - first.surface.vertices[:, 2].mean(), .4, places=5)
        self.assertEqual(drawn[body_lines.PROPERTY], text)
        bend.angle = .5
        bpy.context.view_layer.update()
        posed = body_lines.found(bpy.context, drawn)
        self.assertFalse(np.allclose(posed.surface.vertices, second.surface.vertices))
        drawn.rotation_euler = (.2, .3, .4)
        obj.scale.x *= 2
        bpy.context.view_layer.update()
        plane = body_lines.shown_plane(drawn)
        for tangent in (Vector((0, 1, 0)), Vector((0, 0, 1))):
            direction = drawn.matrix_world.to_3x3() @ tangent
            self.assertAlmostEqual(float(plane.normal @ np.array(direction)), 0., places=6)
        self.assertEqual(digest(obj), before)
        self.assertFalse(store.roots(bpy.context.scene))

    def test_drawing_save_reload_and_mirror_toggle_keep_shared_mirrored_points(self):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=12, radius=.4)
        obj = bpy.context.object
        pen = Pen(obj)
        first = pen.line((.2, -.3, 0), (.2, -.25, .2))
        mirrored = pen.lines.flip(pen.drawing.lines[first].points[0])
        pen.line(mirrored, (0, -.4, .1))
        drawn = pen.save()
        name, source = drawn.name, obj.name
        before = drawn[body_lines.PROPERTY]
        drawn[body_lines.MIRROR] = False
        found = body_lines.found(bpy.context, drawn)
        self.assertIn(mirrored, found.spots)
        self.assertEqual(len(found.runs[first]), 2)
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / 'drawn.blend')
            bpy.ops.wm.save_as_mainfile(filepath=path)
            bpy.ops.wm.open_mainfile(filepath=path)
        restored = bpy.data.objects[name]
        self.assertEqual(restored[body_lines.PROPERTY], before)
        self.assertEqual(restored[body_lines.BODY], bpy.data.objects[source])
        self.assertEqual(body_lines.current(bpy.context), restored)
        self.assertIn(mirrored, body_lines.found(bpy.context, restored).spots)

    def test_flat_hole_is_kept_and_failed_display_leaves_no_garment(self):
        bpy.ops.mesh.primitive_plane_add(size=1)
        obj = bpy.context.object
        pen = Pen(obj, mirror=False)
        pen.line((-.4, -.4, 0), (.4, -.4, 0), (.4, .4, 0), (-.4, .4, 0), closed=True, corners=(0, 1, 2, 3))
        pen.line((-.1, -.1, 0), (.1, -.1, 0), (.1, .1, 0), (-.1, .1, 0), closed=True, corners=(0, 1, 2, 3))
        pen.choose((.3, 0, 0))
        drawn = pen.save()
        before = drawn[body_lines.PROPERTY], digest(obj)
        with patch.object(shape_object, 'show', side_effect=ValueError('Could not show cloth')):
            with self.assertRaisesRegex(RuntimeError, 'Could not show cloth'):
                bpy.ops.designblender.body_make_pattern()
        self.assertFalse(store.roots(bpy.context.scene))
        self.assertEqual(before, (drawn[body_lines.PROPERTY], digest(obj)))
        self.assertEqual(bpy.ops.designblender.body_make_pattern(), {'FINISHED'})
        garment = store.load(state.root(bpy.context))
        self.assertEqual(len(garment.pieces), 1)
        self.assertTrue(garment.pieces[0].lines[0].hole)
        self.assertFalse(garment.seams)

    def prove(self, obj, draw, label, **options):
        before = digest(obj)
        drawn = draw(obj)
        surface = body_lines.surface(bpy.context, obj)
        drawing = body_lines.load(drawn)
        drawing_text = drawn[body_lines.PROPERTY]
        line_error = 0.
        for rows in lines.traces(drawing, surface, body_lines.plane(drawn)).values():
            for run in rows:
                for k, face in enumerate(run.trace.faces):
                    for point in run.trace.points[k:k+2]:
                        self.assertGreaterEqual(surface.weights((int(face), point)).min(), -1e-5)
                        gap = float(np.linalg.norm(surface.nearest(point)[1] - point))
                        line_error = max(line_error, gap)
                        self.assertLess(gap, .001)
        self.assertEqual(bpy.ops.designblender.body_make_pattern(**options), {'FINISHED'})
        root = state.root(bpy.context)
        garment = store.load(root)
        mesh, positions, _ = shape_object.starting_shape(root, garment)
        document.validate(garment)
        self.assertTrue(garment.seams)
        editable = [len(piece.points) for piece in garment.pieces]
        self.assertLessEqual(max(editable), 32)
        self.assertLess(np.mean(editable), 16)
        self.assertEqual(drawn[body_lines.PROPERTY], drawing_text)
        mismatch = max(abs(sewing.side_length(garment, seam.a) - sewing.side_length(garment, seam.b)) for seam in garment.seams)
        self.assertLess(mismatch, 1e-8)
        collision = body.read(bpy.context, obj)
        tree = BVHTree.FromPolygons(collision.positions.tolist(), collision.triangles.tolist(), all_triangles=True)
        self.assertFalse(tree.overlap(BVHTree.FromPolygons(positions.tolist(), mesh.triangles.tolist(), all_triangles=True)))
        self.assertEqual(checks.check_body_penetration(collision.positions, collision.triangles, positions).count, 0)
        self.assertEqual(checks.check_cloth_crossings(positions, mesh.triangles, mesh.chains).count, 0)
        data, _ = solver.cloth_input(garment, mesh, positions)
        simulation = solver.backend().start(data, [collision], gravity=0)
        try:
            for _ in range(12):
                simulation.step(1 / 120)
            end = simulation.positions()
            self.assertTrue(simulation.sewn())
            self.assertEqual(checks.check_cloth_crossings(end, mesh.triangles, mesh.chains).count, 0)
            self.assertEqual(checks.check_body_penetration(collision.positions, collision.triangles, end).count, 0)
            self.assertFalse(tree.overlap(BVHTree.FromPolygons(end.tolist(), mesh.triangles.tolist(), all_triangles=True)))
        finally:
            simulation.close()
        self.assertEqual(before, digest(obj))
        print(f'[{label}: {len(obj.data.polygons)} faces, {len(garment.pieces)} pieces, seam difference {mismatch * 1000:.5f} mm, 0 crossings, 0 inside]', flush=True)
        render(obj, drawn, mesh, end, label)
        self.assertEqual(before, digest(obj))
        (BUILD / (label + '.json')).write_text(json.dumps({
            'body_faces': len(obj.data.polygons), 'panels': len(garment.pieces),
            'editable_points_per_panel': editable, 'line_error_mm': line_error * 1000,
            'seam_length_difference_mm': mismatch * 1000, 'crossings': 0, 'inside_body': 0,
            'source_before_sha256': before, 'source_after_sha256': digest(obj),
            'steps': 12, 'gravity': 0, 'ease_mm': options.get('ease', 15),
        }, indent=2) + '\n')
        return collision, mesh, positions, end

    def test_human_draw_make_simulate_render(self):
        self.prove(human(), human_wrap, 'human')

    def test_four_legged_draw_make_simulate_render(self):
        self.prove(four_legged(), saddle, 'four-legged')

    def test_winged_front_and_top_alone_have_only_free_edges(self):
        obj = winged()
        before = digest(obj)
        drawn = winged_bands(obj, complete=False)
        found = body_lines.found(bpy.context, drawn)
        cut_mesh = found.regions.cut
        cloth = cut_mesh.triangles[np.isin(found.regions.labels, list(found.chosen))]
        owners = surface_pattern._edges(cloth)
        borders = cut_mesh.edges.intersection(owners)
        self.assertTrue(borders)
        self.assertEqual(borders, {e for e in owners if len(owners[e]) == 1})
        with redirect_stdout(io.StringIO()) as report:
            self.assertEqual(bpy.ops.designblender.body_make_pattern(), {'FINISHED'})
        self.assertIn('Made 2 pieces with 0 seams.', report.getvalue())
        self.assertNotIn('Warning:', report.getvalue())
        root = state.root(bpy.context)
        garment = store.load(root)
        self.assertEqual(len(garment.pieces), 2)
        self.assertFalse(garment.seams)
        mesh, positions, _ = shape_object.starting_shape(root, garment)
        parts = label_faces(mesh.triangles)
        bounds = []
        for part in np.unique(parts):
            patch = surface_pattern._open(mesh.triangles, np.flatnonzero(parts == part), set())
            self.assertEqual(len(patch.boundary), 1)
            points = positions[patch.source]
            bounds.append((points.min(axis=0), points.max(axis=0)))
        # The belly front reaches both sides. The tail top stops at the second ring.
        front, top = sorted(bounds, key=lambda box: box[0][1])
        np.testing.assert_allclose(front, [(-.185, -.235, .685), (.185, 0, .86)], atol=.01)
        np.testing.assert_allclose(top, [(-.057, .58, .22), (.057, .825, .32)], atol=.01)
        collision = body.read(bpy.context, obj)
        self.assertEqual(checks.check_body_penetration(collision.positions, collision.triangles, positions).count, 0)
        self.assertEqual(checks.check_cloth_crossings(positions, mesh.triangles, mesh.chains).count, 0)
        self.assertEqual(before, digest(obj))

    def test_turned_winged_bands_sew_the_drawn_sides(self):
        obj = winged()
        drawn = winged_bands(obj)
        obj.location, obj.rotation_euler, obj.scale = (1, -2, 3), (.92, -.44, .35), (1.1, 1.1, 1.1)
        bpy.context.view_layer.update()
        found = body_lines.found(bpy.context, drawn)
        mesh = found.regions.cut
        cloth = mesh.triangles[np.isin(found.regions.labels, list(found.chosen))]
        inverse = np.linalg.inv(np.asarray(obj.matrix_world))
        local = mesh.vertices[np.unique(cloth)] @ inverse[:3, :3].T + inverse[:3, 3]
        self.assertLess(local[:, 1].max(), .84, 'Cloth leaked past the last ring onto the tail tip')
        sides = {edge for edge, owners in surface_pattern._edges(cloth).items()
                 if edge in mesh.edges and len(owners) == 2}
        self.assertTrue(sides)
        pattern = body_pattern.make(found.surface, found.drawing, found.plane, cdt, .0163, .1)
        sewn = {tuple(sorted(pattern.charts[i].source[[a, b]])) for (i, a, b), _ in pattern.seams}
        self.assertEqual(sewn, sides)
        # Follow the original open strokes independently of the cutter's marks.
        strokes = [run.trace for runs in found.runs.values() for run in runs if not run.closed]
        self.assertEqual(len(strokes), 4)
        self.assertEqual(len(pattern.charts), 4)
        vertices = np.unique(list(sewn))
        for stroke in strokes:
            distance = np.linalg.norm(stroke.points[:, None] - mesh.vertices[vertices], axis=2)
            self.assertLess(distance.min(axis=1).max(), .002)
            path = vertices[distance.argmin(axis=1)]
            for a, b in zip(path, path[1:]):
                if a != b:
                    self.assertIn(tuple(sorted((a, b))), sewn)

    def test_winged_draw_make_simulate_render(self):
        collision, mesh, start, end = self.prove(winged(), winged_bands, 'winged')
        # Join only actual stitches. Each band must have two hems and no open side.
        sewn = checks._vertex_groups(len(start), mesh.chains)[mesh.triangles]
        parts = label_faces(sewn)
        self.assertEqual(len(np.unique(parts)), 2)
        for part in np.unique(parts):
            band = surface_pattern._open(sewn, np.flatnonzero(parts == part), set())
            self.assertEqual(len(band.boundary), 2)
        for positions in (start, end):
            for chain in mesh.chains:
                np.testing.assert_allclose(positions[chain.a], positions[chain.b], atol=1e-5)
            for seed, normal in (((0, -.22, .77), (0, 0, 1)), ((0, .7, .25), (0, 1, 0))):
                girth = measure.garment_girth(collision.positions, collision.triangles, positions,
                                              mesh.triangles, seed, normal, seed, join_tolerance=.0001)
                self.assertTrue(girth.complete)
                self.assertEqual(len(girth.sections), 1)
                self.assertAlmostEqual(girth.ease / (2 * np.pi), .015, delta=.005)

    def test_winged_bands_choose_both_sides_of_the_drawn_seams(self):
        obj = winged()
        drawn = winged_bands(obj)
        surface = body_lines.surface(bpy.context, obj)
        drawing, plane = body_lines.load(drawn), body_lines.plane(drawn)
        found = body_pattern.regions(surface, drawing, plane, cdt)
        self.assertEqual(len(body_pattern.picked(surface, drawing, plane, found)), 4)

    def test_200_face_draw_make_simulate_render(self):
        obj = low_poly()
        self.assertEqual(len(obj.data.polygons), 200)
        self.prove(obj, saddle, '200-face', ease=30)


if __name__ == '__main__':
    unittest.main()
