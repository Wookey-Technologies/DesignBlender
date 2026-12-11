# SPDX-License-Identifier: Apache-2.0
"""Short solver and display regressions for refused starting surfaces."""
from types import SimpleNamespace
import unittest
from unittest import mock

import bpy
import numpy as np

import designblender
from designblender import solver
from designblender.blender import check_tools, outfit, shape_object, simulate, state, store
from designblender.blender.delaunay import cdt
from designblender.core import checks, document as doc, editing, lines, measure, meshing, shaping
from core.test_start_checks import trousers_corner


def crossing_garment(name='Trousers'):
    g = doc.new_garment(name)
    g.particle_distance = .08
    a = editing.add_rectangle(g, 'Leg', (0,0), (.2,.2))
    b = editing.add_rectangle(g, 'Waistband', (.3,0), (.5,.2))
    root = store.create(bpy.context, g)
    bpy.context.scene.designblender.garment = root
    g = store.load(root)
    mesh = meshing.build(g, cdt)
    p = np.column_stack([mesh.rest, np.zeros(len(mesh.rest))])
    own = mesh.vertex_piece == 1
    p[own] = np.column_stack([np.full(own.sum(), .037), mesh.rest[own, 0], mesh.rest[own, 1] - .083])
    shape_object.show(root, mesh, p)
    bpy.context.scene.designblender_simulation.gravity = False
    return root, g, mesh, p


def submitted_run(root, g, mesh, positions, other=None, mode='STILL'):
    data, _ = solver.cloth_input(g, mesh, positions)
    entries = [(root.name, data, False)]
    members = [SimpleNamespace(root=root.name, mesh_data=mesh)]
    if other is not None:
        r, garment, m, p = other
        d, _ = solver.cloth_input(garment, m, p)
        if mode == 'STILL':
            d.locked[:] = True
        entries.append((r.name, d, mode == 'STILL'))
        members.append(SimpleNamespace(root=r.name, mesh_data=m))
    from designblender.solver.outfit import combine
    combined, _ = combine(entries)
    return SimpleNamespace(combined=combined, entries=entries, members=members, bodies=[])


class StartChecksTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)

    def test_refusal_names_pieces_marks_and_selects_the_submitted_mesh(self):
        root, g, mesh, p = crossing_garment()
        run = submitted_run(root, g, mesh, p)
        message = check_tools.simulation_refusal(bpy.context, run, 'surface checkpoint refused: seed crossing faces 12 / 33')
        self.assertIn('Leg crosses Waistband', message)
        self.assertNotIn('12', message)
        self.assertIn('place the pieces again', message)
        self.assertGreater(len(check_tools._marks[0]), 0)
        self.assertEqual(bpy.ops.designblender.select_check_finding(kind='cloth_crossing'), {'FINISHED'})
        self.assertEqual(bpy.context.mode, 'EDIT_MESH')
        bpy.ops.object.mode_set(mode='OBJECT')
        self.assertTrue(any(v.select for v in shape_object.find(root).data.vertices))

    def test_other_garment_uses_edited_start_or_still_shape_and_names_both(self):
        a = crossing_garment('Inner')
        b = crossing_garment('Outer')
        root, g, mesh, p = a
        # Keep each garment flat; the two garments intersect each other.
        p = np.column_stack([mesh.rest, np.zeros(len(mesh.rest))])
        p[mesh.vertex_piece == 1, 0] += .4
        shape_object.show(root, mesh, p)
        r, other_g, other_m, other_p = b
        other_p = np.column_stack([np.full(len(other_m.rest), .037), other_m.rest[:,0], other_m.rest[:,1] - .083])
        other_p[other_m.vertex_piece == 1, 1] += .4
        shape_object.show(r, other_m, other_p)
        bpy.context.scene.designblender.garment = root
        for mode in ('SIMULATE', 'STILL'):
            outfit.choose(root, r, mode)
            result = outfit.crossings(bpy.context.scene, root, mesh, p)
            self.assertGreater(result.count, 0)
            run = submitted_run(root, g, mesh, p, (r, other_g, other_m, other_p), mode)
            message = check_tools.simulation_refusal(bpy.context, run, 'Inner and Outer: surface checkpoint refused:')
            self.assertIn('Inner: Leg', message)
            self.assertIn('Outer: Leg', message)
        # An edited pattern must use starting_shape for Simulate Too.
        with mock.patch.object(shape_object, 'starting_shape', wraps=shape_object.starting_shape) as start:
            outfit.choose(root, r, 'SIMULATE')
            outfit.crossings(bpy.context.scene, root, mesh, p)
            self.assertTrue(any(call.args[0] == r for call in start.call_args_list))

    def test_body_crossing_message_without_inside_points_and_missing_location(self):
        root, g, mesh, p = crossing_garment()
        run = submitted_run(root, g, mesh, p)
        # Remove the other piece so the message must describe the body.
        own = mesh.vertex_piece == 1
        run.combined.positions[own] += (3,0,0)
        body_pos = np.array([[-1,-1,-.05],[1,-1,-.05],[0,1,-.05],[0,0,.05]])
        body_tri = np.array([[0,1,2],[0,3,1],[1,3,2],[2,3,0]])
        run.bodies = [solver.Body(body_pos, body_tri)]
        target = bpy.data.objects.new('Sideways animal', None)
        bpy.context.collection.objects.link(target)
        bpy.context.scene.designblender.body = target
        message = check_tools.simulation_refusal(bpy.context, run, 'surface checkpoint refused:')
        self.assertIn('body Sideways animal', message)
        run.combined.positions += (20,0,0)
        message = check_tools.simulation_refusal(bpy.context, run, 'surface checkpoint refused: seed crossing faces 12 / 33')
        self.assertIn('could not be located', message)
        self.assertNotIn('12', message)
        self.assertIsNone(check_tools._marks)

    def test_cut_keeps_an_untouched_placement_exact_on_a_tilted_guide(self):
        g = doc.new_garment('Cut on a guide')
        g.particle_distance = .035
        p = editing.add_rectangle(g, 'Leg', (0,0), (.24,.3))
        guide = doc.Guide(g.new_id('guide'), 'Sideways', (.2,.1,.3), (.5,.5,.5,.5), .5, .15, .17)
        g.guides.append(guide)
        p.placement = doc.Placement(guide=guide.id, wrap=.52, tilt=.37)
        root = store.create(bpy.context, g)
        mesh, pos, _ = shape_object.starting_shape(root, g)
        shape_object.show(root, mesh, pos)
        lid = lines.add_line(g, p.id, [(p.outline[1].id, .83), (p.outline[3].id, .17)])
        old_ids = {p.id for p in g.pieces}
        shaping.cut(g, lid, sew=True)
        new_id = next(p.id for p in g.pieces if p.id not in old_ids)
        mesh, pos = shape_object.cut_shape(root, g, [(new_id, p.id)])
        for index, pid in enumerate(mesh.pieces):
            own = mesh.vertex_piece == index
            np.testing.assert_allclose(pos[own], shape_object.placed_positions(root, g, g.piece(pid), mesh.rest[own]), atol=1e-12)

    def test_material_edit_after_drape_keeps_triangles_that_clear_the_body(self):
        g = doc.new_garment('Edited drape')
        g.particle_distance = .04
        piece = editing.add_rectangle(g, 'Curved panel', (0,0), (.4,.3))
        root = store.create(bpy.context, g)
        bpy.context.scene.designblender.garment = root
        g = store.load(root)
        mesh = meshing.build(g, cdt)
        angle = mesh.rest[:,0] / .2
        positions = np.c_[.2 * np.sin(angle), .2 * np.cos(angle), 1 + mesh.rest[:,1]]
        shape_object.show(root, mesh, positions)
        old = shape_object.read(shape_object.find(root))
        editing.set_point_position(g, g.pieces[0].outline[0].start, (-.21,-.16))
        remeshed = meshing.build(g, cdt)
        from designblender.core import drape
        carried, _ = drape.transfer(old, remeshed)
        corners = old.positions[old.triangles]
        centres = carried[remeshed.triangles].mean(axis=1)
        gaps = []
        for point in centres:
            q, _ = measure.tri_closest_features(point, corners[:,0], corners[:,1], corners[:,2])
            gaps.append(np.linalg.norm(q - point, axis=1).min())
        index = int(np.argmax(gaps))
        self.assertGreater(gaps[index], 1e-5)
        radius = gaps[index] / 3
        # Put a small closed body at a remeshed face, clear of the old drape.
        vertices = centres[index] + radius * np.array([[-1,-1,-1],[1,-1,1],[-1,1,1],[1,1,-1]])
        faces = np.array([[0,1,2],[0,3,1],[1,3,2],[2,3,0]])
        body_mesh = bpy.data.meshes.new('Body')
        body_mesh.from_pydata(vertices.tolist(), [], faces.tolist())
        target = bpy.data.objects.new('Small body', body_mesh)
        bpy.context.collection.objects.link(target)
        bpy.context.scene.designblender.body = target
        self.assertGreater(checks.check_surface_crossings(carried, remeshed.triangles, vertices, faces).count, 0)
        self.assertEqual(checks.check_surface_crossings(old.positions, old.triangles, vertices, faces).count, 0)
        new, positions, _ = shape_object.starting_shape(root, g)
        np.testing.assert_array_equal(new.triangles, old.triangles)
        np.testing.assert_array_equal(positions, old.positions)
        self.assertEqual(checks.check_surface_crossings(positions, new.triangles, vertices, faces).count, 0)

    def test_rounded_sewn_corner_stays_identical_when_saved(self):
        positions = trousers_corner()
        mesh = SimpleNamespace(chains=[(np.array([2]), np.array([4]))])
        corrected = shape_object._coincident_seams(mesh, positions).astype(np.float32).astype(float)
        np.testing.assert_array_equal(corrected[2], corrected[4])
        self.assertEqual(checks.check_cloth_crossings(corrected, [[0,1,2], [3,4,5]]).count, 0)
        # A real opening remains open.
        positions[4,2] += .001
        np.testing.assert_array_equal(shape_object._coincident_seams(mesh, positions), positions)

    def test_native_accepts_shallow_contact_and_refuses_the_small_trousers_corner(self):
        fabric = doc.Fabric('fabric', 'Cloth')
        triangles = np.array([[0,1,2], [3,4,5]])
        rest = np.array([[0,0],[.02,0],[0,.02],[1,0],[1.02,0],[1,.02]])
        first = np.array([[-.1,-.1,0],[.1,-.1,0],[0,.1,0]])
        second = first.copy()
        second[:,2] = [-5e-11,-5e-11,5e-11]
        for positions, refuses in ((np.r_[first,second], False), (trousers_corner(), True)):
            data = solver.ClothInput(positions, rest, triangles, rest[triangles], np.zeros(6,bool), [], [fabric], np.zeros(2,int), {})
            sim = None
            try:
                if refuses:
                    with self.assertRaises(solver.SolverError):
                        sim = solver.backend().start(data, gravity=0)
                        sim.step(1/120)
                else:
                    sim = solver.backend().start(data, gravity=0)
                    sim.step(1/120)
                    self.assertEqual(checks.check_cloth_crossings(positions, triangles).count, 0)
            finally:
                if sim is not None:
                    sim.close()


if __name__ == '__main__':
    unittest.main()
