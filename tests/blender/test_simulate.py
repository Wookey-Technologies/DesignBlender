# SPDX-License-Identifier: Apache-2.0
import time
import unittest
from types import SimpleNamespace

import bpy
import numpy as np
from mathutils import Matrix

from designblender.core import meshing
from designblender.core.document import new_garment
from designblender.blender.delaunay import cdt
from designblender.solver import sansar_clothfit
from samples import add_rectangle

from designblender import solver
from designblender.blender import body
from designblender.solver.runner import Runner


DATA = SimpleNamespace(locked=np.zeros(3, bool), triangles=np.array([[0, 1, 2]]))


class FakeSimulation:
    """Lifts a triangle 1 cm a step for 20 steps, and records gravity changes."""

    def __init__(self, fail_at=None):
        self.gravity, self.count, self.fail_at, self.closed = [], 0, fail_at, False

    def start(self, *arguments):
        return self

    def step(self, seconds):
        self.count += 1
        time.sleep(0.0005)
        if self.count == self.fail_at:
            raise solver.SolverError("it broke")

    def positions(self):
        return np.full((3, 3), 0.01 * min(self.count, 20))

    def sewn(self):
        return True

    def set_gravity(self, gravity):
        self.gravity.append(gravity)

    def close(self):
        self.closed = True


def wait(condition):
    end = time.monotonic() + 10
    while not condition():
        if time.monotonic() > end:
            raise AssertionError("timed out")
        time.sleep(0.001)


class RunnerTest(unittest.TestCase):
    def test_settles_and_stops(self):
        fake = FakeSimulation()
        runner = Runner(fake, DATA)
        wait(lambda: runner.state == "settled")
        self.assertGreaterEqual(runner.steps, 100)  # a whole window without moving
        first = runner.take_positions()
        self.assertGreater(first[0, 2], 0)
        runner.set_gravity(0.0)
        wait(lambda: fake.gravity)
        runner.stop()
        self.assertEqual((runner.state, runner.alive(), fake.closed), ("stopped", False, True))
        self.assertIsNotNone(runner.take_positions())
        self.assertIsNone(runner.take_positions())

    def test_frozen_cloth_does_not_hide_a_moving_piece(self):
        data = SimpleNamespace(locked=np.arange(103) < 100, triangles=np.array([[0, 1, 2], [100, 101, 102]]))
        fake = FakeSimulation()
        fake.positions = lambda: np.where(np.arange(103)[:, None] < 100, 0.0, -0.01 * fake.count) * np.ones(3)
        runner = Runner(fake, data)
        wait(lambda: runner.steps > 200)
        self.assertEqual(runner.state, "running")
        runner.stop()

    @unittest.skipIf(sansar_clothfit.unavailable(), "solver library not built")
    def test_gravity_can_be_turned_on_after_settling(self):
        g = new_garment("Sheet")
        add_rectangle(g, "Sheet", 0.1, 0.1)
        mesh = meshing.build(g, cdt)
        data = solver.cloth_input(g, mesh, np.column_stack([mesh.rest, np.ones(len(mesh.rest))]))[0]
        runner = Runner(solver.backend(), data, gravity=0.0)
        wait(lambda: runner.state == "settled")
        runner.set_gravity(-9.81)
        self.assertEqual(runner.state, "running")  # at once, not after a step
        steps = runner.steps
        wait(lambda: runner.steps > steps + 70)
        self.assertEqual(runner.state, "running")
        self.assertLess(runner.take_positions()[:, 2].max(), 0.5)
        runner.stop()

    def test_failure_is_reported(self):
        fake = FakeSimulation(fail_at=5)
        runner = Runner(fake, DATA)
        wait(lambda: not runner.alive())
        self.assertEqual((runner.state, runner.error, fake.closed), ("failed", "it broke", True))


class BodyTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.5)
        self.obj = bpy.context.object

    def volume(self, result):
        a, b, c = (result.positions[result.triangles[:, k]] for k in range(3))
        return np.einsum("ij,ij->", a, np.cross(b, c)) / 6

    def test_world_space_modifiers_and_direction(self):
        self.obj.modifiers.new("Bigger", "SUBSURF").levels = 1
        self.obj.matrix_world = Matrix.Translation((1, 0, 0)) @ Matrix.Diagonal((-2, 1, 1, 1))
        result = body.read(bpy.context, self.obj)
        self.assertGreater(len(result.positions), len(self.obj.data.vertices))
        self.assertAlmostEqual(result.positions[:, 0].mean(), 1.0, places=2)
        self.assertGreater(self.volume(result), 0.8)  # outward despite the mirror

    def test_open_mesh_is_refused(self):
        bpy.ops.mesh.primitive_grid_add()
        with self.assertRaisesRegex(body.BodyError, "Grid is not a closed surface: 40 open edges"):
            body.read(bpy.context, bpy.context.object)

    def test_separate_parts_all_face_outward(self):
        bpy.ops.mesh.primitive_cube_add(location=(3, 0, 0), size=1)
        inside_out = bpy.context.object
        inside_out.data.flip_normals()
        self.obj.select_set(True)
        bpy.ops.object.join()
        result = body.read(bpy.context, inside_out)
        part = result.positions[result.triangles[:, 0], 0] > 2
        for chosen in (part, ~part):
            self.assertGreater(self.volume(solver.Body(result.positions, result.triangles[chosen])), 0.4)

    def test_disabled_body_is_refused(self):
        self.obj.hide_set(True)
        body.read(bpy.context, self.obj)  # only hidden: fine
        self.obj.hide_viewport = True
        with self.assertRaisesRegex(body.BodyError, "disabled in viewports"):
            body.read(bpy.context, self.obj)
