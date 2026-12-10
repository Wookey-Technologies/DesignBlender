# SPDX-License-Identifier: Apache-2.0
import time
import unittest

import bpy
import numpy as np
from mathutils import Matrix

from designblender import solver
from designblender.blender import body
from designblender.solver.runner import Runner


class FakeSimulation:
    """Moves one vertex up a little less each step, and records calls."""

    def __init__(self, fail_at=None):
        self.calls, self.count, self.fail_at, self.closed = [], 0, fail_at, False

    def start(self, *arguments):
        return self

    def step(self, seconds):
        self.count += 1
        time.sleep(0.0005)
        if self.count == self.fail_at:
            raise solver.SolverError("it broke")

    def positions(self):
        return np.array([[0.0, 0.0, self.count]])

    def sewn(self):
        return True

    def motion(self):
        return 1.0 if self.count < 20 else 0.0

    def __getattr__(self, name):
        if name not in ("set_gravity", "grab", "release"):
            raise AttributeError(name)
        return lambda *arguments: self.calls.append(name)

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
        runner = Runner(fake, None)
        wait(lambda: runner.state == "settled")
        self.assertGreaterEqual(runner.steps, 49)
        first = runner.take_positions()
        self.assertGreater(first[0, 2], 0)
        runner.set_gravity(0.0)
        wait(lambda: fake.calls)
        runner.stop()
        self.assertEqual((runner.state, runner.alive(), fake.closed), ("stopped", False, True))
        self.assertEqual(runner.take_positions()[0, 2], fake.count)
        self.assertIsNone(runner.take_positions())

    def test_latest_hold_wins(self):
        fake = FakeSimulation()
        runner = Runner(fake, None)
        with runner._lock:  # keep the thread from taking commands in between
            runner._commands = {"grab": ([0], [[0, 0, 0]])}
        runner.release()
        wait(lambda: fake.calls)
        runner.stop()
        self.assertEqual(fake.calls[-1], "release")

    def test_failure_is_reported(self):
        fake = FakeSimulation(fail_at=5)
        runner = Runner(fake, None)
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
