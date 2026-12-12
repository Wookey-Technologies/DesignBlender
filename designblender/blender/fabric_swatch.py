# SPDX-License-Identifier: Apache-2.0
"""Pictures of a fabric: a round cloth hanging over a small round plate.

The folds come from the fabric's physical values, using the same solver as the
garment. These are visual previews; docs/fabrics.md describes the measurement
fixture and its limits.
"""

import math
from dataclasses import replace
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

from .. import solver
from .delaunay import cdt

RADIUS, PLATE, SPACING = 0.15, 0.09, 0.01  # meters
PIXELS = 192
_STEP = 1 / 120
# The contact gap must fit the mesh. Render the full thickness.
_THICKEST = 0.001


def _crossings(radius, rows, spacing):
    """Where the rows and columns meet a quarter circle. Join close pairs."""
    angle = np.arcsin(rows[rows < radius - 1e-7] / radius)
    angle = np.sort(np.r_[angle, math.pi / 2 - angle])
    breaks = np.flatnonzero(np.diff(angle) * radius > spacing / 2) + 1
    return np.array([group.mean() for group in np.split(angle, breaks)])


def _ring(radius, rows, spacing):
    quarter = _crossings(radius, rows, spacing)
    angle = (quarter[:-1] + np.arange(4)[:, None] * math.pi / 2).ravel()
    return radius * np.column_stack([np.cos(angle), np.sin(angle)])


def _circle(radius, plate, spacing):
    """Follow the warp and weft so folding along a yarn need not stretch it."""
    count = math.ceil(radius / spacing)
    uniform = np.arange(count + 1) * spacing
    rows = uniform.copy()
    # Move whole yarns to meet the circular cuts. Moving just their ends
    # makes a fold stretch the last triangle across the grain.
    for r in (radius, plate):
        angle = _crossings(r, uniform, spacing)
        for x, y in r * np.column_stack([np.cos(angle), np.sin(angle)]):
            i, j = round(x / spacing), round(y / spacing)
            if i != j and max(abs(x - uniform[i]), abs(y - uniform[j])) < spacing / 4:
                rows[i], rows[j] = x, y
    row = np.arange(-count, count + 1)
    grid = np.stack(np.meshgrid(row, row), axis=-1).reshape(-1, 2)
    points = rows[abs(grid)] * np.sign(grid)
    distance = np.linalg.norm(points, axis=1)
    # Leave room for the edge triangles, especially at the clamped hinges.
    keep = (distance < radius - spacing / 4) & (abs(distance - plate) > spacing / 3)
    grid = grid[keep]
    # Alternate the diagonals so neither bias is favored.
    index = {tuple(ij): k for k, ij in enumerate(grid)}
    diagonals = []
    for (i, j), k in index.items():
        if (i + 1, j + 1) in index and (i + 1, j) in index and (i, j + 1) in index:
            if (i + j) % 2:
                diagonals.append((k, index[i + 1, j + 1]))
            else:
                diagonals.append((index[i + 1, j], index[i, j + 1]))
    # Keep the clamp continuous between grid points at the edge of the plate.
    edge = _ring(plate, rows, spacing)
    edges = [(len(grid) + i, len(grid) + (i + 1) % len(edge)) for i in range(len(edge))]
    points, triangles, _ = cdt(np.vstack([points[keep], edge, _ring(radius, rows, spacing)]),
                               diagonals + edges)
    return points, triangles


def swatch(fabric, radius=RADIUS, plate=PLATE, spacing=SPACING, *, seed=1):
    """A round sample with its center clamped to the plate."""
    rest, triangles = _circle(radius, plate, spacing)
    distance = np.linalg.norm(rest, axis=1)
    angle = np.arctan2(rest[:, 1], rest[:, 0])
    # Small waves break the symmetry without picking one fold count.
    phases = np.random.default_rng(seed).uniform(0, math.tau, 13)
    waves = sum(np.cos(count * angle + phase) for count, phase in enumerate(phases, 2))
    locked = distance <= plate + 1e-7
    height = .0006 * waves * np.maximum(distance - plate, 0) / (radius - plate)
    height[locked] = 0
    fabric = replace(fabric, thickness=min(fabric.thickness, _THICKEST))
    return solver.ClothInput(np.column_stack([rest, height]), rest, triangles, rest[triangles],
                             locked, [], [fabric], np.zeros(len(triangles), int))


def settle(data):
    """Support the hem while the cloth relaxes, then let it hang freely."""
    distance = np.linalg.norm(data.rest, axis=1)
    hem = distance > distance.max() - 1e-7
    positions = data.positions.copy()
    positions[hem, :2] = data.rest[hem]
    positions[hem, 2] = 0
    solve = solver.backend().settle_swatch
    relaxed = solve(replace(data, positions=positions, locked=data.locked | hem))
    return solve(replace(data, positions=relaxed))


def drape(fabric, radius=RADIUS, plate=PLATE, spacing=SPACING, seconds=None):
    """Hang the cloth to equilibrium, or stop after a given time for motion tests."""
    data = swatch(fabric, radius, plate, spacing)
    if seconds is None:
        return data.rest, settle(data), data.triangles
    session = solver.backend().start(data)
    try:
        for _ in range(round(seconds / _STEP)):
            session.step(_STEP)
        return data.rest, session.positions(), data.triangles
    finally:
        session.close()


def render(fabric, material, path, shape=None, pixels=PIXELS):
    """Write a small picture of `fabric` wearing `material` to `path`.

    Uses a scene of its own, removed afterwards, and leaves the open file alone.
    """
    rest, positions, triangles = shape or drape(fabric)
    scene = bpy.data.scenes.new("Fabric Swatch")
    made = [scene]
    try:
        _stage(scene, made, fabric, material, rest, positions, triangles)
        settings = scene.render
        settings.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples, scene.cycles.use_denoising = 48, True
        settings.resolution_x = settings.resolution_y = pixels
        settings.image_settings.file_format = "JPEG"
        settings.image_settings.quality = 88
        settings.use_file_extension = False
        settings.filepath = str(path)
        scene.view_settings.view_transform = "AgX"
        bpy.ops.render.render(write_still=True, scene=scene.name)
    finally:
        for item in reversed(made):
            bpy.data.batch_remove([item])
    if not Path(path).is_file():
        raise RuntimeError("the picture was not written")


def _stage(scene, made, fabric, material, rest, positions, triangles):
    def keep(item):
        made.append(item)
        return item

    def add(name, data):
        obj = keep(bpy.data.objects.new(name, data))
        scene.collection.objects.link(obj)
        return obj

    mesh = keep(bpy.data.meshes.new("Swatch"))
    mesh.from_pydata(positions.tolist(), [], triangles.tolist())
    mesh.shade_smooth()
    mesh.uv_layers.new(name="Pattern").uv.foreach_set(
        "vector", rest[triangles.ravel()].astype(np.float32).ravel())
    mesh.materials.append(material)
    cloth = add("Swatch", mesh)
    smooth = cloth.modifiers.new("Smooth", "SUBSURF")
    smooth.levels = smooth.render_levels = 1
    solid = cloth.modifiers.new("Thickness", "SOLIDIFY")
    solid.thickness, solid.offset = fabric.thickness, 0
    from . import fabric_maps, graphic_look
    if fabric_maps.different_back(material):
        cloth.vertex_groups.new(name=graphic_look.SHELL)
        solid.shell_vertex_group = graphic_look.SHELL

    floor = keep(bpy.data.meshes.new("Floor"))
    low = positions[:, 2].min() - 0.004
    floor.from_pydata([(-5, -5, low), (5, -5, low), (5, 5, low), (-5, 5, low)], [], [(0, 1, 2, 3)])
    gray = keep(bpy.data.materials.new("Floor"))
    gray.use_nodes = True
    surface = gray.node_tree.nodes["Principled BSDF"]
    surface.inputs["Base Color"].default_value = (0.22, 0.23, 0.25, 1)
    surface.inputs["Roughness"].default_value = 1
    floor.materials.append(gray)
    add("Floor", floor)

    def aim(obj, place, at):
        obj.matrix_world = Matrix.Translation(place) @ (
            Vector(at) - Vector(place)).to_track_quat("-Z", "Y").to_matrix().to_4x4()

    for name, place, size, power in (("Key", (-0.55, -0.35, 0.55), 0.25, 9),
                                     ("Rim", (0.5, 0.45, 0.35), 0.35, 5)):
        light = keep(bpy.data.lights.new(name, "AREA"))
        light.size, light.energy = size, power
        aim(add(name, light), place, (0, 0, -0.03))
    world = keep(bpy.data.worlds.new("Swatch"))
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.5, 0.52, 0.55, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.5
    scene.world = world
    camera = keep(bpy.data.cameras.new("Camera"))
    camera.lens = 85
    view = add("Camera", camera)
    aim(view, (0, -0.71, 0.35), (0, 0, low * 0.5))
    scene.camera = view
