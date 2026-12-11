# SPDX-License-Identifier: Apache-2.0
"""Reproduce arm-blocked sewing with background Blender; results go to build/.

Run from the checkout: Blender -b -t 1 --python-exit-code 1
    --python tests/measure_open_seams.py -- [minimal top clear sideways trousers references]
No external avatar assets are needed. This is a measurement, not a suite entry.
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from designblender import solver
from designblender.blender import body as body_reader, collision_body
from designblender.blender.delaunay import cdt
from designblender.core import editing, meshing
from designblender.core.document import Seam, Span, new_garment
from designblender.core.fabrics import PRESETS
from designblender.solver import sansar_clothfit
from any_avatar import cells, trousers
from held_bands import four_legged_body, rotation, skirt
from measure_held_bands import body_distances
from samples import two_panels
from tangles import crossings

STEP = 1 / 120
STEPS = 1139
SIDES = ("Right side", "Left side", "Right shoulder", "Left shoulder")


def poplin(garment):
    for name, value in PRESETS["Cotton Poplin"].items():
        setattr(garment.fabrics[0], name, value)


def side_seams(garment, edges):
    front, back = garment.pieces
    for a, b in edges:
        garment.seams.append(Seam(garment.new_id("seam"), [Span(front.outline[a].id)],
                                 [Span(back.outline[b].id, 1, 0)]))


def flat_input(garment, height, depth=.18):
    mesh = meshing.build(garment, cdt)
    x, z = mesh.rest.T
    back = mesh.vertex_piece == 1
    positions = np.column_stack([np.where(back, -x, x), np.where(back, depth, -depth), z + height])
    return mesh, solver.cloth_input(garment, mesh, positions)[0]


def top():
    garment = new_garment("Guide top")
    garment.particle_distance = .02
    poplin(garment)
    outline = np.array([[-.27, 0], [.27, 0], [.22, .38], [.19, .66], [.10, .66],
                        [-.10, .66], [-.19, .66], [-.22, .38]])
    for name, neck in (("Front", .12), ("Back", .045)):
        piece = editing.add_polygon(garment, name, outline)
        for edge, offset in ((2, (-.04, 0)), (4, (0, -neck)), (6, (.04, 0))):
            editing.bend_edge(garment, piece.outline[edge].id, .5, offset)
    side_seams(garment, ((1, 7), (7, 1), (3, 5), (5, 3)))
    return flat_input(garment, 1.23)


def form(arm):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    parts = [("Torso", (0, 0, 1.20), (.215, .13, .33)),
             ("Shoulders", (0, 0, 1.44), (.255, .125, .09)),
             ("Neck", (0, 0, 1.56), (.075, .075, .15))]
    if arm:
        parts += [("Arm", (sign * arm, 0, 1.19), (.065, .065, .30)) for sign in (-1, 1)]
    objects = []
    for name, center, scale in parts:
        bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=20, radius=1, location=center)
        obj = bpy.context.object
        obj.name, obj.scale = name, scale
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        objects.append(obj)
    bpy.ops.object.select_all(action="SELECT")
    bpy.context.view_layer.objects.active = objects[0]
    bpy.ops.object.join()
    obj = bpy.context.object
    obj.data.remesh_voxel_size = .012
    bpy.ops.object.voxel_remesh()
    smooth = obj.modifiers.new("Soften joins", "SMOOTH")
    smooth.factor, smooth.iterations = 1, 5
    bpy.ops.object.modifier_apply(modifier=smooth.name)
    # Keep the guide's remeshed bridges, with fewer contact triangles.
    simplify = obj.modifiers.new("Measurement surface", "DECIMATE")
    simplify.ratio = .10
    bpy.ops.object.modifier_apply(modifier=simplify.name)
    return body_reader.read(bpy.context, obj)


def band(arm, friction):
    garment = new_garment("Narrow band")
    garment.particle_distance = .06
    poplin(garment)
    garment.fabrics[0].friction = friction
    outline = np.array([[-.27, -.025], [.27, -.025], [.27, .025], [-.27, .025]])
    for name in ("Front", "Back"):
        editing.add_polygon(garment, name, outline)
    side_seams(garment, ((1, 3), (3, 1)))
    mesh, data = flat_input(garment, 0)
    axes = [np.array([-.17, .17, .30]), np.array([-.09, -.065, .065, .09]), np.array([-.2, .2])]
    occupied = {(0, j, 0) for j in range(3)}
    if arm:
        occupied.add((1, 1, 0))
    bm = cells(axes, occupied)
    body = collision_body.arrays(bm)
    bm.free()
    return mesh, data, body


def turn(data, body, matrix):
    data.positions = data.positions @ matrix.T
    data.holds = [replace(hold, reference=hold.reference @ matrix.T, across=hold.across @ matrix.T)
                  for hold in data.holds]
    return solver.Body(body.positions @ matrix.T, body.triangles)


def measure(name, mesh, data, body, labels, *, guide=False, gravity=0, sew_first=False):
    distance = body_distances(body)
    body_tree = BVHTree.FromPolygons(body.positions.tolist(), body.triangles.tolist(), all_triangles=True)
    sim = solver.backend().start(data, [body], gravity=0 if sew_first else gravity)
    started = time.perf_counter()
    first_closed, minimum, samples, scale = None, float("inf"), [], 1.0
    hanging = False
    try:
        for step in range(STEPS + 1):
            if step:
                if sew_first and first_closed is not None and not hanging:
                    sim.set_gravity(gravity)
                    hanging = True
                if guide and step == 151:
                    sim.set_gravity(-9.81)
                if guide and step > 250 and scale < 1.04:
                    scale = sim.set_rest_scale(min(1.04, scale + .1 * STEP))
                sim.step(STEP)
            if sim.sewn() and first_closed is None:
                first_closed = step
            if step % 60 and step not in (150, 250, STEPS):
                continue
            points = sim.positions()
            gaps = [float(np.linalg.norm(points[a] - points[b], axis=1).max()) for a, b in data.seams]
            clearance = float(distance(points).min())
            minimum = min(minimum, clearance)
            surface = BVHTree.FromPolygons(points.tolist(), mesh.triangles.tolist(), all_triangles=True)
            unique, remap = np.unique(points, axis=0, return_inverse=True)
            assert clearance >= -1e-6, (name, step, "cloth inside body", clearance)
            assert not body_tree.overlap(surface), (name, step, "cloth cuts through body")
            assert crossings(unique, remap[mesh.triangles]) == 0, (name, step, "cloth crosses itself")
            samples.append(dict(step=step, gaps_mm=[gap * 1000 for gap in gaps], sewn=sim.sewn()))
        seams = []
        for label, (a, b), gap in zip(labels, data.seams, gaps):
            index = int(np.linalg.norm(points[a] - points[b], axis=1).argmax())
            ends = points[[a[index], b[index]]]
            chord = ends[0] + np.linspace(0, 1, 101)[:, None] * (ends[1] - ends[0])
            seams.append(dict(name=label, gap_mm=gap * 1000, points=[int(a[index]), int(b[index])],
                              ends=ends.tolist(), chord_inside_mm=float(min(0, distance(chord).min()) * -1000)))
        result = dict(name=name, points=len(points), body_points=len(body.positions), steps=STEPS,
                      first_closed=first_closed, sewn=sim.sewn(), seams=seams, clearance_mm=minimum * 1000,
                      sampled_poses=len(samples), inside=0, body_crossings=0, cloth_crossings=0,
                      wall_seconds=time.perf_counter() - started, samples=samples)
        np.savez(ROOT / "build" / (name + ".npz"), positions=points, triangles=mesh.triangles,
                 body=body.positions, body_triangles=body.triangles)
        print(json.dumps({key: value for key, value in result.items() if key != "samples"}), flush=True)
        return result
    finally:
        sim.close()


def run(case):
    results = []
    if case == "minimal":
        for arm, friction in ((False, .3), (True, .3), (True, 0)):
            mesh, data, body = band(arm, friction)
            result = measure(f"band-{arm}-{friction}", mesh, data, body, SIDES[:2])
            assert result["sewn"] == (not arm), result
            if arm:
                assert result["seams"][0]["gap_mm"] > 100
                assert result["seams"][0]["chord_inside_mm"] > 1
                assert result["seams"][1]["gap_mm"] < 2
            results.append(result)
    elif case in ("top", "clear", "sideways"):
        matrices = (("yaw", np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])),
                    ("lying", rotation(90))) if case == "sideways" else ((case, np.eye(3)),)
        for name, matrix in matrices:
            mesh, data = top()
            body = form(.285 if case == "top" else .36)
            bridge = float(body_distances(body)(np.array([[.2175, 0, 1.2]]))[0])
            body = turn(data, body, matrix)
            result = measure(name, mesh, data, body, SIDES, guide=True)
            result["underarm_point_clearance_mm"] = bridge * 1000
            if case == "top":
                assert bridge < 0, "The torso and arm must form a solid bridge"
                assert not result["sewn"]
                assert all(seam["gap_mm"] > 2 for seam in result["seams"][:2])
                assert all(seam["chord_inside_mm"] > 0 for seam in result["seams"][:2])
                assert all(seam["gap_mm"] < 10 and seam["chord_inside_mm"] == 0
                           for seam in result["seams"][2:])
            else:
                assert result["sewn"], result
            results.append(result)
    elif case == "trousers":
        for center, name in ((.5, "front"), (-.5, "hind")):
            mesh, data = trousers(2.4)
            data.positions = np.column_stack([center + .5 * data.positions[:, 1], data.positions[:, 0],
                                              data.positions[:, 2] / 2.4 * .85])
            data.positions[:, 0] += np.where(mesh.vertex_piece == 0, -.012, .012)
            for hold in data.holds:
                hold.reference = data.positions[hold.vertices].copy()
                hold.across[:] = (0, 0, 1)
            matrix = np.array([[np.cos(.7), -np.sin(.7), 0], [np.sin(.7), np.cos(.7), 0], [0, 0, 1]])
            body = turn(data, four_legged_body(), matrix @ rotation(np.rad2deg(.4)))
            result = measure("trousers-" + name, mesh, data, body,
                             ("Inseam A", "Inseam B", "Outside A", "Outside B"),
                             gravity=-9.81, sew_first=True)
            assert result["sewn"], result
            assert result["first_closed"] > 0, result
            assert min(result["samples"][0]["gaps_mm"]) > 10, result
            results.append(result)
    elif case == "references":
        _, mesh, data, body = skirt()
        result = measure("held-skirt", mesh, data, body, SIDES[:2], gravity=-9.81)
        assert result["sewn"], result
        results.append(result)
        garment = two_panels()
        garment.particle_distance = .025
        mesh = meshing.build(garment, cdt)
        angle = .06 / 2 / .21 + mesh.rest[:, 0] / .5 * (np.pi - .06 / .21)
        angle = np.where(mesh.vertex_piece == 0, -angle, angle)
        positions = np.column_stack([.21 * np.cos(angle), .21 * np.sin(angle), mesh.rest[:, 1] + .75])
        data = solver.cloth_input(garment, mesh, positions)[0]
        bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=20, radius=1, location=(0, 0, .75))
        obj = bpy.context.object
        obj.scale = (.19, .16, .6)
        bpy.context.view_layer.update()
        body = body_reader.read(bpy.context, obj)
        result = measure("sample-panels", mesh, data, body, SIDES[:2], gravity=-9.81)
        assert result["sewn"], result
        results.append(result)
    return results


if __name__ == "__main__":
    choices = ("minimal", "top", "clear", "sideways", "trousers", "references")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", choices=choices)
    arguments = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    options = parser.parse_args(arguments or choices)
    library = sansar_clothfit._load()
    create = library.dbs_create
    library.dbs_create = lambda _: create(1)
    (ROOT / "build").mkdir(exist_ok=True)
    for case in options.cases:
        results = run(case)
        (ROOT / "build" / ("open-seams-" + case + ".json")).write_text(json.dumps(results, indent=2) + "\n")
    print("OPEN SEAMS MEASUREMENTS PASSED", flush=True)
