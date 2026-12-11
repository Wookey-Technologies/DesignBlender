# SPDX-License-Identifier: Apache-2.0
"""Blender -b -t 1 --python tests/render_wind_tacks.py; images and measurements in build/."""
from dataclasses import replace
import json
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tests'), str(ROOT / 'tests/blender')]

import designblender
from designblender import solver
from designblender.blender import drape_record, shape_object, store, tack_body
from designblender.blender.delaunay import cdt
from designblender.core import checks, document, meshing, tacks
from designblender.solver import sansar_clothfit
from held_bands import skirt
from measure_held_bands import body_distances
from moving_body import cylinder
from render_hardware import aim
from render_outfit import studio
from samples import add_rectangle
from test_moving_body import advance
from test_tack_solver import NOWHERE, STEP, hanging, place, start


def swag():
    body = cylinder()
    garment = document.new_garment('Two-tack swag')
    garment.particle_distance = .015
    piece = add_rectangle(garment, 'Swag', .45, .22)
    ids = [tacks.add(garment, piece.id, (x, .21), body=NOWHERE).id for x in (.06, .39)]
    mesh = meshing.build(garment, cdt)
    positions = np.column_stack((mesh.rest[:, 0] - .225, np.full(len(mesh.rest), -.18), mesh.rest[:, 1] + .84))
    targets = dict(zip(ids, ((-.08, -.098, 1.05), (.08, -.098, 1.05))))
    data, warnings = solver.cloth_input(garment, mesh, positions, body_points=targets)
    assert not warnings, warnings
    return garment, mesh, data, body, targets


def clean(mesh, points, body):
    tangled = checks.check_cloth_crossings(points, mesh.triangles).count
    # Include triangle interiors so a clear set of vertices alone is not enough.
    corners = points[mesh.triangles]
    samples = np.concatenate((points, corners.mean(axis=1), (corners + np.roll(corners, 1, axis=1)).reshape(-1, 3) / 2))
    gaps = body_distances(body)(samples) if body is not None else np.array((1.,))
    assert tangled == 0, tangled
    assert gaps.min() > 0, float(gaps.min())
    return dict(crossings=int(tangled), inside=int(np.count_nonzero(gaps < 0)),
                clearance_mm=None if body is None else float(gaps.min() * 1000))


def drape(mesh, data, body=None, wind=(), steps=480):
    sim = solver.backend().start(data, [] if body is None else [body])
    try:
        if wind:
            sim.set_wind(wind)
        for step in range(steps):
            sim.step(STEP)
            if step % 60 == 59:
                clean(mesh, sim.positions(), body)
        return sim.positions()
    finally:
        sim.close()


def draw_mesh(name, points, faces, color):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points.tolist(), [], faces.tolist())
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    material = bpy.data.materials.new(name)
    material.diffuse_color = (*color, 1)
    mesh.materials.append(material)
    return obj


def thread(a, b):
    curve = bpy.data.curves.new('Tack thread', 'CURVE')
    curve.dimensions, curve.bevel_depth = '3D', .0008
    line = curve.splines.new('POLY')
    line.points.add(1)
    for point, position in zip(line.points, (a, b)):
        point.co = (*position, 1)
    obj = bpy.data.objects.new('Tack thread', curve)
    bpy.context.collection.objects.link(obj)
    material = bpy.data.materials.new('Gold tack mark')
    material.diffuse_color = (1., .45, .04, 1)
    curve.materials.append(material)
    for p in (a, b):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=.0025, location=p)
        bpy.context.object.data.materials.append(material)


def render(name, garment, mesh, data, points, body=None, targets=None, wind=()):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    designblender.register()
    garment.fabrics[0].color = (.16, .48, .62)
    root = store.create(bpy.context, garment)
    bpy.context.scene.designblender.garment = root
    cloth = shape_object.show(root, mesh, points)
    if body is not None:
        target = draw_mesh('Body', body.positions, body.triangles, (.25, .27, .30))
        bpy.context.scene.designblender.body = target
        fingerprint, vertices, triangles = tack_body.surface(bpy.context, target)
        for tack in garment.tacks:
            if tack.body is None:
                continue
            from designblender.solver.tacks import on_body
            ids, weights = on_body(targets[tack.id], [body])
            tack.body = tack_body.make(root, fingerprint, ids, weights, weights @ vertices[ids])
        store.save(root, garment)
        drape_record.write(cloth.data, body, points, True)
    edge = cloth.modifiers.new('Cloth thickness', 'SOLIDIFY')
    edge.thickness, edge.offset = garment.fabrics[0].thickness, 0
    for face in cloth.data.polygons:
        face.use_smooth = True
    for tack in data.tacks:
        a = place(tack.a, points)
        b = place(tack.b, points) if tack.b is not None else targets[tack.id]
        thread(a, b)
    scene, camera = studio()
    if wind:
        bpy.ops.object.effector_add(type='WIND')
        obj = bpy.context.object
        velocity, obj.field.noise, obj.field.seed = wind[0]
        obj.field.strength = np.linalg.norm(velocity)
        obj.rotation_euler = Vector(velocity).to_track_quat('Z', 'Y').to_euler()
        scene.designblender_simulation.wind = True
    low, high = points.min(axis=0), points.max(axis=0)
    center = (low + high) / 2
    camera.data.ortho_scale = max(high - low) * 1.5
    camera.location = center + (.45, -1., .35)
    aim(camera, center)
    scene.render.resolution_x, scene.render.resolution_y = 1000, 850
    scene.render.filepath = str(ROOT / 'build' / f'{name}.png')
    bpy.ops.render.render(write_still=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(ROOT / 'build' / f'{name}.blend'))
    designblender.unregister()


def main():
    library = sansar_clothfit._load()
    create = library.dbs_create
    library.dbs_create = lambda _: create(1)
    reports = {}
    garment, (piece,) = hanging(.01)
    tacks.add(garment, piece.id, (.01, .01), piece.id, (.1, .12))
    mesh, data, warnings, sim = start(garment)
    assert not warnings, warnings
    try:
        for step in range(480):
            sim.step(STEP)
            if step % 60 == 59:
                clean(mesh, sim.positions(), None)
        points = sim.positions()
    finally:
        sim.close()
    reports['tack-corner'] = clean(mesh, points, None)
    reports['tack-corner']['gap_mm'] = float(np.linalg.norm(place(data.tacks[0].a, points) - place(data.tacks[0].b, points)) * 1000)
    render('tack-corner', garment, mesh, data, points)

    garment, mesh, data, body, targets = swag()
    points = drape(mesh, data, body)
    reports['tack-swag'] = clean(mesh, points, body)
    render('tack-swag', garment, mesh, data, points, body, targets)
    wind = [((2., 0., 0.), .6, 3)]
    sim = solver.backend().start_animation(replace(data, positions=points), [body])
    try:
        sim.set_wind(wind)
        for frame in range(1, 49):
            offset = np.array((.002, 0., .001)) * frame
            posed = solver.Body(body.positions + offset, body.triangles)
            points = advance(sim, [posed])
            clean(mesh, points, posed)
        reports['wind-tacks-moving'] = clean(mesh, points, posed)
        for hold in data.tacks:
            gap = np.linalg.norm(place(hold.a, points) - hold.target - offset)
            assert gap < .015, gap
    finally:
        sim.close()
    targets = {key: value + offset for key, value in targets.items()}
    render('wind-tacks-moving', garment, mesh, data, points, posed, targets, wind)

    garment, mesh, data, body = skirt(distance=.02, height=.35, flare=.25, fabric='Cotton Poplin')
    calm = drape(mesh, data, body, steps=360)
    data = replace(data, positions=calm)
    wind = [((3., 0., 0.), .6, 7)]
    points = drape(mesh, data, body, wind, steps=600)
    reports['wind-skirt'] = clean(mesh, points, body)
    hem = mesh.rest[:, 1] < mesh.rest[:, 1].min() + .03
    reports['wind-skirt']['hem_shift_mm'] = float((points[hem, 0] - calm[hem, 0]).mean() * 1000)
    assert reports['wind-skirt']['hem_shift_mm'] > 20, reports['wind-skirt']
    render('wind-skirt', garment, mesh, data, points, body, {}, wind)
    (ROOT / 'build/wind-tacks.json').write_text(json.dumps(reports, indent=2) + '\n')
    print(json.dumps(reports, indent=2), flush=True)


if __name__ == '__main__':
    main()
