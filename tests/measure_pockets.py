# SPDX-License-Identifier: Apache-2.0
"""Blender -b -t 1 --python tests/measure_pockets.py: cloth proofs and pictures."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import time

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tests'), str(ROOT/'tests/blender')]

from designblender import solver
from designblender.core import checks
from designblender.solver import sansar_clothfit as native
from pockets import STEP, measure, moving_pull, worn


def run(kind, animal, without=False):
    g, mesh, data, body = worn(kind, animal, without)
    sim = solver.backend().start(data, [body])
    try:
        worst = dict(crossings=0, inside=0)
        for step in range(600):
            sim.step(STEP)
            if step % 120 == 119:
                report = measure(g, mesh, sim.positions(), body)
                for key in worst:
                    worst[key] = max(worst[key], report[key])
        start = time.perf_counter()
        for _ in range(120):
            sim.step(STEP)
        milliseconds = (time.perf_counter()-start)*1000/120
        positions = sim.positions()
        report = measure(g, mesh, positions, body)
        report.update(step_ms=milliseconds, points=len(positions), sewn=sim.sewn(), worst=worst)
        assert report['sewn'] and report['gap_error_mm'] < 1 and not any(worst.values()), report
        if not without:
            assert report['side_mm'] > 0, report
        return g, mesh, positions, body, report
    finally:
        sim.close()


def aim(obj, target):
    obj.rotation_euler = (Vector(target)-obj.location).to_track_quat('-Z', 'Y').to_euler()


def material(name, color):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1)
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get('Principled BSDF')
    shader.inputs['Base Color'].default_value = (*color, 1)
    shader.inputs['Roughness'].default_value = .78
    return mat


def render(name, mesh, positions, body, animal):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    cloth = bpy.data.meshes.new('Separate stitched cloth surfaces')
    cloth.from_pydata(positions.tolist(), [], mesh.triangles.tolist())
    obj = bpy.data.objects.new(name, cloth)
    bpy.context.collection.objects.link(obj)
    for mat in (material('Indigo cloth', (.025, .085, .16)), material('Pocket cloth', (.09, .27, .36))):
        cloth.materials.append(mat)
    for face, piece in zip(cloth.polygons, mesh.triangle_piece):
        face.material_index = int(piece == 1)
        face.use_smooth = True
    solid = obj.modifiers.new('Fabric thickness', 'SOLIDIFY')
    solid.thickness, solid.offset = .0006, 0
    form = bpy.data.meshes.new('Body')
    form.from_pydata(body.positions.tolist(), [], body.triangles.tolist())
    avatar = bpy.data.objects.new('Four legged body' if animal else 'Mannequin leg', form)
    bpy.context.collection.objects.link(avatar)
    form.materials.append(material('Warm display form', (.22, .18, .14)))
    target = (0, -.24, .83) if animal else (0, -.11, .85)
    bpy.ops.object.camera_add(location=(.65, -1.25, 1.23) if animal else (.48, -.95, 1.14))
    camera = bpy.context.object
    aim(camera, target)
    camera.data.type, camera.data.ortho_scale = 'ORTHO', .65
    scene = bpy.context.scene
    scene.camera = camera
    for location, energy in (((-.6, -.9, 1.6), 45), ((.6, -.2, 1.4), 30), ((0, .7, 1.3), 35)):
        bpy.ops.object.light_add(type='AREA', location=location)
        light = bpy.context.object
        light.data.energy, light.data.size = energy, .8
        aim(light, target)
    scene.world = bpy.data.worlds.new('Studio')
    scene.world.use_nodes = True
    scene.world.node_tree.nodes['Background'].inputs[0].default_value = (.15, .17, .2, 1)
    scene.world.node_tree.nodes['Background'].inputs[1].default_value = .4
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = 32
    scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = 900, 900, 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.filepath = str(ROOT/'build'/f'{name}.png')
    bpy.ops.wm.save_as_mainfile(filepath=str(ROOT/'build'/f'{name}.blend'))
    bpy.ops.render.render(write_still=True)
    if animal:
        camera.location = (1.6, -2.8, 1.6)
        aim(camera, (.3, 0, .6))
        camera.data.ortho_scale = 2.6
        scene.render.filepath = str(ROOT/'build'/f'{name}-body.png')
        bpy.ops.render.render(write_still=True)


def boundary_reference():
    from test_folds import strip
    from unittest.mock import patch
    reference = ROOT/'build/pocket-reference/build/designblender_solver.dylib'
    source = ROOT/'build/pocket-reference/designblender/solver/sansar_clothfit.py'
    assert reference.exists() and source.exists(), (
        'Build the version 16 native library and its matching Python wrapper in build/pocket-reference first')
    spec = importlib.util.spec_from_file_location('designblender.solver.pocket_reference', source)
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    baseline.LIBRARY = str(reference)
    values = []
    for backend in (native, baseline):
        library = backend._load()
        create = library.dbs_create
        with patch.object(library, 'dbs_create', lambda ignored, create=create: create(1)):
            _, _, data = strip('seam', gap=.02)
            sim = backend.start(data, gravity=-9.81)
            try:
                frames = []
                for step in range(360):
                    sim.step(STEP)
                    frames.append(sim.positions())
                values.append(np.array(frames))
            finally:
                sim.close()
    assert np.array_equal(*values), np.abs(values[0]-values[1]).max()
    return dict(steps=360, bitwise_identical=True, max_difference_m=0)


def main():
    # Measurements use one solver thread independently of Blender's render threads.
    from unittest.mock import patch
    library = native._load()
    create = library.dbs_create
    results = {}
    with patch.object(library, 'dbs_create', lambda ignored: create(1)):
        for kind, animal in [('pocket', False), ('pocket', True), ('loop', False), ('lining', False)]:
            name = f'{kind}-'+('coat' if animal else 'leg')
            g, mesh, positions, body, report = run(kind, animal)
            baseline = run(kind, animal, True)[-1]
            report['without_attachment_step_ms'] = baseline['step_ms']
            report['step_ratio'] = report['step_ms']/baseline['step_ms']
            results[name] = report
            print(name, report, flush=True)
            np.savez(ROOT/'build'/f'{name}.npz', positions=positions, triangles=mesh.triangles)
            render(name, mesh, positions, body, animal)
        _, mesh, pulled, body, report = moving_pull()
        assert report['min_pull_side_mm'] > 0 and report['max_pull_gap_error_mm'] < 2, report
        results['moving-pull'] = report
        render('pocket-moving-pull', mesh, pulled, body, False)
    results['boundary_reference'] = boundary_reference()
    (ROOT/'build/pockets.json').write_text(json.dumps(results, indent=2)+'\n')
    print(json.dumps(results, indent=2), flush=True)


if __name__ == '__main__':
    main()
