# SPDX-License-Identifier: Apache-2.0
"""Walking, worn outfits through the same animation job used by the button."""
from dataclasses import replace
import time

import bpy
import numpy as np

from designblender import solver
from designblender.blender import animation, animation_cache, body, outfit as controls, shape_object, store
from worn_outfit import blankets, clean, outfit, solve, tops, touching_order


def prepare(kind, frames=13):
    collider, garments = tops(.025) if kind == 'tops' else blankets(.04)
    ready = []
    for root, garment, mesh, data in garments:
        if root is None:
            root = store.create(bpy.context, garment)
        shape_object.show(root, mesh, data.positions)
        garment = store.load(root)
        mesh, positions, _ = shape_object.starting_shape(root, garment)
        data = solver.cloth_input(garment, mesh, positions)[0]
        ready.append((root, garment, mesh, data))
    lower, upper = ready
    lower_points, report = solve(lower[3], collider, 240 if kind == 'tops' else 0, 360)
    assert report['sewn'] and report['settled'], report
    lower = (*lower[:3], replace(lower[3], positions=lower_points))
    data, regions, points, report = outfit(lower, upper, collider, False, 700 if kind == 'tops' else 0)
    assert report['sewn'] and report['settled'], report
    near, reversed_order = touching_order(points[regions[0]], lower[3].triangles, points[regions[1]])
    assert near > 20 and reversed_order == 0, ('Initial drape', near, reversed_order)
    roots = []
    for entry, region in zip((lower, upper), regions):
        root, garment, mesh, _ = entry
        if root is None:
            root = store.create(bpy.context, garment)
        shape_object.show(root, mesh, points[region])
        roots.append(root)
    if kind == 'tops':
        target = bpy.context.scene.designblender.body
    else:
        mesh = bpy.data.meshes.new('Walking four-legged body')
        mesh.from_pydata(collider.positions, [], collider.triangles)
        target = bpy.data.objects.new(mesh.name, mesh)
        bpy.context.collection.objects.link(target)
    target.shape_key_add(name='Basis')
    motion = target.shape_key_add(name='Walking')
    original = np.array([v.co[:] for v in target.data.vertices])
    for frame in range(1, frames+1):
        t = (frame-1)/(frames-1)
        moved = original.copy()
        phase = np.sin(2*np.pi*t)
        if kind == 'tops':
            legs = np.clip((.86-original[:, 2])/.70, 0, 1)
            arms = np.clip((abs(original[:, 0])-.23)/.17, 0, 1)
            arms *= np.clip((original[:, 2]-.80)/.12, 0, 1)
            moved[:, 1] += np.sign(original[:, 0])*phase*(.12*legs-.055*arms)
        else:
            legs = np.clip((.70-original[:, 2])/.6, 0, 1)
            moved[:, 0] += np.sign(original[:, 0])*np.sign(original[:, 1])*phase*.10*legs
        moved[:, 0] += .30*t
        # One key per evaluated pose keeps the mesh's connectivity unchanged.
        key = target.shape_key_add(name=f'Pose {frame}') if frame > 1 else motion
        key.data.foreach_set('co', moved.ravel())
        key.value = 0
        if frame > 1:
            key.keyframe_insert('value', frame=frame-1)
        key.value = 1
        key.keyframe_insert('value', frame=frame)
        key.value = 0
        key.keyframe_insert('value', frame=frame+1)
    scene = bpy.context.scene
    scene.designblender.body, scene.designblender.garment = target, roots[1]
    controls.order(roots)
    controls.choose(roots[1], roots[0], 'SIMULATE')
    scene.render.fps = 12
    scene.designblender_simulation.start_frame, scene.designblender_simulation.end_frame = 1, frames
    scene.designblender_simulation.gravity = True
    scene.frame_set(1)
    return roots, target, data, points


def animate(roots, target, data, mode='SIMULATE'):
    controls.choose(roots[1], roots[0], mode)
    job = animation.Job(bpy.context)
    deadline = time.monotonic()+600
    elapsed, before = [], time.perf_counter()
    try:
        while time.monotonic() < deadline:
            completed = job.completed
            message = job.tick(bpy.context)
            if job.completed != completed:
                now = time.perf_counter()
                elapsed.append(now-before)
                before = now
            if message:
                assert message == 'Animation complete', message
                break
            time.sleep(.001)
        else:
            raise AssertionError('Walking outfit timed out')
    except BaseException:
        job.close('Failed', keep=False)
        raise
    job.close(message)
    reports = []
    for frame in range(job.start, job.end+1):
        bpy.context.scene.frame_set(frame)
        points = [animation_cache.positions(shape_object.find(root), frame) for root in roots]
        collider = body.read(bpy.context, target)
        clean(data, collider, np.concatenate(points))
        from tangles import crossings
        unique, remap = np.unique(np.concatenate(points), axis=0, return_inverse=True)
        assert crossings(unique, remap[data.triangles]) == 0, f'Frame {frame}: crossing cloth'
        lower = shape_object.read(shape_object.find(roots[0]))
        near, reversed_order = touching_order(points[0], lower.triangles, points[1])
        assert near > 20 and reversed_order == 0, (frame, near, reversed_order)
        reports.append(dict(frame=frame, inside=0, crossings=0, reversed_order=reversed_order, touching=near))
    return dict(mode=mode, points=[len(shape_object.find(r).data.vertices) for r in roots],
                seconds_per_frame=float(np.mean(elapsed[1:])), frames=reports)
