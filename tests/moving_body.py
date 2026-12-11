# SPDX-License-Identifier: Apache-2.0
"""Small animated shells, without armatures or an assumed standing body."""

import numpy as np

from designblender import solver
from designblender.blender.delaunay import cdt
from designblender.core import document, meshing, pins
from designblender.solver.moving import diagnostics
from held_bands import four_legged_body, skirt
from samples import add_rectangle


def cylinder():
    points = []
    faces = []
    around, up = 24, 8
    for z in np.linspace(0, 1.5, up+1):
        a = np.arange(around)*2*np.pi/around
        points.extend(np.column_stack((.14*np.cos(a), .12*np.sin(a), np.full(around, z))))
    for ring in range(up):
        for j in range(around):
            a, b = ring*around+j, ring*around+(j+1)%around
            faces.extend(((a, b, b+around), (a, b+around, a+around)))
    faces.extend((0, j+1, j) for j in range(1, around-1))
    last = up*around
    faces.extend((last, last+j, last+j+1) for j in range(1, around-1))
    return solver.Body(np.asarray(points), np.asarray(faces))


def combine(bodies):
    points, triangles, offset = [], [], 0
    for body in bodies:
        points.append(body.positions)
        triangles.append(body.triangles+offset)
        offset += len(body.positions)
    return solver.Body(np.concatenate(points), np.concatenate(triangles))


def ellipsoid(radius, center):
    from blender.test_solver import ellipsoid as make
    return make(np.asarray(radius), np.asarray(center), around=16, up=8)


def tube(distance=.04):
    collider = cylinder()
    g, mesh, data, _ = skirt(distance=distance, height=.3, flare=.06, body=collider)
    def pose(t):
        points = collider.positions.copy()
        points[:, 0] += .015*np.sin(points[:, 2]*np.pi/1.5)*np.sin(t*np.pi)
        angle = .12*t
        rotation = np.array(((np.cos(angle), 0, np.sin(angle)), (0, 1, 0), (-np.sin(angle), 0, np.cos(angle))))
        return solver.Body((points-(0, 0, .75)) @ rotation.T + (.03*t, 0, .75), collider.triangles)
    return data, [collider], lambda t: [pose(t)]


def walking(distance=.04):
    hip = ellipsoid((.145, .125, .23), (0, 0, 1.05))
    legs = [ellipsoid((.058, .075, .46), (x, 0, .46)) for x in (-.07, .07)]
    collider = combine([hip, *legs])
    _, _, data, _ = skirt(distance=distance, height=.4, flare=.3, body=collider)
    def pose(t):
        moved = []
        for side, leg in zip((-1, 1), legs):
            points = leg.positions.copy()
            points[:, 1] += side*.12*np.sin(t*2*np.pi)*np.clip((.92-points[:, 2])/.92, 0, 1)
            moved.append(solver.Body(points, leg.triangles))
        result = combine([hip, *moved])
        return [solver.Body(result.positions + (.015*t, 0, 0), result.triangles)]
    return data, [collider], pose


def blanket():
    collider = four_legged_body()
    g = document.new_garment('Animal blanket')
    g.particle_distance = .08
    piece = add_rectangle(g, 'Back', 1.15, .65)
    for x in (.15, 1.):
        pins.add(g, piece.id, (x, .325), hold='body')
    mesh = meshing.build(g, cdt)
    positions = np.column_stack((mesh.rest[:, 0]-.575, mesh.rest[:, 1]-.325, np.full(len(mesh.rest), 1.18)))
    data = solver.cloth_input(g, mesh, positions)[0]
    def pose(t):
        points = collider.positions.copy()
        points[:, 0] += .035*np.sin(t*2*np.pi)*np.clip((.55-points[:, 2])/.55, 0, 1)*np.sign(points[:, 1])
        points += (.025*t, .01*t, 0)
        return [solver.Body(points, collider.triangles)]
    return data, [collider], pose


def pinch():
    torso = cylinder()
    arm = ellipsoid((.13, .1, .17), (.42, 0, .95))
    g = document.new_garment('Pinned side panel')
    g.particle_distance = .025
    piece = add_rectangle(g, 'Side', .16, .3)
    pins.add(g, piece.id, (.08, .28), hold='body')
    mesh = meshing.build(g, cdt)
    positions = np.column_stack((np.full(len(mesh.rest), .155), mesh.rest[:, 0]-.08, .8+mesh.rest[:, 1]))
    data = solver.cloth_input(g, mesh, positions)[0]
    def pose(t):
        depth = .3 * min(1, max(0, min(t/.3, (1-t)/.3)))
        return [torso, solver.Body(arm.positions-(depth, 0, 0), arm.triangles)]
    return data, [torso, arm], pose


def jerk():
    data, bodies, _ = tube(.05)
    collider, = bodies
    def pose(t):
        offset = .45 if .2 <= t < .5 else 0
        return [solver.Body(collider.positions+(offset, 0, 0), collider.triangles)]
    return data, bodies, pose


def run(sample, frames=12, fps=24, recovery=0):
    from dataclasses import replace
    import time
    data, bodies, pose = sample
    drape = solver.backend().start(data, bodies, gravity=0)
    try:
        for _ in range(240):
            drape.step(1/120)
        data = replace(data, positions=drape.positions())
    finally:
        drape.close()
    sim = solver.backend().start_animation(data, bodies, gravity=0)
    reports = []
    try:
        reports.append(dict(frame=0, seconds=0, **diagnostics(data, bodies, sim.positions())))
        for frame in range(1, frames+recovery+1):
            target = pose(min(frame/frames, 1))
            began = time.perf_counter()
            cpu = time.process_time()
            steps = sim.begin_frame(target, np.eye(4), 1/fps)
            for step in range(steps):
                sim.animation_step((step+1)/steps, 1/fps/steps)
            elapsed = time.perf_counter()-began
            cpu = time.process_time()-cpu
            positions = sim.positions()
            assert np.isfinite(positions).all()
            assert np.abs(positions).max() < 10, 'Cloth escaped the scene'
            reports.append(dict(frame=frame, seconds=elapsed, cpu_seconds=cpu, steps=steps,
                                limited=sim.animation_refusals(), **diagnostics(data, target, positions)))
        return dict(points=len(data.positions), fps=fps, frames=reports), positions
    finally:
        sim.close()
