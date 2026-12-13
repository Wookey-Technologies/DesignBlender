# SPDX-License-Identifier: Apache-2.0
"""Small animated shells, without armatures or an assumed standing body."""

import numpy as np

from designblender import solver
from designblender.blender.delaunay import cdt
from designblender.core import document, measure, meshing, pins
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


def pinch(distance=.025, depth=.3):
    """The arm starts 15 cm from the torso and travels `depth` toward it and back."""
    torso = cylinder()
    arm = ellipsoid((.13, .1, .17), (.42, 0, .95))
    g = document.new_garment('Pinned side panel')
    g.particle_distance = distance
    piece = add_rectangle(g, 'Side', .16, .3)
    pins.add(g, piece.id, (.08, .28), hold='body')
    mesh = meshing.build(g, cdt)
    positions = np.column_stack((np.full(len(mesh.rest), .155), mesh.rest[:, 0]-.08, .8+mesh.rest[:, 1]))
    data = solver.cloth_input(g, mesh, positions)[0]
    def pose(t):
        travel = depth * min(1, max(0, min(t/.3, (1-t)/.3)))
        return [torso, solver.Body(arm.positions-(travel, 0, 0), arm.triangles)]
    return data, [torso, arm], pose


def jerk(distance=.05):
    data, bodies, _ = tube(distance)
    collider, = bodies
    def pose(t):
        offset = .45 if .2 <= t < .5 else 0
        return [solver.Body(collider.positions+(offset, 0, 0), collider.triangles)]
    return data, bodies, pose


def run(sample, frames=12, fps=24, recovery=0, gravity=0, seconds=False, drape_steps=240, transverse=False, start=0):
    """`start` other than 0 moves the draped cloth by up to 0.1 µm, the size of a
    rounding difference between builds, keeping sewn points together."""
    from dataclasses import replace
    import time
    data, bodies, pose = sample
    drape = solver.backend().start(data, bodies, gravity=0)
    try:
        for _ in range(drape_steps):
            drape.step(1/120)
        data = replace(data, positions=drape.positions())
    finally:
        drape.close()
    if start:
        noise = np.random.default_rng(start).uniform(-1e-7, 1e-7, data.positions.shape)
        _, first = np.unique(data.positions, axis=0, return_inverse=True)
        data = replace(data, positions=data.positions+noise[first.ravel()])
    sim = solver.backend().start_animation(data, bodies, gravity=gravity)
    reports = []
    try:
        def report(target, points):
            finding = diagnostics(data, target, points)
            if transverse:
                from tangles import crossings
                unique, remap = np.unique(points, axis=0, return_inverse=True)
                finding['crossing_edges'] = crossings(unique, remap[data.triangles])
            if data.layers and len(set(data.layers)) > 1:
                counts = {}
                finding['layer_minimum_mm'] = float(layer_sides(data, points, target, counts).min()*1000)
                finding['layer_past_edge'] = counts['past_edge']
            return finding
        reports.append(dict(frame=0, seconds=0, **report(bodies, sim.positions())))
        previous = bodies
        initial_body = combine(bodies) if bodies else None
        initial_center = data.positions.mean(axis=0)
        for frame in range(1, frames+recovery+1):
            target = pose(min(frame, frames)/fps if seconds else min(frame/frames, 1))
            began = time.perf_counter()
            cpu = time.process_time()
            steps = sim.begin_frame(target, np.eye(4), 1/fps)
            for step in range(steps):
                sim.animation_step((step+1)/steps, 1/fps/steps)
            elapsed = time.perf_counter()-began
            cpu = time.process_time()-cpu
            positions = sim.positions()
            finding = report(target, positions)
            if finding['inside']:
                relief_start, relief_cpu = time.perf_counter(), time.process_time()
                positions = sim.relieve_frame()
                elapsed += time.perf_counter()-relief_start
                cpu += time.process_time()-relief_cpu
                finding = report(target, positions)
            assert np.isfinite(positions).all()
            assert np.abs(positions).max() < 10, 'Cloth escaped the scene'
            speed = max((np.linalg.norm(a.positions-b.positions, axis=1).max(initial=0)*fps
                         for a, b in zip(target, previous)), default=0)
            center = np.concatenate([b.positions for b in target]).mean(axis=0) if target else np.zeros(3)
            if target:
                from designblender.solver.moving import PosePath
                path = PosePath(initial_body, combine(target))
                expected = path.target + (initial_center-path.center) @ path.rotation.T
            else:
                expected = initial_center
            drift = np.linalg.norm((positions.mean(axis=0)-expected)[:2])
            previous = target
            reports.append(dict(frame=frame, seconds=elapsed, cpu_seconds=cpu, steps=steps,
                                body_speed=float(speed), drift=float(drift), offset=float(np.linalg.norm((positions.mean(axis=0)-center)[:2])),
                                limited=sim.animation_refusals(), **finding))
        return dict(points=len(data.positions), fps=fps, frames=reports), positions
    finally:
        sim.close()


def travel(t, speed):
    return speed*t*t/.6 if t < .3 else speed*(t-.15)


def fast_tube(distance=.04, kind='sway', speed=4):
    data, bodies, _ = tube(distance)
    collider, = bodies
    def pose(t):
        points = collider.positions.copy()
        if kind == 'sway':
            points[:, 0] += .25*(1-np.cos(speed*t/.25))
        elif kind == 'walk':
            points[:, 0] += travel(t, speed)
        else:
            angle = 2*np.pi*travel(t, 1)
            rotation = np.array(((np.cos(angle), -np.sin(angle), 0),
                                 (np.sin(angle), np.cos(angle), 0), (0, 0, 1)))
            points = points @ rotation.T
        return [solver.Body(points, collider.triangles)]
    return data, bodies, pose


def fast_walking(distance=.04, trousers=False):
    hip = ellipsoid((.145, .125, .23), (0, 0, 1.05))
    legs = [ellipsoid((.058, .075, .46), (x, 0, .46)) for x in (-.09, .09)]
    collider = combine(legs if trousers else [hip, *legs])
    if trousers:
        from designblender.core.document import Attachment, Seam, Span
        g = document.new_garment('Walking trousers')
        g.particle_distance = distance
        width, height = 2*np.pi*.083, .68
        for side in (-1, 1):
            piece = add_rectangle(g, 'Trouser leg', width, height)
            g.seams.append(Seam(g.new_id('seam'), [Span(piece.outline[1].id)],
                                [Span(piece.outline[3].id, 1, 0)]))
            g.attachments.append(Attachment(g.new_id('attachment'), 'cuff', [Span(piece.outline[2].id)]))
        mesh = meshing.build(g, cdt)
        angle = .015+(mesh.rest[:, 0]/width)*(2*np.pi-.03)
        positions = np.column_stack((np.where(mesh.vertex_piece == 0, -.09, .09)+.074*np.cos(angle),
                                     .091*np.sin(angle), .18+mesh.rest[:, 1]))
        data = solver.cloth_input(g, mesh, positions)[0]
    else:
        _, _, data, _ = skirt(distance=distance, height=.4, flare=.3, body=collider)
    def pose(t):
        moved = [] if trousers else [hip]
        for side, leg in zip((-1, 1), legs):
            angle = side*.5*np.sin(2*np.pi*t)*min(1, t/.3)
            c, s = np.cos(angle), np.sin(angle)
            rotation = np.array(((1, 0, 0), (0, c, -s), (0, s, c)))
            points = (leg.positions-(0, 0, .92)) @ rotation.T+(0, 0, .92)
            moved.append(solver.Body(points, leg.triangles))
        result = combine(moved)
        return [solver.Body(result.positions+(travel(t, 1.5), 0, 0), result.triangles)]
    return data, [collider], pose


def trot(distance=.04):
    collider = four_legged_body()
    bodies = [collider]
    g = document.new_garment('Trotting blanket')
    g.particle_distance = distance
    piece = add_rectangle(g, 'Back', 1.15, .65)
    for x in (.15, 1.):
        pins.add(g, piece.id, (x, .325), hold='body')
    mesh = meshing.build(g, cdt)
    xyz = np.column_stack((mesh.rest[:, 0]-.575, mesh.rest[:, 1]-.325, np.full(len(mesh.rest), 1.18)))
    data = solver.cloth_input(g, mesh, xyz)[0]
    collider, = bodies
    def pose(t):
        points = collider.positions.copy()
        phase = np.sign(points[:, 0])*np.sign(points[:, 1])
        points[:, 0] += .18*np.sin(4*np.pi*t)*phase*np.clip((.7-points[:, 2])/.7, 0, 1)*min(1, t/.3)
        points[:, 0] += travel(t, 1.5)
        return [solver.Body(points, collider.triangles)]
    return data, bodies, pose


def armature(distance=.04, bend=False, fast=False):
    from rigged_body import bending_body, running_body
    return bending_body(distance) if bend else running_body(distance, fast=fast)


def joint(distance=.015, degrees=130, knee=False):
    """A held sleeve (or, with `knee`, a looser trouser leg) on a tube that bends
    at 0.85 m and straightens again. A simple weighted bend squashes the inside
    of the joint, so past about 90 degrees the tube crosses itself."""
    ease, flare, radius = (.10, .14, .06) if knee else (.04, .05, .05)
    around, rows, joint_height = 20, 35, .85
    a = np.arange(around)*2*np.pi/around
    points = np.concatenate([np.column_stack((radius*np.cos(a), radius*np.sin(a), np.full(around, z)))
                             for z in np.linspace(.5, 1.2, rows+1)])
    faces = []
    for r in range(rows):
        for j in range(around):
            p, q = r*around+j, r*around+(j+1) % around
            faces += [(p, q, q+around), (p, q+around, p+around)]
    top = rows*around
    faces += [(0, j+1, j) for j in range(1, around-1)]+[(top, top+j, top+j+1) for j in range(1, around-1)]
    limb = solver.Body(points, np.array(faces))
    _, _, data, _ = skirt(distance=distance, ease=ease, flare=flare, height=.38, body=limb, gap=.01,
                          offset=.008, fabric='Cotton Poplin')
    weight = np.clip((joint_height+.06-points[:, 2])/.12, 0, 1)
    weight = (weight*weight*(3-2*weight))[:, None]
    def pose(t):
        s = min(1, max(0, min(t/.4, (1-t)/.4)))
        angle = np.radians(degrees)*s*s*(3-2*s)
        c, n = np.cos(angle), np.sin(angle)
        origin = np.array((0, 0, joint_height))
        bent = (points-origin) @ np.array(((1, 0, 0), (0, c, -n), (0, n, c))).T+origin
        return [solver.Body(points*(1-weight)+bent*weight, limb.triangles)]
    return data, [limb], pose


def layered(distance=.04):
    from dataclasses import replace
    data, bodies, pose = fast_tube(distance, 'walk', 3)
    count, faces = len(data.positions), len(data.triangles)
    radial = data.positions.copy()
    radial[:, 2] = 0
    outward = radial / np.maximum(np.linalg.norm(radial, axis=1)[:, None], 1e-30)*.008
    positions = np.concatenate((data.positions, data.positions+outward))
    holds = data.holds+[replace(h, vertices=h.vertices+count, reference=h.reference+outward[h.vertices]) for h in data.holds]
    combined = replace(data, positions=positions, rest=np.concatenate((data.rest, data.rest+(2, 0))),
                       triangles=np.concatenate((data.triangles, data.triangles+count)),
                       metric=np.concatenate((data.metric, data.metric)), locked=np.tile(data.locked, 2),
                       seam_angles=data.seam_angles*2,
                       seams=data.seams+[(a+count, b+count) for a, b in data.seams], holds=holds,
                       seam_info=[replace(info, id=f'{layer}/{info.id}', name=f'{name}: {info.name}')
                                  for layer, name in enumerate(('Inner', 'Outer')) for info in data.seam_info],
                       triangle_fabric=np.tile(data.triangle_fabric, 2), layers=[0]*faces+[1]*faces)
    return combined, bodies, pose


def layer_sides(data, points, bodies, report=None):
    """Signed distance of each upper-layer point from the nearest lower-layer
    feature, positive on the side away from the body.

    A point past the lower layer's open edge, such as an outer hem hanging
    below the inner one, has no layer to be under, so it is left out. That
    needs all three: its nearest lower feature is an open edge or corner, it
    lies farther past that edge, in the edge's own face plane, than it lies
    behind the layer, and a line through it along the lower layer's normal
    meets no lower cloth within 5 mm. A point under the layer next to its
    edge still counts. `report`
    receives how many points were left out as 'past_edge'.

    The side of the lower layer comes from its winding: each connected,
    consistently wound patch faces the way most of its area faces away from
    the body. The nearest face alone can't decide it: the flank of a fold
    can face sideways, so the body direction there can point either way."""
    from mathutils.bvhtree import BVHTree
    lower = data.triangles[np.asarray(data.layers) == 0]
    vertices, remap = np.unique(points[lower].reshape(-1, 3), axis=0, return_inverse=True)
    faces = remap.reshape(-1, 3)
    tree = BVHTree.FromPolygons(vertices, faces, all_triangles=True)
    corners = vertices[faces]
    normals = np.cross(corners[:, 1]-corners[:, 0], corners[:, 2]-corners[:, 0])
    areas = np.linalg.norm(normals, axis=1)
    normals /= np.maximum(areas[:, None], 1e-30)
    from designblender.solver.moving import surface
    body_vertices, body_faces = surface(bodies)
    body_tree = BVHTree.FromPolygons(body_vertices, body_faces, all_triangles=True)
    # Orient each consistently wound patch. A face's directed edge (a, b)
    # meets its neighbor's (b, a) when both are wound the same way.
    edges = {}
    for f, (a, b, c) in enumerate(faces):
        for u, v in ((a, b), (b, c), (c, a)):
            edges.setdefault((min(u, v), max(u, v)), []).append((f, u < v))
    flip = np.zeros(len(faces), bool)
    patch = np.full(len(faces), -1)
    for seed in range(len(faces)):
        if patch[seed] >= 0:
            continue
        patch[seed], stack = seed, [seed]
        while stack:
            f = stack.pop()
            for u, v in ((faces[f, 0], faces[f, 1]), (faces[f, 1], faces[f, 2]), (faces[f, 2], faces[f, 0])):
                shared = edges[min(u, v), max(u, v)]
                if len(shared) != 2:
                    continue
                (g, forward), = [(g, d) for g, d in shared if g != f]
                if patch[g] < 0:
                    patch[g] = seed
                    flip[g] = flip[f] ^ (forward == (u < v))
                    stack.append(g)
    oriented = np.where(flip[:, None], -normals, normals)
    centers = corners.mean(axis=1)
    away = np.array([np.asarray(body_tree.find_nearest(p)[0]) for p in centers])
    away = centers-away
    votes = np.einsum('ij,ij->i', oriented, away)/np.maximum(np.linalg.norm(away, axis=1), 1e-30)*areas
    sign = {seed: 1 if votes[patch == seed].sum() >= 0 else -1 for seed in np.unique(patch)}
    oriented *= np.array([sign[s] for s in patch])[:, None]
    incident = [set() for _ in vertices]
    for f, ids in enumerate(faces):
        for v in ids:
            incident[v].add(f)

    def outward(f, a, b):
        # In face f's plane, the direction from its open edge (a, b) away from the face.
        c, = [v for v in faces[f] if v != a and v != b]
        o = np.cross(vertices[b]-vertices[a], normals[f])
        o /= max(np.linalg.norm(o), 1e-30)
        return -o if o @ (vertices[c]-vertices[a]) > 0 else o
    open_edges = {key: shared[0][0] for key, shared in edges.items() if len(shared) == 1}
    open_corners = {}
    for (a, b), f in open_edges.items():
        for v in (a, b):
            open_corners[v] = open_corners.get(v, 0)+outward(f, a, b)

    def covered(p, normal):
        return any(tree.ray_cast(p, direction, .005)[0] is not None for direction in (normal, -normal))

    sides, past_edge = [], 0
    for p in points[np.unique(data.triangles[np.asarray(data.layers) == 1])]:
        _, _, face, _ = tree.find_nearest(p)
        candidates = sorted(set.union(*(incident[v] for v in faces[face])))
        tri = corners[candidates]
        feet, _ = measure.tri_closest_features(p, *tri.transpose(1, 0, 2))
        chosen = int(np.argmin(np.linalg.norm(feet-p, axis=1)))
        face, foot = candidates[chosen], feet[chosen]
        tri = corners[face]
        uv = np.linalg.lstsq((tri[1:]-tri[0]).T, foot-tri[0], rcond=None)[0]
        feature = faces[face][np.r_[1-uv.sum(), uv] > 1e-6]
        # Average all faces sharing the closest edge or corner.
        adjacent = set.intersection(*(incident[v] for v in feature))
        normal = oriented[list(adjacent)].sum(axis=0)
        normal /= max(np.linalg.norm(normal), 1e-30)
        side = (p-foot) @ normal
        if len(feature) < 3 and np.linalg.norm(p-foot-normal*side) > .0021:
            continue
        beyond = None
        if len(feature) == 2 and (key := (int(min(feature)), int(max(feature)))) in open_edges:
            beyond = outward(open_edges[key], *key)
        elif len(feature) == 1 and int(feature[0]) in open_corners:
            beyond = open_corners[int(feature[0])]
        beyond = None if beyond is None else beyond/max(np.linalg.norm(beyond), 1e-30)
        if beyond is not None and (p-foot) @ beyond > abs(side) and not covered(p, normal):
            past_edge += 1
            continue
        sides.append(side)
    if report is not None:
        report['past_edge'] = past_edge
    return np.asarray(sides)
