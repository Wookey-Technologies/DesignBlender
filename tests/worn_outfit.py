# SPDX-License-Identifier: Apache-2.0
"""Sewn tops on an armed body, and a scarf over a four-legged blanket."""
from dataclasses import replace
import time

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from designblender import solver
from designblender.blender import body, store
from designblender.blender.delaunay import cdt
from designblender.core import checks, document, editing, fabrics, measure, meshing, starters
from designblender.solver.outfit import combine
from held_bands import four_legged_body


def tops(distance=.025, loose=0., preset=None):
    from test_placement_tools import make_standing_body
    target = make_standing_body('Body with arms')
    bpy.context.view_layer.objects.active = target
    target.select_set(True)
    target.data.remesh_voxel_size = .02
    bpy.ops.object.voxel_remesh()
    bpy.context.scene.designblender.body = target
    bpy.context.view_layer.update()
    collider = body.read(bpy.context, target)
    garments = []
    for index, name in enumerate(('Shirt', 'Jacket')):
        garment = starters.draft_sleeveless_top(chest_girth=1.04 if index == 0 else 1.22+loose,
            hem_girth=1.08 if index == 0 else 1.26+loose, length=.62 if index == 0 else .50,
            shoulder_width=.40 if index == 0 else .44, neck_width=.14 if index == 0 else .26,
            armhole_depth=.38, ease=.10)
        garment.name, garment.particle_distance = name, distance
        if preset:
            fabrics.apply_preset(garment, garment.default_fabric, preset)
        garment.fabrics[0].color = (.8, .53, .14) if index == 0 else (.025, .13, .32)
        mesh = meshing.build(garment, cdt)
        positions = np.empty((len(mesh.rest), 3))
        for piece in range(len(mesh.pieces)):
            own = mesh.vertex_piece == piece
            q = mesh.rest[own]
            x = q[:, 0] - (q[:, 0].min()+q[:, 0].max())/2
            side = 1 if piece == 0 else -1
            radius = .205 if index == 0 else .24+loose/(2*np.pi)
            angle = x/radius
            positions[own] = np.column_stack((-side*radius*np.sin(angle), side*radius*np.cos(angle),
                                             q[:, 1]-q[:, 1].max()+1.50))
        root = store.create(bpy.context, garment)
        data = solver.cloth_input(garment, mesh, positions)[0]
        garments.append((root, garment, mesh, data))
    return collider, garments


def blankets(distance=.04):
    collider = four_legged_body()
    garments = []
    for name, length, width, height, center in (
            ('Blanket', 1.04, 1.22, 1.20, 0.), ('Scarf', .20, 1.36, 1.25, .15)):
        garment = document.new_garment(name)
        garment.particle_distance = distance
        editing.add_rectangle(garment, name, (-length/2, -width/2), (length/2, width/2))
        garment.fabrics[0].color = (.06, .22, .25) if name == 'Blanket' else (.65, .12, .025)
        mesh = meshing.build(garment, cdt)
        positions = np.column_stack((mesh.rest[:, 0]+center, mesh.rest[:, 1], np.full(len(mesh.rest), height)))
        data = solver.cloth_input(garment, mesh, positions)[0]
        garments.append((None, garment, mesh, data))
    return collider, garments


def solve(data, collider, sewing=0, hanging=600):
    sim = solver.backend().start(data, [collider], gravity=0 if sewing else -9.81)
    samples, drift, previous = [], float('inf'), None
    groups = solver.components(len(data.positions), data.triangles)
    moving = [groups == key for key in np.unique(groups) if not data.locked[groups == key].all()]
    limit = .0015*max(np.linalg.norm(np.ptp(data.rest[own], axis=0)) for own in moving)
    start = time.perf_counter()
    try:
        for step in range(sewing+hanging+2400):
            if step == sewing:
                sim.set_gravity(-9.81)
            sim.step(1/120)
            samples.append(sim.motion())
            if (step+1) % 60 == 0:
                positions = sim.positions()
                clean(data, collider, positions)
                if previous is not None:
                    moved = np.linalg.norm(positions-previous, axis=1)
                    drift = max(np.percentile(moved[own], 95) for own in moving)
                previous = positions
                if step+1 >= sewing+hanging and sim.sewn() and drift < limit:
                    break
        positions = sim.positions()
        result = dict(sewn=sim.sewn(), settled=drift < limit, drift=drift,
                      motion=max(samples[-30:]), steps=len(samples),
                      ms_per_step=1000*(time.perf_counter()-start)/len(samples))
        print(result, flush=True)
        return positions, result
    finally:
        sim.close()


def outfit(lower, upper, collider, still, sewing=700, hanging=500):
    data, regions = combine([(lower[1].name, lower[3], still), (upper[1].name, upper[3], False)])
    positions, result = solve(data, collider, sewing, hanging)
    return data, regions, positions, result


def touching_order(lower, triangles, upper):
    cloth = BVHTree.FromPolygons(lower.tolist(), triangles.tolist(), all_triangles=True)
    closest = [cloth.find_nearest(point) for point in upper]
    face = np.array([hit[2] for hit in closest])
    a, b, c = (lower[triangles[face, k]] for k in range(3))
    feet, feature = measure.tri_closest_features(upper, a, b, c)
    face_n, edge_n, vertex_n, edges, edge_b, vertex_b, _ = checks._body_normals(lower, triangles)
    normal = face_n[face].copy()
    vertex, edge = feature < 3, (feature >= 3) & (feature < 6)
    normal[vertex] = vertex_n[triangles[face[vertex], feature[vertex]]]
    normal[edge] = edge_n[edges[face[edge], feature[edge]-3]]
    eligible = np.array([hit[3] < .03 for hit in closest])
    eligible[vertex] &= ~vertex_b[triangles[face[vertex], feature[vertex]]]
    eligible[edge] &= ~edge_b[edges[face[edge], feature[edge]-3]]
    # Both drafts put fabric fronts outward. A fold keeps that material side;
    # the nearest body part cannot decide which side of a collar is outside.
    separation = np.einsum('ij,ij->i', upper-feet, normal)
    bad = eligible & (separation < -1e-5)
    # Under the lower garment means lower cloth lies on the point's outer side.
    # Upper cloth hanging past a curled open edge can face a crease's back
    # with nothing over it, so look outward for the lower garment.
    for i in np.flatnonzero(bad):
        outward = normal[i] / np.linalg.norm(normal[i])
        bad[i] = cloth.ray_cast(Vector(upper[i]), Vector(outward), .03)[0] is not None
    return int(eligible.sum()), int(bad.sum())


def planted_swaps(lower, triangles, upper, gap, count=30, seed=0):
    """Move touching upper points under the lower garment, anywhere and next to its open edge.

    Returns (name, depth, moved upper points, number moved) for each group and depth.
    """
    cloth = BVHTree.FromPolygons(lower.tolist(), triangles.tolist(), all_triangles=True)
    closest = [cloth.find_nearest(point) for point in upper]
    face = np.array([hit[2] for hit in closest])
    a, b, c = (lower[triangles[face, k]] for k in range(3))
    feet, feature = measure.tri_closest_features(upper, a, b, c)
    front = checks._body_normals(lower, triangles)[0][face]
    touching = np.flatnonzero((feature == 6) & (np.array([hit[3] for hit in closest]) < .03))
    pairs = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
    edges, uses = np.unique(pairs, axis=0, return_counts=True)
    start, end = lower[edges[uses == 1, 0]], lower[edges[uses == 1, 1]]
    along = end - start
    t = np.clip(np.einsum('pej,ej->pe', feet[touching, None]-start, along)/np.einsum('ej,ej->e', along, along), 0, 1)
    to_edge = np.linalg.norm(feet[touching, None] - (start + along*t[..., None]), axis=2).min(axis=1)
    rng = np.random.default_rng(seed)
    groups = []
    for name, near in (('anywhere', np.inf), ('within 25 mm of an open edge', .025),
                       ('within the layer gap of an open edge', gap)):
        pool = touching[to_edge < near]
        chosen = rng.choice(pool, min(count, len(pool)), replace=False)
        for depth in (.0005, .002, .005):
            moved = upper.copy()
            moved[chosen] = feet[chosen] - front[chosen]*depth
            groups.append((name, depth, moved, len(chosen)))
    return groups


def clean(data, collider, positions):
    inside = checks.check_body_penetration(collider.positions, collider.triangles, positions)
    crossing = checks.check_cloth_crossings(positions, data.triangles, data.seams)
    assert inside.count == 0, inside.message
    assert crossing.count == 0, crossing.message
