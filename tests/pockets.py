# SPDX-License-Identifier: Apache-2.0
"""Patch pockets, belt loops and lining coupons shared by tests and pictures."""

import numpy as np

from designblender import solver
from designblender.blender.delaunay import cdt
from designblender.core import document as d, meshing
from samples import add_rectangle

STEP = 1 / 120


def line(g, piece, points, closed=False):
    ids = []
    for point in points:
        key = next((key for key, value in piece.points.items() if np.allclose(value, point, atol=1e-10)), None)
        if key is None:
            key = g.new_id('point')
            piece.points[key] = tuple(point)
        ids.append(key)
    edges = [d.Edge(g.new_id('edge'), a, b) for a, b in zip(ids, ids[1:]+ids[:1] if closed else ids[1:])]
    result = d.InternalLine(g.new_id('line'), edges, closed=closed)
    piece.lines.append(result)
    return result


def coupon(kind='pocket', side=1, ease=1, closed=False, frozen=False, spacing=.025):
    g = d.new_garment(kind)
    # Equal-width IDs keep this physical coupon's mesh when saved keys are sorted.
    g.next_id = 1000
    g.particle_distance = spacing
    base = add_rectangle(g, 'Coat front', .4, .4)
    base.state = 'frozen' if frozen else 'active'
    width, height = (.025, .1) if kind == 'loop' else (.1*ease, .12)
    if kind == 'lining':
        width, height = .16, .18
    patch = add_rectangle(g, {'pocket': 'Patch pocket', 'loop': 'Belt loop', 'lining': 'Lining'}[kind], width, height)
    if kind == 'lining':
        a = line(g, patch, [(.03, .06), (.13, .06)])
        b = line(g, base, [(.15, .16), (.25, .16)])
        pairs = [(a.edges[0], b.edges[0])]
        offset = (.12, .1)
    elif kind == 'loop':
        low = line(g, base, [(.18, .12), (.205, .12)])
        high = line(g, base, [(.205, .22), (.18, .22)])
        pairs = [(patch.outline[0], low.edges[0]), (patch.outline[2], high.edges[0])]
        offset = (.18, .12)
    else:
        path = [(.15, .22), (.15, .1), (.25, .1), (.25, .22)]
        sewn = line(g, base, path, closed)
        order = [3, 0, 1, 2] if closed else [3, 0, 1]
        pairs = [(patch.outline[i], edge) for i, edge in zip(order, sewn.edges)]
        offset = (.15, .1)
    for a, b in pairs:
        g.seams.append(d.Seam(g.new_id('seam'), [d.Span(a.id)], [d.Span(b.id)]))
    mesh = meshing.build(g, cdt)
    positions = np.column_stack((mesh.rest, np.ones(len(mesh.rest))))
    high = mesh.vertex_piece == 1
    positions[high, :2] += offset
    positions[high, 2] += side*.006
    return g, mesh, positions


def measure(g, mesh, positions, body=None, side=1):
    from designblender.core import checks, surface_seams
    from designblender.core.measure import tri_closest_features
    gaps = [np.linalg.norm(positions[c.a]-positions[c.b], axis=1) for c in mesh.chains]
    heights, surface_heights, seen = [], [], set()
    for _, a, b, _ in surface_seams.supports(g, mesh, positions, mesh.chains):
        pair = (int(mesh.vertex_piece[a[0]]), int(mesh.vertex_piece[b[0]]))
        triangles = mesh.triangles[mesh.triangle_piece == pair[1]]
        face_n, edge_n, vertex_n, edges, *_ = checks._body_normals(positions, triangles)
        heights.append(np.einsum('ij,ij->i', positions[a]-positions[b], vertex_n[b])*side)
        if pair in seen:
            continue
        seen.add(pair)
        corners = positions[triangles]
        for point in positions[mesh.vertex_piece == pair[0]]:
            feet, features = tri_closest_features(point, *corners.transpose(1, 0, 2))
            index = np.argmin(np.linalg.norm(feet-point, axis=1))
            feature = features[index]
            normal = vertex_n[triangles[index, feature]] if feature < 3 else edge_n[edges[index, feature-3]] if feature < 6 else face_n[index]
            surface_heights.append(float((point-feet[index]) @ normal)*side)
    return dict(gap_mm=float(max((v.max() for v in gaps), default=0)*1000),
                gap_error_mm=float(max((np.abs(v-c.gap).max() for v, c in zip(gaps, mesh.chains)), default=0)*1000),
                side_mm=float(min((v.min() for v in heights), default=0)*1000),
                surface_side_mm=float(min(surface_heights, default=0)*1000),
                crossings=checks.check_cloth_crossings(positions, mesh.triangles, mesh.chains).detail['pairs'],
                inside=checks.check_body_penetration(body.positions, body.triangles, positions).count if body else 0)


def worn(kind='pocket', animal=False, without=False, spacing=.025):
    from held_bands import four_legged_body
    from test_solver import ellipsoid
    g, _, _ = coupon(kind, spacing=spacing)
    front, patch = g.pieces
    front.name = 'Coat side' if animal else 'Trouser front'
    if without:
        patch.state = 'off'
    if not animal:
        back = add_rectangle(g, 'Trouser back', .4, .4)
        for a, b in ((1, 3), (3, 1)):
            g.seams.append(d.Seam(g.new_id('seam'), [d.Span(front.outline[a].id)], [d.Span(back.outline[b].id, 1, 0)]))
    mesh = meshing.build(g, cdt)
    flat = mesh.rest.copy()
    high = mesh.vertex_piece == mesh.pieces.index(patch.id) if patch.id in mesh.pieces else np.zeros(len(flat), bool)
    flat[high] += (.18, .12) if kind == 'loop' else (.12, .1) if kind == 'lining' else (.15, .1)
    height = np.where(high, .006, 0.)
    if animal:
        body = four_legged_body()
        positions = np.column_stack((flat[:, 0]-.2, -.252-height, .65+flat[:, 1]))
    else:
        body = ellipsoid((.115, .105, .75), (0, 0, .8), around=32, up=24)
        angle = flat[:, 0]*np.pi/.4
        angle[mesh.vertex_piece == mesh.pieces.index(back.id)] += np.pi
        radius = .4/np.pi+height
        positions = np.column_stack((-radius*np.cos(angle), -radius*np.sin(angle), .65+flat[:, 1]))
    data, _ = solver.cloth_input(g, mesh, positions)
    data.locked[:] = (~high) & (mesh.rest[:, 1] > .4-1e-8)
    return g, mesh, data, body


def moving_pull():
    g, mesh, data, body = worn()
    sim = solver.backend().start_animation(data, [body])
    try:
        for _ in range(480):
            sim.step(STEP)
        patch = np.flatnonzero((mesh.vertex_piece == 1) & (mesh.rest[:, 1] > .095))
        before = sim.positions()
        sim.grab(patch, before[patch]+(.08, -.12, .06))
        worst_gap, lowest = 0., float('inf')
        for frame in range(24):
            shift = np.array((.015*np.sin(frame/12), 0, .005*np.sin(frame/8)))
            moved = solver.Body(body.positions+shift, body.triangles)
            matrix = np.eye(4)
            matrix[:3, 3] = shift
            steps = sim.begin_frame([moved], matrix, 1/24)
            for step in range(steps):
                sim.animation_step((step+1)/steps, 1/24/steps)
            report = measure(g, mesh, sim.positions(), moved)
            assert report['inside'] == report['crossings'] == 0, report
            lowest = min(lowest, report['surface_side_mm'])
            worst_gap = max(worst_gap, report['gap_error_mm'])
        pulled = sim.positions()
        moved_distance = float(np.linalg.norm(pulled[patch]-before[patch], axis=1).max())
        sim.release()
        for _ in range(240):
            sim.step(STEP)
        report = measure(g, mesh, sim.positions(), moved)
        report.update(max_pull_gap_error_mm=worst_gap, min_pull_side_mm=lowest,
                      animation_refusals=sim.animation_refusals(), hand_move_mm=moved_distance*1000)
        return g, mesh, pulled, moved, report
    finally:
        sim.close()
