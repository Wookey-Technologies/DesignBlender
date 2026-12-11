# SPDX-License-Identifier: Apache-2.0
"""A flared hem and a loose neckline shaped with saved Steam."""
import numpy as np

from designblender import solver
from designblender.core import steam
from held_bands import skirt, cuff, STEP
from steam_samples import fill


def hem():
    g, mesh, data, body = skirt(distance=.025, flare=.55, height=.35)
    sim = solver.backend().start(data, [body])
    try:
        for _ in range(600):
            sim.step(STEP)
        before = sim.positions()
        for piece in g.pieces:
            bottom = min(p[1] for p in piece.points.values())
            fill(piece, 40, lambda p: float(np.clip(1-(p[1]-bottom)/.09, 0, 1)))
        target = 1-steam.triangle_values(g, mesh)/100
        for _ in range(1000):
            sim.set_triangle_rest_scales(target)
            sim.step(STEP)
        after = sim.positions()
    finally:
        sim.close()
    edge = np.unique(np.concatenate([mesh.edge_vertices[p.outline[0].id] for p in g.pieces]))
    radius = lambda positions: float(np.linalg.norm(positions[edge, :2], axis=1).mean())
    return g, mesh, body, before, after, dict(before_radius=radius(before), after_radius=radius(after))


def neckline():
    g, mesh, data, body = cuff()
    # Start the collar well away from its form, supporting the lower edge.
    g.attachments.clear()
    data.holds = []
    data.positions[:, 1:] = (data.positions[:, 1:]-(0, .9))*1.2 + (0, .9)
    bottom = mesh.rest[:, 1].min()
    g.pieces[0].shrink_weft = -20
    data = solver.cloth_input(g, mesh, data.positions)[0]
    data.locked = mesh.rest[:, 1] <= bottom+1e-6
    sim = solver.backend().start(data, [body], gravity=0)
    try:
        for _ in range(240):
            sim.step(STEP)
        before = sim.positions()
        top = mesh.rest[:, 1].max()
        fill(g.pieces[0], 35, lambda p: float(np.clip(1-(top-p[1])/.06, 0, 1)))
        target = 1-steam.triangle_values(g, mesh)/100
        for _ in range(900):
            sim.set_triangle_rest_scales(target)
            sim.step(STEP)
        after = sim.positions()
    finally:
        sim.close()
    edge = mesh.edge_vertices[g.pieces[0].outline[2].id]
    radius = lambda p: float(np.linalg.norm(p[edge, 1:]-(0, .9), axis=1).mean())
    return dict(before_radius=radius(before), after_radius=radius(after))
