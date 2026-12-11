# SPDX-License-Identifier: Apache-2.0
"""Small front panels with overlapping plackets for button pictures."""
import numpy as np

from designblender.core import buttons, document as doc, editing, stitches


def shirt():
    g = doc.new_garment('Buttoned shirt front')
    g.particle_distance = .018
    g.fabrics[0].color = (.035, .11, .21)
    outline = [(-.21, -.3), (.008, -.3), (.008, .21), (-.06, .3),
               (-.13, .3), (-.12, .16), (-.21, .02)]
    a = editing.add_polygon(g, 'Left front', outline)
    b = editing.add_polygon(g, 'Right front', [(-x, y) for x, y in outline[::-1]])
    for p in (a, b):
        p.placement = doc.Placement()
        stitches.add_stitch(g, [e.id for e in p.outline], rows=2, color=(.15, .28, .39))
    for y in np.linspace(-.24, .16, 6):
        button = buttons.add(g, a.id, tuple(editing.to_local(a, (0, float(y)))), color=(.85, .8, .69))
        hole = buttons.add(g, b.id, tuple(editing.to_local(b, (0, float(y)))), buttonhole=True, color=(.16, .3, .42))
        buttons.fasten(g, [button.id], [hole.id])
    return g


def drape_front(g, mesh):
    """Gravity drape with shoulders held; no button holding force is present."""
    from designblender import solver
    table = np.empty_like(mesh.rest)
    for i, pid in enumerate(mesh.pieces):
        own = mesh.vertex_piece == i
        table[own] = editing.to_table(g.piece(pid), mesh.rest[own])
    positions = np.column_stack((table[:, 0], .06*np.cos(table[:, 0]*5) - mesh.vertex_piece*.003,
                                 table[:, 1]+.5))
    data, _ = solver.cloth_input(g, mesh, positions)
    data.locked = table[:, 1] > .25
    sim = solver.backend().start(data, [], gravity=-9.81, floor=None)
    try:
        for _ in range(100):
            sim.step(1/120)
        return sim.positions()
    finally:
        sim.close()
