# SPDX-License-Identifier: Apache-2.0
"""Small sewn garments for trim tests and close-up inspection."""
import math

import numpy as np

from designblender.core import document as d, editing, meshing, sewing, trims
from designblender.blender.delaunay import cdt
from stitch_samples import tank


def top():
    g = tank()
    g.name = 'Piped neckline and bound armholes and hem'
    g.stitches.clear()
    g.particle_distance = .018
    front = g.pieces[0]
    back, = editing.duplicate_pieces(g, [front.id], (.6, 0))
    front.name, back.name = 'Front', 'Back'
    back.placement = d.Placement()
    for i, j in ((1, 10), (10, 1), (4, 7), (7, 4)):
        sewing.add_seam(g, [d.Span(front.outline[i].id)], [d.Span(back.outline[j].id, 1, 0)])
    for label, kind, groups in [('Neckline', 'piping', ((5, 6), (5, 6))),
                               ('Hem', 'binding', ((0,), (0,))),
                               ('Right armhole', 'binding', ((2, 3), (8, 9))),
                               ('Left armhole', 'binding', ((8, 9), (2, 3)))]:
        spans = [d.Span(p.outline[i].id) for p, indices in zip((front, back), groups) for i in indices]
        trims.add_trim(g, kind=kind, spans=spans, name=label, width=.004 if kind == 'piping' else .007,
                       color=(.85, .43, .10))
    mesh = meshing.build(g, cdt)
    x, y = mesh.rest.T
    theta = x/.22*(math.pi/2-.015)
    shoulder = np.clip((.3-y)/.1, 0, 1)
    positions = np.column_stack((np.where(mesh.vertex_piece == 0, .22, -.22)*np.sin(theta),
                                 np.where(mesh.vertex_piece == 0, -.14, .14)*np.cos(theta)*shoulder, .8+y))
    return g, mesh, positions


def collar():
    g = d.new_garment('Animal collar with two piped edges')
    g.particle_distance = .012
    g.fabrics[0].color = (.025, .13, .19)
    # A rounded rectangle surrounds a horizontal neck, not a vertical body.
    radius = .045
    points = []
    for cy, cz, angle in ((.08, .11, 0), (-.08, .11, 90), (-.08, -.11, 180), (.08, -.11, 270)):
        a = np.radians(np.linspace(angle, angle+90, 25))
        points.extend(np.column_stack((cy+radius*np.cos(a), cz+radius*np.sin(a))).tolist())
    path = np.vstack((points, points[:1]))
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    length = along[-1]
    p = editing.add_rectangle(g, 'Collar', (0, 0), (length, .065))
    p.placement = d.Placement()
    sewing.add_seam(g, [d.Span(p.outline[1].id)], [d.Span(p.outline[3].id, 1, 0)])
    trims.add_trim(g, [p.outline[0].id, p.outline[2].id], width=.0035, color=(.88, .40, .09))
    mesh = meshing.build(g, cdt)
    distance = mesh.rest[:, 0]+length/2
    y, z = [np.interp(distance, along, path[:, k]) for k in (0, 1)]
    positions = np.column_stack((.83+mesh.rest[:, 1], y, .85+z))
    # The pattern front faces out even when the collar's axis is horizontal.
    return g, mesh, positions


def pouch():
    g = d.new_garment('Pouch with piping in its gusset seams')
    g.particle_distance = .009
    g.fabrics[0].color = (.17, .045, .035)
    a = editing.add_rectangle(g, 'Front', (0, 0), (.16, .18))
    b, = editing.duplicate_pieces(g, [a.id], (.2, 0))
    band = editing.add_rectangle(g, 'Gusset', (0, 0), (.52, .035))
    for p in g.pieces:
        p.placement = d.Placement()
    for p, edge in ((a, 2), (b, 0)):
        sewing.add_seam(g, [d.Span(p.outline[i].id) for i in (3, 0, 1)], [d.Span(band.outline[edge].id, 1, 0)])
    trims.add_trim(g, [p.outline[i].id for p in (a, b) for i in (3, 0, 1)], width=.0035, color=(.8, .43, .16))
    mesh = meshing.build(g, cdt)
    x, y = mesh.rest.T
    puff = .001+.014*np.maximum(0, 1-(x/.08)**2)*np.maximum(0, 1-(y/.09)**2)
    positions = np.column_stack((np.where(mesh.vertex_piece == 0, x, -x),
                                 np.where(mesh.vertex_piece == 0, -.0175-puff, .0175+puff), .16+y))
    mask = mesh.vertex_piece == 2
    t = x[mask]+.26
    positions[mask, 0] = np.interp(t, (0, .18, .34, .52), (-.08, -.08, .08, .08))
    positions[mask, 1] = -y[mask]
    positions[mask, 2] = np.interp(t, (0, .18, .34, .52), (.25, .07, .07, .25))
    return g, mesh, positions


def corner(striped=False):
    g = d.new_garment('Striped binding' if striped else 'Tight inward corner')
    g.particle_distance = .008
    g.fabrics[0].color = (.035, .15, .21)
    coords = [(0, 0), (.16, 0), (.16, .14), (.093, .14), (.08, .065), (.067, .14), (0, .14)]
    p = editing.add_rectangle(g, 'Stripe panel', (0, 0), (.18, .11)) if striped else editing.add_polygon(g, 'Inward corner', coords)
    p.placement = d.Placement()
    trims.add_trim(g, [e.id for e in p.outline], kind='binding', width=.007, color=(.9, .7, .3))
    mesh = meshing.build(g, cdt)
    positions = np.column_stack((mesh.rest, np.full(len(mesh.rest), .004)))
    return g, mesh, positions


def sleeve():
    g = d.new_garment('Bound sleeve with a piped seam')
    g.particle_distance = .035
    g.fabrics[0].color = (.035, .15, .21)
    length = 2*math.pi*.118
    p = editing.add_rectangle(g, 'Sleeve', (0, 0), (length, .8))
    p.placement = d.Placement()
    seam = sewing.add_seam(g, [d.Span(p.outline[1].id)], [d.Span(p.outline[3].id, 1, 0)])
    trims.add_trim(g, spans=seam.a, width=.004, color=(.9, .5, .12))
    trims.add_trim(g, [p.outline[i].id for i in (0, 2)], kind='binding', width=.007, color=(.9, .5, .12))
    mesh = meshing.build(g, cdt)
    theta = mesh.rest[:, 0]/.118
    positions = np.column_stack((.118*np.cos(theta), .118*np.sin(theta), .5+mesh.rest[:, 1]))
    return g, mesh, positions


def round_hem():
    g = d.new_garment('Round hem with binding')
    g.particle_distance = .015
    p = editing.add_polygon(g, 'Round panel', [(.1, 0), (0, .1), (-.1, 0), (0, -.1)])
    k = .055228475
    for edge, a, b in zip(p.outline, ((0, k), (-k, 0), (0, -k), (k, 0)),
                           ((k, 0), (0, k), (-k, 0), (0, -k))):
        editing.set_curved(g, edge.id, True)
        editing.set_handles(g, edge.id, a, b)
    p.placement = d.Placement()
    trims.add_trim(g, [e.id for e in p.outline], kind='binding', width=.008, color=(.9, .5, .12))
    mesh = meshing.build(g, cdt)
    r = np.linalg.norm(mesh.rest, axis=1)
    positions = np.column_stack((mesh.rest, .018*np.cos(r/.1*math.pi/2)))
    return g, mesh, positions
