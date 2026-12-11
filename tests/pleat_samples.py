# SPDX-License-Identifier: Apache-2.0
"""Small pleated panels, without a body."""
from designblender.core import document as doc, editing, lines


def panel(band=False, reverse=False, slant=False, curved=False):
    g = doc.new_garment("Pleats")
    g.particle_distance = .01
    p = editing.add_rectangle(g, "Panel", (0, 0), (.24, .12))
    p.placement = doc.Placement(location=(.12, .06, 0))
    if slant:
        for pid, (x, y) in p.points.items():
            p.points[pid] = (x, y + .2 * x)
    if curved:
        editing.set_curved(g, p.outline[2].id, True)
        editing.set_handles(g, p.outline[2].id, (-.08, .025), (.08, .025))
    if band:
        b = editing.add_rectangle(g, "Band", (0, .12), (.24, .14))
        b.placement = doc.Placement(location=(.12, .13, 0))
        b.state = "frozen"
        g.seams.append(doc.Seam(g.new_id("seam"), [doc.Span(p.outline[2].id, 1, 0)],
                                [doc.Span(b.outline[0].id)]))
    ends = [(p.outline[0].id, .25), (p.outline[2].id, .75)]
    lid = lines.add_line(g, p.id, ends[::-1] if reverse else ends)
    return g, p, lid


def review_panel(particle_distance=.012, flip=False):
    """The 50 by 40 cm panel that exposed contacts at the band and sewn tip."""
    g = doc.new_garment('Pleat regression')
    g.particle_distance = particle_distance
    p = editing.add_rectangle(g, 'Panel', (0, 0), (.5, .4))
    p.placement = doc.Placement(location=(0, 0, 1))
    b = editing.add_rectangle(g, 'Band', (0, .4), (.5, .44))
    b.placement = doc.Placement(location=(0, .22, 1))
    b.state = 'frozen'
    g.seams.append(doc.Seam(g.new_id('seam'), [doc.Span(p.outline[2].id, 1, 0)],
                            [doc.Span(b.outline[0].id)]))
    a = .85 if flip else .15
    lid = lines.add_line(g, p.id, [(p.outline[2].id, a), (p.outline[0].id, 1 - a)])
    return g, p, lid
