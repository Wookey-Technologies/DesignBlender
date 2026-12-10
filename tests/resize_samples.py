# SPDX-License-Identifier: Apache-2.0
"""A pattern with the different kinds of lengths resized together."""
import math

from designblender.core import document as doc, editing, graphics, lines, mirroring, symmetry

FACTORS = (0.01, 0.3, 0.97, 1.03, 5, 100)


def garment():
    g = doc.new_garment("Resize")
    a = editing.add_rectangle(g, "Curved", (-.1, -.125), (.1, .125))
    a.outline[1].start_handle = (.025, .06)
    a.outline[1].end_handle = (.025, -.06)
    hole = lines.add_rectangle(g, a.id, (-.06, -.06), (-.02, -.02))
    lines.set_hole(g, [hole], True)
    lines.add_line(g, a.id, [(.03, -.08), (.07, .09)])
    lines.add_notch(g, a.outline[0].id, .37)
    a.layout.position = (.35, -.2)
    a.layout.rotation = .4
    a.particle_distance = .012
    a.placement = doc.Placement(location=(.3, -.4, 1.7), rotation=(math.cos(.3), math.sin(.3), 0, 0))
    graphic = graphics.add_graphic(g, a.id, 'image-1')
    graphics.set_graphic(g, graphic.id, position=(.03, .04), rotation=.6, width=.06, height=.03)
    b = mirroring.mirror_copy(g, [a.id])[0]
    b.placement = doc.Placement(location=(-.3, -.4, 1.7))
    g.seams.append(doc.Seam(g.new_id('seam'), [doc.Span(a.outline[1].id, .1, .9)],
                            [doc.Span(b.outline[1].id, .17, .8)]))
    g.attachments.append(doc.Attachment(g.new_id('attachment'), 'other',
                                       [doc.Span(a.outline[2].id, .15, .85)], width=.025, stiffness=1500))
    c = editing.add_ellipse(g, "Symmetric", (.5, -.1), (.7, .1))
    symmetry.make_symmetric(g, c.id)
    lines.add_notch(g, c.outline[0].id, .3)
    guide = doc.Guide(g.new_id('guide'), 'Form', (3, 2, -1), (1, 0, 0, 0), .8, .3, .2)
    g.guides.append(guide)
    c.placement = doc.Placement(guide=guide.id, around=.7, height=.35, tilt=.2, wrap=.4,
                                location=(.01, -.02, .03), rotation=(math.cos(.1), 0, 0, math.sin(.1)))
    doc.validate(g)
    return g
