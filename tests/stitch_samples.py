# SPDX-License-Identifier: Apache-2.0
"""A small tank pattern shared by stitch rendering and geometry tests."""
from designblender.core import document, editing, stitches


def tank():
    g = document.new_garment('Topstitched tank')
    g.particle_distance = .035
    p = editing.add_polygon(g, 'Tank front', [(-.22, -.3), (.22, -.3), (.22, .02),
        (.12, .18), (.13, .3), (.07, .3), (0, .21), (-.07, .3),
        (-.13, .3), (-.12, .18), (-.22, .02)])
    for index, handles in {2: ((-.075, .015), (-.005, -.06)),
                           3: ((-.005, .04), (-.02, -.025)),
                           5: ((-.005, -.055), (.03, 0)),
                           6: ((-.03, 0), (.005, -.055)),
                           8: ((.02, -.025), (.005, .04)),
                           9: ((.005, -.06), (.075, .015))}.items():
        editing.set_curved(g, p.outline[index].id, True)
        editing.set_handles(g, p.outline[index].id, *handles)
    g.fabrics[0].color = (.025, .12, .20)
    for label, indices in [('Hem', (0,)), ('Neck', (5, 6)), ('Right armhole', (2, 3)), ('Left armhole', (8, 9))]:
        stitches.add_stitch(g, [p.outline[i].id for i in indices], label, rows=2)
    p.placement = document.Placement()
    return g
