# SPDX-License-Identifier: Apache-2.0
"""Original loose samples, built with DesignBlender pattern and placement tools."""
import math
import numpy as np
from designblender.core import attachments, body_guides, curves, document, editing, fabrics, placement, sewing, starters, mirroring
from designblender.core.document import Guide, Placement, Span

TAU = math.tau
FABRICS = {'short-skirt': ('Chiffon', 'SILK'), 'midi-skirt': ('Denim', 'DENIM'),
           'hoodie': ('Jersey Knit', 'JERSEY'), 'scarf': ('Wool Suiting', 'COTTON'),
           'tie-top': ('Cotton Poplin', 'COTTON'), 'cape': ('Wool Suiting', 'COTTON')}


def panel(g, name, corners):
    p = editing.add_polygon(g, name, corners)
    # add_polygon centers the local frame; return that shift for placement.
    return p, np.asarray(p.layout.position)


def seam(g, p, edges, q, other, reverse=True):
    a = [Span(p.outline[i].id) for i in edges]
    b = [Span(q.outline[i].id, 1, 0) for i in reversed(other)] if reverse else [Span(q.outline[i].id) for i in other]
    return sewing.add_seam(g, a, b)


def free(p, origin, x, y):
    x, y = np.asarray(x), np.asarray(y)
    p.placement = Placement(location=tuple(origin), rotation=body_guides.matrix_to_quat(np.column_stack((x, y, np.cross(x, y)))))


def skirt(midi=False, waist=.80, waist_height=1.11, center=(0, .01), scale=1., placement_waist=None):
    """Four flared gores and four waistband panels on conical/cylindrical guides."""
    g = document.new_garment('Midi denim skirt' if midi else 'Short chiffon skirt')
    length, flare = ((.72, 2.2) if midi else (.40, 2.7))
    length *= scale
    band_h = .035 * scale
    r = waist / TAU
    placed_r = r if placement_waist is None else placement_waist / TAU
    slant = length - band_h
    sine = (flare - 1) * r / slant
    cosine = math.sqrt(1 - sine*sine)
    inner = r / sine
    angle = TAU * sine / 4
    origin = (*center, waist_height-band_h)
    cone = Guide(g.new_id('guide'), 'Skirt cone', origin, (1,0,0,0), placed_r*cosine/sine*.8, placed_r, placed_r*.2)
    band = Guide(g.new_id('guide'), 'Waistband', (*center, waist_height-band_h/2), (1,0,0,0), band_h, placed_r, placed_r)
    g.guides.extend((cone, band))
    gores, bands = [], []
    # Polygon arcs are fine enough that their chord error stays below 0.1 mm.
    n = 24
    theta = np.linspace(-angle/2, angle/2, n+1)
    for k in range(4):
        corners = np.vstack((np.column_stack((inner*np.sin(theta), -inner*np.cos(theta)+inner)),
                             np.column_stack(((inner+slant)*np.sin(theta[::-1]), -(inner+slant)*np.cos(theta[::-1])+inner))))
        p, shift = panel(g, f'Gore {k+1}', corners)
        # The shifted sector maps isometrically onto a cone with axis +Z.
        h = (shift[1] - inner) * cosine + inner*cosine
        p.placement = Placement(guide=cone.id, around=k*TAU/4, height=float(h), wrap=1.)
        if placement_waist is not None:
            top = placement.positions(g,p,[p.points[e.start] for e in p.outline[:n+1]])
            p.placement.location = (0,0,float(origin[2]-top[:,2].max()-.006*scale))
        gores.append(p)
        w = waist/4
        b, _ = panel(g, f'Waistband {k+1}', [(-w/2,-band_h/2),(w/2,-band_h/2),(w/2,band_h/2),(-w/2,band_h/2)])
        b.placement = Placement(guide=band.id, around=k*TAU/4)
        bands.append(b)
        seam(g, b, [0], p, list(range(n)), reverse=False)
    for k in range(4):
        seam(g, gores[k], [n], gores[(k+1)%4], [2*n+1])
        seam(g, bands[k], [1], bands[(k+1)%4], [3])
    hold = attachments.add_attachment(g, [b.outline[2].id for b in bands], 'waist')
    attachments.set_attachment(g, hold.id, width=band_h)
    return g


def tie_top(measurements=None):
    dims = dict(chest_girth=.96, hem_girth=.98, length=.57, shoulder_width=.37,
                neck_width=.20, armhole_depth=.22, ease=.10)
    if measurements:
        dims.update(measurements)
    g = starters.draft_sleeveless_top(**dims)
    g.name = 'Top with two free sashes'
    # The two short ends are sewn to separate portions of the front hem.
    front = g.pieces[0]
    edge = front.outline[0]
    width = curves.length(editing.edge_curve(front, edge))
    for k, fraction in enumerate((.22, .78)):
        w, length = .055, .48 if k == 0 else .57
        p, _ = panel(g, f'Free sash {k+1}', [(-w/2,-length/2),(w/2,-length/2),(w/2,length/2),(-w/2,length/2)])
        sewing.add_seam(g, [Span(edge.id, fraction-w/(2*width), fraction+w/(2*width))], [Span(p.outline[2].id,1,0)])
    return g


def hoodie(measurements=None):
    dims = dict(chest_girth=1., hem_girth=1., length=.65, shoulder_width=.40,
                neck_width=.22, armhole_depth=.23, sleeve_length=.48, cuff_girth=.34, ease=.12)
    if measurements:
        dims.update(measurements)
    g = starters.draft_tshirt(**dims)
    g.name = 'Deep hood jersey pullover'
    front, back = g.pieces[:2]
    # A rounded back and crown leave no square corner behind the head.
    neck = sum(curves.length(editing.edge_curve(p,p.outline[i])) for p in (front,back) for i in (4,5)) / 2
    s = dims['neck_width'] / .22
    width = neck
    for _ in range(8):
        curve = [(0,0),(.09*s,-.005*s),(width-.09*s,.01*s),(width,.04*s)]
        width *= neck / curves.length(curve)
    p, _ = panel(g, 'Hood 1', [(0,0),(width,.04*s),(width+.015*s,.30*s),(-.03*s,.40*s)])
    for i, a, b in ((0,(.09,-.005),(-.09,-.03)),
                    (1,(.04,.075),(0,-.10)),
                    (2,(0,.18),(.14,.03)),
                    (3,(.01,-.08),(-.04,.08))):
        editing.set_curved(g, p.outline[i].id, True)
        editing.set_handles(g, p.outline[i].id, np.array(a)*s, np.array(b)*s)
    other = mirroring.mirror_copy(g, [p.id])[0]
    other.name = 'Hood 2'
    hood = [p, other]
    seam(g, hood[0], [1,2], hood[1], [1,2], reverse=False)
    # Left half neckline follows one front and one back neck edge.
    sewing.add_seam(g, [Span(hood[0].outline[0].id)], [Span(front.outline[4].id,1,0),Span(back.outline[5].id,1,0)])
    sewing.add_seam(g, [Span(hood[1].outline[0].id)], [Span(front.outline[5].id),Span(back.outline[4].id)])
    return g


def scarf():
    g = document.new_garment('Long open wool scarf')
    radius, width, length = .13, .08, .72
    sweep = math.radians(330)
    back, _ = panel(g, 'Neck wrap', [(-radius*sweep/2,-width/2),
        (radius*sweep/2,-width/2),(radius*sweep/2,width/2),(-radius*sweep/2,width/2)])
    guide = Guide(g.new_id('guide'), 'Neck wrap', (0,0,.070), (1,0,0,0), width, radius, radius)
    g.guides.append(guide)
    back.placement = Placement(guide=guide.id,around=-math.pi/2)
    for k,edge_index in enumerate((3,1)):
        tail_length=length+width
        p, _ = panel(g, f'Free end {k+1}', [(-width/2,-tail_length/2),
            (width/2,-tail_length/2),(width/2,tail_length/2),(-width/2,tail_length/2)])
        edge=back.outline[edge_index]
        middle=(np.array(back.points[edge.start])+np.array(back.points[edge.end]))/2
        anchor=placement.positions(g,back,[middle])[0]
        sign=-1 if k==0 else 1
        # A short side join turns each long end down from the neck wrap.
        # The remaining length and all three other sides stay free.
        origin=anchor+np.array((sign*width/2,.025,-tail_length/2+width/2))
        free(p,origin,(1,0,0),(0,0,1))
        tail_span=(Span(p.outline[1].id,1,1-width/tail_length) if k==0
                   else Span(p.outline[3].id,width/tail_length,0))
        sewing.add_seam(g,[Span(back.outline[edge_index].id)],[tail_span])
    return g


def cape():
    g = document.new_garment('Open shoulder cape')
    radius, slant, sine = .105, .47, .75
    cosine=math.sqrt(1-sine*sine)
    inner=radius/sine
    sweep=math.radians(300)
    guide=Guide(g.new_id('guide'),'Cape cone',(0,0,.085),(1,0,0,0),
                radius*cosine/sine*.8,radius,radius*.2)
    g.guides.append(guide)
    n=24
    theta=np.linspace(-sweep*sine/6,sweep*sine/6,n+1)
    panels=[]
    for k in range(3):
        corners=np.vstack((np.column_stack((inner*np.sin(theta),-inner*np.cos(theta)+inner)),
                           np.column_stack(((inner+slant)*np.sin(theta[::-1]),-(inner+slant)*np.cos(theta[::-1])+inner))))
        p,shift=panel(g,f'Cape gore {k+1}',corners)
        p.placement=Placement(guide=guide.id,around=-math.pi/2+(k-1)*sweep/3,
                              height=float(shift[1]*cosine))
        panels.append(p)
    for k in range(2):
        seam(g,panels[k],[n],panels[k+1],[2*n+1])
    hold=attachments.add_attachment(g,[p.outline[i].id for p in panels for i in range(n)],'shoulders')
    attachments.set_attachment(g,hold.id,width=.035)
    return g


def finish(g, kind):
    fabrics.apply_preset(g,g.default_fabric,FABRICS[kind][0])
    # Lay pieces out in rows without changing their local pattern or placement.
    x=y=0.
    for i,p in enumerate(g.pieces):
        lo,hi=np.min(list(p.points.values()),axis=0),np.max(list(p.points.values()),axis=0)
        if i and i%4==0:
            x=0.; y-=.9
        p.layout=document.Layout((float(x-lo[0]),float(y-hi[1])))
        x+=hi[0]-lo[0]+.07
    document.validate(g)
    return g
