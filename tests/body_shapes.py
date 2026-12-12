# SPDX-License-Identifier: Apache-2.0
"""Bodies built in code for the tests of drawing on a body, with lines on them."""
import math

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector


def _join(parts, name, voxel):
    """One skin around ellipsoids (center, radii, rotation) and cones (a, b, radius a, radius b)."""
    bm = bmesh.new()
    for part in parts:
        if len(part) == 3:
            center, radii, turn = part
            matrix = Matrix.Translation(center) @ turn.to_4x4() @ Matrix.Diagonal((*radii, 1))
            bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=1, matrix=matrix)
        else:
            a, b, first, second = Vector(part[0]), Vector(part[1]), part[2], part[3]
            turn = (b - a).to_track_quat("Z", "Y").to_matrix().to_4x4()
            matrix = Matrix.Translation((a + b) / 2) @ turn
            bmesh.ops.create_cone(bm, cap_ends=True, segments=32, radius1=first, radius2=second,
                                  depth=(b - a).length, matrix=matrix)
            for end, radius in ((a, first), (b, second)):
                bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=radius, matrix=Matrix.Translation(end))
    data = bpy.data.meshes.new(name)
    bm.to_mesh(data)
    bm.free()
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    for other in bpy.context.selected_objects:
        other.select_set(False)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    data.remesh_voxel_size = voxel
    bpy.ops.object.voxel_remesh()
    smooth = obj.modifiers.new("Smooth", "SMOOTH")
    smooth.iterations = 8
    bpy.ops.object.modifier_apply(modifier=smooth.name)
    return obj


STRAIGHT = Matrix.Identity(3)


def both(function):
    return [part for side in (-1, 1) for part in function(side)]


def human(voxel=.016):
    parts = [((0, 0, 1.28), (.17, .115, .2), STRAIGHT), ((0, 0, 1.05), (.145, .1, .2), STRAIGHT),
             ((0, 0, .92), (.17, .12, .13), STRAIGHT), ((0, 0, 1.62), (.085, .1, .12), STRAIGHT),
             ((0, .0, 1.4), (0, 0, 1.56), .055, .05)]
    parts += both(lambda s: [((s * .17, 0, 1.4), (s * .42, 0, 1.2), .055, .042),
                             ((s * .42, 0, 1.2), (s * .62, -.03, 1.0), .04, .03),
                             ((s * .66, -.035, .96), (.035, .025, .06), STRAIGHT),
                             ((s * .09, 0, .88), (s * .1, 0, .48), .088, .058),
                             ((s * .1, 0, .48), (s * .1, .01, .09), .056, .038),
                             ((s * .1, -.05, .04), (.045, .12, .04), STRAIGHT)])
    return _join(parts, "Human", voxel)


def four_legged(voxel=.016):
    parts = [((0, 0, .75), (.2, .5, .21), STRAIGHT), ((0, -.42, .85), (0, -.68, 1.18), .13, .085),
             ((0, -.78, 1.22), (.08, .17, .085), STRAIGHT), ((0, .46, .82), (0, .85, .6), .05, .025)]
    parts += both(lambda s: [((s * .11, -.33, .65), (s * .12, -.34, .08), .075, .045),
                             ((s * .11, .33, .65), (s * .12, .36, .08), .085, .045)])
    return _join(parts, "Four-legged", voxel)


def winged(voxel=.016):
    parts = [((0, 0, .8), (.17, .22, .34), STRAIGHT), ((0, -.06, 1.1), (0, -.12, 1.3), .08, .06),
             ((0, -.18, 1.36), (.08, .14, .08), STRAIGHT), ((0, .1, .6), (0, .6, .25), .11, .04),
             ((0, .6, .25), (0, 1.0, .2), .04, .015)]
    parts += both(lambda s: [((s * .12, .1, .95), (s * .5, .22, 1.2), .05, .035),
                             ((s * .5, .22, 1.2), (s * .85, .25, 1.0), .035, .02),
                             ((s * .5, .23, 1.02), (.32, .025, .16), Matrix.Rotation(s * -.2, 3, "Y")),
                             ((s * .1, 0, .55), (s * .12, 0, .06), .075, .045),
                             ((s * .12, -.06, .04), (.05, .1, .035), STRAIGHT)])
    return _join(parts, "Winged", voxel)


def low_poly(faces=200):
    """A creature of about `faces` triangles."""
    obj = four_legged(.03)
    obj.name = obj.data.name = "Low poly"
    reduce = obj.modifiers.new("Reduce", "DECIMATE")
    # Symmetry-preserving collapse can leave pinched triangles on the plane.
    reduce.use_symmetry = False
    reduce.use_collapse_triangulate = True
    reduce.ratio = faces / sum(len(p.vertices) - 2 for p in obj.data.polygons)
    bpy.ops.object.modifier_apply(modifier=reduce.name)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.triangulate(bm, faces=list(bm.faces))
    while len(bm.faces) < faces:
        bmesh.ops.poke(bm, faces=[max(bm.faces, key=lambda face: face.calc_area())])
    bm.to_mesh(obj.data)
    bm.free()
    return obj


class Pen:
    """Draws lines through the surface places nearest to given positions."""

    def __init__(self, obj, mirror=True):
        from designblender.blender import body_lines as store
        from designblender.core import body_lines
        self.store, self.lines = store, body_lines
        self.obj = store.create(bpy.context, obj)
        self.obj[store.MIRROR] = mirror
        self.surface = store.surface(bpy.context, obj)
        self.plane = store.plane(self.obj) if mirror else None
        self.drawing = body_lines.Drawing()

    def point(self, position, corner=False):
        """Reuse a point, join a line, or add a point. x = 0 is on the mirror plane."""
        if isinstance(position, str):
            return position
        at = self.surface.nearest(position)
        middle = self.plane is not None and abs(self.plane.height(position)) < 2e-3
        return self.lines.add_point(self.drawing, self.surface, at, self.plane, middle, corner)

    def line(self, *positions, closed=False, corners=()):
        names = [self.point(p, k in corners) for k, p in enumerate(positions)]
        name = self.drawing.new_id()
        self.drawing.lines[name] = self.lines.Line(names, closed, self.plane is not None)
        return name

    def join(self, line, position):
        """A new point on a line, at the place nearest to a position."""
        runs = self.lines.traces(self.drawing, self.surface, self.plane)[line]
        (_, segment, at), run = min(((self.lines.nearest_on(r.trace, np.array(position)), r) for r in runs),
                                    key=lambda item: item[0][0])
        return self.lines.insert(self.drawing, self.surface, line, run, segment, at, self.plane)

    def ring(self, center, axis, radius, count=6):
        """A closed line around a limb."""
        axis = Vector(axis).normalized()
        u = axis.orthogonal().normalized()
        v = axis.cross(u)
        return self.line(*(np.array(Vector(center) + radius * (math.cos(a) * u + math.sin(a) * v))
                           for a in np.arange(count) * math.tau / count), closed=True)

    def choose(self, position, mirror=True):
        at = self.surface.nearest(position)
        self.drawing.picks.append(self.lines.Pick(self.lines.place(self.surface, at), mirror and self.plane is not None))

    def save(self):
        self.store.save(self.obj, self.drawing)
        return self.obj


def human_top(obj):
    """A pullover: neckline, hem, armholes, side and shoulder lines, and sleeves."""
    pen = Pen(obj)
    neck = pen.line((0, -.1, 1.42), (.07, 0, 1.47), (0, .1, 1.45))
    hem = pen.line((0, -.13, .95), (.17, 0, .95), (0, .13, .95))
    arm = pen.ring((.17, 0, 1.39), (1, 0, -.75), .07)
    cuff = pen.ring((.33, 0, 1.28), (1, 0, -.8), .05)
    pen.line(pen.join(neck, (.07, 0, 1.47)), pen.join(arm, (.2, 0, 1.47)))
    pen.line(pen.join(arm, (.14, 0, 1.3)), (.15, 0, 1.12), pen.join(hem, (.17, 0, .95)))
    pen.line(pen.join(arm, (.14, 0, 1.3)), pen.join(cuff, (.3, 0, 1.24)))
    pen.line(pen.drawing.lines[neck].points[0], (0, -.12, 1.2), pen.drawing.lines[hem].points[0])
    pen.line(pen.drawing.lines[neck].points[-1], (0, .12, 1.2), pen.drawing.lines[hem].points[-1])
    pen.line(pen.join(arm, (.22, 0, 1.45)), pen.join(cuff, (.36, 0, 1.33)))
    for place in ((.08, -.12, 1.2), (.08, .12, 1.2), (.25, -.05, 1.4), (.25, .05, 1.4)):
        pen.choose(place)
    return pen.save()


def saddle(obj):
    """A blanket over a four-legged back, in two halves."""
    pen = Pen(obj)
    front = pen.line((0, -.28, .96), (.16, -.24, .85), (.2, -.2, .7))
    back = pen.line((0, .28, .96), (.16, .24, .85), (.2, .2, .7))
    pen.line(pen.drawing.lines[front].points[-1], (.2, 0, .68), pen.drawing.lines[back].points[-1])
    pen.line(pen.drawing.lines[front].points[0], (0, 0, .97), pen.drawing.lines[back].points[0])
    pen.choose((.12, 0, .93))
    return pen.save()


def trunk_and_tail(obj):
    """A body tube and a tail sleeve without any side lines."""
    pen = Pen(obj)
    pen.line((0, -.24, 1.0), (.14, -.05, 1.02), (0, .16, 1.04))
    pen.line((0, -.2, .66), (.18, 0, .66), (0, .2, .72))
    pen.choose((0, -.2, .82))
    pen.line((0, .28, .6), (.1, .25, .5), (0, .24, .38))
    pen.line((0, .52, .4), (.05, .48, .32), (0, .46, .24))
    pen.choose((0, .4, .5))
    return pen.save()


def winged_bands(obj, *, complete=True):
    """A belly band and a tail sleeve, or just their front and top patches."""
    pen = Pen(obj)
    upper = pen.line((0, -.22, .86), (.17, 0, .86), (0, .22, .86))
    lower = pen.line((0, -.2, .69), (.15, 0, .69), (0, .2, .69))
    pen.line(pen.join(upper, (.17, 0, .86)), pen.join(lower, (.15, 0, .69)))
    # Picks on the mirror plane need a separate click for the opposite panel.
    pen.choose((0, -.22, .77))
    if complete:
        pen.choose((0, .22, .77))
    first = pen.ring((0, .58, .27), (0, 1, -.25), .045)
    last = pen.ring((0, .82, .22), (0, 1, -.15), .025)
    pen.line(pen.join(first, (.045, .58, .27)), pen.join(last, (.025, .82, .22)))
    pen.choose((0, .7, .25))
    if complete:
        pen.choose((0, .7, .20))
    return pen.save()


def human_wrap(obj):
    """A fitted bodice below the armholes and matching forearm sleeves."""
    pen = Pen(obj)
    upper = pen.line((0, -.12, 1.30), (.16, 0, 1.30), (0, .12, 1.30))
    lower = pen.line((0, -.12, .98), (.16, 0, .98), (0, .12, .98))
    pen.line(pen.join(upper, (.16, 0, 1.30)), pen.join(lower, (.16, 0, .98)))
    pen.choose((0, -.12, 1.16))
    first = pen.ring((.46, -.005, 1.16), (1, 0, -1), .044)
    last = pen.ring((.56, -.02, 1.06), (1, 0, -1), .034)
    pen.line(pen.join(first, (.46, -.05, 1.16)), pen.join(last, (.56, -.055, 1.06)))
    pen.choose((.51, -.045, 1.11))
    return pen.save()
