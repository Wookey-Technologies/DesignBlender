# SPDX-License-Identifier: Apache-2.0
"""Avatars nobody tested: odd bodies, odd poses and odd meshes, all made in code.

`build(name)` links one into the current scene and returns an Avatar. Its
`garments` say what a person would dress it in and where they would click.
Base shapes use round limbs in meters, Z up and facing -Y. Variants turn,
pose and transform them.
Points in `parts` are world points near the skin, after the object's transform.
"""
from dataclasses import dataclass, field
import math

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector


@dataclass
class Avatar:
    object: bpy.types.Object
    parts: dict  # name -> (point to click, point to drag to)
    garments: list  # (starter kind, part or None for the Add button)
    fitted: bool = False  # a standing person, so Add should place clothes by itself


@dataclass
class Shape:
    """Round limbs: (start, end, start radius, end radius). Balls are (center, radii)."""

    limbs: list = field(default_factory=list)
    balls: list = field(default_factory=list)
    parts: dict = field(default_factory=dict)

    def limb(self, *points, radii):
        for a, b, r, s in zip(points, points[1:], radii, radii[1:]):
            self.limbs.append((Vector(a), Vector(b), r, s))

    def ball(self, center, radii):
        self.balls.append((Vector(center), Vector((radii,) * 3 if isinstance(radii, float) else radii)))


# --- Shapes -------------------------------------------------------------------


def person(leg=.80, trunk=.60, wide=.16, deep=.10, neck=.10, neck_r=.05, head=.11, arm=.56,
           arm_angle=35., arm_r=.04, leg_r=.07, stance=.09, belly=0., lean=0., left=1., left_leg=1.,
           right_arm_angle=None):
    """A standing person. `arm_angle` is degrees away from hanging; `left` scales the left arm."""
    s = Shape()
    hip, top = leg, leg + trunk
    forward = lambda z: -math.tan(math.radians(lean)) * max(0, z - hip) ** 1.5
    s.limb(*[(0, forward(z), z) for z in (hip + .02, hip + trunk * .35, hip + trunk * .75, top - .05)],
           radii=(deep, deep * .95, deep * 1.1, deep * .8))
    for x in (-1, 1):
        s.limb(*[(x * (wide - deep) * k, forward(z), z) for z, k in
                 ((hip + .02, 1), (hip + trunk * .35, .85), (hip + trunk * .8, 1.1), (top - .06, 1.))],
               radii=(deep, deep * .9, deep, deep * .6))
    if belly:
        s.ball((0, -.35 * belly, hip + trunk * .35), (belly, belly, belly))
    collar = Vector((0, forward(top), top - .04))
    tip = collar + Vector((0, forward(top) * .3, neck + .04))
    s.limb(collar, tip, radii=(neck_r * 1.15, neck_r))
    s.ball(tip + Vector((0, forward(top) * .2, head * .8)), (head * .85, head * .95, head * 1.1))
    for x in (-1, 1):
        reach = arm * (left if x > 0 else 1.)
        angle = math.radians(right_arm_angle if x < 0 and right_arm_angle is not None else arm_angle)
        start = Vector((x * (wide - .01), forward(top - .08), top - arm_r - .04))
        along = Vector((x * math.sin(angle), 0, -math.cos(angle)))
        s.limb(start, start + along * reach * .5, start + along * reach, radii=(arm_r * 1.15, arm_r, arm_r * .8))
        s.ball(start + along * (reach + arm_r * .6), arm_r)
        name = "left" if x > 0 else "right"
        out = Vector((x * math.cos(angle), 0, math.sin(angle)))
        s.parts[name + " arm"] = (start + along * reach * .35 + out * arm_r, start + along * reach * .85 + out * arm_r)
        foot = leg_r * .62 if left_leg == 1 or x < 0 else leg_r * .62 + hip * (1 - left_leg)
        s.limb((x * stance, 0, hip), (x * stance, 0, hip * .5 + foot * .5), (x * stance, 0, foot),
               radii=(leg_r * 1.15, leg_r * .85, leg_r * .6))
        s.limb((x * stance, 0, foot), (x * stance, -leg_r * 2, foot * .8 if left_leg == 1 else foot), radii=(leg_r * .6, leg_r * .45))
        s.parts[name + " leg"] = ((x * (stance + leg_r), 0, hip * .62), (x * (stance + leg_r), 0, hip * .25))
    s.parts["waist"] = ((0, -deep * 1.05 - (belly * 1.3 if belly else 0), hip + trunk * .40), (0, -deep * 1.05, hip - .12))
    z = hip + trunk * .62
    s.parts["chest"] = ((0, forward(z) - deep * 1.1, z),) * 2
    s.parts["neck"] = (collar + Vector((0, -neck_r, .05)), tip + Vector((0, -neck_r, 0)))
    return s


def four_legs(body=.42, height=.62, r=.16, long_neck=.42, tail=.4):
    s = Shape()
    s.limb((-body, 0, height), (0, 0, height - .02), (body, 0, height), radii=(r * .95, r, r * 1.05))
    for x in (-body, body):
        for y in (-r * .62, r * .62):
            s.limb((x, y, height - .05), (x - .02, y, height * .45), (x, y, .05), radii=(r * .5, r * .34, r * .3))
    base, top = Vector((body + .03, 0, height + .05)), Vector((body + .03 + long_neck * .55, 0, height + long_neck))
    s.limb(base, top, radii=(r * .75, r * .45))
    s.ball(top + Vector((.07, 0, .03)), (.15, .085, .09))
    s.limb((-body - .05, 0, height + .05), (-body - tail * .7, 0, height - .05), (-body - tail, 0, height - .3), radii=(.05, .04, .03))
    along = (top - base).normalized()
    up = Vector((-along.z, 0, along.x))
    mid = base.lerp(top, .72)
    s.parts = {"neck": (mid + up * r * .55, base.lerp(top, .3) + up * r * .7),
               "trunk": ((0, 0, height + r - .02), (-body * .55, 0, height + r - .02)),
               "left leg": ((body, -r * .95, height * .5), (body, -r * .95, height * .25)),
               "tail": ((-body - tail * .35, 0, height + .06), (-body - tail * .65, 0, height))}
    return s


def snake():
    """Lies in an S on the ground with its front third raised."""
    s = Shape()
    path = [(.9 - 1.5 * t, .25 * math.sin(t * 6.3), .07) for t in np.linspace(0, 1, 12)]
    front = [(.9, .0, .07), (1.02, 0, .16), (1.05, 0, .34), (1.05, 0, .62)]
    points = path[::-1] + front[1:]
    s.limb(*points, radii=np.interp(np.arange(len(points)), [0, 6, len(points) - 1], [.02, .07, .06]).tolist())
    s.ball((1.07, 0, .66), (.10, .075, .06))
    s.parts = {"neck": ((1.11, 0, .52), (1.11, 0, .28)),
               "trunk": (Vector(path[5]) + Vector((0, 0, .07)), Vector(path[7]) + Vector((0, 0, .07)))}
    return s


def blob():
    s = Shape()
    s.ball((0, 0, .42), (.48, .42, .42))
    s.ball((.14, -.05, .80), (.27, .25, .22))
    s.parts = {"waist": ((.14, -.31, .80), (.14, -.4, .45))}
    return s


def spider():
    s = Shape()
    s.ball((0, 0, .42), (.26, .22, .13))
    s.ball((-.42, 0, .50), (.28, .24, .21))
    for side in (-1, 1):
        for k, x in enumerate((-.15, -.04, .08, .18)):
            out = Vector((.9 * (k - 1.5) / 1.5, side, 0)).normalized()
            hip = Vector((x, side * .16, .42))
            s.limb(hip, hip + out * .34 + Vector((0, 0, .22)), Vector((*(hip + out * .68).xy, .02)), radii=(.035, .03, .018))
    s.parts = {"trunk": ((-.42, 0, .71), (-.28, 0, .68)), "left leg": ((.46, -.45, .52), (.55, -.6, .3))}
    return s


def seated():
    s = person(arm_angle=70)
    s.limbs = [l for l in s.limbs if not (abs(l[0].x) > .05 and max(l[0].z, l[1].z) <= .81 and abs(l[0].x) < .1 and l[2] < .09)]
    for x in (-.09, .09):
        s.limb((x, 0, .80), (x * 1.3, -.45, .80), (x * 1.3, -.47, .38), (x * 1.3, -.60, .36), radii=(.085, .065, .042, .032))
    for name, x in (("right leg", -1), ("left leg", 1)):
        s.parts[name] = ((x * .117, -.25, .885), (x * .117, -.42, .87))
    s.parts["waist"] = ((0, -.1, .80 + .30), (0, -.1, .80 + .12))
    return s


def mermaid():
    """A person to the waist, then one tail lying curved behind."""
    s = person()
    s.limbs = [l for l in s.limbs if max(l[0].z, l[1].z) > .815 and not (l[1].z < .6 and abs(l[0].x) < .1)]
    s.limb((0, 0, .9), (0, 0, .5), (0, .08, .16), (0, .4, .07), (0, .8, .06), radii=(.14, .13, .10, .06, .03))
    s.ball((0, .9, .05), (.2, .12, .03))
    s.parts = {k: v for k, v in s.parts.items() if "leg" not in k}
    return s


def extra_arms():
    s = person(trunk=.75)
    for x in (-1, 1):
        a, d = Vector((x * .14, 0, 1.2)), Vector((x * .9, 0, -.43))
        s.limb(a, a + d * .26, a + d * .52, radii=(.045, .04, .032))
    return s


# --- Skin ---------------------------------------------------------------------


def _round_limb(bm, a, b, ra, rb, segments=20):
    ball = lambda center, r: bmesh.ops.create_uvsphere(
        bm, u_segments=segments, v_segments=segments // 2, radius=r, matrix=Matrix.Translation(center))
    ball(a, ra)
    ball(b, rb)
    along = b - a
    turn = along.to_track_quat('Z', 'Y').to_matrix().to_4x4()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=segments, radius1=ra, radius2=rb, depth=along.length,
                          matrix=Matrix.Translation(a.lerp(b, .5)) @ turn)


def _pieces(shape):
    bm = bmesh.new()
    for limb in shape.limbs:
        _round_limb(bm, *limb)
    for center, radii in shape.balls:
        bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=14, radius=1,
                                  matrix=Matrix.Translation(center) @ Matrix.Diagonal((*radii, 1)))
    return bm


def _link(mesh, name):
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _evaluated(obj, *modifiers):
    """Replace the mesh by its modified copy."""
    for kind, values in modifiers:
        modifier = obj.modifiers.new(kind, kind)
        for key, value in values.items():
            setattr(modifier, key, value)
    result = bpy.data.meshes.new_from_object(obj.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    old, obj.data = obj.data, result
    obj.modifiers.clear()
    bpy.data.meshes.remove(old)
    return obj


def skin(shape, name="Avatar", voxel=.018):
    bm = _pieces(shape)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    return _evaluated(_link(mesh, name), ("REMESH", dict(mode="VOXEL", voxel_size=voxel)),
                      ("SMOOTH", dict(factor=.6, iterations=4)))


def narrow_waist(shape):
    form = skin(shape)
    for v in form.data.vertices:
        if abs(v.co.x) < .18 and .85 < v.co.z < 1.18:
            v.co.xy *= .75
    form.data.update()
    return form


def _edit(obj, change):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    change(bm)
    bm.to_mesh(obj.data)
    bm.free()


def _hole(bm, center, radius):
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if (v.co - Vector(center)).length < radius], context="VERTS")


# --- The set ------------------------------------------------------------------

TOP, BOTTOM = ("tshirt", None), ("skirt", "waist")
PERSON = [TOP, BOTTOM, ("tube", "left arm"), ("trousers", None)]
_SHAPES = {
    "person": (lambda: person(), PERSON, True),
    "short and wide": (lambda: person(leg=.34, trunk=.50, wide=.34, deep=.24, neck=.05, neck_r=.09, head=.15,
                                      arm=.36, arm_r=.065, leg_r=.10, stance=.17, arm_angle=50), PERSON, False),
    "tall and thin": (lambda: person(leg=1.3, trunk=.70, wide=.11, deep=.065, neck=.22, neck_r=.03, head=.09,
                                     arm=.95, arm_r=.025, leg_r=.045, stance=.06, arm_angle=25), PERSON, False),
    "huge head": (lambda: person(leg=.40, trunk=.42, wide=.15, deep=.10, neck=.04, head=.36, arm=.30,
                                 stance=.08, arm_angle=60), PERSON, False),
    "no neck": (lambda: person(neck=-.06, neck_r=.10, head=.13, wide=.20, deep=.12), [TOP, BOTTOM, ("cape", None)], False),
    "big belly": (lambda: person(belly=.24, wide=.18), [TOP, BOTTOM], True),
    "hunched": (lambda: person(lean=48), [TOP, BOTTOM], False),
    "seated": (seated, [TOP, BOTTOM, ("tube", "left leg")], False),
    "arms down": (lambda: person(arm_angle=8, wide=.17), [TOP, BOTTOM], True),
    "T pose": (lambda: person(arm_angle=90), PERSON, True),
    "uneven": (lambda: person(left=.45, left_leg=.75), [TOP, BOTTOM, ("tube", "left arm")], False),
    "six limbs": (extra_arms, [TOP, BOTTOM], False),
    "mermaid": (mermaid, [TOP, BOTTOM], False),
    "four legs": (four_legs, [("tube", "neck"), ("tube", "trunk"), ("tube", "tail")], False),
    "snake": (snake, [("tube", "neck"), ("scarf", "neck"), ("tube", "trunk")], False),
    "blob": (blob, [("skirt", "waist"), ("poncho", "waist"), ("sleeveless_top", "waist")], False),
    "spider": (spider, [("tube", "trunk"), ("tube", "left leg")], False),
}


def _tail(s=None):
    s = person()
    s.limb((0, .06, .86), (0, .25, .78), (0, .45, .50), (0, .62, .35), radii=(.055, .045, .035, .02))
    s.parts["tail"] = ((0, .40, .62), (0, .52, .46))
    return skin(s), s


def _wings():
    """Thin single-sided wings that cut into the back."""
    s = person()
    obj = skin(s)
    def change(bm):
        for x in (-1, 1):
            points = [(x * .02, .06, 1.28), (x * .5, .25, 1.7), (x * .85, .3, 1.4), (x * .45, .25, 1.0), (x * .02, .06, 1.16)]
            bm.faces.new([bm.verts.new(p) for p in points])
    _edit(obj, change)
    return obj, s


def _scaled(size):
    def make():
        s = person()
        obj = skin(s, voxel=.02)
        obj.data.transform(Matrix.Scale(size / 1.72, 4))
        s.parts = {k: tuple(Vector(p) * size / 1.72 for p in v) for k, v in s.parts.items()}
        return obj, s
    return make


def _transformed(matrix, shape=person, parent=None):
    def make():
        s = shape()
        obj = skin(s)
        if parent is not None:
            empty = bpy.data.objects.new("Parent", None)
            bpy.context.scene.collection.objects.link(empty)
            empty.matrix_world = parent
            obj.parent = empty
            obj.matrix_local = matrix
        else:
            obj.matrix_world = matrix
        full = matrix if parent is None else parent @ matrix
        s.parts = {k: tuple(full @ Vector(p) for p in v) for k, v in s.parts.items()}
        return obj, s
    return make


def _unapplied():
    """Modeled at a tenth of the size on another axis; the object transform stands it up."""
    obj, s = _transformed(Matrix())()
    turn = Matrix.Rotation(math.radians(90), 4, 'X') @ Matrix.Diagonal((.1, .05, .2, 1))
    obj.data.transform(turn)
    obj.matrix_world = turn.inverted()
    return obj, s


def _separate():
    s = person()
    bm = _pieces(s)
    mesh = bpy.data.meshes.new("Pieces")
    bm.to_mesh(mesh)
    bm.free()
    return _link(mesh, "Pieces"), s


def _holes():
    s = person()
    obj = skin(s)
    _edit(obj, lambda bm: [_hole(bm, p, r) for p, r in (((0, 0, 1.62), .16), ((0, .10, 1.1), .05), ((-.48, 0, .86), .06),
                                                        ((.48, 0, .86), .06))])
    return obj, s


def _flipped():
    obj, s = _transformed(Matrix())()
    def change(bm):
        for f in bm.faces:
            if f.calc_center_median().x > -.05:
                f.normal_flip()
    _edit(obj, change)
    return obj, s


def _crowded():
    """Fins and an inner wall share edges with the skin, and some points repeat."""
    obj, s = _transformed(Matrix())()
    def change(bm):
        bm.faces.ensure_lookup_table()
        for f in list(bm.faces)[::97]:
            edge = f.edges[0]
            bm.faces.new([*edge.verts, bm.verts.new(f.calc_center_median() + f.normal * .012)])
        bmesh.ops.split_edges(bm, edges=[e for e in bm.edges if abs(e.calc_length()) and e.is_manifold][::41])
    _edit(obj, change)
    return obj, s


def _dense():
    s = person()
    obj = skin(s, voxel=.009)
    _evaluated(obj, ("SUBSURF", dict(levels=1, subdivision_type="SIMPLE")))
    _edit(obj, lambda bm: bmesh.ops.triangulate(bm, faces=list(bm.faces)))
    return obj, s


def _coarse():
    s = person()
    obj = skin(s)
    return _evaluated(obj, ("DECIMATE", dict(ratio=.012))), s


def _rigged():
    """A rig bends the raised arm and the waist."""
    s = person(arm_angle=90)
    obj = skin(s)
    rig = bpy.data.objects.new("Rig", bpy.data.armatures.new("Rig"))
    bpy.context.scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode='EDIT')
    bones = {}
    for name, head, tail, parent in (("Root", (0, 0, 0), (0, 0, .95), None), ("Chest", (0, 0, .95), (0, 0, 1.6), "Root"),
                                     ("Left", (.17, 0, 1.32), (.8, 0, 1.32), "Chest"), ("Right", (-.17, 0, 1.32), (-.8, 0, 1.32), "Chest")):
        bone = rig.data.edit_bones.new(name)
        bone.head, bone.tail = head, tail
        bone.parent = bones.get(parent)
        bones[name] = bone
    bpy.ops.object.mode_set(mode='OBJECT')
    groups = {name: obj.vertex_groups.new(name=name) for name in ("Root", "Chest", "Left", "Right")}
    ease = lambda t: max(0., min(1., t)) ** 2 * (3 - 2 * max(0., min(1., t)))
    for v in obj.data.vertices:
        x, _, z = v.co
        left, right = ease((x - .12) / .12) * (z > 1.1), ease((-x - .12) / .12) * (z > 1.1)
        chest = ease((z - .85) / .25) * (1 - left - right)
        for name, w in zip(groups, (1 - chest - left - right, chest, left, right)):
            if w > 0:
                groups[name].add([v.index], w, 'REPLACE')
    obj.modifiers.new("Armature", 'ARMATURE').object = rig
    obj.parent = rig
    rig.matrix_world = Matrix.Translation((.4, -.3, .1)) @ Matrix.Rotation(math.radians(130), 4, 'Z')
    for name, axis, angle in (("Chest", 'X', -14), ("Left", 'Z', 40), ("Right", 'Z', -35)):
        bone = rig.pose.bones[name]
        bone.rotation_mode = 'XYZ'
        setattr(bone.rotation_euler, axis.lower(), math.radians(angle))
    bpy.context.view_layer.update()
    s.parts = {k: tuple(rig.matrix_world @ Vector(p) for p in v) for k, v in s.parts.items() if k in ("chest", "waist", "right leg", "left leg")}
    return obj, s


def _modified():
    """Half a body: a mirror and a subdivision modifier make the rest."""
    s = person()
    obj = skin(s, voxel=.03)
    def change(bm):
        bmesh.ops.bisect_plane(bm, geom=[*bm.verts, *bm.edges, *bm.faces], plane_co=(0, 0, 0), plane_no=(1, 0, 0), clear_inner=True)
    _edit(obj, change)
    mirror = obj.modifiers.new("Mirror", 'MIRROR')
    mirror.use_clip = True
    obj.modifiers.new("Subdivision", 'SUBSURF').levels = 1
    return obj, s


def _keyed():
    """Shape keys make it heavier and taller than its base mesh."""
    s = person()
    obj = skin(s)
    obj.shape_key_add(name="Basis")
    heavy, tall = obj.shape_key_add(name="Heavy"), obj.shape_key_add(name="Tall")
    for i, v in enumerate(obj.data.vertices):
        x, y, z = v.co
        k = math.exp(-((z - 1.02) / .2) ** 2) * (abs(x) < .2)
        heavy.data[i].co = (x * (1 + .5 * k), y * (1 + .9 * k), z)
        tall.data[i].co = (x, y, z * 1.15)
    heavy.value, tall.value = .8, 1.
    s.parts["waist"] = ((0, -.20, 1.04 * 1.15), (0, -.12, .68 * 1.15))
    return obj, s


def _lying():
    return _transformed(Matrix.Translation((0, 0, .3)) @ Matrix.Rotation(math.radians(-90), 4, 'X'))()


_MESHES = {
    "tail": (_tail, [TOP, BOTTOM, ("tube", "tail")], False),
    "wings": (_wings, [TOP, BOTTOM], False),
    "3 cm tall": (_scaled(.03), PERSON, True),
    "10 m tall": (_scaled(10.), PERSON, True),
    "transform not applied": (_unapplied, PERSON, True),
    "faces +X": (_transformed(Matrix.Rotation(math.radians(90), 4, 'Z')), PERSON, False),
    "far away at 37 degrees": (_transformed(Matrix.Translation((24, -18, 3)) @ Matrix.Rotation(math.radians(37), 4, 'Z')), PERSON, False),
    "lying down": (_lying, [("tube", "left arm"), ("tube", "waist")], False),
    "parented": (_transformed(Matrix.Scale(.5, 4), parent=Matrix.Translation((1, 2, .5)) @ Matrix.Scale(1.6, 4)), PERSON, True),
    "separate pieces": (_separate, PERSON, True),
    "open holes": (_holes, PERSON, False),
    "flipped normals": (_flipped, PERSON, True),
    "crowded edges": (_crowded, PERSON, False),
    "200k faces": (_dense, PERSON, True),
    "very coarse": (_coarse, PERSON, False),
    "posed rig": (_rigged, [TOP, BOTTOM], False),
    "mirror and subdivision": (_modified, PERSON, True),
    "shape keys": (_keyed, PERSON, False),
}
NAMES = (*_SHAPES, *_MESHES)


def build(name):
    """Make one avatar in the current scene and choose it as the Body."""
    if name in _SHAPES:
        shape, garments, fitted = _SHAPES[name]
        shape = shape()
        obj = skin(shape)
    else:
        make, garments, fitted = _MESHES[name]
        obj, shape = make()
    obj.name = name
    for face in obj.data.polygons:
        face.use_smooth = True
    bpy.context.view_layer.update()
    bpy.context.scene.designblender.body = obj
    parts = {k: tuple(np.array(p, float) for p in v) for k, v in shape.parts.items()}
    return Avatar(obj, parts, garments, fitted)
