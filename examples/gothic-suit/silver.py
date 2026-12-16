# SPDX-License-Identifier: Apache-2.0
"""Small castings, braid and leatherwork. Shop measurements in millimeters."""

import math

import bpy
import numpy as np


def material(name, color, metal, roughness):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1)
    shader = mat.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = mat.diffuse_color
    shader.inputs["Metallic"].default_value = metal
    shader.inputs["Roughness"].default_value = roughness
    return mat


def rotate(xy, angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.asarray(xy) @ ((c, s), (-s, c))


class Casting:
    def __init__(self, *, light=False):
        self.light = light
        self.vertices, self.faces, self.slots = [], [], []

    def rings(self, points, slot, closed=False):
        offset = len(self.vertices)
        m, n, _ = points.shape
        self.vertices.extend(points.reshape(-1, 3))
        ids = np.arange(m*n).reshape(m, n) + offset
        across = np.roll(ids, -1, axis=1)
        faces = np.stack((ids, across, np.roll(across, -1, axis=0),
                          np.roll(ids, -1, axis=0)), axis=2)
        self.faces.extend((faces if closed else faces[:-1]).reshape(-1, 4).tolist())
        if not closed:
            self.faces.extend((ids[0, ::-1].tolist(), ids[-1].tolist()))
        self.slots.extend([slot] * (len(self.faces) - len(self.slots)))

    def bead(self, x, y, z, rx, ry=None, rz=None, *, slot=0, sides=16):
        if self.light:
            sides = sides * 3 // 4
        az = np.arange(sides) * math.tau / sides
        el = np.linspace(-1.46, 1.46, 6 if self.light else 9)[:, None]
        ring = np.column_stack((rx*np.cos(az), (ry or rx)*np.sin(az), np.zeros_like(az)))
        points = np.cos(el[:, :, None]) * ring
        points[:, :, 2] = (rz or rx)*np.sin(el)
        self.rings(points + [x, y, z], slot)

    def wire(self, path, radius, slot=0, closed=False, sides=None):
        line = np.asarray(path, float)
        tangent = np.roll(line, -1, axis=0) - np.roll(line, 1, axis=0) if closed else np.gradient(line, axis=0)
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        across = np.cross(tangent, [0, 0, 1])
        across /= np.linalg.norm(across, axis=1, keepdims=True)
        up = np.cross(tangent, across)
        count = sides or (6 if self.light else 8)
        angle = np.arange(count)[:, None] * (math.tau / count)
        profile = across[:, None]*np.cos(angle) + up[:, None]*np.sin(angle)
        self.rings(line[:, None] + radius*profile, slot, closed)

    def loop(self, x, y, z, a, b, gauge, *, slot=0, angle=0, exponent=1, tilt=0, steps=36, sides=None):
        if self.light:
            steps = steps * 2 // 3
        t = np.arange(steps) * (math.tau / steps)
        arc = np.column_stack((np.cos(t), np.sin(t)))
        u, v = (np.sign(arc)*abs(arc)**exponent * (a, b)).T
        xy = rotate(np.column_stack((u, v*math.cos(tilt))), angle)
        self.wire(np.column_stack((xy, v*math.sin(tilt))) + [x, y, z], gauge, slot, True, sides)

    def rosette(self, x, y, z, r, count=8):
        self.bead(x, y, z, r, rz=r*.31, slot=1, sides=24)
        self.loop(x, y, z+.22*r, .89*r, .89*r, .08*r)
        for i in range(count):
            angle = i * math.tau / count
            u, v = rotate((r*.61, 0), angle)
            self.loop(x+u, y+v, z+.3*r, .29*r, .145*r, .06*r, angle=angle, steps=12)
        self.loop(x, y, z+.36*r, .33*r, .33*r, .07*r)
        self.bead(x, y, z+.39*r, .29*r, rz=.2*r, slot=3)

    def finish(self, name, materials):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata((np.array(self.vertices)*.001).tolist(), [], self.faces)
        for mat in materials:
            mesh.materials.append(mat)
        mesh.polygons.foreach_set("material_index", np.array(self.slots, np.int32))
        mesh.polygons.foreach_set("use_smooth", np.ones(len(self.faces), bool))
        mesh.update()
        return mesh


def brooch():
    b = Casting()
    for i in range(4):
        a = i*math.pi/2
        for side in (-1, 1):
            # Two bright leaves curl back into each arm of the cross.
            line = rotate([(5, 0), (14, 6*side), (21, 0), (16, -2*side),
                           (12, 0), (15, 2*side)], a)
            b.wire(np.column_stack((line, [4, 5, 6, 6, 7, 7])), .86)
            x, y = rotate((14, 6*side), a)
            b.bead(x, y, 5, 1.6)
        x, y = rotate((9, 9), a)
        b.bead(x, y, 3, 2.1, sides=8)
    b.loop(0, 0, 3, 14, 14, .95, slot=1)
    b.rosette(0, 0, 6, 10)
    b.loop(0, 0, 1.9, 18.5, 18.5, .74, slot=1)
    b.loop(0, -24, 6, 2.9, 7, .85)
    return b


def pendant():
    b = Casting()
    b.loop(0, 11, 5, 2.2, 4.8, .86)
    b.loop(0, 0, 5, 5.4, 10, 1)
    b.bead(0, 0, 5, 3.8, 8, 4, slot=3, sides=8)
    b.bead(0, -11, 5, 1.8)
    return b


def buckle():
    b = Casting()
    # A knurled oval frame, forked tongue and a chased boss at either end.
    for width, height, size, slot in ((35, 29, 3.5, 1), (38, 32, 1.3, 0), (32, 26, 1.1, 0)):
        b.loop(0, 0, 5, width, height, size, slot=slot, exponent=.8, steps=72)
    for i in range(40):
        a = math.tau*i/40
        x, y = (np.sign(t)*abs(t)**.8*r for t, r in ((math.cos(a), 35), (math.sin(a), 29)))
        b.bead(x, y, 8, 1.3, sides=8)
    for s in (-1, 1):
        b.rosette(s*34, 0, 8, 8)
        b.wire([(s*33, 5, 7), (s*25, 15, 6), (s*18, 15, 6), (s*22, 10, 6)], 1.)
        b.wire([(s*33, -5, 7), (s*25, -15, 6), (s*18, -15, 6), (s*22, -10, 6)], 1.)
    b.wire([(-34, 0, 8), (-21, 0, 10), (8, 0, 7), (17, 0, 3)], 1.95)
    b.bead(12, 0, 7, 6, 3, 2)
    # The tongue end rides above the overlapping band.
    for vertex in b.vertices:
        vertex[2] += max(0., -vertex[0] * .27 - vertex[1] * .08)
    return b


def frog():
    f = Casting(light=True)
    f.loop(0, 0, 2.6, 29, 3.9, 1.65, exponent=.58, slot=2)
    f.loop(0, 0, 3.8, 26, 2.9, .48, exponent=.61, slot=1)
    f.loop(27, 0, 2.8, 5.6, 5.6, 1.35, slot=1)
    f.loop(27, 0, 4, 4.6, 4.6, .55)
    f.bead(-24, 0, 4.6, 3.8, 11, 3, slot=1)
    for s in (-1, 1):
        f.bead(-24, s*9, 4.6, 2.3)
        f.loop(-17, 4*s, 5, 5, 1.65, .75, angle=.47*s)
    f.rosette(-24, 0, 6.3, 6.8, 6)
    return f


def epaulette(*, light=False):
    tab = Casting()
    outline = np.array([(-47, 0), (-35, -14), (41, -16), (43, -13), (43, 13), (41, 16), (-35, 14)])
    profile = [(0, 1), (4, .94)] if light else [(0, .94), (1, 1), (3, 1), (4, .94)]
    tab.rings(np.array([np.column_stack((outline*size, np.full(len(outline), z)))
                        for z, size in profile]), 2)
    tab.wire(np.column_stack((outline*.89, np.full(len(outline), 4))), .56, 1, True, sides=3 if light else 8)
    return tab


def make():
    metals = [material("Sterling", (.64, .62, .59), .92, .24),
              material("Oxidized silver", (.15, .14, .145), .85, .34),
              material("Waxed braid", (.008, .007, .01), .05, .48),
              material("Jet", (.012, .014, .02), .48, .15)]
    button = Casting()
    button.loop(0, 0, .32, 3.5, 3.5, .27, slot=1)
    stud = Casting()
    stud.bead(0, 0, 1.3, 4.6, rz=2.2, slot=1)
    stud.bead(0, 0, 2.3, 3.8, rz=2.5, sides=8)
    eye = Casting()
    eye.loop(0, 0, 1.8, 6.2, 6.2, 1.8, slot=1)
    eye.loop(0, 0, 2.8, 5.3, 5.3, .92)
    eye.bead(0, 0, 1, 4.6, rz=.8, slot=3)
    clasp = Casting()
    clasp.loop(0, 0, 4, 11.5, 8.4, 1.55, exponent=.45)
    clasp.wire([(-10, 0, 4), (2, 0, 6.6), (12, 0, 4)], 1.1)
    clasp.bead(-13, 0, 3.8, 5, 7, 3, slot=1)
    clasp.rosette(-14, 0, 5, 5.6, 6)
    chain = Casting()
    for i in (-1, 0, 1):
        chain.loop(7*i, 0, 3.2, 5.3, 3.15, .94, exponent=.83, tilt=.83 if i else -.83, steps=20)
    parts = {"Brooch": brooch(), "Drop": pendant(), "Cartouche": buckle(), "Frog": frog(), "Button": button,
             "Stud": stud, "Eyelet": eye, "Clasp": clasp, "Links": chain, "Epaulette": epaulette()}
    meshes = {name: item.finish(name, metals) for name, item in parts.items()}
    import light_silver
    light_silver.make(meshes)
    meshes["Epaulette"].designblender_light_mesh = epaulette(light=True).finish("Shoulder tab", metals)
    return meshes
