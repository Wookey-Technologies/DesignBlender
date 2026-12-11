# SPDX-License-Identifier: Apache-2.0
"""Small surfaces for pattern cutting and flattening tests."""
import math
from pathlib import Path

import numpy as np


def organic(name):
    with np.load(Path(__file__).parent / "data" / "surface_panels.npz") as data:
        return tuple(data[name + "_" + key].copy() for key in ("v", "t", "normals"))


def lowpoly(name="creature"):
    # Original Blender primitives, remeshed and decimated for coarse-body tests.
    with np.load(Path(__file__).parent / "data" / "surface_lowpoly.npz") as data:
        return tuple(data[name + "_" + key].copy() for key in ("v", "t", "allf", "normals"))


def animal(name="coat"):
    # Original joined primitives, including saved selections with marked seams.
    with np.load(Path(__file__).parent / "data" / "surface_animals.npz") as data:
        return tuple(data[name + "_" + key].copy() for key in ("v", "t", "allf", "normals", "seams"))


def tube(segments=32, rings=8, taper=0.0, bend=0.0, slit=False):
    columns = segments + int(slit)
    vertices, faces = [], []
    for j in range(rings + 1):
        z = j / rings
        for i in range(columns):
            t = i * math.tau / segments
            r = .2 * (1 - taper * z)
            if bend:
                q = z * bend
                vertices.append(((.6 + r * math.cos(t)) * math.cos(q),
                                 r * math.sin(t), (.6 + r * math.cos(t)) * math.sin(q)))
            else:
                vertices.append((r * math.cos(t), r * math.sin(t), z))
    for j in range(rings):
        for i in range(segments):
            a, b = j * columns + i, j * columns + (i + 1) % columns
            c, d = a + columns, b + columns
            faces.extend([(a, b, d), (a, d, c)])
    return np.array(vertices), np.array(faces, int)


def grid(size=8, hole=False):
    vertices = np.array([(i / size, j / size, 0.) for j in range(size + 1) for i in range(size + 1)])
    faces = []
    for j in range(size):
        for i in range(size):
            if hole and size // 3 <= i < 2 * size // 3 and size // 3 <= j < 2 * size // 3:
                continue
            a = j * (size + 1) + i
            faces.extend([(a, a + 1, a + size + 2), (a, a + size + 2, a + size + 1)])
    return vertices, np.array(faces, int)
