# SPDX-License-Identifier: Apache-2.0
"""Light castings with the chasing from the full meshes on a shared texture."""

import math

import bpy
import numpy as np

from silver import Casting
from designblender.blender import game_asset, game_bake, sansar_details
from designblender.export import texture_bake

# Centers in millimeters on one square, with space for smaller mip levels.
CENTERS = {"Cartouche": (45, 37), "Brooch": (116, 36), "Frog": (35, 91),
           "Clasp": (98, 90), "Drop": (132, 95), "Links": (25, 121)}
SPAN, SIZE = 144, 1024


def relief(meshes, link):
    # Paint one flat link. The three copies will tilt in alternate directions.
    pixels = np.zeros((SIZE, SIZE, 9), np.uint8)
    pixels[:, :, 4:7] = (128, 128, 255)
    scale = SIZE / SPAN
    for name, center in CENTERS.items():
        mesh = link if name == "Links" else meshes[name]
        points, faces, colors, _ = sansar_details._source(mesh)
        points = points * 1000 + (*center, 0)
        x, y = np.floor(points.min(0)[:2] * scale).astype(int)
        right, top = np.ceil(points.max(0)[:2] * scale).astype(int)
        tile = pixels[y:top, x:right]
        texture_bake._project([(points[faces], colors)], np.eye(2) * scale, -np.array((x, y)),
                              np.ones(tile.shape[:2], bool), tile, True)
    alpha = pixels[:, :, 3].copy()
    texture_bake._fill_gaps(pixels, alpha > 127)
    # Soften the facets across each wire while keeping a sharp cutout.
    normal = pixels[:, :, 4:7].astype(np.float32) / 127.5 - 1
    for axis in (0, 1):
        normal = 2*normal + np.roll(normal, 1, axis) + np.roll(normal, -1, axis)
    normal /= np.maximum(np.linalg.norm(normal, axis=2, keepdims=True), 1e-6)
    maps = dict(color=texture_bake.to_linear(pixels[:, :, :3] / 255), alpha=alpha / 255,
                normal=.5 + .5*normal, roughness=pixels[:, :, 7] / 255, metallic=pixels[:, :, 8] / 255)
    mat = game_asset._material("Chased silver", maps, SIZE)
    tree = mat.node_tree
    socket = game_bake.principled(tree).inputs["Alpha"]
    clip = tree.nodes.new("ShaderNodeMath")
    clip.operation = 'GREATER_THAN'
    clip.inputs[1].default_value = .5
    tree.links.new(socket.links[0].from_socket, clip.inputs[0])
    tree.links.new(clip.outputs[0], socket)
    return mat


def plate(cast, stations):
    """Raise a ridge down the middle. Stations give x, half-width and height."""
    start = len(cast.vertices)
    cast.vertices.extend([x, y * width, z if y else z + 1] for x, width, z in stations for y in (-1, 0, 1))
    for i in range(start, len(cast.vertices)-3):
        if (i-start) % 3 != 2:
            cast.faces.append([i, i+3, i+4, i+1])
            cast.slots.append(4)


def frog():
    cast = Casting()
    # The two cords have depth even when seen edge on.
    for side in (-1, 1):
        cast.wire([(x, side*3.8, 2.6) for x in (-24, 0, 24)], 1.45, 2, sides=3)
    plate(cast, [(-32, 12, 5), (-24, 12, 7), (-16, 12, 4), (0, 7, 3.8),
                 (16, 7, 3.8), (27, 8, 3.8), (34, 8, 3.8)])
    return cast


def buckle():
    cast = Casting()
    cast.loop(0, 0, 4.5, 35, 29, 3.3, slot=1, exponent=.8, steps=24, sides=4)
    plate(cast, [(x, 34, 9 if abs(x) == 34 else 7.5) for x in (-43, -34, -26, -15, 0, 15, 26, 34, 43)])
    for v in cast.vertices:
        v[2] += max(0., -v[0] * .27 - v[1] * .08)
    return cast


def links():
    cast = Casting()
    face = [(-6.5, -4.5), (6.5, -4.5), (6.5, 4.5), (-6.5, 4.5)]
    for i in (-1, 0, 1):
        tilt = .83 if i else -.83
        start = len(cast.vertices)
        cast.vertices.extend((7*i + x, y*math.cos(tilt), 3.2 + y*math.sin(tilt)) for x, y in face)
        cast.faces.append(list(range(start, start+4)))
        cast.slots.append(4)
    return cast, face*3


def make(meshes):
    metals = list(meshes["Stud"].materials)
    link = Casting()
    link.loop(0, 0, 0, 5.3, 3.15, .94, exponent=.83)
    mesh = link.finish("Flat link", metals)
    try:
        mat = relief(meshes, mesh)
    finally:
        bpy.data.meshes.remove(mesh)
    chain, flat = links()
    parts = {"Frog": frog(), "Cartouche": buckle(), "Links": chain}
    for name, stations in {
        "Brooch": [(-23, 23, 4), (-10, 23, 6), (0, 34, 8), (10, 23, 6), (23, 23, 4)],
        "Clasp": [(-21, 11, 5), (-13, 11, 6), (-6, 11, 4), (4, 11, 4), (14, 11, 4)],
        "Drop": [(-7, 17, 5), (0, 17, 7), (7, 17, 5)],
    }.items():
        parts[name] = Casting()
        plate(parts[name], stations)
    for name, cast in parts.items():
        mesh = cast.finish(name + " relief", [*metals, mat])
        xy = flat if name == "Links" else np.asarray(cast.vertices)[:, :2]
        uv = (np.asarray(xy) + CENTERS[name]) / SPAN
        loops = [loop.vertex_index for loop in mesh.loops]
        mesh.uv_layers.new().uv.foreach_set("vector", uv[loops].astype(np.float32).ravel())
        mesh.update()
        meshes[name].designblender_light_mesh = mesh

    # Turn the stud, eyelet and button shank from their cross sections.
    for name, sides, profile, slots in (
            ("Stud", 10, [(4.3, 0), (4.5, 1.8), (3.1, 4.4)], [1, 0, 1, 0]),
            ("Eyelet", 12, [(8, 0), (7.6, 3), (5.6, 4), (4.6, 1)], [1, 0, 0, 1, 3]),
            ("Button", 8, [(3.8, .2), (3.2, .6)], [1])):
        angle = np.arange(sides) * (math.tau / sides)
        unit = np.column_stack((np.cos(angle), np.sin(angle)))
        cast = Casting()
        cast.rings(np.array([np.column_stack((unit*r, np.full(sides, z))) for r, z in profile]), 0)
        cast.slots = np.repeat(slots[:len(profile)-1], sides).tolist()
        if name == "Button":
            cast.faces = cast.faces[:-2]
        else:
            cast.slots.extend(slots[-2:])
        meshes[name].designblender_light_mesh = cast.finish(name + " turned", metals)
