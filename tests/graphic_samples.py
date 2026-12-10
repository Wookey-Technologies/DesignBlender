# SPDX-License-Identifier: Apache-2.0
"""Asymmetric transparent artwork shared by Blender and UI tests."""

import math

import bpy
import numpy as np

from designblender.blender import graphic_look, store
from designblender.core import document, editing, graphics, lines, mirroring, shaping


def arrow_image(name='Graphic arrow'):
    pixels = np.zeros((128, 128, 4), np.float32)
    # Four unequal regions and a black arrow pointing up. Pixel rows start below.
    pixels[:64, :64] = (1, 0, 0, 1)
    pixels[:64, 64:] = (0, 1, 0, 0.5)
    pixels[64:, :64] = (0, 0, 1, 1)
    pixels[64:, 64:] = (1, 1, 0, 0)
    pixels[30:90, 58:70] = (0.01, 0.01, 0.01, 1)
    for row in range(90, 116):
        half = 116 - row
        pixels[row, 64 - half:64 + half] = (0.01, 0.01, 0.01, 1)
    image = bpy.data.images.new(name, width=128, height=128, alpha=True)
    image.colorspace_settings.name = 'Non-Color'
    image.pixels.foreach_set(pixels.ravel())
    image.pack()
    return image


def fixture(context, cut=False):
    g = document.new_garment('Placed graphics')
    g.fabrics[0].color = (0.2, 0.3, 0.4)
    g.particle_distance = 0.025
    p = editing.add_rectangle(g, 'Front', (-0.2, -0.18), (0.2, 0.18))
    m = mirroring.mirror_copy(g, [p.id])[0]
    mirroring.unpair(g, [p.id])
    p.layout.position, m.layout.position = (-0.24, 0), (0.24, 0)
    p.grain, m.grain = 0.8, -0.8
    root = store.create(context, g)
    context.scene.designblender.garment = root
    image = arrow_image()
    key = graphic_look.link_image(root, g, image)
    for piece in (p, m):
        a = graphics.add_graphic(g, piece.id, key, 'Turned arrow')
        a.position, a.rotation, a.width, a.height = (0.075, 0), math.radians(30), 0.3, 0.24
        piece.placement = document.Placement(location=(*piece.layout.position, 0))
    # A cutout through the opaque blue part of the artwork.
    hole = lines.add_rectangle(g, m.id, editing.to_table(m, (-0.06, -0.06)), editing.to_table(m, (-0.01, -0.02)))
    next(line for line in m.lines if line.id == hole).hole = True
    missing = graphics.add_graphic(g, m.id, 'image-999', 'Missing image')
    missing.position, missing.width, missing.height = (-0.13, 0.105), 0.07, 0.06
    if cut:
        line = lines.add_line(g, p.id, [(p.outline[0].id, 0.5), (p.outline[2].id, 0.5)])
        shaping.cut(g, line, sew=True)
    store.save(root, g)
    return root, g, image
