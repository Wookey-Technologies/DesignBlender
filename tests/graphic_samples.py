# SPDX-License-Identifier: Apache-2.0
"""Asymmetric transparent artwork shared by Blender and UI tests."""

import math
from pathlib import Path
import struct
import zlib

import bpy
import numpy as np
from mathutils import Vector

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


def emission(material):
    tree = material.node_tree
    shader = tree.nodes.new('ShaderNodeEmission')
    tree.links.new(tree.nodes[graphic_look.GROUP].outputs[0], shader.inputs['Color'])
    tree.links.new(shader.outputs[0], next(n for n in tree.nodes if n.type == 'OUTPUT_MATERIAL').inputs['Surface'])


def camera(scene, scale=1.0):
    obj = bpy.data.objects.new('Color camera', bpy.data.cameras.new('Color camera'))
    scene.collection.objects.link(obj)
    scene.camera = obj
    obj.data.type, obj.data.ortho_scale = 'ORTHO', scale
    obj.location = (0, 0, 2)
    return obj


def aim(camera, position, target=(0, 0, 0)):
    camera.location = position
    camera.rotation_euler = (Vector(target) - camera.location).to_track_quat('-Z', 'Y').to_euler()


def render(scene, folder, engine='CYCLES', width=128, height=128, samples=1):
    scene.render.engine = engine
    scene.cycles.samples, scene.cycles.use_denoising = samples, False
    scene.cycles.pixel_filter_type, scene.cycles.filter_width = 'BOX', 0.01
    if engine == 'BLENDER_EEVEE':
        scene.eevee.taa_render_samples = 8
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = 'OPEN_EXR'
    scene.render.filepath = str(Path(folder, 'colors.exr'))
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(scene.render.filepath, check_existing=False)
    pixels = np.array(image.pixels[:]).reshape(height, width, 4)
    bpy.data.images.remove(image)
    return pixels


def soft_image(folder, format, mode, colorspace='Non-Color'):
    """A colored soft disc with partly transparent pixels and a transparent border."""
    y, x = np.mgrid[:32, :32] / 31
    alpha = np.clip((0.46 - np.hypot(x - 0.5, y - 0.5)) / 0.24, 0, 1)
    pixels = np.empty((32, 32, 4), np.float32)
    pixels[:, :, :3] = (0.8, 0.2, 0.06)
    pixels[:, :, 3] = alpha
    if mode == 'PREMUL':
        pixels[:, :, :3] *= alpha[:, :, None]
    path = Path(folder, f'{format}_{mode}.' + ('png' if format == 'PNG' else 'exr'))
    if format == 'PNG':
        # Write the intended association exactly; Blender's PNG saver converts alpha.
        def chunk(kind, data):
            return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))
        rows = (np.clip(pixels[::-1], 0, 1) * 65535).astype('>u2')
        raw = b''.join(b'\0' + row.tobytes() for row in rows)
        path.write_bytes(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', 32, 32, 16, 6, 0, 0, 0))
                         + chunk(b'IDAT', zlib.compress(raw)) + chunk(b'IEND', b''))
    else:
        image = bpy.data.images.new('Soft disc', width=32, height=32, alpha=True, float_buffer=True)
        image.colorspace_settings.name, image.alpha_mode = 'Non-Color', 'PREMUL'
        image.pixels.foreach_set(pixels.ravel())
        image.filepath_raw, image.file_format = str(path), format
        image.save()
        bpy.data.images.remove(image)
    loaded = bpy.data.images.load(str(path), check_existing=False)
    # Exercise both interpretations of each file type, as a user's image can do.
    loaded.alpha_mode = mode
    loaded.colorspace_settings.name = colorspace
    loaded.reload()
    return loaded
