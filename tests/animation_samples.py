# SPDX-License-Identifier: Apache-2.0
"""A small cached garment with every surface treatment."""
import bpy
import numpy as np
from mathutils import Matrix

from designblender.blender import animation_cache, graphic_look, hardware_mesh, shape_object, store
from designblender.core import buttons, document as d, editing, graphics, hardware, sewing, stitches, trims


def garment():
    g = d.new_garment('Animated details')
    g.particle_distance = .04
    a = editing.add_rectangle(g, 'Front', (-.2, -.3), (0, .3))
    b = editing.add_rectangle(g, 'Back', (.02, -.3), (.22, .3))
    for i, p in enumerate(g.pieces):
        p.placement = d.Placement(location=(i*.25, 0, 1))
    seam = sewing.add_seam(g, [d.Span(a.outline[1].id)], [d.Span(b.outline[3].id, 1, 0)])
    seam.zipper = d.Zipper()
    stitches.add_stitch(g, [a.outline[0].id])
    trims.add_trim(g, [a.outline[3].id], kind='piping')
    buttons.add(g, a.id, (0, .1))
    root = store.create(bpy.context, g)
    mesh = bpy.data.meshes.new('Buckle')
    mesh.from_pydata([(-.02, -.01, 0), (.02, -.01, 0), (.02, .01, 0), (-.02, .01, 0)], [], [(0, 1, 2, 3)])
    key = hardware_mesh.link_mesh(root, g, mesh)
    hardware.add(g, a.id, key, (0, -.1), 'Buckle', lift=.002)
    image = bpy.data.images.new('Emblem', width=2, height=2)
    image.pixels[:] = [1, .2, .05, 1]*4
    key = graphic_look.link_image(root, g, image)
    graphics.add_graphic(g, a.id, key)
    store.save(root, g)
    bpy.context.scene.designblender.garment = root
    obj = shape_object.sync(root, store.load(root))
    return root, obj


def transform(frame):
    matrix = np.array(Matrix.Rotation((frame-1)*.25, 4, 'Y'))
    matrix[:3, 3] = ((frame-1)*.08, 0, (frame-1)*.03)
    return matrix


def playback(root, obj):
    shape = shape_object.read(obj)
    cache = animation_cache.writer(len(shape.positions))
    for frame in range(1, 4):
        matrix = transform(frame)
        cache.append(shape.positions @ matrix[:3, :3].T + matrix[:3, 3])
    animation_cache.attach(root, obj, cache, 1, [])
    cache.close()
    bpy.context.scene.frame_set(1)


def points(obj, depsgraph=None):
    source = obj.evaluated_get(depsgraph) if depsgraph is not None else obj
    matrix = np.array(source.matrix_world)
    local = np.array([v.co[:] for v in source.data.vertices])
    return local @ matrix[:3, :3].T + matrix[:3, 3]
