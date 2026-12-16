# SPDX-License-Identifier: Apache-2.0
"""Blender: export a ten-piece 4096px sample and record bake time and peak memory."""

import json
from pathlib import Path
import resource
import sys
import time

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tests')]

import designblender
from designblender.blender import fabric_look, graphic_look, sansar_export, shape_object, store
from designblender.blender.delaunay import cdt
from designblender.core import graphics, meshing
from designblender.core.document import Fabric, new_garment
from designblender.export import sansar_v3_check, texture_bake
from samples import add_rectangle


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    designblender.register()
    garment = new_garment('Ten printed pieces')
    garment.particle_distance = 0.06
    garment.fabrics.extend([Fabric(garment.new_id('fabric'), 'Blue', color=(0.12, 0.3, 0.65)),
                            Fabric(garment.new_id('fabric'), 'Gold', color=(0.7, 0.4, 0.1))])
    for i in range(10):
        piece = add_rectangle(garment, f'Piece {i + 1}', 0.4 + i * 0.015, 0.5 + i * 0.012)
        piece.grain = 0.17 * i
        piece.fabric = garment.fabrics[i % 3].id
    mesh = meshing.build(garment, cdt)
    root = store.create(bpy.context, garment)
    positions = np.column_stack((mesh.rest, np.zeros(len(mesh.rest))))
    positions[:, 0] += mesh.vertex_piece * 0.7
    shape_object.show(root, mesh, positions)
    image = bpy.data.images.new('Woven print', width=512, height=512, alpha=True)
    image.colorspace_settings.name = 'sRGB'
    y, x = np.indices((512, 512))
    pixels = np.ones((512, 512, 4), np.float32)
    pixels[..., :3] = np.where((((x // 16) + (y // 16)) % 2)[..., None], (0.95, 0.8, 0.7), (0.3, 0.42, 0.6))
    image.pixels.foreach_set(pixels.ravel())
    for fabric in garment.fabrics:
        mat = fabric_look.material(root, fabric.id)
        fabric_look.set_image(mat, image)
        fabric_look.set_width(mat, 0.12)
    art = bpy.data.images.new('Translucent graphic', width=32, height=32, alpha=True, float_buffer=True)
    art.colorspace_settings.name = 'Linear Rec.709'
    pixels = np.ones((32, 32, 4), np.float32)
    pixels[..., :3] = (0.8, 0.12, 0.25)
    pixels[..., 3] = np.linspace(0, 0.8, 32)[None, :]
    art.pixels.foreach_set(pixels.ravel())
    key = graphic_look.link_image(root, garment, art)
    for piece in garment.pieces:
        for center, angle in [((0.2, 0.3), 0.4), ((0.28, 0.27), -0.3)]:
            graphic = graphics.add_graphic(garment, piece.id, key)
            graphic.position, graphic.rotation = center, angle
            graphic.width, graphic.height = 0.25, 0.24
    store.save(root, garment)
    folder = ROOT / 'build'
    folder.mkdir(exist_ok=True)
    metrics = {}
    original = texture_bake.bake_maps

    def measured(*args):
        start = time.perf_counter()
        atlas = original(*args)
        metrics['bake_seconds'] = time.perf_counter() - start
        (folder / 'sansar_texture.png').write_bytes(texture_bake.png(atlas['color']))
        return atlas

    texture_bake.bake_maps = measured
    try:
        start = time.perf_counter()
        warnings = sansar_export.export(bpy.context, root, str(folder / 'sansar_texture.glb'),
                                        texture_size=4096, report=lambda text: metrics.update(detail=text))
        metrics['export_seconds_including_preview'] = time.perf_counter() - start
    finally:
        texture_bake.bake_maps = original
    metrics['peak_memory_mib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2 if sys.platform == 'darwin' else 1024)
    metrics['pieces'] = 10
    metrics['triangles'] = len(mesh.triangles)
    metrics['warnings'] = warnings
    sansar_v3_check.check((folder / 'sansar_texture.glb').read_bytes())
    (folder / 'sansar_texture_measurement.json').write_text(json.dumps(metrics, indent=2) + '\n')
    print(json.dumps(metrics, indent=2))
    assert metrics['bake_seconds'] < 20, metrics
    assert metrics['peak_memory_mib'] < 1024, metrics
    designblender.unregister()


if __name__ == '__main__':
    main()
