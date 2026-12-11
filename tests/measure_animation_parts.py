# SPDX-License-Identifier: Apache-2.0
"""Blender -b -t 1 --python tests/measure_animation_parts.py."""
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tests')]

import designblender
from designblender.blender import body, fit_map, shape_object, store, surface_parts
from designblender.core import drape, meshing
from animation_samples import garment, playback


def grid(g):
    rest, faces, owners, edges = [], [], [], {}
    for i, piece in enumerate(g.pieces):
        bounds = np.array(list(piece.points.values()))
        x = np.linspace(bounds[:, 0].min(), bounds[:, 0].max(), 50)
        y = np.linspace(bounds[:, 1].min(), bounds[:, 1].max(), 100)
        rest.append(np.array(np.meshgrid(x, y)).reshape(2, -1).T)
        indices = np.arange(5000).reshape(100, 50)+i*5000
        a, b, c, d = (indices[:-1, :-1].ravel(), indices[:-1, 1:].ravel(),
                       indices[1:, 1:].ravel(), indices[1:, :-1].ravel())
        faces.extend((np.column_stack((a, b, c)), np.column_stack((a, c, d))))
        for edge, vertices in zip(piece.outline, (indices[0], indices[:, -1], indices[-1, ::-1], indices[::-1, 0])):
            edges[edge.id] = vertices
        owners.append(np.full(5000, i))
    rest, faces, owners = np.concatenate(rest), np.concatenate(faces), np.concatenate(owners)
    mesh = meshing.GarmentMesh([p.id for p in g.pieces], rest, owners, faces,
                              owners[faces[:, 0]], [], edges, drape.pattern(g))
    positions = np.column_stack((rest[:, 0]+owners*.25, rest[:, 1], np.ones(10000)))
    return mesh, positions


def main():
    results = {}
    for selected in range(6):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        root, obj = garment()
        g = store.load(root)
        kinds = surface_parts.kinds()
        for i, kind in enumerate(kinds):
            if i == selected or selected == 5:
                continue
            if i == 0:
                g.stitches.clear()
            elif i == 1:
                for seam in g.seams:
                    seam.zipper = None
            elif i == 2:
                for piece in g.pieces:
                    piece.buttons.clear()
            elif i == 3:
                g.trims.clear()
            else:
                for piece in g.pieces:
                    piece.hardware.clear()
        store.save(root, g)
        mesh, positions = grid(g)
        obj = shape_object.show(root, mesh, positions)
        playback(root, obj)
        kind = kinds[min(selected, 4)]
        name = 'All parts' if selected == 5 else kind.NAME
        result = dict(cloth_points=len(obj.data.vertices))
        for live in (False, True) if getattr(kind, 'LIVE', False) else (False,):
            timings = []
            with patch.object(surface_parts, 'playing', return_value=live):
                for step in range(16):
                    started = time.perf_counter()
                    bpy.context.scene.frame_set(2+step % 2)
                    if step:
                        timings.append((time.perf_counter()-started)*1000)
            result['play_ms' if live else 'all_ms'] = dict(median=float(np.median(timings)), maximum=max(timings))
        measured = kinds if selected == 5 else [kind]
        objects = [obj for k in measured for obj in
                   (k.instances(root) if hasattr(k, 'instances') else [k.find(root)])]
        result['part_vertices'] = sum(len(obj.data.vertices) for obj in objects)
        results[name] = result
        print(name, json.dumps(result), flush=True)
        if selected == 5:
            bpy.ops.mesh.primitive_plane_add(size=4, location=(0, 0, .8))
            target = bpy.context.object
            bpy.context.scene.designblender.body = target
            settings = bpy.context.scene.designblender_fit_map
            settings.mode = 'STRETCH'
            timings = []
            for step in range(16):
                bpy.context.scene.frame_set(2+step % 2)
                started = time.perf_counter()
                display = fit_map.current(bpy.context)
                display.prepare(settings)
                if step:
                    timings.append((time.perf_counter()-started)*1000)
            distance = fit_map.Distance([body.read(bpy.context, target)])
            distances = [distance.run(display.positions)[2]*1000 for _ in range(5)]
            results['Fit Map'] = dict(snapshot_stretch_ms=float(np.median(timings)),
                                      distance_worker_ms=float(np.median(distances)))
            print('Fit Map', json.dumps(results['Fit Map']), flush=True)
        designblender.unregister()
    (ROOT/'build').mkdir(exist_ok=True)
    (ROOT/'build'/'animation-parts.json').write_text(json.dumps(results, indent=2)+'\n')


if __name__ == '__main__':
    main()
