# SPDX-License-Identifier: Apache-2.0
"""Measure sewing feedback in a real window; pass --output results.json.

Run Blender with --factory-startup --python tests/measure_seams.py --
--output PATH. Measures CPU submission, including new GPU batches, separately
from the solver. No native steps or full-window redraws enter these timings.
"""

import argparse
import json
from pathlib import Path
import sys
import time
import traceback

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tests')]
import designblender
from designblender.blender import seam_view, shape_object, store
from designblender.core.meshing import GarmentMesh, SeamChain
from samples import two_panels

args = argparse.ArgumentParser()
args.add_argument('--output', type=Path, required=True)
options = args.parse_args(sys.argv[sys.argv.index('--') + 1:])


def timing(function, samples=200):
    for _ in range(10):
        function()
    costs = []
    for _ in range(samples):
        began = time.perf_counter_ns()
        function()
        costs.append((time.perf_counter_ns() - began) / 1e6)
    return dict(samples=samples, median_ms=float(np.median(costs)),
                p95_ms=float(np.percentile(costs, 95)), max_ms=max(costs))


def measure():
    g = two_panels()
    root = store.create(bpy.context, g)
    bpy.context.scene.designblender.garment = root
    grid = np.indices((100, 100)).reshape(2, -1).T * .005
    corners = np.arange(10000).reshape(100, 100)
    a, b, c, d = (corners[:-1, :-1].ravel(), corners[1:, :-1].ravel(),
                  corners[1:, 1:].ravel(), corners[:-1, 1:].ravel())
    triangles = np.vstack((np.column_stack((a, b, c)), np.column_stack((a, c, d))))
    mesh = GarmentMesh([p.id for p in g.pieces], np.tile(grid, (2, 1)), np.repeat([0, 1], 10000),
                       np.vstack((triangles, triangles + 10000)), np.repeat([0, 1], len(triangles)), [], {})
    positions = np.column_stack((mesh.rest[:, 0], mesh.vertex_piece * .032, mesh.rest[:, 1]))
    obj = shape_object.show(root, mesh, positions)
    for other in bpy.context.scene.objects:
        other.hide_set(other not in {root, obj})
    results = dict(vertices=len(positions), triangles=len(mesh.triangles), cases=[])
    for name, sides in (
            ('two boundary seams', (corners[0], corners[-1])),
            ('every vertex sewn', (np.arange(5000), np.arange(5000, 10000)))):
        mesh.chains = [SeamChain(s.id, side, side + 10000) for s, side in zip(g.seams, sides)]
        seam_view.begin(root, obj, g, mesh, positions)
        display = seam_view._display
        step = 0
        def update():
            nonlocal step
            step += 15
            display.update(obj, positions, step, 0, False)
        def update_draw():
            update()
            seam_view.draw()
        class Panel:
            def column(self, **kwargs):
                return self

            def label(self, **kwargs):
                pass
        def feedback():
            update()
            seam_view.panel(Panel(), bpy.context)
            seam_view.draw()
        # Warm up the shaders outside the measurements.
        seam_view.draw()
        result = dict(name=name, pairs=len(display.measure.pairs),
                      calculation=timing(update), cached_draw=timing(seam_view.draw),
                      update_and_draw=timing(update_draw),
                      update_panel_and_draw=timing(feedback))
        display.freeze(root, obj)
        result['stopped_draw'] = timing(seam_view.draw)
        results['cases'].append(result)
    options.output.write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2), flush=True)


def run():
    try:
        window = bpy.context.window_manager.windows[0]
        area = max(window.screen.areas, key=lambda a: a.width * a.height)
        area.type = 'VIEW_3D'
        region = next(r for r in area.regions if r.type == 'WINDOW')
        with bpy.context.temp_override(window=window, area=area, region=region):
            measure()
    except Exception:
        traceback.print_exc()
    finally:
        designblender.unregister()
        bpy.ops.wm.quit_blender()


designblender.register()
bpy.app.timers.register(run, first_interval=1)
