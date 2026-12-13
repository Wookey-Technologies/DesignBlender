# SPDX-License-Identifier: Apache-2.0
"""Live skirt Fit and unchanged-step comparison. Run with background Blender."""
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tests')]

from designblender import solver
from designblender.blender.delaunay import cdt
from designblender.core import checks, editing, meshing
from designblender.solver import sansar_clothfit
from designblender.solver.runner import STEP, _FIT_RATE
from held_bands import comparison_skirt, skirt
from measure_held_bands import body_distances, male_body
from tangles import crossings as transverse_crossings


def one_thread(backend):
    library = backend._load()
    create = library.dbs_create
    library.dbs_create = lambda _: create(1)


def unchanged(body):
    spec = importlib.util.spec_from_file_location('designblender.solver.main_clothfit',
                                                ROOT / 'build/main_clothfit.py')
    main = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(main)
    main.LIBRARY = str(ROOT / 'build/main-native/designblender_solver.dylib')
    one_thread(main)
    _, _, data, _ = comparison_skirt(distance=.02, body=body)
    a, b = main.start(data, [body]), sansar_clothfit.start(data, [body])
    costs = [[], []]
    try:
        for step in range(600):
            # Alternate order, measuring process CPU time to exclude other jobs.
            for index in ((0, 1) if step % 2 else (1, 0)):
                start = time.process_time_ns()
                (a, b)[index].step(STEP)
                costs[index].append((time.process_time_ns() - start) / 1e6)
            np.testing.assert_array_equal(a.positions(), b.positions())
    finally:
        a.close()
        b.close()
    return dict(steps=600, bitwise_identical=True,
                main_step_ms=float(np.median(costs[0])), fit_step_ms=float(np.median(costs[1])))


def live_fit(body):
    garment, mesh, data, _ = skirt(distance=.02, body=body)
    center = np.array((*(body.positions[:, :2].min(0) + body.positions[:, :2].max(0)) / 2, 1.05))
    positions = center + (data.positions - center) * 1.3
    editing.scale_garment(garment, 1.3, center)
    mesh = meshing.build(garment, cdt)
    data, _ = solver.cloth_input(garment, mesh, positions)
    distances = body_distances(body)
    sim = sansar_clothfit.start(data, [body])
    start, cpu = time.perf_counter(), time.process_time()
    scale, peak, inside, crossings, sidebar_pairs = 1.0, 0.0, 0, 0, 0
    samples = []
    first_limit = None
    fit_peak = 0.0
    try:
        for step in range(2400):
            if step >= 240:
                requested = max(.3, scale - _FIT_RATE * STEP)
                scale = sim.set_rest_scale(requested)
                if first_limit is None and scale > requested + 1e-8:
                    first_limit = dict(step=step, wall_s=time.perf_counter()-start, factor=scale)
            sim.step(STEP)
            peak = max(peak, sim.stretch())
            if scale < 1:
                fit_peak = max(fit_peak, sim.stretch())
            if step % 60 == 59:
                points = sim.positions()
                penetration = int(np.count_nonzero(distances(points) < 0))
                finding = checks.check_cloth_crossings(points, mesh.triangles, mesh.chains)
                # Welded seam copies share one physical particle. The sidebar
                # check also includes near contacts within its 100 nm tolerance.
                unique, remap = np.unique(points, axis=0, return_inverse=True)
                crossing = transverse_crossings(unique, remap[mesh.triangles])
                if finding.count and not sidebar_pairs:
                    np.savez(ROOT / 'build/fit-crossing.npz', positions=points,
                             triangles=mesh.triangles, faces=finding.triangles)
                inside, crossings = max(inside, penetration), max(crossings, crossing)
                sidebar_pairs = max(sidebar_pairs, finding.detail['pairs'])
                sample = dict(step=step+1, scale=scale, stretch=sim.stretch(),
                              inside=penetration, crossings=crossing, sidebar_pairs=finding.detail['pairs'])
                samples.append(sample)
                print(json.dumps(sample), flush=True)
        points = sim.positions()
        waist = np.unique(np.concatenate([mesh.edge_vertices[p.outline[2].id] for p in garment.pieces]))
        return dict(points=len(points), steps=2400, factor=scale,
                    wall_s=time.perf_counter()-start, cpu_s=time.process_time()-cpu,
                    first_limit=first_limit, maximum_stretch=peak, fit_maximum_stretch=fit_peak,
                    inside=inside, crossings=crossings, sidebar_pairs=sidebar_pairs,
                    waist_gap_p95_mm=float(np.percentile(distances(points)[waist], 95)*1000),
                    clearance_mm=float(distances(points).min()*1000), samples=samples)
    finally:
        sim.close()


if __name__ == '__main__':
    one_thread(sansar_clothfit)
    body = male_body()
    result = dict(unchanged=unchanged(body))
    print(json.dumps(result), flush=True)
    result['live'] = live_fit(body)
    (ROOT / 'build/fit.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: {a: b for a, b in v.items() if a != 'samples'} for k, v in result.items()}), flush=True)
    assert result['live']['inside'] == result['live']['crossings'] == 0
