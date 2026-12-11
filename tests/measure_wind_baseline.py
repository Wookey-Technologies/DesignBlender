# SPDX-License-Identifier: Apache-2.0
"""Compare unused wind/tacks against a built pre-feature tree passed after --."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tests'), str(ROOT / 'tests/blender')]

from designblender.core import buttons, document, meshing
from designblender.blender.delaunay import cdt
from designblender import solver
from designblender.solver import sansar_clothfit as current
from held_bands import skirt
from samples import add_rectangle


def main():
    before = Path(sys.argv[sys.argv.index('--') + 1]).resolve()
    spec = importlib.util.spec_from_file_location('designblender.solver.before_wind',
        before / 'designblender/solver/sansar_clothfit.py')
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    baseline.LIBRARY = str(before / 'build/designblender_solver.dylib')
    for backend in (baseline, current):
        library = backend._load()
        create = library.dbs_create
        library.dbs_create = lambda _, create=create: create(1)
    garment = document.new_garment('Still air')
    garment.particle_distance = .02
    piece = add_rectangle(garment, 'Panel', .2, .3)
    other = add_rectangle(garment, 'Other panel', .2, .3)
    button = buttons.add(garment, piece.id, (.1, .02))
    hole = buttons.add(garment, other.id, (.1, .02), buttonhole=True)
    buttons.fasten(garment, [button.id], [hole.id])
    mesh = meshing.build(garment, cdt)
    points = np.column_stack((mesh.rest[:, 0], mesh.vertex_piece * .04, mesh.rest[:, 1] + 1))
    data, _ = solver.cloth_input(garment, mesh, points)
    data.locked |= mesh.rest[:, 1] > .3 - 1e-6
    _, _, worn, body = skirt(distance=.03, height=.3, flare=.06)
    results = {}
    for name, cloth, bodies in (('buttoned-panels', data, []), ('held-skirt', worn, [body])):
        samples = []
        for backend in (baseline, current):
            sim = backend.start(cloth, bodies)
            try:
                frames = []
                for step in range(360):
                    sim.step(1/120)
                    if step % 30 == 29:
                        frames.append(sim.positions())
                samples.append(np.asarray(frames))
            finally:
                sim.close()
        np.testing.assert_array_equal(*samples)
        results[name] = dict(frames=len(samples[0]), points=len(cloth.positions), bitwise_equal=True,
                            sha256=hashlib.sha256(samples[0].tobytes()).hexdigest())
    (ROOT / 'build/wind-tacks-baseline.json').write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2), flush=True)


if __name__ == '__main__':
    main()
