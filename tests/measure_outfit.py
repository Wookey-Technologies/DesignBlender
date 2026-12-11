# SPDX-License-Identifier: Apache-2.0
"""Time one and two 5,000-point garments with the same solver settings."""
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tests')]

from designblender import solver
from designblender.core.document import Fabric
from designblender.solver.outfit import combine


def sheet(height):
    x, y = np.meshgrid(np.arange(50)*.009, np.arange(100)*.009)
    rest = np.column_stack((x.ravel(), y.ravel()))
    positions = np.column_stack((rest, height+.001*np.sin(x.ravel()*12)*np.sin(y.ravel()*9)))
    a = (np.arange(99)[:, None]*50+np.arange(49)).ravel()
    triangles = np.concatenate((np.column_stack((a, a+1, a+51)), np.column_stack((a, a+51, a+50))))
    return solver.ClothInput(positions, rest, triangles, rest[triangles], rest[:, 1] == rest[:, 1].max(),
                            [], [Fabric('fabric-1', 'Cotton')], np.zeros(len(triangles), int))


def main():
    results = {}
    for count in (1, 2):
        data, _ = combine([(name, sheet(1+.004*index), False) for index, name in enumerate(('Shirt', 'Jacket')[:count])])
        samples = []
        for repeat in range(3):
            sim = solver.backend().start(data, gravity=-9.81)
            try:
                for _ in range(10):
                    sim.step(1/120)
                start = time.perf_counter()
                for _ in range(60):
                    sim.step(1/120)
                samples.append((time.perf_counter()-start)/60)
            finally:
                sim.close()
        results[str(count)] = dict(points=len(data.positions), steps_per_repeat=60, repeats=3,
                                  seconds_per_step=float(np.median(samples)), samples=samples)
    results['ratio'] = results['2']['seconds_per_step']/results['1']['seconds_per_step']
    output = ROOT/'build'/'outfit-timing.json'
    output.write_text(json.dumps(results, indent=2)+'\n')
    print(json.dumps(results, indent=2), flush=True)


if __name__ == '__main__':
    from run_blender_tests import solver_threads
    with solver_threads('1'):
        main()
