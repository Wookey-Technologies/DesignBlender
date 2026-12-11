# SPDX-License-Identifier: Apache-2.0
"""Run with Blender --background --python tests/measure_moving_body.py."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tests')]

from designblender.solver import sansar_clothfit
from moving_body import blanket, jerk, pinch, run, tube, walking

library = sansar_clothfit._load()
create = library.dbs_create
library.dbs_create = lambda _: create(1)
results = {}
for name, sample in (('tube', tube()), ('walking', walking()), ('four-legged', blanket()),
                     ('pinch', pinch()), ('jerk', jerk())):
    for fps in (24, 60):
        result, _ = run(sample, frames=18, fps=fps, recovery=60 if name == 'jerk' else 0)
        results[f'{name}-{fps}'] = result
        print(name, fps, json.dumps(result), flush=True)
        (ROOT/'build/moving-body.json').write_text(json.dumps(results, indent=2)+'\n')
for distance in (.0143, .0055):
    data, bodies, pose = tube(distance)
    result, _ = run((data, bodies, lambda t: pose(.2*t)), frames=6)
    results[f'performance-{distance}'] = result
    print('performance', json.dumps(result), flush=True)
    (ROOT/'build/moving-body.json').write_text(json.dumps(results, indent=2)+'\n')
