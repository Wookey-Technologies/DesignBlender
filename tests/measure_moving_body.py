# SPDX-License-Identifier: Apache-2.0
"""Blender -b -t 1 --python tests/measure_moving_body.py -- [--case sway]."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tests')]

from designblender import solver
from moving_body import armature, fast_tube, fast_walking, jerk, layered, pinch, run, trot


def prepared(sample):
    data, bodies, pose = sample
    sim = solver.backend().start(data, bodies, gravity=0)
    try:
        for _ in range(240):
            sim.step(1/120)
        return replace(data, positions=sim.positions()), bodies, pose
    finally:
        sim.close()


def summary(result):
    frames = result['frames']
    active = frames[1:]
    longest = consecutive = 0
    for frame in active:
        consecutive = consecutive+1 if frame['inside'] else 0
        longest = max(longest, consecutive)
    finding = dict(points=result['points'], fps=result['fps'], frames=len(active),
                inside=max(r['inside'] for r in frames), final_inside=frames[-1]['inside'],
                inside_frames=sum(r['inside'] > 0 for r in active), longest_inside_frames=longest,
                last_inside_frame=max((r['frame'] for r in active if r['inside']), default=0),
                deepest_mm=max(r['deepest_mm'] for r in frames),
                crossings=max(r['crossings'] for r in frames),
                crossing_edges=max(r['crossing_edges'] for r in frames),
                refused=frames[-1]['limited'], speed=max(r['body_speed'] for r in active),
                offset=max(r['offset'] for r in active), drift=max(r['drift'] for r in active),
                seconds=sum(r['seconds'] for r in active)/len(active),
                cpu_seconds=sum(r['cpu_seconds'] for r in active)/len(active),
                steps=sum(r['steps'] for r in active)/len(active))
    if 'layer_minimum_mm' in frames[0]:
        finding['layer_minimum_mm'] = min(r['layer_minimum_mm'] for r in frames)
    return finding


def scenarios(spacing):
    cases = [(f'sway-{v}', lambda v=v: fast_tube(spacing, 'sway', v)) for v in (.5, 1, 2, 4)]
    cases += [(f'walk-{v}', lambda v=v: fast_tube(spacing, 'walk', v)) for v in (1, 3)]
    cases += [('turn', lambda: fast_tube(spacing, 'turn')),
              ('skirt-legs', lambda: fast_walking(spacing)),
              ('trousers', lambda: fast_walking(spacing, trousers=True)),
              ('trot', lambda: trot(spacing)),
              ('armature', lambda: armature(spacing)),
              ('bend', lambda: armature(spacing, bend=True)),
              ('layers', lambda: layered(spacing)), ('pinch', lambda: pinch(spacing)), ('jerk', lambda: jerk(spacing))]
    return cases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--case', default='')
    parser.add_argument('--spacing', nargs='+', type=float, default=[.04, .02, .01])
    parser.add_argument('--fps', nargs='+', type=int, default=[24, 60])
    parser.add_argument('--output', default='build/moving-body.json')
    args = parser.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
    results = {}
    output = ROOT/args.output
    def record(name, sample, fps, frames, seconds=True, recovery=0):
        result, _ = run(sample, frames=frames, fps=fps, seconds=seconds, gravity=-9.81,
                        drape_steps=0, recovery=recovery, transverse=True)
        result['summary'] = summary(result)
        results[name] = result
        output.write_text(json.dumps(results, indent=2)+'\n')
        print(name, json.dumps(result['summary']), flush=True)
    for spacing in args.spacing:
        cases = scenarios(spacing)
        if args.case == 'armature-stress':
            cases = [('armature-stress', lambda: armature(spacing, fast=True))]
        for name, make in cases:
            if args.case not in name:
                continue
            sample = prepared(make())
            for fps in args.fps:
                legacy = name in ('pinch', 'jerk')
                record(f'{name}-{spacing}-{fps}', sample, fps, fps if legacy else round(1.5*fps),
                       seconds=not legacy, recovery=round(.5*fps) if legacy else 0)
    if not args.case or args.case == 'performance':
        for spacing in (.0143, .0055):
            sample = prepared(fast_tube(spacing, 'walk', 3))
            record(f'performance-{spacing}', sample, 24, 12)


if __name__ == '__main__':
    main()
