# SPDX-License-Identifier: Apache-2.0
"""Run with background Blender, one measurement at a time; results go in build/."""

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from designblender import solver
from designblender.solver import sansar_clothfit
from held_bands import STEP, advance, cylinder, skirt


def cpu_worker():
    python = Path(sys.prefix) / "bin" / f"python{sys.version_info.major}.{sys.version_info.minor}"
    worker = subprocess.Popen([str(python), "-u", "-c", "print('ready')\nwhile True: sum(range(10000))"],
                              stdout=subprocess.PIPE, text=True)
    ready = worker.stdout.readline()
    worker.stdout.close()
    if ready != "ready\n":
        worker.terminate()
        worker.wait()
        raise RuntimeError("The competing CPU work did not start.")
    return worker


def body_mesh(refinements):
    body = cylinder()
    for _ in range(refinements):
        points, faces, edges = body.positions.tolist(), [], {}
        for a, b, c in body.triangles:
            mid = []
            for u, v in ((a, b), (b, c), (c, a)):
                edge = tuple(sorted((u, v)))
                if edge not in edges:
                    edges[edge] = len(points)
                    points.append(((body.positions[u] + body.positions[v]) / 2).tolist())
                mid.append(edges[edge])
            ab, bc, ca = mid
            faces.extend(((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)))
        body = solver.Body(np.array(points), np.array(faces))
    return body


def fixture(target, create):
    cache = ROOT / "build" / f"threads-skirt-{target}-2.npz"
    body = body_mesh(2)
    if cache.exists():
        with np.load(cache) as saved:
            _, mesh, data, _ = skirt(float(saved["distance"]), body=body)
            if len(mesh.rest) == int(saved["points"]):
                return data, replace(data, positions=saved["positions"])
    distance = .02 * (1500 / target) ** .5
    for attempt in range(3):
        _, mesh, data, _ = skirt(distance, body=body)
        if abs(len(mesh.rest) / target - 1) < .04 or attempt == 2:
            break
        distance *= (len(mesh.rest) / target) ** .5
    with patch.object(sansar_clothfit._load(), "dbs_create", lambda _: create(1)):
        sim = sansar_clothfit.start(data, [body])
    try:
        for step in range(600):
            if sim.sewn():
                break
            sim.step(STEP)
            if step % 60 == 59:
                print(f"Preparing {len(mesh.rest)} points: sewing step {step + 1}", flush=True)
        assert sim.sewn(), "The reference skirt did not finish sewing."
        for step in range(4):
            advance(sim, 60)
            print(f"Preparing {len(mesh.rest)} points: draped step {(step + 1) * 60}", flush=True)
        positions = sim.positions()
    finally:
        sim.close()
    np.savez(cache, distance=distance, points=len(mesh.rest), positions=positions)
    return data, replace(data, positions=positions)


def fold_fixture(create, distance):
    from blender.test_folds import strip
    _, _, data = strip("line", distance=distance)
    with patch.object(sansar_clothfit._load(), "dbs_create", lambda _: create(1)):
        sim = sansar_clothfit.start(data, gravity=0)
    try:
        advance(sim, 7200)
        return replace(data, positions=sim.positions())
    finally:
        sim.close()


def load_average():
    # Windows has no system load average. Keep the JSON field as null there.
    return os.getloadavg() if hasattr(os, "getloadavg") else None


def measure(data, bodies, phase, threads, steps, create):
    load = load_average()
    with patch.object(sansar_clothfit._load(), "dbs_create", lambda _: create(threads)):
        sim = sansar_clothfit.start(data, bodies, gravity=0 if phase == "fold" else -9.81)
    values, cpu = [], time.process_time()
    try:
        if phase == "draped":
            assert sim.sewn(), "The draped skirt has an open seam."
        if phase in ("draped", "fold"):
            advance(sim, 12)
        for _ in range(steps):
            if phase == "sewing" and sim.sewn():
                break
            began = time.perf_counter()
            sim.step(STEP)
            values.append((time.perf_counter() - began) * 1000)
        assert values, "No steps were measured."
    finally:
        cpu = time.process_time() - cpu
        sim.close()
    return dict(phase=phase, threads=threads, load=load, ms=values, cpu_s=cpu,
                median_ms=statistics.median(values), p90_ms=float(np.percentile(values, 90)))


def main(arguments):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[500, 1500, 5000, 15000, 40000])
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 6, 8, 10, 0])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--body-refinements", type=int, default=2)
    parser.add_argument("--competing", action="store_true")
    parser.add_argument("--fold", nargs="?", const=.01, type=float,
                        help="Measure a fold coupon, optionally giving its particle distance in meters.")
    parser.add_argument("--output", type=Path, default=ROOT / "build/threads.json")
    args = parser.parse_args(arguments)
    if os.environ.get("THREADS_LIBRARY"):
        sansar_clothfit.LIBRARY = os.path.abspath(os.environ["THREADS_LIBRARY"])
    create = sansar_clothfit._load().dbs_create
    records, workers = [], []
    report = dict(machine=platform.platform(), cores=os.cpu_count(), initial_load=load_average(),
                  competing_workers=4 if args.competing else 0, body_refinements=args.body_refinements,
                  fold_coupon=args.fold, steps=args.steps, records=records)
    if sys.platform == "darwin":
        report["core_types"] = subprocess.check_output(
            ["sysctl", "-i", "hw.perflevel0.physicalcpu", "hw.perflevel1.physicalcpu"], text=True).strip()
    try:
        if args.competing:
            for _ in range(4):
                workers.append(cpu_worker())
        if args.fold is not None:
            data = fold_fixture(create, args.fold)
            args.sizes = [len(data.positions)]
            fixtures = {args.sizes[0]: (data, data)}
            body = None
        else:
            fixtures = {size: fixture(size, create) for size in args.sizes}
            body = body_mesh(args.body_refinements)
        for repeat in range(args.repeats):
            order = args.threads[repeat:] + args.threads[:repeat]
            if repeat % 2:
                order = order[::-1]
            for threads in order:
                for size in args.sizes[::(-1 if repeat % 2 else 1)]:
                    data, draped = fixtures[size]
                    falling = replace(data, seams=[], seam_angles=[], holds=[], seam_info=[])
                    phases = (("fold", data, []),) if args.fold is not None else (
                        ("falling", falling, []), ("sewing", data, [body]), ("draped", draped, [body]))
                    for phase, cloth, bodies in phases:
                        assert all(worker.poll() is None for worker in workers), "The competing CPU work stopped."
                        record = measure(cloth, bodies, phase, threads, args.steps, create)
                        record.update(target=size, points=len(data.positions),
                                      body_faces=sum(len(b.triangles) for b in bodies),
                                      repeat=repeat, time=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
                        records.append(record)
                        args.output.write_text(json.dumps(report, indent=2) + "\n")
                        print(json.dumps({k: v for k, v in record.items() if k != "ms"}), flush=True)
    finally:
        for worker in workers:
            worker.terminate()
        for worker in workers:
            worker.wait()


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
