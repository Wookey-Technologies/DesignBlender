# SPDX-License-Identifier: Apache-2.0
"""Measure body preparation for a collision OBJ and a generated sphere."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import bmesh
import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(ROOT / "tests/blender")]
from designblender.blender import body
from collision_obj import parse_obj
from test_any_avatar import avatar, closed

MALE_SHA256 = "1804c423bab4a4acb168e93b34fb0d585becac2a2a67358e09e1b051711652df"


def save_cut(mesh, output):
    # Only the original T-pose has its neck and wrists at these coordinates.
    bm = bmesh.new()
    bm.from_mesh(mesh)
    cut = [v for v in bm.verts if v.co.z > 1.53 or abs(v.co.x) > .70]
    bmesh.ops.delete(bm, geom=cut, context="VERTS")
    obj = avatar(bm, "Male cut neck and wrists")
    prepared = body.read(bpy.context, obj, report=print)
    print("Cut reference", len(obj.data.vertices), len(obj.data.polygons), bool(closed(prepared)))
    positions = np.array([v.co for v in obj.data.vertices])
    triangles = np.array([p.vertices[:] for p in obj.data.polygons])
    np.savez_compressed(output / "male_cut.npz", positions=positions, triangles=triangles)


def sphere():
    bpy.ops.mesh.primitive_uv_sphere_add(segments=500, ring_count=401, radius=1)
    return bpy.context.object


def timing(label, target):
    start = time.perf_counter()
    result = body.read(bpy.context, target, report=print)
    cold = time.perf_counter() - start
    start = time.perf_counter()
    body.read(bpy.context, target)
    return dict(case=label, vertices=len(target.data.vertices), prepare=cold,
                cached=time.perf_counter() - start, closed=bool(closed(result)))


def measure(path, output):
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    positions, triangles = parse_obj(raw.decode())
    print("Reference", digest, len(positions), "vertices")
    mesh = bpy.data.meshes.new("Reference")
    mesh.from_pydata(positions, [], triangles)
    obj = bpy.data.objects.new(mesh.name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    timings = [timing("reference", obj)]
    output.mkdir(exist_ok=True)
    if digest == MALE_SHA256:
        save_cut(mesh, output)
    timings.append(timing("200k", sphere()))
    print(json.dumps(timings, indent=2))
    (output / "any-avatar-times.json").write_text(json.dumps(timings, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(
        prog="Blender --background --python-exit-code 1 --python tests/measure_any_avatar.py --",
        description=__doc__)
    parser.add_argument("obj", type=Path, help="Triangulated collision OBJ in meters, Z up")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    if not args.obj.is_file():
        parser.error(f"Cannot find the input OBJ: {args.obj}")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    measure(args.obj, ROOT / "build")


if __name__ == "__main__":
    main()
