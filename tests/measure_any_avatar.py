# SPDX-License-Identifier: Apache-2.0
"""Run with SANSAR_REPO=<Sansar checkout> Blender --background --python tests/measure_any_avatar.py."""

from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time

import bmesh
import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(ROOT / "tests/blender")]
from designblender.blender import body
from test_any_avatar import avatar, closed


def reference():
    source = "Plans/BlenderClothing/fixtures/any-avatar/male_body_collision.obj"
    raw = subprocess.check_output(["git", "-C", os.environ["SANSAR_REPO"], "show",
                                   "origin/codex/blender-clothing:" + source])
    positions, triangles = [], []
    for line in raw.decode().splitlines():
        if line.startswith("v "):
            positions.append([float(n) for n in line.split()[1:]])
        elif line.startswith("f "):
            triangles.append([int(n.split("/")[0]) - 1 for n in line.split()[1:]])
    print("Reference", hashlib.sha256(raw).hexdigest(), len(positions), "vertices")
    mesh = bpy.data.meshes.new("Male reference")
    mesh.from_pydata(positions, [], triangles)
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bpy.data.meshes.remove(mesh)
    return bm


def timing(label, target):
    start = time.perf_counter()
    result = body.read(bpy.context, target, report=print)
    cold = time.perf_counter() - start
    start = time.perf_counter()
    body.read(bpy.context, target)
    return dict(case=label, vertices=len(target.data.vertices), prepare=cold,
                cached=time.perf_counter() - start, closed=bool(closed(result)))


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bm = reference()
    obj = avatar(bm.copy(), "Male reference")
    timings = [timing("26k", obj)]
    # Cut the head above the neck and the hands beyond the wrists in the T pose.
    cut = [v for v in bm.verts if v.co.z > 1.53 or abs(v.co.x) > .70]
    bmesh.ops.delete(bm, geom=cut, context="VERTS")
    cut_obj = avatar(bm, "Male cut neck and wrists")
    prepared = body.read(bpy.context, cut_obj, report=print)
    print("Cut reference", len(cut_obj.data.vertices), len(cut_obj.data.polygons), bool(closed(prepared)))
    fixture = ROOT / "tests/fixtures/male_cut.npz"
    fixture.parent.mkdir(exist_ok=True)
    positions = np.array([v.co for v in cut_obj.data.vertices])
    triangles = np.array([p.vertices[:] for p in cut_obj.data.polygons])
    np.savez_compressed(fixture, positions=positions, triangles=triangles)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=500, ring_count=401, radius=1)
    timings.append(timing("200k", bpy.context.object))
    print(json.dumps(timings, indent=2))
    (ROOT / "build").mkdir(exist_ok=True)
    (ROOT / "build/any-avatar-times.json").write_text(json.dumps(timings, indent=2) + "\n")


if __name__ == "__main__":
    main()
