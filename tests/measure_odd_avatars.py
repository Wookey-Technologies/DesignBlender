# SPDX-License-Identifier: Apache-2.0
"""Dress every odd avatar, report what happened and render it.

Run: Blender -b --factory-startup --python tests/measure_odd_avatars.py -- [--out build/odd-avatars] [--bodies] [names]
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
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(ROOT / "tests/blender")]

import designblender
from designblender.blender import body, finished_mesh, shape_object, store
from designblender.core import checks
import dressing
import odd_avatars
from render_hardware import aim
from render_outfit import studio


def picture(path, target, root=None):
    scene, camera = studio()
    scene.render.resolution_x, scene.render.resolution_y = 640, 640
    grey = bpy.data.materials.new("Body")
    grey.diffuse_color = (.33, .35, .38, 1)
    target.data.materials.clear()
    target.data.materials.append(grey)
    target.hide_render = False
    surface = body.read(bpy.context, target, require_closed=False)
    low, high = surface.positions.min(0), surface.positions.max(0)
    if root is not None:
        obj = finished_mesh.find(root)
        cloth = shape_object.find(root)
        shown = obj or cloth
        for item in (obj, cloth):
            if item:
                item.hide_render = item is not shown
        points = shape_object.read(cloth).positions
        near = np.clip(points, low - (high - low).max() * .3, high + (high - low).max() * .3)
        low, high = np.minimum(low, near.min(0)), np.maximum(high, near.max(0))
    center, size = (low + high) / 2, float(np.linalg.norm(high - low))
    camera.data.ortho_scale = size * 1.02
    camera.data.clip_start, camera.data.clip_end = size * .01, size * 10
    images = []
    for label, direction in (("front", (.45, -1, .3)), ("back", (-.6, 1, .35))):
        camera.location = center + np.array(direction) * size * 2
        aim(camera, center)
        scene.render.filepath = f"{path}-{label}.png"
        bpy.ops.render.render(write_still=True)
        images.append(scene.render.filepath)
    return images


def dress(name, kind, part, folder, *, start_only=False):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.edit.use_global_undo = False
    row = dict(avatar=name, garment=kind, part=part)
    began = time.perf_counter()
    context = bpy.context
    avatar, root = None, None
    messages = []
    def stage(label):
        print(f"STAGE {name} / {kind} / {part}: {label}", flush=True)
    try:
        stage("build")
        avatar = odd_avatars.build(name)
        row["build"] = round(time.perf_counter() - began, 1)
        row["faces"] = len(avatar.object.data.polygons)
        began = time.perf_counter()
        stage("body")
        body.read(context, avatar.object, report=messages.append)
        row["read"] = round(time.perf_counter() - began, 1)
        row["repair"] = " ".join(messages)
        began = time.perf_counter()
        stage("start")
        try:
            root, said = dressing.start(context, avatar, kind, part)
        except Exception as error:
            row["refused"] = "start: " + str(error).strip()
            return row
        row["place"], row["said"] = round(time.perf_counter() - began, 1), " ".join(said)
        ring = None
        if part:
            properties = dressing.around(context, avatar, kind, part)
            ring = properties["frame_center"], properties["frame_direction"]
        dressing.coarsen(root)
        if kind == "tube" and part != "waist":
            dressing.hold_top(root)
        garment = store.load(root)
        row["distance"] = round(garment.particle_distance, 5)
        _, mesh, positions = dressing.drape(root)
        surface = body.read(context, avatar.object)
        row["start_checks"] = {f.kind: f.count for f in checks.run_all(
            garment, mesh, positions, surface.positions, surface.triangles)}
        row["placement_problems"] = dressing.starting_placement_problems(context, avatar, root, kind, part)
        if start_only:
            return row
        stage("simulate and Fit")
        result = dressing.simulate(context, fit=1.03)
        row.update(refused=result.refused, steps=result.steps, simulate=round(result.seconds, 1),
                   warned=" ".join(result.messages), fit=result.fit, motion=result.motion)
        if not result.refused:
            stage("check, finish and export")
            dressing.inspect(context, root, result, ring)
            row.update(problems=result.problems, worn=result.worn)
            row["finish"] = dressing.finish(context, root)
            row["v1"], row["v2"] = (dressing.export(context, root, f) for f in ("V1", "V2"))
            stage("render")
            stem = f"{name}-{kind}-{part or 'add'}".replace(" ", "_")
            row["images"] = picture(folder / stem, avatar.object, root)
            stage("rebuild for a smaller body")
            other = avatar.object.copy()
            other.data = avatar.object.data.copy()
            from mathutils import Matrix
            other.data.transform(Matrix.Scale(.98, 4))
            context.scene.collection.objects.link(other)
            context.view_layer.update()
            row["rebuild"] = dressing.rebuild(context, root, other)
            bpy.data.objects.remove(other, do_unlink=True)
            context.scene.designblender.body = avatar.object
    except body.BodyError as error:
        row["refused"] = "body: " + str(error)
    except Exception:
        row["crash"] = traceback.format_exc()[-1500:]
    finally:
        if avatar is not None and not row.get("images"):
            stem = f"{name}-{kind}-{part or 'add'}".replace(" ", "_")
            row["images"] = picture(folder / stem, avatar.object, root)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "build/odd-avatars"))
    parser.add_argument("--bodies", action="store_true")
    parser.add_argument("--garment")
    parser.add_argument("--start-only", action="store_true", help="measure placement before a full drape")
    parser.add_argument("--shard", default="0/1", help="avatar group, zero-based index/count")
    parser.add_argument("--threads", default="1", help="solver threads, or auto")
    parser.add_argument("names", nargs="*")
    options = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    from run_blender_tests import solver_threads
    with solver_threads(options.threads):
        sweep(options)


def sweep(options):
    folder = Path(options.out)
    folder.mkdir(parents=True, exist_ok=True)
    designblender.register()
    index, count = (int(v) for v in options.shard.split("/"))
    names = options.names or odd_avatars.NAMES
    for name in names[index::count]:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        if options.bodies:
            began = time.perf_counter()
            avatar = odd_avatars.build(name)
            print("BODY", name, len(avatar.object.data.polygons), round(time.perf_counter() - began, 1), flush=True)
            picture(folder / ("body-" + name.replace(" ", "_")), avatar.object)
            continue
        garments = odd_avatars.build(name).garments
        for kind, part in garments:
            if options.garment and options.garment != kind:
                continue
            row = dress(name, kind, part, folder, start_only=options.start_only)
            print("ROW " + json.dumps(row), flush=True)
            with open(folder / "rows.jsonl", "a") as out:
                out.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
