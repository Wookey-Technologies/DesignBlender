# SPDX-License-Identifier: Apache-2.0
"""Exercise only the extension installed in a throwaway profile."""

import importlib
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import addon_utils
import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

MODULE = "bl_ext.package_test.designblender"


def installed(name):
    module = importlib.import_module(MODULE + ("." + name if name else ""))
    assert Path(module.__file__).resolve().is_relative_to(PROFILE), module.__file__
    return module


def progress(phase, steps):
    # The parent can also stop a hung native step, thread join or Blender exit.
    (PROFILE / "steps").write_text(f"{phase} {steps}")


def simulate_garment(phase):
    """Press Simulate, wait for the garment to settle and keep its last positions."""
    simulate = installed("blender.simulate")
    operator = SimpleNamespace(report=print)
    try:
        simulate.DESIGNBLENDER_OT_simulate._start(operator, bpy.context)
        runner = operator.runner
        reported = 0
        while runner.state != "settled" and runner.steps < 8000 and runner.alive():
            if runner.steps >= reported + 10:
                reported = runner.steps
                progress(phase, reported)
            time.sleep(0.01)
        assert runner.state == "settled", (runner.state, runner.error, runner.steps)
        assert not runner.hang_warning, runner.hang_warning
        runner.stop()
        assert not runner.alive() and not runner.error, runner.error
        end = runner.take_positions()
        assert end is not None and np.isfinite(end).all()
        return end, runner.steps
    finally:
        simulate._stop()


def check_worn(body, positions, triangles):
    """The middle of this form must have cloth in front, behind and on both sides."""
    center = (body.positions.min(0) + body.positions.max(0)) / 2
    shirt = BVHTree.FromPolygons(positions.tolist(), triangles.tolist(), all_triangles=True)
    for direction in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)):
        assert shirt.ray_cast(center, direction)[0] is not None, "T-shirt fell off the form"
    near = .02 * np.ptp(body.positions, axis=0).max()
    assert any(shirt.find_nearest(p, near)[0] is not None for p in body.positions), "T-shirt touches nothing"


def check_seams(mesh, end):
    gaps = installed("core.seam_gaps").SeamGaps(mesh.chains, mesh.triangles)
    gap = gaps.measure(end).widest
    assert gap < 1e-6, f"Open seam: {gap} m"
    return gap


def check_shirt(label, garment, mesh, body, start, end, steps):
    assert np.isfinite(end).all()
    check_worn(body, end, mesh.triangles)
    gap = check_seams(mesh, end)
    for result in installed("core.checks").run_all(garment, mesh, end, body.positions, body.triangles):
        assert not result.skipped and not result.count, result.message
    assert end[:, 2].min() < start[:, 2].min() - .02 and end[:, 2].max() > .15
    print(f"{label}: {len(end)} points, {steps} steps, max gap {gap:.6f} m, "
          f"bounds {end.min(0).round(4)} to {end.max(0).round(4)} m, all checks passed", flush=True)


def export_shirt(garment, mesh, end):
    """The practice shirt already faces +Y. A valid GLB can still be backward."""
    path = PROFILE / "tshirt.glb"
    assert bpy.ops.designblender.export_sansar(filepath=str(path), facing="+Y") == {"FINISHED"}
    data = path.read_bytes()
    check = installed("export.sansar_v3_check")
    doc = check.check(data)
    _, binary = installed("export.sansar_glb").read_glb(data)
    read = check.Accessors(doc, binary).read
    y = np.empty(doc["extensions"]["SANSAR_cloth"]["particleCount"])
    for prim in doc["meshes"][0]["primitives"]:
        attrs = prim["attributes"]
        y[read(attrs["_SANSAR_PARTICLE"]).astype(int)] = -read(attrs["POSITION"])[:, 2]
    pieces = [garment.piece(pid) for pid in mesh.pieces]
    front = next(i for i, piece in enumerate(pieces) if piece.name == "Front")
    particle, _ = installed("export.sansar")._weld(pieces, mesh, end, mesh.chains)
    vertices = mesh.vertex_piece == front
    front_y = y[particle[vertices]].mean()
    assert front_y > 0, f"Backward T-shirt: mean front Y {front_y:.4f} m"
    np.testing.assert_allclose(front_y, end[vertices, 1].mean(), atol=1e-6)
    print(f"Exported T-shirt: mean front Y {front_y:+.4f} m", flush=True)


def drape_starter():
    """Compare a coarse shirt across builds, then try Add with the shipping defaults."""
    shape = installed("blender.shape_object")
    store = installed("blender.store")
    garment = installed("core.starters").draft("tshirt")
    garment.particle_distance = .045
    root = store.create(bpy.context, garment)
    mesh, start, _ = shape.starting_shape(root, garment)
    assert len(mesh.chains) == 12
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, location=(0, 0, -.1))
    form = bpy.context.object
    form.scale = (.191, .093, .382)
    bpy.context.view_layer.update()
    body = installed("blender.body").read(bpy.context, form, require_closed=True)
    shape.show(root, mesh, start)
    settings = bpy.context.scene.designblender
    settings.garment, settings.body = root, form
    end, steps = simulate_garment("comparison")
    check_shirt("Starter T-shirt", garment, mesh, body, start, end, steps)

    # Take this shirt off, or the next one is worn over it.
    settings.body = settings.garment = None
    for obj in [*root.children_recursive, root]:
        bpy.data.objects.remove(obj, do_unlink=True)
    assert bpy.ops.designblender.add_starter(kind="tshirt") == {"FINISHED"}
    root = settings.garment
    garment = store.load(root)
    assert np.isclose(garment.particle_distance, .026) and bpy.context.scene.designblender_simulation.gravity
    mesh, start, missing = shape.starting_shape(root, garment)
    assert not missing and len(mesh.pieces) == 6 and len(mesh.chains) == 12
    settings.body = form
    end, steps = simulate_garment("Add")
    shape.move(shape.find(root), end)
    check_shirt("Add T-shirt", garment, mesh, body, start, end, steps)
    export_shirt(garment, mesh, end)


def main():
    assert Path(bpy.utils.user_resource("CONFIG")).resolve().is_relative_to(PROFILE)
    assert addon_utils.check(MODULE) == (True, True), "Installation did not enable the extension"
    installed("")
    document = installed("core.document")
    editing = installed("core.editing")
    sewing = installed("core.sewing")
    meshing = installed("core.meshing")
    store = installed("blender.store")
    shape = installed("blender.shape_object")
    simulate = installed("blender.simulate")
    backend = installed("solver.sansar_clothfit")
    assert Path(backend.LIBRARY).resolve().is_relative_to(PROFILE)
    if sys.platform == "darwin":
        attributes = subprocess.check_output(["/usr/bin/xattr", backend.LIBRARY], text=True).splitlines()
        print("Installed solver quarantine:", "com.apple.quarantine" in attributes, flush=True)
    assert backend.unavailable() is None, backend.unavailable()

    library = installed("blender.fabric_library_tools")
    for name in installed("core.fabrics").PRESETS:
        assert (library.PICTURES / library.picture_file(name)).is_file(), f"No picture for {name}"

    garment = document.new_garment("Package fitting")
    garment.particle_distance = 0.025
    front, back = [editing.add_rectangle(garment, name, (0, 0), (0.5, 0.6))
                   for name in ("Front", "Back")]
    for side in (1, 3):
        sewing.add_seam(garment, [document.Span(front.outline[side].id)],
                        [document.Span(back.outline[4 - side].id, 1.0, 0.0)])
    mesh = meshing.build(garment, installed("blender.delaunay").cdt)
    rest = mesh.rest + (0.25, 0.3)
    angle = 0.03 / 0.21 + rest[:, 0] / 0.5 * (np.pi - 0.06 / 0.21)
    angle = np.where(mesh.vertex_piece == 0, -angle, np.pi - angle)
    start = np.column_stack([-0.21 * np.cos(angle), 0.21 * np.sin(angle) * 0.85,
                             0.75 + rest[:, 1]])
    assert all(np.linalg.norm(start[c.a] - start[c.b], axis=1).max() > 0.04 for c in mesh.chains)
    root = store.create(bpy.context, garment)
    shape.show(root, mesh, start)
    bpy.context.scene.designblender.garment = root
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=32, location=(0, 0, 0.75))
    body = bpy.context.object
    body.name = "Fitting body"
    body.scale = (0.19, 0.16, 0.6)
    bpy.context.view_layer.update()
    bpy.context.scene.designblender.body = body
    bpy.context.scene.unit_settings.scale_length = 1.0

    end, steps = simulate_garment("panels")
    for chain in mesh.chains:
        np.testing.assert_allclose(end[chain.a], end[chain.b], atol=1e-6)
    assert np.linalg.norm((end - (0, 0, 0.75)) / (0.19, 0.16, 0.6), axis=1).min() > 0.99
    # The cloth starts at 0.75 to 1.35 m. It must come down and stay on the body.
    # How high a single crumpled corner stands differs between builds.
    assert end[:, 2].min() > 0.65 and np.percentile(end[:, 2], 95) < 1.3
    assert np.linalg.norm(end - start, axis=1).max() > 0.05
    shape.move(shape.find(root), end)

    path = PROFILE / "two-panel.glb"
    assert bpy.ops.designblender.export_sansar(filepath=str(path), facing="-Y") == {"FINISHED"}
    doc = installed("export.sansar_v3_check").check(path.read_bytes())
    cloth = doc["extensions"]["SANSAR_cloth"]
    assert cloth["particleCount"] == len(mesh.rest) - sum(len(c.a) for c in mesh.chains)
    assert sum(doc["accessors"][p["indices"]]["count"] for p in doc["meshes"][0]["primitives"]) == 3 * len(mesh.triangles)
    assert [s["kind"] for s in cloth["seams"]] == ["welded"] * len(mesh.chains)
    drape_starter()
    addon_utils.disable(MODULE, default_set=True)
    assert addon_utils.check(MODULE) == (False, False)
    assert not hasattr(bpy.types.Scene, "designblender")
    assert not hasattr(bpy.types.Scene, "designblender_simulation")
    assert not simulate.running()
    print(f"PACKAGE SMOKE PASSED: {len(mesh.rest)} points, {steps} steps, {path.stat().st_size} byte GLB", flush=True)


if __name__ == "__main__":
    PROFILE = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
    main()
