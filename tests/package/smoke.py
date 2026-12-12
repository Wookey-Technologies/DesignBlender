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
    """Start the same runner as the Simulate button and keep its last positions."""
    simulate = installed("blender.simulate")
    operator = SimpleNamespace(report=print)
    try:
        simulate.DESIGNBLENDER_OT_simulate._start(operator, bpy.context)
        runner = operator.runner
        reported = 0
        while runner.steps < 900 and runner.alive():
            if runner.steps >= reported + 10:
                reported = runner.steps
                progress(phase, reported)
            time.sleep(0.01)
        assert runner.steps >= 900, (runner.state, runner.error, runner.steps)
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


def drape_starter():
    """Compare fixed inputs across builds, then try Add with the shipping defaults."""
    solver = installed("solver")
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
    cloth, _ = solver.cloth_input(garment, mesh, start, pin_matrix=np.array(root.matrix_world))
    simulation = solver.backend().start(cloth, [body], gravity=0)
    try:
        for step in range(330):
            if step == 240:
                simulation.set_gravity(-9.81)
            if step % 10 == 0:
                progress("comparison", step)
            simulation.step(1 / 120)
        end = simulation.positions()
        assert simulation.sewn(), "The starter T-shirt did not finish sewing"
    finally:
        simulation.close()
    check_shirt("Starter T-shirt", garment, mesh, body, start, end, 330)

    settings = bpy.context.scene.designblender
    settings.body = settings.garment = None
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
    assert end[:, 2].min() > 0.65 and end[:, 2].max() < 1.3
    assert np.linalg.norm(end - start, axis=1).max() > 0.05
    shape.move(shape.find(root), end)

    path = PROFILE / "two-panel.glb"
    assert bpy.ops.designblender.export_sansar(filepath=str(path), facing="-Y", fabric="COTTON") == {"FINISHED"}
    _, payload = installed("export.sansar_glb").verify_garment_glb(path.read_bytes())
    assert len(payload.rest) == len(mesh.rest) - sum(len(c.a) for c in mesh.chains)
    assert len(payload.triangles) == 3 * len(mesh.triangles)
    assert not payload.seams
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
