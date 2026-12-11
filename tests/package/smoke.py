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

PROFILE = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
MODULE = "bl_ext.package_test.designblender"


def installed(name):
    module = importlib.import_module(MODULE + ("." + name if name else ""))
    assert Path(module.__file__).resolve().is_relative_to(PROFILE), module.__file__
    return module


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

    # The Simulate button starts this same runner and displays its positions.
    operator = SimpleNamespace(report=lambda *args: print(*args))
    simulate.DESIGNBLENDER_OT_simulate._start(operator, bpy.context)
    runner = operator.runner
    try:
        deadline = time.monotonic() + 120
        while runner.steps < 900 and runner.alive() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert runner.steps >= 900, (runner.state, runner.error, runner.steps)
        runner.stop()
        end = runner.take_positions()
        assert end is not None and np.isfinite(end).all()
        for chain in mesh.chains:
            np.testing.assert_allclose(end[chain.a], end[chain.b], atol=1e-6)
        assert np.linalg.norm((end - (0, 0, 0.75)) / (0.19, 0.16, 0.6), axis=1).min() > 0.99
        assert end[:, 2].min() > 0.65 and end[:, 2].max() < 1.3
        assert np.linalg.norm(end - start, axis=1).max() > 0.05
        shape.move(shape.find(root), end)
    finally:
        simulate._stop()
    assert not runner.alive()

    path = PROFILE / "two-panel.glb"
    assert bpy.ops.designblender.export_sansar(filepath=str(path), facing="-Y", fabric="COTTON") == {"FINISHED"}
    _, payload = installed("export.sansar_glb").verify_garment_glb(path.read_bytes())
    assert len(payload.rest) == len(mesh.rest) - sum(len(c.a) for c in mesh.chains)
    assert len(payload.triangles) == 3 * len(mesh.triangles)
    assert not payload.seams
    addon_utils.disable(MODULE, default_set=True)
    assert addon_utils.check(MODULE) == (False, False)
    assert not hasattr(bpy.types.Scene, "designblender")
    assert not hasattr(bpy.types.Scene, "designblender_simulation")
    assert not simulate.running()
    print(f"PACKAGE SMOKE PASSED: {len(mesh.rest)} points, {runner.steps} steps, {path.stat().st_size} byte GLB", flush=True)


main()
