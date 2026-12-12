# SPDX-License-Identifier: Apache-2.0
"""Saving the Blender file while Simulate runs."""
from pathlib import Path
import tempfile
from types import SimpleNamespace

import bpy
import numpy as np

from designblender.blender import drape_record, outfit, pin_tools, shape_object, simulate, state, store
from designblender.blender.delaunay import cdt
from designblender.core import meshing, pins
from outfit_samples import garments
from test_resize import _scene
from test_simulate import set_up, start, until


def save_and_read(ui):
    """Save a copy now and return each garment as the file holds it, by name."""
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder, 'saved.blend'))
        with ui.context():
            assert bpy.ops.wm.save_as_mainfile(filepath=path, copy=True) == {'FINISHED'}
        with bpy.data.libraries.load(path) as (found, wanted):
            names = list(found.objects)
            wanted.objects = list(names)  # Blender replaces these names with the objects
        loaded = list(wanted.objects)
        result = {}
        for name, root in zip(names, loaded):
            if store.is_root(root):
                cloth = shape_object.find(root)
                result[name] = SimpleNamespace(garment=store.load(root), shape=shape_object.read(cloth),
                    topology=cloth.data[shape_object._TOPOLOGY], body=drape_record.read(cloth.data))
        for obj in loaded:
            bpy.data.objects.remove(obj, do_unlink=True)
        return result


def stop(ui):
    with ui.context():
        bpy.ops.designblender.stop_simulation()
    yield from until(lambda: not simulate.running(), 'Stop after saving')


def free_drape():
    settings = bpy.context.scene.designblender_simulation
    settings.gravity, settings.stop_when_settled = False, False


def tidy():
    settings = bpy.context.scene.designblender_simulation
    settings.gravity, settings.stop_when_settled = True, True


def same_after_stop(saved, root):
    """The file must hold what Stop would have kept, with a matching mesh."""
    shape, kept = shape_object.read(shape_object.find(root)), store.load(root)
    for garment in (saved.garment, kept):
        for piece in garment.pieces:
            piece.placement = None  # follows the middle of the cloth, which moved on
    assert saved.garment == kept, 'the saved pattern differs from the one Stop keeps'
    np.testing.assert_array_equal(saved.shape.rest, shape.rest)
    assert saved.topology == shape_object.topology_stamp(meshing.build(saved.garment, cdt))


def test_saving_during_fit_keeps_the_reached_size_and_continues(ui):
    root, _ = _scene()
    free_drape()
    before, text = shape_object.read(shape_object.find(root)), root[store.PROPERTY]
    with ui.context():
        bpy.ops.ed.undo_push(message='Before Fit')
    start(ui)
    runner = simulate._runner
    bpy.context.window_manager.designblender_fit = 115
    yield from until(lambda: runner.shown_scale > 1.05, 'part of the Fit')
    reached = runner.shown_scale
    cloth = shape_object.find(root)
    shown, running_rest = shape_object.read(cloth).positions, shape_object.read(cloth).rest
    saved = save_and_read(ui)[root.name]
    assert 1.05 < reached < 1.15
    np.testing.assert_allclose(saved.shape.rest, before.rest * reached, atol=1e-7)
    np.testing.assert_allclose(saved.shape.positions, shown, atol=1e-6)
    assert saved.topology == shape_object.topology_stamp(meshing.build(saved.garment, cdt))
    # The run goes on from the size it started with, as if nothing was saved.
    assert root[store.PROPERTY] == text
    np.testing.assert_array_equal(shape_object.read(cloth).rest, running_rest)
    assert drape_record.read(cloth.data) is None
    steps = runner.steps
    yield from until(lambda: runner.shown_scale == 1.15 and runner.steps > steps, 'the rest of the Fit')
    assert simulate._runner is runner, 'saving stopped the simulation'
    saved = save_and_read(ui)[root.name]
    yield from stop(ui)
    root = state.root(bpy.context)
    same_after_stop(saved, root)
    np.testing.assert_allclose(saved.shape.rest, before.rest * 1.15, atol=1e-7)
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert state.root(bpy.context)[store.PROPERTY] == text, 'saving added an undo step'
    tidy()


def test_saving_a_fabric_change_during_hanging_keeps_fit_and_one_undo(ui):
    import threading
    from unittest.mock import patch
    from designblender.blender import fabric_panels
    from designblender.solver import sansar_clothfit

    root, _ = _scene()
    text = root[store.PROPERTY]
    rest = shape_object.read(shape_object.find(root)).rest
    free_drape()
    with ui.context():
        bpy.ops.ed.undo_push(message='Before changing fabric')
    ready, resume = threading.Event(), threading.Event()
    solve = sansar_clothfit._Simulation.hang

    def hold(simulation, count):
        ready.set()
        resume.wait()
        return solve(simulation, count)

    try:
        with patch.object(sansar_clothfit._Simulation, 'hang', hold):
            start(ui)
            first = simulate._runner
            bpy.context.window_manager.designblender_fit = 110
            bpy.context.scene.designblender_simulation.stop_when_settled = True
            yield from until(lambda: ready.is_set() and first.shown_scale == 1.10, 'hanging at 110%')
            bpy.context.scene.designblender_fabric.fabric_bend_warp += 12
            fabric_panels._forget_field_edit()
            saved = save_and_read(ui)[root.name]
            np.testing.assert_allclose(saved.shape.rest, rest * 1.10, atol=1e-7)
            resume.set()
        yield from until(lambda: not simulate.running(), 'settling with the new fabric')
        assert 'Pattern fitted to 110%' in simulate.summary(bpy.context)
        same_after_stop(saved, root)
        with ui.context():
            bpy.ops.ed.undo()
        yield
        assert state.root(bpy.context)[store.PROPERTY] == text
    finally:
        resume.set()
        if simulate.running():
            yield from stop(ui)
        tidy()


def test_saving_during_simulate_keeps_the_drape_body_and_new_pins(ui):
    set_up(distance=.04)
    root = state.root(bpy.context)
    settings = bpy.context.scene.designblender_simulation
    settings.stop_when_settled = False
    start(ui)
    runner = simulate._runner
    yield from until(lambda: runner.shown_steps > 30, 'the first steps')
    operator = simulate._operator
    garment = store.load(root)
    piece = garment.pieces[0]
    pins.add(garment, piece.id, tuple(np.mean(list(piece.points.values()), axis=0)), radius=.02, target=(0, -.3, .9))
    pin_tools.save(bpy.context, garment)
    shown = shape_object.read(shape_object.find(root)).positions
    saved = save_and_read(ui)[root.name]
    np.testing.assert_allclose(saved.shape.positions, shown, atol=1e-6)
    assert len(saved.garment.pieces[0].pins) == 1, 'the pin added in this run is missing from the file'
    assert saved.body is not None, 'the file does not say which body shaped the drape'
    assert operator.pins_changed and not store.load(root).pieces[0].pins
    assert simulate._runner is runner
    yield from stop(ui)
    root = state.root(bpy.context)
    assert len(store.load(root).pieces[0].pins) == 1
    same_after_stop(saved, root)
    tidy()


def test_saving_an_outfit_fits_every_moving_garment(ui):
    roots, _ = garments()
    shirt, jacket = roots
    names = [root.name for root in roots]
    outfit.choose(jacket, shirt, 'SIMULATE')
    before = {name: shape_object.read(shape_object.find(bpy.data.objects[name])).rest for name in names}
    texts = [root[store.PROPERTY] for root in roots]
    free_drape()
    start(ui)
    runner = simulate._runner
    bpy.context.window_manager.designblender_fit = 103
    yield from until(lambda: runner.shown_scale > 1.01 or runner.state == 'failed', 'fitting both garments')
    assert runner.state != 'failed', runner.error
    reached = runner.shown_scale
    saved = save_and_read(ui)
    for name in names:
        np.testing.assert_allclose(saved[name].shape.rest, before[name] * reached, atol=1e-7)
    assert [root[store.PROPERTY] for root in roots] == texts
    yield from stop(ui)
    tidy()
