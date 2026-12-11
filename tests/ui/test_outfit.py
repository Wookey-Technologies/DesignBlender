# SPDX-License-Identifier: Apache-2.0
import bpy
import numpy as np

from designblender.blender import animation, animation_cache, drape_record, outfit, shape_object, simulate, state, store
from outfit_samples import garments
from test_simulate import start, until


def snapshot(names):
    return [shape_object.read(shape_object.find(bpy.data.objects[name])).positions for name in names]


def test_outfit_list_and_all_drapes_undo_together(ui):
    roots, _ = garments()
    shirt, jacket = roots
    names = [root.name for root in roots]
    settings = bpy.context.scene.designblender_simulation
    settings.gravity, settings.stop_when_settled = False, False
    ui.area.ui_type = 'VIEW_3D'
    ui.area.spaces.active.show_region_ui = True
    yield
    sidebar = next(r for r in ui.area.regions if r.type == 'UI')
    sidebar.active_panel_category = 'DesignBlender'
    yield
    with ui.context():
        bpy.ops.ed.undo_push(message='Two garments')
        bpy.ops.designblender.other_garment('EXEC_DEFAULT', True, garment=shirt.name, action='MODE', mode='SIMULATE')
    yield
    assert jacket.designblender_other_garments[0].garment == shirt
    assert dict(outfit.choices(bpy.context.scene, jacket))[shirt] == 'SIMULATE'
    ui.screenshot('outfit-list')
    with ui.context():
        bpy.ops.ed.undo()
    yield
    jacket, shirt = bpy.data.objects[names[1]], bpy.data.objects[names[0]]
    assert dict(outfit.choices(bpy.context.scene, jacket))[shirt] == 'STILL'
    with ui.context():
        bpy.ops.ed.redo()
    yield
    jacket, shirt = bpy.data.objects[names[1]], bpy.data.objects[names[0]]
    assert jacket.designblender_other_garments[0].garment == shirt
    before = snapshot(names)
    with ui.context():
        bpy.ops.ed.undo_push(message='Before outfit drape')
    start(ui)
    runner = simulate._runner
    yield from until(lambda: runner.steps >= 90 or runner.state == 'failed', 'both garments')
    assert runner.state != 'failed', runner.error
    with ui.context():
        bpy.ops.designblender.stop_simulation()
    yield from until(lambda: not simulate.running(), 'outfit Stop')
    after = snapshot(names)
    assert all(np.max(np.abs(a-b)) > 1e-6 for a, b in zip(before, after)), 'a garment was not shown'
    for name in names:
        assert drape_record.read(shape_object.find(bpy.data.objects[name]).data) is not None
    with ui.context():
        bpy.ops.ed.undo()
    yield
    for actual, expected in zip(snapshot(names), before):
        np.testing.assert_array_equal(actual, expected)
    with ui.context():
        bpy.ops.ed.redo()
    yield
    for actual, expected in zip(snapshot(names), after):
        np.testing.assert_array_equal(actual, expected)
    settings = bpy.context.scene.designblender_simulation
    settings.gravity, settings.stop_when_settled = True, True


def test_outfit_animation_saves_and_undoes_both_caches(ui):
    roots, _ = garments()
    shirt, jacket = roots
    names = [root.name for root in roots]
    outfit.choose(jacket, shirt, 'SIMULATE')
    settings = bpy.context.scene.designblender_simulation
    settings.gravity, settings.start_frame, settings.end_frame = False, 1, 3
    ui.area.ui_type = 'VIEW_3D'
    with ui.context():
        bpy.ops.ed.undo_push(message='Before outfit animation')
        assert bpy.ops.designblender.simulate_animation('INVOKE_DEFAULT') == {'RUNNING_MODAL'}
    yield from until(lambda: not animation.running(), 'both animation caches')
    assert animation._message.startswith('Animation complete'), animation._message
    for name in names:
        saved = animation_cache.record(shape_object.find(bpy.data.objects[name]))
        assert saved and saved['end'] == 3
    with ui.context():
        bpy.ops.ed.undo()
    yield
    for name in names:
        assert animation_cache.record(shape_object.find(bpy.data.objects[name])) is None
    with ui.context():
        bpy.ops.ed.redo()
    yield
    for name in names:
        assert animation_cache.record(shape_object.find(bpy.data.objects[name]))['end'] == 3
    bpy.context.scene.designblender_simulation.gravity = True


def test_outfit_cached_shirt_stays_unchanged_and_jacket_retry_undoes(ui):
    roots, _ = garments()
    shirt, jacket = roots
    names = [root.name for root in roots]
    outfit.choose(jacket, shirt, 'SIMULATE')
    settings = bpy.context.scene.designblender_simulation
    settings.gravity, settings.start_frame, settings.end_frame = False, 1, 3
    ui.area.ui_type = 'VIEW_3D'
    with ui.context():
        bpy.ops.ed.undo_push(message='Before animated outfit')
        bpy.ops.designblender.simulate_animation('INVOKE_DEFAULT')
    yield from until(lambda: not animation.running(), 'recording the outfit')
    assert animation._message.startswith('Animation complete'), animation._message
    before = [shape_object.find(root)[animation_cache.PROPERTY] for root in roots]
    outfit.choose(jacket, shirt, 'STILL')
    with ui.context():
        bpy.ops.ed.undo_push(message='Before jacket retry')
        bpy.ops.designblender.simulate_animation('INVOKE_DEFAULT')
    yield from until(lambda: not animation.running(), 'jacket over the cached shirt')
    assert animation._message.startswith('Animation complete'), animation._message
    assert shape_object.find(shirt)[animation_cache.PROPERTY] == before[0]
    assert shape_object.find(jacket)[animation_cache.PROPERTY] != before[1]
    with ui.context():
        bpy.ops.ed.undo()
    yield
    for name, expected in zip(names, before):
        assert shape_object.find(bpy.data.objects[name])[animation_cache.PROPERTY] == expected
    bpy.context.scene.designblender_simulation.gravity = True
