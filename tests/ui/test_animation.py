# SPDX-License-Identifier: Apache-2.0
import bpy
import numpy as np

from designblender.blender import animation, animation_cache, shape_object, state
from test_simulate import set_up, until


def start(ui, end=8):
    set_up(.05)
    settings = bpy.context.scene.designblender_simulation
    settings.gravity = False
    settings.start_frame, settings.end_frame = 1, end
    target = bpy.context.scene.designblender.body
    target.keyframe_insert('location', frame=1)
    target.location.x = .012
    target.keyframe_insert('location', frame=end)
    bpy.context.scene.frame_set(1)
    ui.area.ui_type = 'VIEW_3D'
    with ui.context():
        bpy.ops.ed.undo_push(message='Before animation')
        assert bpy.ops.designblender.simulate_animation('INVOKE_DEFAULT') == {'RUNNING_MODAL'}


def cloth():
    return shape_object.find(state.root(bpy.context))


def test_animation_frame_to_drape_is_one_undo_step(ui):
    start(ui)
    yield from until(lambda: not animation.running(), 'animation frames')
    assert animation._message.startswith('Animation complete'), animation._message
    obj = cloth()
    before = shape_object.read(obj).positions
    bpy.context.scene.frame_set(4)
    expected = animation_cache.positions(obj, 4)
    with ui.context():
        assert bpy.ops.designblender.animation_drape('EXEC_DEFAULT', True) == {'FINISHED'}
    yield
    assert animation_cache.record(cloth())['stale']
    assert np.allclose(shape_object.read(cloth()).positions, expected, atol=1e-6)
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert not animation_cache.record(cloth())['stale'], 'one Undo did not restore playback'
    assert np.allclose(shape_object.read(cloth()).positions, before, atol=1e-6)
    with ui.context():
        bpy.ops.ed.redo()
    yield
    assert animation_cache.record(cloth())['stale']
    assert np.allclose(shape_object.read(cloth()).positions, expected, atol=1e-6)


def test_animation_escape_keeps_completed_frames_and_clear_undoes(ui):
    start(ui, end=100)
    yield from until(lambda: animation._job and animation._job.completed >= 3, 'completed frames')
    yield from ui.key('ESC')
    yield from until(lambda: not animation.running(), 'stopping animation')
    assert animation._message.startswith('Stopped'), animation._message
    saved = animation_cache.record(cloth())
    assert 3 <= saved['end'] < 100, saved
    with ui.context():
        assert bpy.ops.designblender.clear_animation('EXEC_DEFAULT', True) == {'FINISHED'}
    yield
    assert animation_cache.record(cloth()) is None
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert animation_cache.record(cloth()) == saved


def test_animation_panel_shows_progress(ui):
    start(ui, end=100)
    ui.area.spaces.active.show_region_ui = True
    yield
    sidebar = next(r for r in ui.area.regions if r.type == 'UI')
    sidebar.active_panel_category = 'DesignBlender'
    for _ in range(5):
        yield
    ui.screenshot('animation')
    with ui.context():
        bpy.ops.designblender.stop_simulation()
    yield from until(lambda: not animation.running(), 'Stop button')


def test_animation_undo_stops_the_worker_and_keeps_restored_data(ui):
    start(ui, end=100)
    before = shape_object.read(cloth()).positions
    job = animation._job
    yield from until(lambda: job.completed >= 2, 'frames before Undo')
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert not animation.running() and not job.runner.alive()
    assert job.timer is None
    assert animation_cache.record(cloth()) is None
    assert np.allclose(shape_object.read(cloth()).positions, before, atol=1e-6)
    for _ in range(5):
        yield
    assert animation_cache.record(cloth()) is None, 'the worker overwrote Undo'
