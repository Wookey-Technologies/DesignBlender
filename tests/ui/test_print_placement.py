# SPDX-License-Identifier: Apache-2.0
import math

import bpy
import numpy as np

from designblender.blender import fabric_look, pattern_editor, state, store
from designblender.core import editing, fabrics, sewing
from designblender.core.document import Span
from test_fabric_panels import _open_sidebar


def test_place_print_drag_turn_match_cancel_and_undo(ui):
    ui.create(((-.31, -.17), (-.05, .17)), ((.05, -.17), (.31, .17)))
    root = state.root(bpy.context)
    g = store.load(root)
    a, b = g.pieces
    a.name, b.name = 'Left front', 'Right front'
    a.layout.rotation = .24
    seam = sewing.add_seam(g, [Span(a.outline[1].id)], [Span(b.outline[3].id, 1., 0.)])
    g.fabrics[0].color = (1., 1., 1.)
    image = bpy.data.images.new('Twill', 64, 32)
    pixels = np.ones((32, 64, 4), np.float32)
    pixels[:10, :, :3] = (.06, .18, .32)
    pixels[:, 12:18, :3] *= (.95, .24, .15)
    image.pixels.foreach_set(pixels.ravel())
    image.update()
    mat = fabric_look.ensure(root, g.fabrics[0])
    fabric_look.set_image(mat, image)
    store.save(root, g)
    with ui.context():
        bpy.ops.ed.undo_push(message='Print ready')
        bpy.ops.designblender.frame_pattern(everything=True)
        bpy.ops.designblender.choose_pattern_tool(tool='place_print')
        assert pattern_editor.active_tool(bpy.context).idname == 'designblender.place_print_tool'
    yield
    saved = root[store.PROPERTY]
    start, end, turn = editing.to_table(a, [[.07, 0], [.10, -.012], [0, .07]])
    ui.move(start)
    yield
    ui.send('LEFTMOUSE', 'PRESS')
    yield
    ui.screenshot('start_print')
    batches = pattern_editor._cache[1]
    fixed = pattern_editor._texture_batches[b.id][1]
    ui.move(end)
    yield
    assert root[store.PROPERTY] == saved
    np.testing.assert_allclose(fabrics.print_frame(ui.garment().piece(a.id)), [.03, -.012, 0], atol=.002)
    ui.screenshot('moving_print')
    assert pattern_editor._cache[1] is batches, 'A print drag rebuilt the pattern'
    assert pattern_editor._texture_batches[b.id][1] is fixed
    assert abs(pattern_editor._texture_batches[a.id][0][3][0] - .03) < .002
    ui.send('LEFTMOUSE', 'RELEASE')
    yield
    translated = root[store.PROPERTY]
    assert translated != saved
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert state.root(bpy.context)[store.PROPERTY] == saved
    with ui.context():
        bpy.ops.ed.redo()
    yield
    assert state.root(bpy.context)[store.PROPERTY] == translated
    yield from ui.drag(start, turn, shift=True, ctrl=True)
    rotated = state.root(bpy.context)[store.PROPERTY]
    np.testing.assert_allclose(fabrics.print_frame(ui.garment().piece(a.id)), [.012, .03, math.pi/2], atol=.002)
    assert ui.garment().piece(a.id).grain == 0
    ui.move(start)
    yield
    ui.send('LEFTMOUSE', 'PRESS')
    yield
    ui.move(end)
    yield
    yield from ui.key('ESC')
    ui.send('LEFTMOUSE', 'RELEASE')
    yield
    assert state.root(bpy.context)[store.PROPERTY] == rotated
    assert state._preview is None
    yield from _open_sidebar(ui)
    with ui.context():
        bpy.ops.designblender.frame_pattern(everything=True)
    yield
    ui.screenshot('print_fields')
    state.selection.clear()
    state.selection.add(seam.id)
    ui.tool('edit_seam')
    yield
    ui.move((0., 0.))
    yield
    with ui.context():
        assert bpy.ops.designblender.match_print('INVOKE_DEFAULT', True, seam_id=seam.id) == {'RUNNING_MODAL'}
    yield
    ui.screenshot('match_print')
    yield from ui.key('RET')
    yield
    assert abs(ui.garment().piece(a.id).print_angle - math.pi/2) < .002
    assert abs(ui.garment().piece(b.id).print_angle - math.pi/2) < .002
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert state.root(bpy.context)[store.PROPERTY] == rotated


def test_place_print_escape_keeps_finished_playback(ui):
    from animation_samples import playback
    from designblender.blender import animation_cache, finish_animation, shape_object
    from designblender.core.document import Placement

    g = ui.create(((-.15, -.15), (.15, .15)))
    root = state.root(bpy.context)
    g.particle_distance = .04
    g.pieces[0].placement = Placement()
    store.save(root, g)
    cloth = shape_object.sync(root, g)
    fabric_look.set_image(fabric_look.material(root, g.default_fabric), bpy.data.images.new('Print', 8, 8))
    bpy.context.scene.designblender.body = None
    playback(root, cloth)
    finish, _ = finish_animation.follow(root)
    before = root[store.PROPERTY], cloth[animation_cache.PROPERTY], finish[animation_cache.PROPERTY]
    ui.tool('place_print')
    yield
    ui.move((0, 0))
    yield
    ui.send('LEFTMOUSE', 'PRESS')
    yield
    ui.move((.04, 0))
    yield
    assert ui.garment().pieces[0].print_x > .03
    yield from ui.key('ESC')
    ui.send('LEFTMOUSE', 'RELEASE')
    yield
    bpy.context.scene.frame_set(2)
    assert finish_animation.showing(root)
    assert before == (root[store.PROPERTY], cloth[animation_cache.PROPERTY], finish[animation_cache.PROPERTY])


def test_place_print_during_simulation_keeps_the_same_run(ui):
    from designblender.blender import fit_map, seam_view, simulate
    from test_simulate import set_up, start, until

    set_up(.04)
    state.selection.add(ui.garment().pieces[0].id)
    settings = bpy.context.scene.designblender_fit_map
    previous = settings.mode
    settings.mode = 'ALONG'
    start(ui)
    try:
        yield from until(lambda: simulate._runner and simulate._runner.steps > 2, 'cloth moving')
        runner = simulate._runner
        bpy.context.window_manager.designblender_fit = 96
        display = simulate._operator.fit_display
        sewing = simulate._operator.sewing
        yield from until(lambda: display.scale < 1, 'a fitted frame')
        assert display.prepare(settings)
        values = display.values.copy()
        bpy.context.scene.designblender_fabric.piece_print_angle = .36
        assert seam_view.current(bpy.context) is sewing
        assert fit_map.current(bpy.context) is display and not display.stopped
        assert display.prepare(settings)
        np.testing.assert_array_equal(display.values, values)
        steps = runner.steps
        with ui.context():
            assert simulate._operator._changed(bpy.context) is None
        yield from until(lambda: runner.steps > steps + 2 or not simulate.running(), 'continued drape')
        assert simulate._runner is runner
        assert seam_view.current(bpy.context) is sewing
        assert fit_map.current(bpy.context) is display
    finally:
        if simulate.running():
            with ui.context():
                bpy.ops.designblender.stop_simulation()
            yield from until(lambda: not simulate.running(), 'stopping simulation')
        bpy.context.scene.designblender_simulation.floor = True
        settings.mode = previous
    assert abs(store.load(state.root(bpy.context)).pieces[0].print_angle - .36) < 1e-6
