# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import tempfile

import bpy
import numpy as np

from designblender.blender import finished_mesh, pin_tools, pin_view, shape_object, simulate, state, store
from test_cloth_drag import move, prepare, press, stop
from test_simulate import start, until


def marks(ui):
    with ui.context():
        return pin_view.markers(bpy.context, *pin_tools.display(bpy.context))


def visible_marks(ui):
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2]/'build') as folder:
        with ui.context():
            bpy.ops.wm.redraw_timer(type='DRAW_WIN_SWAP', iterations=2)
            path = str(Path(folder, 'marks.png'))
            bpy.ops.screen.screenshot(filepath=path)
        image = bpy.data.images.load(path, check_existing=False)
        try:
            pixels = np.array(image.pixels[:]).reshape(image.size[1], image.size[0], 4)
            for _, _, screen in marks(ui):
                x, y = round(ui.region.x+screen[0]), round(ui.region.y+screen[1])
                patch = pixels[y-10:y+11, x-10:x+11, :3]
                dark = (patch.max(axis=2) < .25).sum()
                assert dark > 10, f'the pin mark was not drawn ({dark} dark pixels)'
        finally:
            bpy.data.images.remove(image)


def drag_pin(ui, delta):
    pin, point, _ = marks(ui)[0]
    move(ui, point)
    yield
    ui.send('LEFTMOUSE', 'PRESS')
    yield
    assert pin_tools.selection(bpy.context) == pin.id
    assert not simulate._runner or not simulate._runner._held, 'pin click grabbed the cloth'
    move(ui, point+delta)
    yield
    ui.send('LEFTMOUSE', 'RELEASE')
    yield


def remove_pin(ui):
    move(ui, marks(ui)[0][1], alt=True)
    yield
    move(ui, marks(ui)[0][1], alt=True)  # the running cloth can move between events
    ui.send('LEFTMOUSE', 'PRESS', alt=True)
    yield
    ui.send('LEFTMOUSE', 'RELEASE', alt=True)
    yield


def test_pins_stopped_p_key_move_kind_remove_and_undo(ui):
    prepare(ui)
    before = state.root(bpy.context)[store.PROPERTY]
    with ui.context():
        assert not bpy.ops.designblender.pin_hold.poll()
    yield
    move(ui, (0, 0, 1))
    yield
    yield from ui.key('P')
    pin = store.load(state.root(bpy.context)).pieces[0].pins[0]
    assert pin.target is None and pin.hold == 'space'
    assert len(marks(ui)) == 1
    with ui.context():
        assert bpy.ops.designblender.pin_hold.poll()
        bpy.ops.designblender.pin_hold(hold='body')
    yield
    assert marks(ui)[0][0].hold == 'body'
    yield from drag_pin(ui, np.array((.03, .02, 0)))
    pin = store.load(state.root(bpy.context)).pieces[0].pins[0]
    np.testing.assert_allclose(pin.target, (.03, .02, 1), atol=.003)
    np.testing.assert_allclose(marks(ui)[0][1], pin.target, atol=1e-6)
    moved = state.root(bpy.context)[store.PROPERTY]
    yield from remove_pin(ui)
    assert not store.load(state.root(bpy.context)).pieces[0].pins
    with ui.context():
        assert not bpy.ops.designblender.pin_hold.poll()
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert state.root(bpy.context)[store.PROPERTY] == moved
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert store.load(state.root(bpy.context)).pieces[0].pins[0].target is None
    with ui.context():
        bpy.ops.ed.undo()
        bpy.ops.ed.undo()
    yield
    assert state.root(bpy.context)[store.PROPERTY] == before


def test_pins_toolbar_add_and_both_kinds_are_visible(ui):
    prepare(ui)
    yield
    with ui.context():
        bpy.ops.wm.tool_set_by_id(name='designblender.add_pin_tool')
    move(ui, (-.08, 0, 1))
    yield
    ui.send('LEFTMOUSE', 'PRESS')
    yield
    ui.send('LEFTMOUSE', 'RELEASE')
    yield
    assert len(marks(ui)) == 1
    move(ui, (.08, 0, 1))
    yield
    yield from ui.key('P')
    with ui.context():
        bpy.ops.designblender.pin_hold(hold='body')
    yield
    assert {pin.hold for pin, _, _ in marks(ui)} == {'space', 'body'}
    root = state.root(bpy.context)
    finished_mesh.create(root, store.load(root))
    finished_mesh.show(root, True)
    yield
    assert len(marks(ui)) == 2
    move(ui, (0, .08, 1))
    yield
    yield from ui.key('P')
    assert len(marks(ui)) == 3, 'could not pin the finished garment'
    visible_marks(ui)
    ui.screenshot('pins')


def test_pins_drag_escape_and_undo_do_not_keep_stale_changes(ui):
    prepare(ui)
    yield
    move(ui, (0, 0, 1))
    yield
    yield from ui.key('P')
    saved = state.root(bpy.context)[store.PROPERTY]
    for cancel in ('ESC', 'undo'):
        move(ui, marks(ui)[0][1])
        yield
        ui.send('LEFTMOUSE', 'PRESS')
        yield
        move(ui, (.04, .03, 1))
        yield
        if cancel == 'ESC':
            yield from ui.key('ESC')
            assert state.root(bpy.context)[store.PROPERTY] == saved
        else:
            with ui.context():
                bpy.ops.ed.undo()
            yield
            restored = state.root(bpy.context)[store.PROPERTY]
            move(ui, (.06, .04, 1))
            yield
            ui.send('LEFTMOUSE', 'RELEASE')
            yield
            assert state.root(bpy.context)[store.PROPERTY] == restored


def test_pins_without_body_hold_gravity_and_selection_belongs_to_garment(ui):
    prepare(ui)
    yield
    move(ui, (0, 0, 1))
    yield
    yield from ui.key('P')
    with ui.context():
        bpy.ops.designblender.pin_hold(hold='body')
    root = state.root(bpy.context)
    other = store.create(bpy.context, store.load(root))
    bpy.context.scene.designblender.garment = other
    assert pin_tools.selection(bpy.context) is None
    bpy.context.scene.designblender.garment = root
    assert pin_tools.selection(bpy.context) is not None
    bpy.context.scene.designblender_simulation.gravity = True
    start(ui)
    runner = simulate._runner
    yield from until(lambda: runner.steps > 180, 'hanging from the pin')
    yield
    held = simulate._operator.data.pins[0]
    assert held.patch.center(simulate._operator.drag.positions)[2] > .99
    yield from stop(ui)


def test_pins_live_p_move_alt_remove_fit_and_single_drape_undo(ui):
    obj, mesh, before = prepare(ui)
    saved = state.root(bpy.context)[store.PROPERTY]
    yield
    start(ui)
    runner = simulate._runner
    yield from until(lambda: runner.state == 'settled', 'starting')
    yield from press(ui)
    move(ui, (.025, .02, 1))
    yield
    yield from ui.key('P')
    ui.send('LEFTMOUSE', 'RELEASE')
    yield
    assert not runner._held and simulate.running()
    assert len(simulate._operator.garment.pieces[0].pins) == 1
    assert state.root(bpy.context)[store.PROPERTY] == saved, 'pin inserted a document undo step'
    steps = runner.steps
    yield from until(lambda: runner.steps > steps+90, 'holding the pin')
    yield
    target = simulate._operator.garment.pieces[0].pins[0].target
    yield from drag_pin(ui, np.array((-.02, .025, 0)))
    moved = simulate._operator.garment.pieces[0].pins[0].target
    assert np.linalg.norm(np.array(target)-moved) > .015, (target, moved)
    yield from remove_pin(ui)
    assert not simulate._operator.garment.pieces[0].pins and simulate.running()
    point = shape_object.read(obj).positions[np.argmin(np.linalg.norm(mesh.rest-(.2, .2), axis=1))]
    yield from press(ui, point)
    yield from ui.key('P')
    ui.send('LEFTMOUSE', 'RELEASE')
    yield
    runner.set_fit(.95)
    yield from until(lambda: runner.rest_scale < .98, 'fitting')
    yield from stop(ui)
    root = state.root(bpy.context)
    final = root[store.PROPERTY]
    assert len(store.load(root).pieces[0].pins) == 1
    after = shape_object.read(shape_object.find(root)).positions
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert state.root(bpy.context)[store.PROPERTY] == saved
    np.testing.assert_allclose(shape_object.read(shape_object.find(state.root(bpy.context))).positions, before, atol=1e-6)
    with ui.context():
        bpy.ops.ed.redo()
    yield
    assert state.root(bpy.context)[store.PROPERTY] == final
    np.testing.assert_allclose(shape_object.read(shape_object.find(state.root(bpy.context))).positions, after, atol=1e-6)
