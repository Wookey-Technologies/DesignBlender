# SPDX-License-Identifier: Apache-2.0
import bpy
import numpy as np

from designblender.blender import simulate, state, store, tack_tools, tack_view
from test_cloth_drag import move, prepare
from test_simulate import shape, start, until


def saved():
    return store.load(state.root(bpy.context))


def marks(ui):
    with ui.context():
        root, garment, mesh, positions = tack_view.shown(bpy.context)[0]
        return tack_view.markers(bpy.context, garment, mesh, positions, root)


def click(ui, point, **modifiers):
    move(ui, point, **modifiers)
    yield
    ui.send('LEFTMOUSE', 'PRESS', **modifiers)
    yield
    ui.send('LEFTMOUSE', 'RELEASE', **modifiers)
    yield


def use_tool(ui):
    with ui.context():
        bpy.ops.wm.tool_set_by_id(name='designblender.tack_tool')


def test_tack_a_corner_to_the_middle_select_edit_delete_and_undo(ui):
    prepare(ui)
    before = state.root(bpy.context)[store.PROPERTY]
    use_tool(ui)
    yield
    sidebar = next(r for r in ui.area.regions if r.type == 'UI')
    sidebar.active_panel_category = 'DesignBlender'
    ui.area.spaces.active.show_region_ui = True
    yield from click(ui, (-.18, -.18, 1))
    assert tack_view.pending is not None and not saved().tacks
    move(ui, (-.1, -.1, 1))
    yield
    ui.screenshot('tack_pending')
    yield from click(ui, (-.05, -.05, 1))
    garment = saved()
    tack, = garment.tacks
    ends = [tuple(point.position) for point in garment.pieces[0].tack_points]
    np.testing.assert_allclose(ends, ((.02, .02), (.15, .15)), atol=.003)
    assert tack.side == 'front' and tack.length == 0 and tack_view.pending is None
    (_, places, _), = marks(ui)
    np.testing.assert_allclose(places, ((-.18, -.18, 1), (-.05, -.05, 1)), atol=.003)
    with ui.context():
        bpy.context.scene.designblender_tacks.length = 12
        assert bpy.ops.designblender.tack_command(action='BACK', tack_id=tack.id) == {'FINISHED'}
    assert np.isclose(saved().tacks[0].length, .012) and saved().tacks[0].side == 'back'
    yield
    ui.screenshot('tack_selected')
    # Choosing it again by its line, then removing it.
    tack_tools.selected = None
    yield from click(ui, (-.115, -.115, 1))
    assert tack_tools.selected == (state.root(bpy.context).name, tack.id)
    assert len(saved().tacks) == 1, 'selecting a tack started another'
    yield from click(ui, (-.115, -.115, 1), alt=True)
    assert not saved().tacks and not saved().pieces[0].tack_points
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert len(saved().tacks) == 1
    while saved().tacks:
        with ui.context():
            bpy.ops.ed.undo()
        yield
    assert state.root(bpy.context)[store.PROPERTY] == before


def test_the_same_place_twice_tacks_to_the_body_beneath_and_escape_cancels(ui):
    prepare(ui)
    bpy.ops.mesh.primitive_cube_add(size=.2, location=(0, 0, .88))
    bpy.context.scene.designblender.body = bpy.context.object
    bpy.ops.ed.undo_push(message='Body')
    use_tool(ui)
    yield
    yield from click(ui, (.05, 0, 1))
    yield from ui.key('ESC')
    assert tack_view.pending is None and not saved().tacks
    yield from click(ui, (.05, 0, 1))
    yield from click(ui, (.05, 0, 1))
    tack, = saved().tacks
    assert tack.b is None and tack.body is not None
    np.testing.assert_allclose(tack.body.position, (.05, 0, .98), atol=.003)
    yield from click(ui, (.15, .15, 1))
    yield from click(ui, (.15, .15, 1))  # nothing lies beneath here
    assert len(saved().tacks) == 1 and tack_view.pending is not None
    yield from ui.key('ESC')
    bpy.context.scene.designblender_simulation.gravity = False
    start(ui)
    yield from until(lambda: simulate._runner and simulate._runner.steps > 60, 'the tack')
    yield
    (_, places, _), = marks(ui)  # they follow the running drape
    assert np.linalg.norm(places[0] - places[1]) < .008, places
    with ui.context():
        assert not bpy.ops.designblender.add_tack.poll()
        assert not bpy.ops.designblender.tack_command.poll()
        bpy.ops.designblender.stop_simulation()
    yield from until(lambda: not simulate.running(), 'stopping')
    assert shape().positions[:, 2].min() < .999
