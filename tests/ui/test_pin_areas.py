# SPDX-License-Identifier: Apache-2.0
import bpy
import numpy as np

from designblender.blender import animation_cache, cloth_view, finish_animation, finished_mesh, fit, pin_tools, pin_view, shape_object, state, store
from designblender.core import lines, pins
from test_cloth_drag import move, prepare


def test_pins_pattern_edges_and_line_one_undo_each(ui):
    ui.create(((-.2, -.1), (-.05, .1)), ((.05, -.1), (.2, .1)))
    root = state.root(bpy.context)
    g = store.load(root)
    line = lines.add_line(g, g.pieces[0].id, [(-.18, 0), (-.13, 0), (-.07, -.05)])
    store.save(root, g, 'Add internal line')
    ui.tool('edit_shape')
    yield
    yield from ui.click((-.14, .1))
    yield from ui.click((.11, .1), shift=True)
    edges = {piece.outline[2].id for piece in g.pieces}
    assert state.selection == edges, state.selection
    with ui.context():
        bpy.context.scene.designblender_pin.hold = 'body'
        bpy.ops.designblender.pin_paths(kind='edge')
    yield
    assert {pin.path for _, pin in pins.pins(ui.garment()) if pin.hold == 'body'} == edges
    ui.tool('edit_piece')
    yield
    yield from ui.click((-.15, 0))
    assert state.selection == {line}, state.selection
    with ui.context():
        bpy.context.scene.designblender_pin.hold = 'space'
        bpy.ops.designblender.pin_paths(kind='line')
    yield
    assert [p.path for p in ui.garment().pieces[0].pins] == [g.pieces[0].outline[2].id, line]
    ui.screenshot('pin-pattern')
    yield from ui.key('Z', ctrl=True)
    assert {pin.path for _, pin in pins.pins(ui.garment())} == edges
    yield from ui.key('Z', ctrl=True)
    assert not pins.pins(ui.garment())
    bpy.context.scene.designblender_pin.hold = 'space'


def gesture(ui, tool, points, cancel=False):
    ui.tool(tool)
    yield
    move(ui, (*points[0], 1))
    yield
    ui.send('LEFTMOUSE', 'PRESS')
    yield
    for point in points[1:]:
        move(ui, (*point, 1))
        yield
    if cancel:
        yield from ui.key('ESC')
    ui.send('LEFTMOUSE', 'RELEASE')
    yield


def test_pins_box_and_lasso_visible_cloth_cancel_toggle_clear_undo(ui):
    _, mesh, _ = prepare(ui, body=True)
    yield
    box = [(-.12, -.12), (.12, .12)]
    yield from gesture(ui, 'box_pin', box, cancel=True)
    assert not pins.pins(ui.garment())
    yield from gesture(ui, 'box_pin', box)
    piece = ui.garment().pieces[0]
    assert len(piece.pins) == 1
    assert len(piece.pins[0].area.loops) == 2, 'only the cube should leave a hole'
    ids = pins.vertices(piece, piece.pins[0], mesh)
    radius = np.abs(mesh.rest[ids] - .2).max(axis=1)
    assert len(ids) > 200 and radius.min() >= .059 and radius.max() < .122
    with ui.context():
        bpy.context.space_data.shading.show_xray = True
    yield from gesture(ui, 'lasso_pin', [(-.05, -.05), (.06, -.05), (0, .06), (-.05, -.05)])
    with ui.context():
        bpy.context.space_data.shading.show_xray = False
        assert len(pin_view.markers(bpy.context, ui.garment())) == 2
    piece = ui.garment().pieces[0]
    points = mesh.rest[pins.vertices(piece, piece.pins[1], mesh)] - .2
    assert len(points) > 20 and not ((points[:, 0] > .035) & (points[:, 1] > .03)).any()
    ui.screenshot('pin-areas')
    with ui.context():
        bpy.ops.designblender.edit_pin(action='TOGGLE')
        assert not ui.garment().pieces[0].pins[1].enabled
        assert len(pin_view.markers(bpy.context, ui.garment())) == 1
        bpy.ops.designblender.select_pin(pin_id=piece.pins[1].id)
        bpy.ops.designblender.edit_pin(action='TOGGLE')
        assert len(pins.pins(ui.garment())) == 2
        bpy.ops.designblender.edit_pin(action='CLEAR')
        assert not ui.garment().pieces[0].pins
    for enabled in (2, 1, 2, 1, 0):
        with ui.context():
            bpy.ops.ed.undo()
        yield
        assert len(pins.pins(ui.garment())) == enabled
    with ui.context():
        bpy.ops.wm.tool_set_by_id(name='builtin.select_box')


def test_pins_radius_edits_only_selected_spot(ui):
    prepare(ui)
    yield
    for x in (-.1, .1):
        move(ui, (x, 0, 1))
        yield
        yield from ui.key('P')
    with ui.context():
        settings = bpy.context.scene.designblender_pin
        settings.radius = 23
        assert abs(settings.radius - 23) < 1e-5
        assert [p.radius for _, p in pins.pins(ui.garment())] == [.01, .023]
        assert pin_tools.selection(bpy.context) == ui.garment().pieces[0].pins[1].id


def test_pins_lasso_after_fit_uses_the_shown_patch(ui):
    prepare(ui)
    yield
    root = state.root(bpy.context)
    with ui.context():
        shown = cloth_view.view(bpy.context, root)
        state.selection.add(shown.garment.pieces[0].outline[0].id)
        fit.keep(root, .8)
    yield
    yield from gesture(ui, 'lasso_pin', [(.14, -.05), (.175, -.05), (.175, .05), (.14, .05)])
    garment = store.load(root)
    mesh, world, _ = shape_object.starting_shape(root, garment)
    piece = garment.pieces[0]
    held = world[pins.vertices(piece, piece.pins[0], mesh)]
    assert len(held) > 20
    assert held[:, 0].min() >= .138 and held[:, 0].max() <= .177, held
    with ui.context():
        bpy.ops.wm.tool_set_by_id(name='builtin.select_box')


def test_pins_box_on_subdivided_finish_and_lasso_on_the_back(ui):
    _, mesh, _ = prepare(ui)
    yield
    root = state.root(bpy.context)
    with ui.context():
        finished_mesh.create(root, store.load(root))
        finished_mesh.show(root, True)
        assert root.designblender_finish.density == 1
        assert root.designblender_finish.thickness
        bpy.context.space_data.shading.show_xray = False
    yield
    yield from gesture(ui, 'box_pin', [(-.23, -.23), (.23, .23)])
    piece = ui.garment().pieces[0]
    assert len(pins.vertices(piece, piece.pins[0], mesh)) == len(mesh.rest)
    with ui.context():
        bpy.ops.designblender.edit_pin(action='CLEAR')
        bpy.ops.view3d.view_axis(type='BOTTOM')
    yield
    yield from gesture(ui, 'lasso_pin', [(-.09, -.09), (.09, -.09), (0, .09)])
    piece = ui.garment().pieces[0]
    held = mesh.rest[pins.vertices(piece, piece.pins[0], mesh)] - .2
    assert len(held) > 100 and np.max(np.abs(held)) < .10
    ui.screenshot('pin-finished-reverse')
    with ui.context():
        bpy.ops.wm.tool_set_by_id(name='builtin.select_box')


def test_pins_cancel_radius_and_move_restore_recorded_playback(ui):
    obj, _, positions = prepare(ui)
    yield
    move(ui, (0, 0, 1))
    yield
    yield from ui.key('P')
    root = state.root(bpy.context)
    before = root[store.PROPERTY]
    cache = animation_cache.writer(len(positions))
    cache.append(positions)
    cache.append(positions + (0, 0, .05))
    cache.close()
    animation_cache.attach(root, obj, cache, 1, [])
    yield
    with ui.context():
        settings = bpy.context.scene.designblender_pin
        radius = settings.radius
        settings.radius = radius + 5
        assert not animation_cache.enabled(obj)
        settings.radius = radius  # Blender sends the starting value on Esc.
    yield
    assert root[store.PROPERTY] == before and animation_cache.enabled(obj)
    assert obj.modifiers[animation_cache.MODIFIER].show_viewport
    np.testing.assert_allclose(animation_cache.positions(obj, 2), positions + (0, 0, .05), atol=1e-6)
    finish, _ = finish_animation.follow(root)
    saved = finish[animation_cache.PROPERTY]
    yield
    move(ui, (0, 0, 1))
    yield
    ui.send('LEFTMOUSE', 'PRESS')
    yield
    move(ui, (.08, .03, 1))
    yield
    assert not animation_cache.enabled(obj)
    yield from ui.key('ESC')
    ui.send('LEFTMOUSE', 'RELEASE')
    yield
    assert root[store.PROPERTY] == before and animation_cache.enabled(obj)
    np.testing.assert_allclose(animation_cache.positions(obj, 2), positions + (0, 0, .05), atol=1e-6)
    bpy.context.scene.frame_set(2)
    assert finish_animation.showing(root) and finish[animation_cache.PROPERTY] == saved
    assert finish_animation._WARNING not in root
