# SPDX-License-Identifier: Apache-2.0
"""Drafting tools through real mouse, keyboard, menus and undo."""
import bpy
import numpy as np

from designblender.blender import pattern_editor, shape_object, state, store, tack_body, tack_view
from designblender.core import curves, document, editing, lines, picking, sewing, sizes, symmetry, tacks
from test_shape_tools import end_drag, saved, start_drag, undo_redo


def create(ui, current='M', count=1):
    ui.create(*[((-.2 + i * .65, -.15 + i * .08), (.2 + i * .65, .2 + i * .08)) for i in range(count)])
    root = state.root(bpy.context)
    root.location, root.rotation_euler, root.scale = (1, -2, .5), (.2, -.3, .4), (1.2, 1.2, 1.2)
    g = store.load(root)
    sizes.rename(g, g.base_size, 'M')
    sizes.from_percent(g, {'S': 90, 'L': 110})
    sizes.switch(g, current)
    store.save(root, g, undo_message='Three sizes')
    state.garment(bpy.context)
    with ui.context():
        bpy.ops.designblender.frame_pattern(everything=True)
        bpy.ops.view2d.zoom_out()
    return g


def check(ui):
    g = ui.garment()
    assert len(g.sizes) == 3
    for size in g.sizes:
        document.validate(sizes.at_size(g, size.name))
    return g


def menu(ui, index):
    with ui.context():
        bpy.ops.wm.call_menu(name='DESIGNBLENDER_MT_drafting')
    yield
    yield from ui.key('HOME')
    for _ in range(index):
        yield from ui.key('DOWN_ARROW')
    yield from ui.key('RET')
    yield


def test_drafting_flip_moves_body_tack_ends_with_sewn_cloth_and_undo(ui):
    from mathutils import Euler
    from test_placement_tools import _setup_3d_view
    garment = ui.create(((-.1, -.15), (.1, .15)), ((.3, -.15), (.5, .15)))
    root = state.root(bpy.context)
    a, b = garment.pieces
    turn = tuple(Euler((np.pi / 2, 0, 0)).to_quaternion())
    a.placement = document.Placement(location=(.3, .24, .9), rotation=turn)
    b.placement = document.Placement(location=(.3, .24, .6), rotation=turn)
    garment.seams.append(document.Seam(garment.new_id('seam'),
        [document.Span(a.outline[0].id)], [document.Span(b.outline[2].id, 1, 0)]))
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, .75))
    body = bpy.context.object
    body.name = 'Tack body'
    body.scale = (.4, .3, .8)
    bpy.context.scene.designblender.body = body
    bpy.context.view_layer.update()
    fingerprint, points, triangles = tack_body.surface(bpy.context, body)
    face = triangles[np.argmax(points[triangles].mean(axis=1)[:, 0])]
    target = points[face].mean(axis=0)
    anchor = tack_body.make(root, fingerprint, face, (1/3, 1/3, 1/3), target)
    tack = tacks.add(garment, a.id, (.04, .02), body=anchor, length=.01)
    store.save(root, garment, undo_message='Sewn cloth and body tack')
    shape_object.sync(root, garment)
    state.selection.update((a.id, b.id))
    yield from _setup_3d_view(ui, target=(0, 0, .75), distance=1.8)
    body.select_set(False)
    with ui.context():
        bpy.ops.ed.undo_push(message='Ready tack flip')
    yield
    ui.screenshot('flip_tack_before')
    before = saved()
    ui.at = (ui.region.x + 400, ui.region.y + 300)
    yield from menu(ui, 4)
    yield
    after_shape = shape_object.read(shape_object.find(state.root(bpy.context))).positions.copy()
    with ui.context():
        marks = tack_view.markers(bpy.context, ui.garment())
    assert len(marks) == 1
    assert marks[0][0].id == tack.id
    np.testing.assert_allclose(marks[0][1][1], target * (-1, 1, 1), atol=2e-7)
    assert marks[0][1][0, 0] < 0
    ui.screenshot('flip_tack_after')
    yield from undo_redo(ui, before)
    np.testing.assert_allclose(shape_object.read(shape_object.find(state.root(bpy.context))).positions,
                               after_shape, atol=2e-7)


def test_drafting_round_drag_typed_multiple_corners_all_sizes_undo_escape(ui):
    for current in ('M', 'S', 'L'):
        g = create(ui, current)
        p = g.pieces[0]
        a, b = [editing.to_table(p, p.points[e.start]) for e in p.outline[:2]]
        ui.tool('edit_shape')
        yield
        yield from ui.click(a)
        yield from ui.click(b, shift=True)
        assert len(state.selection) == 2
        ui.tool('round_corner')
        yield
        before = saved()
        yield from start_drag(ui, a, a + (.03, .03))
        assert state._preview is not None
        assert len(ui.garment().pieces[0].outline) == 6
        ui.screenshot('drafting_round_preview_' + current)
        yield from ui.key('ESC')
        yield from end_drag(ui)
        assert saved() == before and state._preview is None
        yield from start_drag(ui, a, a + (.03, .03))
        yield from ui.type('3')
        yield from end_drag(ui)
        assert len(check(ui).pieces[0].outline) == 6
        ui.screenshot('drafting_round_result_' + current)
        yield from undo_redo(ui, before)


def test_drafting_round_limits_typed_radius_and_draws_plain_message(ui):
    create(ui)
    ui.tool('round_corner')
    yield
    a = np.array([-.2, -.15])
    before = saved()
    yield from start_drag(ui, a, a + (.02, .02))
    yield from ui.type('200')
    assert state._preview is not None
    assert 'limited' in state.overlay.labels[0][1]
    ui.screenshot('drafting_round_limit')
    yield from ui.key('RET')
    yield from end_drag(ui)
    assert len(check(ui).pieces[0].outline) == 5
    yield from undo_redo(ui, before)


def test_drafting_divide_menu_dialog_cancel_and_undo(ui):
    create(ui)
    ui.tool('edit_shape')
    yield
    yield from ui.click((0, -.15))
    before = saved()
    yield from ui.key('RIGHTMOUSE')
    ui.screenshot('drafting_context_menu')
    yield from ui.key('ESC')
    yield from menu(ui, 1)
    ui.screenshot('drafting_divide_dialog')
    yield from ui.key('ESC')
    assert saved() == before
    yield from menu(ui, 1)
    yield from ui.key('RET')
    yield
    assert len(check(ui).pieces[0].outline) == 5
    ui.screenshot('drafting_divide_result')
    yield from undo_redo(ui, before)


def test_drafting_extend_trim_preview_cancel_and_undo_all_sizes(ui):
    for current in ('M', 'S', 'L'):
        create(ui, current)
        root = state.root(bpy.context)
        g = store.load(root)
        p = g.pieces[0]
        wall = lines.add_line(g, p.id, [(.08, -.06), (.08, .12)])
        post = lines.add_line(g, p.id, [(-.08, .03), (.01, .03)])
        store.save(root, g, undo_message='Internal lines')
        state.garment(bpy.context)
        ui.tool('edit_piece')
        ui.move((.009, .03))
        yield
        before = saved()
        # Start from the menu so the preview is visible before accepting a click.
        yield from menu(ui, 2)
        ui.move((.009, .03))
        yield
        assert state._preview is not None
        ui.screenshot('drafting_extend_preview_' + current)
        yield from ui.key('ESC')
        assert saved() == before and state._preview is None
        ui.tool('extend_line')
        yield
        yield from ui.click((.009, .03))
        after = check(ui)
        assert len(after.pieces[0].lines[0].edges) == 2
        yield from undo_redo(ui, before)
        ui.tool('edit_piece')
        ui.move((.08, .11))
        yield
        before = saved()
        yield from menu(ui, 3)
        ui.move((.08, .11))
        yield
        assert state._preview is not None
        ui.screenshot('drafting_trim_preview_' + current)
        yield from ui.key('ESC')
        assert saved() == before
        ui.tool('trim_line')
        yield
        yield from ui.click((.08, .11))
        assert len(check(ui).pieces[0].lines[0].edges) == 1
        ui.screenshot('drafting_trim_result_' + current)
        yield from undo_redo(ui, before)


def test_drafting_flip_align_distribute_menus_undo_and_3d_unchanged_for_layout(ui):
    create(ui, count=3)
    root = state.root(bpy.context)
    g = store.load(root)
    # Make the first piece visibly asymmetric, with a grain direction.
    p = g.pieces[0]
    editing.transform_points(g, [p.outline[2].start], (-.05, 0))
    p = g.pieces[0]
    p.grain = .3
    for i, piece in enumerate(g.pieces):
        piece.placement = document.Placement(location=(i * .7, 0, 0))
    store.save(root, g, undo_message='Placed panels')
    shape_object.sync(root, g)
    ui.tool('edit_piece')
    yield
    yield from ui.click((0, 0))
    before = saved()
    ui.move((0, 0))
    yield
    for index in (4, 5):
        before = saved()
        yield from menu(ui, index)
        check(ui)
        assert saved() != before
        ui.screenshot('drafting_flip_' + str(index))
        yield from undo_redo(ui, before)
    yield from ui.click((.65, .1), shift=True)
    yield from ui.click((1.3, .2), shift=True)
    assert len(state.selection) == 3, state.selection
    old = shape_object.read(shape_object.find(state.root(bpy.context))).positions.copy()
    for index in range(6, 14):
        before = saved()
        yield from menu(ui, index)
        check(ui)
        np.testing.assert_array_equal(shape_object.read(shape_object.find(state.root(bpy.context))).positions, old)
        ui.screenshot('drafting_layout_' + str(index))
        if saved() != before:
            yield from undo_redo(ui, before)


def test_drafting_flip_requires_all_sewn_sides_of_a_moving_symmetric_front(ui):
    for current in ('M', 'S', 'L'):
        create(ui, current, count=3)
        root = state.root(bpy.context)
        g = store.load(root)
        front, left, right = g.pieces
        symmetry.make_symmetric(g, front.id)
        front, left, right = g.pieces
        for a, b in ((front.outline[3], left.outline[1]), (front.outline[1], right.outline[3])):
            sewing.add_seam(g, [document.Span(a.id)], [document.Span(b.id)])
        for i, p in enumerate(g.pieces):
            p.placement = document.Placement(location=(i*.7, 0, 0))
        store.save(root, g, undo_message='Sewn front')
        obj = shape_object.sync(root, g)
        positions = shape_object.read(obj).positions.copy()
        state.garment(bpy.context)
        ui.tool('edit_piece')
        yield
        yield from ui.click((0, 0))
        yield from ui.click((.65, .1), shift=True)
        assert state.selection == {front.id, left.id}
        before = saved()
        yield from menu(ui, 4)
        assert saved() == before
        np.testing.assert_array_equal(shape_object.read(obj).positions, positions)
        ui.screenshot('drafting_partial_sewn_flip_' + current)
        yield from ui.click((1.3, .2), shift=True)
        assert state.selection == {front.id, left.id, right.id}
        yield from menu(ui, 4)
        check(ui)
        assert saved() != before
        yield from undo_redo(ui, before)
