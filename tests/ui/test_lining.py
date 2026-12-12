# SPDX-License-Identifier: Apache-2.0
import bpy

from designblender.blender import layer_tools, shape_object, state, store
from designblender.core import document
from panel_helpers import click_property
from test_fabric_panels import _open_sidebar
from test_shape_tools import saved


def frame(ui):
    with ui.context():
        bpy.ops.designblender.frame_pattern(everything=True)
        bpy.ops.view2d.zoom_out()
        bpy.ops.view2d.zoom_out()
    yield


def cloth():
    shape = shape_object.read(shape_object.find(state.root(bpy.context)))
    return tuple(a.tobytes() for a in (shape.positions, shape.rest, shape.vertex_piece, shape.triangles))


def test_lining_refusal_names_the_piece_until_the_next_edit(ui):
    g = ui.create(((-.16, -.1), (.16, .1)))
    p = g.pieces[0]
    p.placement = document.Placement()
    root = state.root(bpy.context)
    store.save(root, g)
    shape_object.sync(root, g)
    bpy.ops.mesh.primitive_cube_add(size=.1, location=(0., 0., -.051))
    body = bpy.context.object
    bpy.context.scene.designblender.body = body
    try:
        state.selection.add(p.id)
        sidebar = yield from _open_sidebar(ui, 'Cloth')
        before = saved(), cloth()
        yield from click_property(ui, sidebar, 'add_layer_inside()')
        ui.screenshot('lining_no_room')
        assert (saved(), cloth()) == before
        assert p.name in layer_tools.last_failure(bpy.context)
        assert state.selection == {p.id}
        body.location.z -= .03
        bpy.context.view_layer.update()
        yield
        assert layer_tools.last_failure(bpy.context) is None
        body.location.z += .03
        bpy.context.view_layer.update()
        yield from click_property(ui, sidebar, 'add_layer_inside()')
        assert p.name in layer_tools.last_failure(bpy.context)
        p.placement.location = (0., 0., .02)
        store.save(root, g)
        shape_object.sync(root, g, reset=[p.id])
        yield
        assert layer_tools.last_failure(bpy.context) is None
        yield from click_property(ui, sidebar, 'add_layer_inside()')
        assert len(ui.garment().pieces) == 2
        assert layer_tools.last_failure(bpy.context) is None
    finally:
        bpy.context.scene.designblender.body = None
        bpy.data.objects.remove(body, do_unlink=True)
        ui.area.spaces.active.show_region_ui = False


def test_lining_buttons_sew_free_or_selected_edges_in_one_undo(ui):
    bpy.context.scene.designblender.body = None
    for outside in (False, True):
        g = ui.create(((-.16, -.1), (.16, .1)))
        p = g.pieces[0]
        root = state.root(bpy.context)
        p.placement = document.Placement(location=(0., 0., .8))
        g.particle_distance = .03
        store.save(root, g)
        obj = shape_object.sync(root, g)
        shape = shape_object.read(obj)
        shape.positions[:, 2] += shape.rest[:, 0] ** 2
        shape_object.move(obj, shape.positions)
        with ui.context():
            bpy.ops.ed.undo_push(message='Placed panel')
        state.selection.clear()
        state.selection.add(p.outline[1].id if outside else p.id)
        sidebar = yield from _open_sidebar(ui, 'Cloth')
        yield from frame(ui)
        before = saved(), cloth()
        label = 'outside' if outside else 'inside'
        ui.screenshot('lining_' + label)
        yield from click_property(ui, sidebar, 'add_layer_' + label + '()')
        new = ui.garment()
        assert len(new.pieces) == 2
        assert len(new.seams) == (1 if outside else 4)
        assert state.selection == {new.pieces[-1].id}
        after = saved(), cloth()
        yield from frame(ui)
        ui.screenshot('lining_' + label + '_sewn')
        with ui.context():
            bpy.ops.ed.undo()
        yield
        assert (saved(), cloth()) == before
        assert shape_object.piece_ids(state.root(bpy.context)) == {p.id}
        with ui.context():
            bpy.ops.ed.redo()
        yield
        assert (saved(), cloth()) == after
        assert shape_object.piece_ids(state.root(bpy.context)) == {p.id, new.pieces[-1].id}
        ui.area.spaces.active.show_region_ui = False


def test_lining_buttons_mix_whole_piece_with_a_selected_edge(ui):
    bpy.context.scene.designblender.body = None
    g = ui.create(((-.24, -.1), (-.04, .1)), ((.04, -.1), (.24, .1)))
    a, b = g.pieces
    a.placement = document.Placement(location=(-.14, 0., .8))
    b.placement = document.Placement(location=(.14, 0., .8))
    g.particle_distance = .03
    root = state.root(bpy.context)
    store.save(root, g)
    shape_object.sync(root, g)
    state.selection.clear()
    state.selection.update((a.id, b.outline[1].id))
    sidebar = yield from _open_sidebar(ui, 'Cloth')
    yield from frame(ui)
    yield from click_property(ui, sidebar, 'add_layer_inside()')
    new = ui.garment()
    assert len(new.pieces) == 4
    assert [s.a[0].edge for s in new.seams] == [e.id for e in a.outline] + [b.outline[1].id]
    yield from frame(ui)
    ui.screenshot('lining_mixed_selection')
    ui.area.spaces.active.show_region_ui = False
