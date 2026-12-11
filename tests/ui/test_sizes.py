# SPDX-License-Identifier: Apache-2.0
import bpy
import numpy as np

from designblender.blender import shape_object, state, store
from designblender.core import document, editing, sizes, starters


def test_sizes_normal_edit_switch_and_one_step_undo(ui):
    g = document.new_garment('Three sizes')
    g.particle_distance = .04
    p = editing.add_rectangle(g, 'Panel', (-.2, -.3), (.2, .3))
    p.placement = document.Placement(location=(0, 0, 1))
    sizes.rename(g, 'Base', 'M')
    sizes.from_percent(g, {'S': 90, 'L': 110})
    root = store.create(bpy.context, g)
    bpy.context.scene.designblender.garment = root
    shape_object.sync(root, g)
    state.selection.clear()
    with ui.context():
        bpy.ops.ed.undo_push(message='Sizes drawn')
    yield
    with ui.context():
        assert bpy.ops.designblender.size('EXEC_DEFAULT', True, action='SWITCH', name='L') == {'FINISHED'}
    yield
    assert ui.garment().current_size == 'L'
    large_shape = shape_object.read(shape_object.find(state.root(bpy.context)))
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert ui.garment().current_size == 'M'
    with ui.context():
        bpy.ops.ed.redo()
    yield
    assert ui.garment().current_size == 'L'
    np.testing.assert_array_equal(shape_object.read(shape_object.find(state.root(bpy.context))).rest, large_shape.rest)
    before = sizes.capture(sizes.at_size(ui.garment(), 'M'))
    ui.tool('edit_shape')
    with ui.context():
        bpy.ops.designblender.frame_pattern(everything=True)
    yield
    p = ui.garment().pieces[0]
    point = p.outline[0].start
    start = editing.to_table(p, p.points[point])
    yield from ui.drag(start, start + (.025, .015))
    assert sizes.capture(sizes.at_size(ui.garment(), 'M')) == before
    assert not np.allclose(ui.garment().pieces[0].points[point], p.points[point])
    bpy.context.scene.designblender_sizes.nested = True
    ui.area.spaces.active.show_region_ui = True
    yield
    next(r for r in ui.area.regions if r.type == 'UI').active_panel_category = 'Pattern'
    yield
    ui.screenshot('sizes_edit_L')
    with ui.context():
        bpy.ops.designblender.size(action='SWITCH', name='S')
    yield
    assert ui.garment().current_size == 'S'


def test_sizes_starters_nested_five_and_three_animal_sizes(ui):
    for kind in ('tshirt', 'trousers', 'skirt', 'tube'):
        if kind == 'tube':
            g = starters.draft_tube(start_girth=.25, end_girth=.3, length=.12)
            sizes.rename(g, 'Base', 'dog')
            sizes.from_percent(g, {'cat': 50, 'horse': 250})
            sizes.reorder(g, 'cat', 0)
            for piece in g.pieces:
                x, y = piece.layout.position
                piece.layout.position = (x * 2.5, y)
        else:
            g = starters.draft(kind)
            sizes.rename(g, 'Base', 'M')
            sizes.from_percent(g, {'XS': 90, 'S': 95, 'L': 105, 'XL': 110})
            sizes.reorder(g, 'S', 0)
            sizes.reorder(g, 'XS', 0)
        root = store.create(bpy.context, g)
        bpy.context.scene.designblender.garment = root
        state.selection.clear()
        bpy.context.scene.designblender_sizes.nested = True
        ui.area.spaces.active.show_region_ui = True
        yield
        next(r for r in ui.area.regions if r.type == 'UI').active_panel_category = 'Pattern'
        with ui.context():
            bpy.ops.designblender.frame_pattern(everything=True)
        for _ in range(5):
            yield
        ui.screenshot('sizes_nested_' + kind)
        assert len(ui.garment().sizes) == (3 if kind == 'tube' else 5)


def test_sizes_draped_switch_undo_redo_preserves_cloth_and_pattern(ui):
    from designblender import solver
    g = starters.draft_tube(start_girth=.3, end_girth=.3, length=.15)
    sizes.rename(g, g.base_size, 'L')
    sizes.from_percent(g, {'S': 95, 'XL': 105})
    root = store.create(bpy.context, g)
    bpy.context.scene.designblender.garment = root
    mesh, positions, _ = shape_object.starting_shape(root, g)
    data, _ = solver.cloth_input(g, mesh, positions, pin_matrix=np.eye(4))
    simulation = solver.backend().start(data, [], 0, None)
    try:
        for _ in range(20):
            simulation.step(1 / 60)
        positions = simulation.positions()
    finally:
        simulation.close()
    shape_object.show(root, mesh, positions)
    original = shape_object.read(shape_object.find(root))
    before = root[store.PROPERTY]
    with ui.context():
        bpy.ops.ed.undo_push(message='Draped L')
        assert bpy.ops.designblender.size('EXEC_DEFAULT', True, action='SWITCH', name='XL') == {'FINISHED'}
    yield
    root = state.root(bpy.context)
    after = root[store.PROPERTY]
    large = shape_object.read(shape_object.find(root))
    with ui.context():
        bpy.ops.ed.undo()
    yield
    root = state.root(bpy.context)
    assert root[store.PROPERTY] == before
    np.testing.assert_array_equal(shape_object.read(shape_object.find(root)).positions, original.positions)
    with ui.context():
        bpy.ops.ed.redo()
    yield
    root = state.root(bpy.context)
    assert root[store.PROPERTY] == after
    np.testing.assert_array_equal(shape_object.read(shape_object.find(root)).positions, large.positions)
    np.testing.assert_array_equal(shape_object.read(shape_object.find(root)).rest, large.rest)
    for _ in range(3):
        with ui.context():
            bpy.ops.designblender.size(action='SWITCH', name='L')
            bpy.ops.designblender.size(action='SWITCH', name='XL')
        yield
        assert state.root(bpy.context)[store.PROPERTY] == after
