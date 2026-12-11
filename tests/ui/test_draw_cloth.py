# SPDX-License-Identifier: Apache-2.0
"""Real mouse strokes, cancellation, sizes and cutting from the 3D view."""
import bpy
import numpy as np
from mathutils import Matrix, Vector

from designblender.blender import animation_cache, draw_cloth, hidden_pieces, shape_object, state, store
from designblender.blender.delaunay import cdt
from designblender.core import document, editing, lines, meshing, mirroring, sizes, symmetry
from pockets import coupon
from test_cloth_drag import move
from test_select_cloth import panels, ready, show, view


def tap(ui, point):
    move(ui, point)
    yield
    ui.send('LEFTMOUSE', 'PRESS')
    yield
    ui.send('LEFTMOUSE', 'RELEASE')
    yield


def begin(ui, point):
    ui.tool('draw_cloth')
    yield from tap(ui, point)
    assert draw_cloth._active is not None, 'the drawing tool did not start'


def test_draw_cloth_across_seam_preview_cut_and_one_step_undo(ui):
    g, mesh, positions = panels(gap=0)
    positions[:, 2] = .04*np.sin(positions[:, 0]*12)
    root = show(g, mesh, positions)
    view(ui)
    yield from ready(ui)
    before = root[store.PROPERTY]
    original = shape_object.read(shape_object.find(root)).positions
    yield from begin(ui, (-.6, -.05, 0))
    yield from tap(ui, (.6, .05, 0))
    active = draw_cloth._active
    assert len(active.preview) == 2 and not active.message, active.message
    assert root[store.PROPERTY] == before, 'preview changed the saved pattern'
    ui.screenshot('draw_cloth_01_preview')
    yield from ui.key('RET')
    assert draw_cloth._active is None
    assert [len(p.lines) for p in ui.garment().pieces] == [1, 1]
    assert state.selection == {p.lines[0].id for p in ui.garment().pieces}
    np.testing.assert_array_equal(shape_object.read(shape_object.find(root)).positions, original)
    ui.screenshot('draw_cloth_02_selected')
    drawn = root[store.PROPERTY]
    with ui.context():
        assert bpy.ops.designblender.cut('EXEC_DEFAULT', True) == {'FINISHED'}
    yield
    assert len(ui.garment().pieces) == 4
    yield from ui.key('Z', ctrl=True)
    restored = state.root(bpy.context)[store.PROPERTY]
    assert restored == drawn, ('Cut did not undo in one step', len(ui.garment().pieces),
                               [len(p.lines) for p in ui.garment().pieces], restored == before)
    yield from ui.key('Z', ctrl=True)
    assert state.root(bpy.context)[store.PROPERTY] == before, 'the stroke did not undo in one step'
    yield from ui.key('Z', ctrl=True, shift=True)
    assert state.root(bpy.context)[store.PROPERTY] == drawn


def test_draw_cloth_escape_backspace_and_view_change(ui):
    g, mesh, positions = panels()
    root = show(g, mesh, positions)
    view(ui)
    yield from ready(ui)
    before = root[store.PROPERTY]
    chosen = {g.pieces[0].id}
    state.selection.update(chosen)
    yield from begin(ui, (-.4, -.1, 0))
    yield from tap(ui, (-.2, .1, 0))
    yield from ui.key('ESC')
    assert root[store.PROPERTY] == before and state.selection == chosen
    yield from begin(ui, (-.4, -.1, 0))
    yield from tap(ui, (-.2, .1, 0))
    yield from tap(ui, (-.3, .2, 0))
    yield from ui.key('BACK_SPACE')
    assert len(draw_cloth._active.points) == 2
    yield from ui.key('RET')
    line = ui.garment().pieces[0].lines[0]
    assert len(line.edges) == 1, 'Backspace kept the last bend'
    after = root[store.PROPERTY]
    yield from begin(ui, (-.4, .1, 0))
    ui.send('MIDDLEMOUSE', 'PRESS')
    yield
    ui.send('MIDDLEMOUSE', 'RELEASE')
    yield
    assert draw_cloth._active is None and root[store.PROPERTY] == after


def test_draw_cloth_placed_sizes_transformed_and_mirrored(ui):
    g = document.new_garment('Draw in three sizes')
    p = editing.add_rectangle(g, 'Panel', (-.2, -.3), (.2, .3))
    p.placement = document.Placement(location=(0, 0, 1))
    sizes.from_percent(g, {'Small': 90, 'Large': 110})
    for obj in bpy.context.scene.objects:
        obj.hide_set(True)
    root = store.create(bpy.context, g)
    bpy.context.scene.designblender.garment = root
    cases = [('Base', (1, 1, 1), 'ORTHO'), ('Small', (1.6, 1.6, 1.6), 'PERSP'), ('Large', (-.03, .03, .03), 'PERSP')]
    for name, scale, perspective in cases:
        sizes.switch(g, name)
        store.save(root, g)
        root.matrix_world = Matrix.LocRotScale((2, -1, .5), Matrix.Rotation(.4, 3, 'X'), Vector(scale))
        bpy.context.view_layer.update()
        shape_object.sync(root, g)
        matrix = root.matrix_world.copy()
        center = matrix @ Vector((0, 0, 1))
        view(ui, center, 1.2*abs(scale[0]), matrix.to_quaternion(), perspective)
        yield from ready(ui)
        before = root[store.PROPERTY]
        yield from begin(ui, matrix @ Vector((-.12, -.12, 1)))
        yield from tap(ui, matrix @ Vector((.12, .12, 1)))
        yield from ui.key('RET')
        assert draw_cloth._active is None, getattr(draw_cloth._active, 'message', '')
        result = ui.garment()
        assert len(result.pieces[0].lines) == 1, name
        for size in result.sizes:
            own = sizes.at_size(result, size.name)
            assert len(own.pieces[0].lines) == 1
            document.validate(own)
        yield from ui.key('Z', ctrl=True)
        root = state.root(bpy.context)
        assert root[store.PROPERTY] == before


def test_draw_cloth_pocket_crosses_internal_sewing_and_refuses_unsewn_jump(ui):
    g, mesh, positions = coupon()
    positions[mesh.vertex_piece == 1, 2] = 1.003
    root = show(g, mesh, positions)
    view(ui, (.2, .2, 1), .65)
    yield from ready(ui)
    yield from begin(ui, (.05, .17, 1))
    yield from tap(ui, (.35, .17, 1))
    active = draw_cloth._active
    assert not active.message, (active.message, [(p.piece, p.flat[0], p.flat[-1]) for p in active.preview])
    yield from ui.key('RET')
    assert draw_cloth._active is None
    assert [len(p.lines) for p in ui.garment().pieces] == [3, 1], 'the pocket stroke did not split at its sewn sides'
    yield from ui.key('Z', ctrl=True)
    root = state.root(bpy.context)
    before = root[store.PROPERTY]
    # The pocket's top is open, so drawing off it cannot jump down to the front.
    yield from begin(ui, (.2, .17, 1.006))
    yield from tap(ui, (.2, .3, 1))
    yield from ui.key('RET')
    assert draw_cloth._active is not None and 'unsewn' in draw_cloth._active.message
    assert root[store.PROPERTY] == before
    yield from ui.key('ESC')


def test_draw_cloth_linked_fronts_in_all_sizes_commit_and_undo(ui):
    g = document.new_garment('Linked fronts')
    a = editing.add_rectangle(g, 'Left front', (-.2, -.3), (.2, .3))
    b, = mirroring.mirror_copy(g, [a.id])
    edge = a.outline[1].id
    g.seams.append(document.Seam(g.new_id('seam'), [document.Span(edge)], [document.Span(g.pairs[0].match[edge])]))
    sizes.from_percent(g, {'Small': 90, 'Large': 110})
    mesh = meshing.build(g, cdt)
    positions = np.column_stack((mesh.rest, np.zeros(len(mesh.rest))))
    positions[:, 0] += np.where(mesh.vertex_piece == 0, -.2, .2)
    root = show(g, mesh, positions)
    root.matrix_world = Matrix.LocRotScale((2, -1, .5), Matrix.Rotation(.4, 3, 'X'), Vector((.8, 1.1, .7)))
    matrix = root.matrix_world.copy()
    view(ui, matrix @ Vector((0, 0, 0)), 1.1, matrix.to_quaternion())
    yield from ready(ui)
    before = root[store.PROPERTY]
    yield from begin(ui, matrix @ Vector((-.5, 0, 0)))
    yield from tap(ui, matrix @ Vector((.5, 0, 0)))
    assert not draw_cloth._active.message, draw_cloth._active.message
    yield from ui.key('RET')
    assert draw_cloth._active is None, getattr(draw_cloth._active, 'message', '')
    result = ui.garment()
    for name in ('Base', 'Small', 'Large'):
        own = sizes.at_size(result, name)
        assert [len(p.lines) for p in own.pieces] == [1, 1]
        document.validate(own)
    assert state.selection == {p.lines[0].id for p in result.pieces}
    after = root[store.PROPERTY]
    yield from ui.key('Z', ctrl=True)
    assert state.root(bpy.context)[store.PROPERTY] == before
    yield from ui.key('Z', ctrl=True, shift=True)
    assert state.root(bpy.context)[store.PROPERTY] == after


def test_draw_cloth_after_resizing_the_pattern_keeps_the_drape_and_undo(ui):
    g = document.new_garment('Resized panel')
    p = editing.add_rectangle(g, 'Panel', (-.2, -.3), (.2, .3))
    mesh = meshing.build(g, cdt)
    positions = np.column_stack((mesh.rest, np.zeros(len(mesh.rest))))
    root = show(g, mesh, positions)
    editing.scale_pieces(g, [p.id], (2, 2), (0, 0))
    store.save(root, g)
    view(ui)
    yield from ready(ui)
    before = root[store.PROPERTY]
    yield from begin(ui, (-.1, -.1, 0))
    yield from tap(ui, (.1, .1, 0))
    yield from ui.key('RET')
    assert draw_cloth._active is None
    piece = ui.garment().pieces[0]
    line, = piece.lines
    np.testing.assert_allclose(piece.points[line.edges[0].start], (-.2, -.2), atol=.001)
    np.testing.assert_allclose(piece.points[line.edges[-1].end], (.2, .2), atol=.001)
    np.testing.assert_allclose(shape_object.read(shape_object.find(root)).positions, positions, atol=1e-6)
    yield from ui.key('Z', ctrl=True)
    assert state.root(bpy.context)[store.PROPERTY] == before


def test_draw_cloth_refuses_an_open_seam_on_scaled_cloth(ui):
    g, mesh, positions = panels(gap=.3)
    root = show(g, mesh, positions)
    root.scale = (.003, .006, .0015)
    bpy.context.view_layer.update()
    matrix = root.matrix_world.copy()
    view(ui, matrix @ Vector((.15, 0, 0)), .0045)
    yield from ready(ui)
    before = root[store.PROPERTY]
    yield from begin(ui, matrix @ Vector((-.4, 0, 0)))
    yield from tap(ui, matrix @ Vector((.7, 0, 0)))
    yield from ui.key('RET')
    assert draw_cloth._active is not None and 'open seam' in draw_cloth._active.message
    assert root[store.PROPERTY] == before
    yield from ui.key('ESC')


def test_draw_cloth_symmetric_internal_junction_and_selection(ui):
    g = document.new_garment('Symmetric back')
    p = editing.add_rectangle(g, 'Back', (-.3, -.4), (.3, .4))
    symmetry.make_symmetric(g, p.id)
    lines.add_line(g, p.id, [(.1, -.2), (.1, .2)])
    mesh = meshing.build(g, cdt)
    root = show(g, mesh, np.column_stack((mesh.rest, np.zeros(len(mesh.rest)))))
    view(ui)
    yield from ready(ui)
    before = root[store.PROPERTY]
    yield from begin(ui, (.1, 0, 0))
    yield from tap(ui, (.2, .1, 0))
    yield from ui.key('RET')
    assert draw_cloth._active is None
    piece = ui.garment().pieces[0]
    chosen = [line for line in piece.lines if line.id in state.selection]
    assert len(chosen) == 2, state.selection
    for line in chosen:
        ends = np.array([piece.points[line.edges[0].start], piece.points[line.edges[-1].end]])
        assert np.linalg.norm(np.abs(ends) - (.1, 0), axis=1).min() < .001, ends
    document.validate(ui.garment())
    yield from ui.key('Z', ctrl=True)
    assert state.root(bpy.context)[store.PROPERTY] == before


def test_draw_cloth_hidden_pieces_blockers_and_frame_change(ui):
    g, mesh, positions = panels()
    root = show(g, mesh, positions)
    view(ui)
    yield from ready(ui)
    hidden_pieces.choose(root, {g.pieces[0].id})
    before = root[store.PROPERTY]
    yield from begin(ui, (-.4, -.1, 0))
    yield from tap(ui, (-.2, .1, 0))
    assert not draw_cloth._active.preview
    yield from ui.key('RET')
    assert root[store.PROPERTY] == before and draw_cloth._active is not None
    yield from ui.key('ESC')
    hidden_pieces.choose(root, ())
    bpy.ops.mesh.primitive_cube_add(size=.15, location=(-.25, 0, .15))
    block = bpy.context.object
    yield from ready(ui)
    yield from begin(ui, (-.4, 0, 0))
    yield from tap(ui, (-.1, 0, 0))
    yield from ui.key('RET')
    assert draw_cloth._active is not None and root[store.PROPERTY] == before
    yield from ui.key('ESC')
    bpy.data.objects.remove(block, do_unlink=True)
    obj = shape_object.find(root)
    cache = animation_cache.writer(len(positions))
    for frame in range(3):
        cache.append(positions + (0, .1*frame, 0))
    animation_cache.attach(root, obj, cache, 1, [])
    cache.close()
    bpy.context.scene.frame_set(1)
    yield from ready(ui)
    yield from begin(ui, (-.4, -.1, 0))
    bpy.context.scene.frame_set(3)
    yield
    move(ui, (-.2, .1, 0))
    yield
    assert draw_cloth._active is None and root[store.PROPERTY] == before
    bpy.context.scene.frame_set(1)


def test_draw_cloth_failed_second_piece_keeps_the_entire_pattern(ui):
    g, mesh, positions = panels(gap=0)
    lines.add_line(g, g.pieces[1].id, [(.25, .1), (.25, .5)])
    root = show(g, mesh, positions)
    view(ui)
    yield from ready(ui)
    before = root[store.PROPERTY]
    yield from begin(ui, (-.6, 0, 0))
    yield from tap(ui, (.6, 0, 0))
    yield from ui.key('RET')
    assert draw_cloth._active is not None
    assert root[store.PROPERTY] == before, 'the first piece was saved before the second failed'
    yield from ui.key('ESC')
