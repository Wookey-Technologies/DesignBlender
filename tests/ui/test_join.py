# SPDX-License-Identifier: Apache-2.0
"""Join Pieces through the editor, with undo and redo of the document and cloth."""
import bpy
import numpy as np

from designblender.blender import drape_record, pattern_editor, shape_object, state, store
from designblender.core import document, editing, lines, shaping
from test_shape_tools import create, slash, saved


def menu_join(ui):
    yield from ui.key('RIGHTMOUSE')
    # Cut and Sew the cut are above Join Pieces in the editor's own menu.
    yield from ui.key('J')
    yield from ui.key('RET')
    yield


def test_join_seam_menu_kept_line_undo_redo_and_drape(ui):
    create(ui)
    lid = slash(ui)
    root = state.root(bpy.context)
    g = store.load(root)
    g.pieces[0].placement = document.Placement(location=(0, 0, .5))
    store.save(root, g)
    obj = shape_object.sync(root, g)
    old = shape_object.read(obj)
    solid = old.positions.copy()
    solid[:, 2] += .04 * np.sin(old.rest[:, 0] * 10)
    shape_object.move(obj, solid)
    state.selection.clear()
    state.selection.add(lid)
    with ui.context():
        bpy.context.scene.designblender_shape.sew_cut = True
        assert bpy.ops.designblender.cut() == {'FINISHED'}
        assert len(ui.garment().seams) == 1
        bpy.ops.ed.undo_push(message='Cut for join')
    ui.tool('edit_seam')
    yield
    yield from ui.click((-.06, .025))
    assert state.selection == {ui.garment().seams[0].id}, state.selection
    bpy.context.scene.designblender_shape.keep_join_line = True
    before = saved()
    root_name, obj_name = root.name, obj.name
    old = shape_object.read(obj)
    drape_record.restore(obj.data, dict(kind='custom', pose='bind', meshSha256='ui', clearance=0, settled=True))
    with ui.context():
        bpy.ops.ed.undo_push(message='Before join')
    yield from ui.key('RIGHTMOUSE')
    ui.screenshot('join_menu')
    yield from ui.key('ESC')
    assert saved() == before
    yield from menu_join(ui)
    after = saved()
    g = ui.garment()
    assert len(g.pieces) == 1 and len(g.pieces[0].lines) == 1
    assert state.selection == {g.pieces[0].id}
    assert drape_record.read(shape_object.find(state.root(bpy.context)).data) is None
    joined = shape_object.read(bpy.data.objects[obj_name])
    assert len(joined.positions) < len(old.positions)
    ui.screenshot('join_kept_line')
    yield from ui.key('Z', oskey=True)
    yield
    assert saved() == before
    restored = shape_object.read(bpy.data.objects[obj_name])
    np.testing.assert_array_equal(restored.positions, old.positions)
    assert drape_record.read(bpy.data.objects[obj_name].data) is not None
    yield from ui.key('Z', oskey=True, shift=True)
    yield
    assert saved() == after
    np.testing.assert_array_equal(shape_object.read(bpy.data.objects[obj_name]).positions, joined.positions)
    document.validate(store.load(bpy.data.objects[root_name]))
    bpy.context.scene.designblender_shape.keep_join_line = False


def test_join_two_outline_edges_after_table_move_and_refusal(ui):
    create(ui)
    lid = slash(ui)
    g = store.load(state.root(bpy.context))
    shaping.cut(g, lid)
    seam = g.seams[0]
    b = g.edge_owners()[seam.b[0].edge][0]
    editing.move_pieces(g, [b.id], (.32, 0))
    store.save(state.root(bpy.context), g, undo_message='Cut and move')
    with ui.context():
        bpy.ops.designblender.frame_pattern(everything=True)
    ui.tool('edit_shape')
    yield
    a_pos = editing.to_table(g.pieces[0], (-.06, .025))
    b_pos = editing.to_table(b, (-.06, .025))
    yield from ui.click(a_pos)
    yield from ui.click(b_pos, shift=True)
    assert state.selection == {seam.a[0].edge, seam.b[0].edge}, state.selection
    before = saved()
    yield from menu_join(ui)
    assert len(ui.garment().pieces) == 1 and not ui.garment().pieces[0].lines
    with ui.context():
        bpy.ops.designblender.frame_pattern(everything=True)
    yield
    ui.screenshot('join_two_edges_result')
    after = saved()
    yield from ui.key('Z', oskey=True)
    yield
    assert saved() == before
    yield from ui.key('Z', oskey=True, shift=True)
    yield
    assert saved() == after
    # An invalid selection is refused without adding an undo step.
    state.selection.clear()
    with ui.context():
        assert bpy.ops.designblender.join_pieces() == {'CANCELLED'}
    assert saved() == after
    yield from ui.key('Z', oskey=True)
    yield
    assert saved() == before
