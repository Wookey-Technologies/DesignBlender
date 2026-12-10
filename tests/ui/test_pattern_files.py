# SPDX-License-Identifier: Apache-2.0
import os
import tempfile

import bpy

from designblender.blender import state, store
from designblender.core import document, editing, lines


def test_pattern_files_round_trip_and_undo(ui):
    garment = ui.create(((0, 0), (.32, .42)))
    root = state.root(bpy.context)
    garment = store.load(root)
    piece = garment.pieces[0]
    piece.name = 'Curved bodice'
    editing.bend_edge(garment, piece.outline[1].id, .5, (.045, 0))
    line = lines.add_rectangle(garment, piece.id, (.1, .15), (.18, .23))
    garment.pieces[0].lines[0].hole = True
    piece.notches.append(document.Notch(garment.new_id('notch'), piece.outline[0].id, .3))
    piece.notches.append(document.Notch(garment.new_id('notch'), piece.outline[1].id, .6))
    store.save(root, garment)
    state.selection.clear()
    state.selection.add(piece.id)
    yield
    with tempfile.TemporaryDirectory(dir=os.getcwd()) as folder:
        for extension in ('svg', 'dxf'):
            state.selection.clear()
            state.selection.add(ui.garment().pieces[0].id)
            path = os.path.join(folder, 'bodice.' + extension)
            with ui.context():
                op = getattr(bpy.ops.designblender, 'export_' + extension + '_pattern')
                assert op(filepath=path, selected=True) == {'FINISHED'}
                bpy.ops.ed.undo_push(message='Before ' + extension + ' import')
                op = getattr(bpy.ops.designblender, 'import_' + extension + '_pattern')
                assert op('EXEC_DEFAULT', True, filepath=path) == {'FINISHED'}
            yield
            imported = ui.garment().pieces[-1]
            assert imported.name == piece.name
            assert len(imported.notches) == 2
            assert len(imported.lines) == 1 and imported.lines[0].hole
            assert any(e.start_handle for e in imported.outline)
            assert state.selection == {imported.id}
            # Interactive UNDO operators must produce exactly one undo step.
            yield from ui.key('Z', oskey=True)
            yield
            assert len(ui.garment().pieces) == (1 if extension == 'svg' else 2)
            yield from ui.key('Z', oskey=True, shift=True)
            yield
            assert len(ui.garment().pieces) == (2 if extension == 'svg' else 3)
        with ui.context():
            bpy.ops.designblender.frame_pattern(everything=True)
        yield
        yield
        ui.screenshot('pattern_files_round_trip')
