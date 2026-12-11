# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace

import bpy
import numpy as np
from mathutils import Euler, Vector

from designblender.blender import fabric_panels, finished_mesh, shape_object, state, store, zipper_mesh
from designblender.core import document as doc, meshing, mirroring, sewing
from designblender.blender.delaunay import cdt
from blender.test_zipper_mesh import hanging, panels, simulate_panels
from run_blender_tests import solver_threads
from test_fabric_panels import _drag_slider, _find_slider, _open_sidebar
from test_finished_mesh import _click


def test_zipper_controls_drag_undo_redo_escape_and_flip(ui):
    g = ui.create(((-.12, -.1), (-.02, .1)), ((.02, -.1), (.12, .1)))
    root = state.root(bpy.context)
    g = store.load(root)
    a, b = g.pieces
    seam = sewing.add_seam(g, [doc.Span(a.outline[1].id)], [doc.Span(b.outline[3].id, 1, 0)])
    store.save(root, g)
    state.selection.clear()
    state.selection.add(seam.id)
    ui.tool('edit_seam')
    with ui.context():
        bpy.ops.ed.undo_push(message='Plain seam')
        assert bpy.ops.designblender.toggle_zipper('EXEC_DEFAULT', True) == {'FINISHED'}
    yield
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert ui.garment().seams[0].zipper is None
    with ui.context():
        bpy.ops.ed.redo()
    yield
    assert ui.garment().seams[0].zipper.closed == 1
    bpy.context.scene.designblender_zipper.closed = .5
    fabric_panels._forget_field_edit()
    with ui.context():
        bpy.ops.ed.undo_push(message='Half closed')
    sidebar = yield from _open_sidebar(ui)
    ui.screenshot('zipper_controls')
    top = sidebar.y + sidebar.height
    for field, dx in (('closed', 70), ('width', 70)):
        read = lambda: getattr(bpy.context.scene.designblender_zipper, field)
        before = read()
        text = state.root(bpy.context)[store.PROPERTY]
        offset = 425 if field == 'closed' else 451
        position = yield from _find_slider(ui, sidebar, read, top-offset, top-offset-28, dx=dx)
        assert position is not None, f'Could not find zipper {field}'
        assert read() == before, (field, before, read(), position)
        yield from _drag_slider(ui, *position, dx=dx)
        changed = read()
        assert changed != before
        with ui.context():
            bpy.ops.ed.undo()
        yield
        assert read() == before, f'{field} did not undo in one step'
        with ui.context():
            bpy.ops.ed.redo()
        yield
        assert read() == changed
        with ui.context():
            bpy.ops.ed.undo()
        yield
        yield from _drag_slider(ui, *position, dx=dx, cancel=True)
        assert state.root(bpy.context)[store.PROPERTY] == text
    before = ui.garment().seams[0]
    yield from _click(ui, sidebar.x+sidebar.width//2, top-509)
    yield
    flipped = ui.garment().seams[0]
    assert flipped.a[0].start == before.a[0].end
    assert flipped.b[0].start == before.b[0].end
    ui.screenshot('zipper_flipped')
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert ui.garment().seams[0] == before
    with ui.context():
        bpy.ops.ed.redo()
    yield
    assert ui.garment().seams[0] == flipped
    yield from _click(ui, sidebar.x+sidebar.width//2, top-409)
    yield
    assert ui.garment().seams[0].zipper is None


def test_zipper_multiple_mirrored_seams_and_color(ui):
    g = panels(length=.1)
    copies = mirroring.mirror_copy(g, [p.id for p in g.pieces])
    root = store.create(bpy.context, g)
    bpy.context.scene.designblender.garment = root
    state.selection.clear()
    state.selection.update(s.id for s in g.seams)
    with ui.context():
        bpy.ops.ed.undo_push(message='Mirrored zippers')
    bpy.context.scene.designblender_zipper.closed = .25
    bpy.context.scene.designblender_zipper.width = 7
    original = tuple(g.seams[0].zipper.color)
    bpy.context.scene.designblender_zipper.color = (.12, .25, .5)
    assert all(np.allclose(s.zipper.color, (.12, .25, .5)) for s in ui.garment().seams)
    # Esc from a color popup sends its original RNA value back through the setter.
    bpy.context.scene.designblender_zipper.color = original
    assert all(s.zipper.color == original for s in ui.garment().seams)
    assert all(abs(s.zipper.closed-.25) < 1e-6 and abs(s.zipper.width-.007) < 1e-9
               for s in ui.garment().seams)
    with ui.context():
        bpy.ops.ed.undo_push(message='Edit all zippers')
        bpy.ops.designblender.flip_zipper('EXEC_DEFAULT', True)
    yield
    assert all(s.a[0].start == 1 for s in ui.garment().seams)
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert all(s.a[0].start == 0 for s in ui.garment().seams)


def test_zipper_half_open_simulation_and_finished_pictures(ui):
    g = panels(length=.1, spacing=.005, width=.04)
    g.fabrics[0].color = (.12, .25, .48)
    other = replace(g.fabrics[0], id=g.new_id('fabric'), name='Right panel', color=(.5, .22, .1))
    g.fabrics.append(other)
    g.pieces[1].fabric = other.id
    root = store.create(bpy.context, g)
    bpy.context.scene.designblender.garment = root
    mesh = meshing.build(g, cdt)
    with solver_threads('1'):
        positions = simulate_panels(g, mesh, hanging(g, mesh))
    cloth = shape_object.show(root, mesh, positions)
    zipper_mesh.refresh(root, g)
    ui.area.ui_type = 'VIEW_3D'
    yield
    space = ui.area.spaces.active
    space.show_region_ui = False
    space.show_region_toolbar = False
    space.overlay.show_overlays = False
    space.shading.type = 'MATERIAL'
    for obj in bpy.context.scene.objects:
        if obj not in {root, cloth, zipper_mesh.find(root)}:
            obj.hide_set(True)
    ui.region.data.view_perspective = 'ORTHO'
    ui.region.data.view_location = Vector((0, 0, .045))
    ui.region.data.view_rotation = Euler((1.3, 0, 3.9), 'XYZ').to_quaternion()
    ui.region.data.view_distance = .16
    for _ in range(35):
        yield
    ui.screenshot('zipper_half_open_simulated')
    ui.region.data.view_rotation = Euler((1.4, 0, 4.4), 'XYZ').to_quaternion()
    for _ in range(8):
        yield
    ui.screenshot('zipper_half_open_edges')
    ui.region.data.view_rotation = Euler((1.3, 0, 3.9), 'XYZ').to_quaternion()
    root.designblender_finish.density = 1
    finished_mesh.create(root, g)
    yield
    for _ in range(20):
        yield
    ui.screenshot('zipper_half_open_finished')
    # Reclosing starts at this exact drape, without replacing its rest mesh.
    g.seams[0].zipper.closed = 1
    store.save(root, g)
    with solver_threads('1'):
        closed = simulate_panels(g, mesh, positions)
    shape_object.move(cloth, closed)
    zipper_mesh.refresh(root, g)
    ui.region.data.view_distance = .19
    ui.region.data.view_location = Vector((0, 0, .04))
    for _ in range(20):
        yield
    ui.screenshot('zipper_closed_after_simulation')
    chain = mesh.chains[0]
    assert np.linalg.norm(closed[chain.a]-closed[chain.b], axis=1).max() < .004
    space.shading.type = 'SOLID'
    space.overlay.show_overlays = True
