# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import tempfile

import bpy
import numpy as np
from mathutils import Euler, Vector

from designblender import solver
from designblender.blender import (colorway_look, fabric_look, finished_mesh, graphic_look,
    sansar_export, shape_object, simulate, state, store)
from designblender.core import colorways as cw
from blender.test_colorways import fixture
from panel_helpers import find_property


def _snap(root):
    g = store.load(root)
    materials = []
    for look in g.colorways:
        mat = colorway_look.material(root, g.default_fabric, look.id)
        image = fabric_look.node(mat, fabric_look.TEXTURE).image
        materials.append((look.id, mat.name, tuple(mat.diffuse_color), image.name if image else None))
    return root[store.PROPERTY], materials


def test_colorways_draped_views_finished_panel_and_one_step_undo(ui):
    root, g, obj, image = fixture()
    # Drape this closed garment briefly, then keep those exact float positions.
    mesh, positions, _ = shape_object.starting_shape(root, g)
    data, _ = solver.cloth_input(g, mesh, positions, pin_matrix=np.eye(4))
    sim = solver.backend().start(data, [], -9.81, None)
    try:
        for _ in range(12):
            sim.step(1/60)
        positions = sim.positions()
    finally:
        sim.close()
    shape_object.move(obj, positions)
    before_positions = shape_object.read(obj).positions.copy()
    with ui.context():
        bpy.ops.ed.undo_push(message='Three colorways draped')
    before = _snap(root)
    first, second, third = [c.id for c in g.colorways]
    with ui.context():
        assert bpy.ops.designblender.colorway('EXEC_DEFAULT', True, action='SWITCH', colorway=first) == {'FINISHED'}
    yield
    after = _snap(root)
    with ui.context():
        bpy.ops.ed.undo()
    yield
    root = state.root(bpy.context)
    assert _snap(root) == before
    with ui.context():
        bpy.ops.ed.redo()
    yield
    root = state.root(bpy.context)
    assert _snap(root) == after
    obj = shape_object.find(root)
    np.testing.assert_array_equal(shape_object.read(obj).positions, before_positions)
    # A named copy and its material edits also undo together.
    with ui.context():
        bpy.ops.designblender.colorway('EXEC_DEFAULT', True, action='ADD', name='Undo look')
    yield
    created = _snap(state.root(bpy.context))
    assert len(created[1]) == 4
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert _snap(state.root(bpy.context)) == after
    with ui.context():
        bpy.ops.ed.redo()
    yield
    assert _snap(state.root(bpy.context)) == created
    with ui.context():
        bpy.ops.ed.undo()
    yield
    root = state.root(bpy.context)
    # Show all looks on the same drape in the real 3D view.
    ui.area.ui_type = 'VIEW_3D'
    yield
    space = ui.area.spaces.active
    space.show_region_toolbar = False
    space.show_region_ui = False
    space.overlay.show_overlays = False
    space.shading.type = 'MATERIAL'
    ui.region.data.view_rotation = Euler((1.18, 0, .55), 'XYZ').to_quaternion()
    ui.region.data.view_perspective = 'ORTHO'
    center = before_positions.mean(axis=0)
    ui.region.data.view_location = Vector(center)
    ui.region.data.view_distance = 1.5
    for other in bpy.context.scene.objects:
        if other != root and other.parent != root:
            other.hide_set(True)
    for index, cid in enumerate((first, second, third), 1):
        with ui.context():
            bpy.ops.designblender.colorway('EXEC_DEFAULT', True, action='SWITCH', colorway=cid)
        for _ in range(12):
            yield
        np.testing.assert_array_equal(shape_object.read(shape_object.find(root)).positions, before_positions)
        ui.screenshot(f'colorways_draped_{index}')
    for index, cid in enumerate((first, second), 1):
        root.designblender_finish.colorway = cid
        with ui.context():
            assert bpy.ops.designblender.create_finished_mesh('EXEC_DEFAULT', True) == {'FINISHED'}
        for _ in range(5):
            yield
        ui.screenshot(f'colorways_finished_{index}')
        assert finished_mesh.find(root)[finished_mesh._COLORWAY] == cid
    # Export must add no undo step and keep the active garment and selection.
    snapshot = _snap(root)
    active = bpy.context.view_layer.objects.active
    selected = list(bpy.context.selected_objects)
    with tempfile.TemporaryDirectory(dir='.') as folder:
        with ui.context():
            assert bpy.ops.designblender.export_sansar('EXEC_DEFAULT', filepath=str(Path(folder, 'chosen.glb')),
                texture_size='1024', colorway=first) == {'FINISHED'}
    assert _snap(root) == snapshot
    assert bpy.context.view_layer.objects.active == active
    assert list(bpy.context.selected_objects) == selected
    with ui.context():
        bpy.ops.ed.undo()
    yield
    # Undo reaches the previous finished mesh directly; exporting adds no step.
    root = state.root(bpy.context)
    assert finished_mesh.find(root)[finished_mesh._COLORWAY] == first
    for other in bpy.context.scene.objects:
        if other != root and other.parent != root:
            other.hide_set(True)
    space.show_region_ui = True
    yield
    sidebar = next(r for r in ui.area.regions if r.type == 'UI')
    sidebar.active_panel_category = 'DesignBlender'
    for _ in range(8):
        yield
    ui.at = (sidebar.x + sidebar.width//2, sidebar.y + sidebar.height//2)
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    for _ in range(60):
        ui.send('WHEELDOWNMOUSE', 'PRESS')
        yield
    ui.screenshot('colorways_closed')
    # Colorways starts closed; Draw on Body and Hardware follow it.
    ui.at = sidebar.x + 25, sidebar.y + 69
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    yield from ui.key('LEFTMOUSE')
    ui.at = sidebar.x + 80, sidebar.y + 80
    for _ in range(20):
        ui.send('WHEELDOWNMOUSE', 'PRESS')
        yield
    ui.screenshot('colorways_panel')
    ui.at = yield from find_property(ui, sidebar, lambda path: 'designblender.colorway(' in path and first in path and 'SWITCH' in path)
    colorway_header_y = ui.at[1] + 55
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    ui.send('LEFTMOUSE', 'PRESS')
    yield
    ui.send('LEFTMOUSE', 'RELEASE')
    yield
    assert state.garment(bpy.context).current_colorway == first, 'Clicking the colorway name did not switch'
    ui.screenshot('colorways_panel_clicked')
    ui.at = sidebar.x + 15, colorway_header_y
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    yield from ui.key('LEFTMOUSE')


def test_colorways_switch_keeps_a_running_simulation(ui):
    root, g, obj, _ = fixture()
    from test_simulate import start, until
    settings = bpy.context.scene.designblender_simulation
    settings.gravity = False
    settings.floor = False
    settle = settings.stop_when_settled
    settings.stop_when_settled = False
    start(ui)
    yield from until(lambda: simulate._runner and simulate._runner.steps > 2, 'colorway simulation start')
    runner = simulate._runner
    import copy
    from designblender.core import pins
    from designblender.blender import pin_tools
    live = copy.deepcopy(simulate._operator.garment)
    pin = pins.add(live, live.pieces[0].id, (.25, .3))
    pin_id = pin.id
    pin_tools.save(bpy.context, live, pin_id)
    with ui.context():
        bpy.ops.designblender.colorway('EXEC_DEFAULT', True, action='ADD', name='Live look')
    yield
    with ui.context():
        bpy.ops.designblender.colorway('EXEC_DEFAULT', True, action='SWITCH', colorway=g.colorways[0].id)
    yield
    assert simulate._runner is runner and runner.alive()
    assert simulate._operator._changed(bpy.context) is None
    assert simulate._operator.garment.current_colorway == g.colorways[0].id
    assert any(p.id == pin_id for piece in simulate._operator.garment.pieces for p in piece.pins)
    step = runner.steps
    yield from until(lambda: runner.steps > step or not simulate.running(), 'simulation after look change')
    assert simulate._runner is runner
    # Stop this test's simulation through its normal UI path.
    yield from ui.key('ESC')
    yield from until(lambda: not simulate.running(), 'colorway simulation stop')
    saved = store.load(state.root(bpy.context))
    assert saved.current_colorway == g.colorways[0].id
    assert len(saved.colorways) == 4
    assert any(p.id == pin_id for piece in saved.pieces for p in piece.pins)
    settings.stop_when_settled = settle


def test_colorways_each_action_and_image_edit_undo_together(ui):
    root, g, obj, image = fixture()
    with ui.context():
        bpy.ops.ed.undo_push(message='Colorway actions')
    for action, name in (('RENAME', '冬' * 80), ('UP', ''), ('REMOVE', ''), ('ALL_FABRIC', '')):
        root = state.root(bpy.context)
        before = _snap(root)
        positions = shape_object.read(shape_object.find(root)).positions.copy()
        with ui.context():
            assert bpy.ops.designblender.colorway('EXEC_DEFAULT', True, action=action, name=name) == {'FINISHED'}
        yield
        after = _snap(state.root(bpy.context))
        with ui.context():
            bpy.ops.ed.undo()
        yield
        assert _snap(state.root(bpy.context)) == before, action
        with ui.context():
            bpy.ops.ed.redo()
        yield
        assert _snap(state.root(bpy.context)) == after, action
        np.testing.assert_array_equal(shape_object.read(shape_object.find(state.root(bpy.context))).positions, positions)
        with ui.context():
            bpy.ops.ed.undo()
        yield
    before = _snap(state.root(bpy.context))
    with ui.context():
        assert bpy.ops.designblender.clear_fabric_texture('EXEC_DEFAULT', True) == {'FINISHED'}
    yield
    cleared = _snap(state.root(bpy.context))
    assert cleared != before
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert _snap(state.root(bpy.context)) == before
    with ui.context():
        bpy.ops.ed.redo()
    yield
    assert _snap(state.root(bpy.context)) == cleared
    # A graphic image change uses the same undo boundary as its material group.
    g = state.garment(bpy.context)
    state.selection.clear()
    state.selection.add(g.pieces[0].graphics[0].id)
    alternate = bpy.data.images.new('Undo artwork', width=8, height=8)
    alternate.use_fake_user = True
    bpy.context.scene.designblender_graphic.existing_image = str(alternate.session_uid)
    before = _snap(state.root(bpy.context))
    with ui.context():
        bpy.ops.ed.undo_push(message='Alternate image available')
        assert bpy.ops.designblender.add_graphic('EXEC_DEFAULT', True, existing=True, replace=True) == {'FINISHED'}
    yield
    after = _snap(state.root(bpy.context))
    assert after != before
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert _snap(state.root(bpy.context)) == before
    with ui.context():
        bpy.ops.ed.redo()
    yield
    assert _snap(state.root(bpy.context)) == after
    root = state.root(bpy.context)
    graphic = state.garment(bpy.context).pieces[0].graphics[0]
    assert graphic_look.image_for_graphic(root, graphic).name == 'Undo artwork'
