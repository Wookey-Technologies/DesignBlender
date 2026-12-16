# SPDX-License-Identifier: Apache-2.0
import bpy

from designblender.blender import sansar_export
from panel_helpers import find_property
from status_helpers import panel_content


def test_sansar_export_source_in_panel_and_file_chooser(ui):
    import os
    from pathlib import Path
    from test_check_tools import _make_body_and_shirt, _setup_3d_view

    from designblender.blender import store
    from designblender.core import buttons

    _, root, _, _ = _make_body_and_shirt()
    garment = store.load(root)
    for y in (.1, .2, .3):
        buttons.add(garment, garment.pieces[0].id, (.2, y))
    store.save(root, garment)
    root.designblender_part_budget = 400
    yield from _setup_3d_view(ui)
    for panel in (sansar_export.DESIGNBLENDER_PT_sansar_export,
                  sansar_export.DESIGNBLENDER_OT_export_sansar):
        content = panel_content(panel, ui)
        assert [label for op, label, _ in content.operators if op == 'designblender.sansar_parts'] == ['3D part', 'Baked']
        text = ' '.join(row[0] for row in content.labels)
        assert 'Source: simulated cloth' in text, text
        assert 'Shirt' in text and '444 / 400' in text, text
        assert 'Buttons' in text and '3 × 148 = 444' in text, text
        assert 'Worn together: 444 triangles' in text, text
        assert 'Over budget' in text, text
        assert 'Finished Mesh smoothing/thickness are not included' in text, text
        assert any(text == 'are not included' for text, _, _ in content.labels)
    # Open the real sidebar. In a popup the garment search can retain the
    # shirt after the file chooser closes and the next test removes it.
    sidebar = next(r for r in ui.area.regions if r.type == 'UI')
    ui.at = sidebar.x + 80, sidebar.y + 80
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    for _ in range(40):
        ui.send('WHEELDOWNMOUSE', 'PRESS')
        yield
    ui.screenshot('sansar-closed')
    # Steam, Colorways, Draw on Body and Hardware follow Sansar Export.
    ui.at = sidebar.x + 25, sidebar.y + 123
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    yield from ui.key('LEFTMOUSE')
    for _ in range(20):
        ui.send('WHEELDOWNMOUSE', 'PRESS')
        yield
    ui.screenshot('09-after-export-panel')
    yield from find_property(ui, sidebar, 'facing')
    _, garment_y = yield from find_property(ui, sidebar, 'garment')
    ui.at = sidebar.x + 25, garment_y + 25
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    yield from ui.key('LEFTMOUSE')
    with ui.context():
        assert bpy.ops.designblender.export_sansar('INVOKE_DEFAULT') == {'RUNNING_MODAL'}
    for _ in range(12):
        yield

    def browsers():
        return [(w, a) for w in bpy.context.window_manager.windows
                for a in w.screen.areas if a.type == 'FILE_BROWSER']

    opened = browsers()
    assert opened, 'The export file chooser did not open'
    window, browser = opened[0]
    from test_simulate import until
    yield from until(lambda: browser.spaces.active.active_operator is not None, 'export file chooser setup')
    operator = browser.spaces.active.active_operator
    assert isinstance(operator, sansar_export.DESIGNBLENDER_OT_export_sansar)
    assert not hasattr(operator, 'format') and not hasattr(operator, 'fabric')
    region = next(r for r in browser.regions if r.type == 'WINDOW')
    window.event_simulate('MOUSEMOVE', 'NOTHING', x=region.x + region.width // 2, y=region.y + region.height // 2)
    for _ in range(60):
        yield
    with bpy.context.temp_override(window=window, area=browser, region=region):
        bpy.ops.wm.redraw_timer(type='DRAW_WIN_SWAP', iterations=4)
        if folder := os.environ.get('DESIGNBLENDER_SHOTS'):
            bpy.ops.screen.screenshot(filepath=str(Path(folder) / '09-after-export-dialog.png'))
    # Esc closes this window; a release would address a freed Blender window.
    window.event_simulate('ESC', 'PRESS', x=region.x + region.width // 2, y=region.y + region.height // 2)
    yield
    yield from until(lambda: not browsers(), 'closing the export file chooser')


def test_sansar_export_garment_hardware_and_selected_button_set(ui):
    from designblender.blender import button_tools, hardware_mesh, hardware_tools, sansar_choices, state, store
    from designblender.core import buttons, hardware
    from status_helpers import panel_picture
    from test_hardware import source

    ui.create(((-.2, -.2), (.2, .2)))
    root = state.root(bpy.context)
    g = store.load(root)
    panel = g.pieces[0]
    key = hardware_mesh.link_mesh(root, g, source().data)
    buckle, stud = [hardware.add(g, panel.id, key, (x, .1)) for x in (-.08, .08)]
    row = [buttons.add(g, panel.id, (x, -.06)) for x in (-.07, 0., .07)]
    store.save(root, g)
    with ui.context():
        bpy.ops.ed.undo_push(message='Fittings ready')

    def modes():
        return [sansar_choices.baked(state.root(bpy.context), item) for item in [buckle, stud, *row]]

    def choose(group, mode):
        with ui.context():
            assert bpy.ops.designblender.sansar_parts('EXEC_DEFAULT', True, group=group, mode=mode) == {'FINISHED'}

    def check_panel(panel):
        content = panel_content(panel, ui)
        assert [label for op, label, _ in content.operators if op == 'designblender.sansar_parts'] == [
            'Default', '3D part', 'Baked']

    assert not any(modes())
    choose('GARMENT', 'BAKED')
    assert all(modes())
    state.selection.clear()
    state.selection.add(buckle.id)
    check_panel(hardware_tools.DESIGNBLENDER_PT_hardware)
    choose('HARDWARE', 'PART')
    yield from panel_picture(ui, hardware_tools.DESIGNBLENDER_PT_hardware, 'hardware-export')
    assert modes() == [False, True, True, True, True]
    mesh = hardware_mesh.mesh_for(root, buckle)
    light = mesh.copy()
    mesh.designblender_light_mesh = light
    light.clear_geometry()
    content = panel_content(hardware_tools.DESIGNBLENDER_PT_hardware, ui)
    assert any('Light Mesh has no faces' in text for text, _, _ in content.labels)
    assert any('0 sets detail by size' in text for text, _, _ in content.labels)
    yield from panel_picture(ui, hardware_tools.DESIGNBLENDER_PT_hardware, 'hardware-empty-light')
    mesh.designblender_light_mesh = None
    bpy.data.meshes.remove(light)
    state.selection.clear()
    state.selection.update(b.id for b in row[:2])
    check_panel(button_tools.DESIGNBLENDER_PT_buttons)
    choose('BUTTONS', 'PART')
    yield from panel_picture(ui, button_tools.DESIGNBLENDER_PT_buttons, 'buttons-export')
    assert modes() == [False, True, False, False, True]
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert modes() == [False, True, True, True, True]
    with ui.context():
        bpy.ops.ed.redo()
    yield
    assert modes() == [False, True, False, False, True]
    state.selection.clear()
    state.selection.update(b.id for b in row)
    choose('BUTTONS', 'DEFAULT')
    assert modes() == [False, True, True, True, True]
    choose('GARMENT', 'PART')
    assert not any(modes())
