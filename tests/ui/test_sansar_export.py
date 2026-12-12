# SPDX-License-Identifier: Apache-2.0
import bpy

from designblender.blender import sansar_export
from panel_helpers import find_property
from status_helpers import panel_content


def test_sansar_format_choice(ui):
    settings = bpy.context.scene.designblender_sansar
    settings.format = 'V1'
    ui.at = (ui.region.x + ui.region.width // 2, ui.region.y + ui.region.height // 2)
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    with ui.context():
        bpy.ops.wm.context_menu_enum('INVOKE_DEFAULT', data_path='scene.designblender_sansar.format')
    yield
    yield from ui.key('DOWN_ARROW')
    yield from ui.key('RET')
    yield
    assert settings.format == 'V2', settings.format
    help_text = settings.bl_rna.properties['format'].description
    assert 'Version 2 passed the reader tests' in help_text
    assert 'Client support is unverified' in help_text
    settings.format = 'V1'


def test_sansar_export_source_and_preset_in_panel_and_file_chooser(ui):
    import os
    from pathlib import Path
    from test_check_tools import _make_body_and_shirt, _setup_3d_view

    _make_body_and_shirt()
    yield from _setup_3d_view(ui)
    settings = bpy.context.scene.designblender_sansar
    for format in ('V1', 'V2'):
        settings.format = format
        for panel in (sansar_export.DESIGNBLENDER_PT_sansar_export,
                      sansar_export.DESIGNBLENDER_OT_export_sansar):
            content = panel_content(panel, ui, format=format)
            text = ' '.join(row[0] for row in content.labels)
            assert 'Source: simulated cloth' in text, text
            assert 'Finished Mesh smoothing/thickness are not included' in text, text
            # Keep the qualification on its own short line in the narrow box.
            assert any(text == 'are not included' for text, _, _ in content.labels)
            if format == 'V1':
                assert 'Export preset; simulation fabric is unchanged' in text, text
    settings.format = 'V1'
    assert settings.bl_rna.properties['fabric'].name == 'Sansar Fabric'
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
    yield from find_property(ui, sidebar, 'format')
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
    region = next(r for r in browser.regions if r.type == 'WINDOW')
    window.event_simulate('MOUSEMOVE', 'NOTHING', x=region.x + region.width // 2, y=region.y + region.height // 2)
    for _ in range(60):
        yield
    with bpy.context.temp_override(window=window, area=browser, region=region):
        bpy.ops.wm.redraw_timer(type='DRAW_WIN_SWAP', iterations=2)
        if folder := os.environ.get('DESIGNBLENDER_SHOTS'):
            bpy.ops.screen.screenshot(filepath=str(Path(folder) / '09-after-export-dialog.png'))
    # Esc closes this window; a release would address a freed Blender window.
    window.event_simulate('ESC', 'PRESS', x=region.x + region.width // 2, y=region.y + region.height // 2)
    yield
    yield from until(lambda: not browsers(), 'closing the export file chooser')
