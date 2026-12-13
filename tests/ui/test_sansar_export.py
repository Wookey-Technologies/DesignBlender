# SPDX-License-Identifier: Apache-2.0
import bpy

from designblender.blender import sansar_export
from panel_helpers import find_property
from status_helpers import panel_content


def test_sansar_export_source_in_panel_and_file_chooser(ui):
    import os
    from pathlib import Path
    from test_check_tools import _make_body_and_shirt, _setup_3d_view

    _make_body_and_shirt()
    yield from _setup_3d_view(ui)
    for panel in (sansar_export.DESIGNBLENDER_PT_sansar_export,
                  sansar_export.DESIGNBLENDER_OT_export_sansar):
        content = panel_content(panel, ui)
        text = ' '.join(row[0] for row in content.labels)
        assert 'Source: simulated cloth' in text, text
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
