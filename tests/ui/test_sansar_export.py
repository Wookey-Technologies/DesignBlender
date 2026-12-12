# SPDX-License-Identifier: Apache-2.0
import bpy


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
