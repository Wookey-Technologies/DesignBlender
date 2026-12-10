# SPDX-License-Identifier: Apache-2.0
"""Launch every PatternTool through Blender's UI entry points."""
from unittest.mock import patch

import bpy

from designblender.blender import (
    draw_tools, edit_tools, graphic_tools, line_tools, pattern_editor, sew_tools, shape_tools, state, store,
)
from designblender.blender.pattern_tool import PatternTool

_target = 'designblender.draw_piece'
_launch_context = 'INVOKE_DEFAULT'


class DESIGNBLENDER_PT_launch_test(bpy.types.Panel):
    bl_space_type = 'NODE_EDITOR'
    bl_region_type = 'UI'
    bl_category = 'Launch Tests'
    bl_label = 'Launch Test'

    def draw(self, context):
        self.layout.operator_context = _launch_context
        self.layout.operator(_target, text='Launch tool')


def _operators():
    for module in (draw_tools, edit_tools, graphic_tools, line_tools, sew_tools, shape_tools):
        for cls in vars(module).values():
            if isinstance(cls, type) and issubclass(cls, PatternTool) and cls.__module__ == module.__name__ and 'bl_idname' in cls.__dict__:
                yield cls


def _click(ui, x, y):
    ui.at = round(x), round(y)
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    yield from ui.key('LEFTMOUSE')


def test_pattern_tools_sidebar_header_context_search_and_shortcut(ui):
    global _target, _launch_context
    ui.create(((-0.2, -0.2), (0.2, 0.2)))
    piece_id = ui.garment().pieces[0].id
    original_text = state.root(bpy.context)[store.PROPERTY]
    # An active tool's click keymap must not swallow the test sidebar button.
    ui.tool('graphics')
    for cls in (DESIGNBLENDER_PT_launch_test,):
        bpy.utils.register_class(cls)
    starts = []
    original = PatternTool._start

    def start(self, context, event):
        result = original(self, context, event)
        if result != {'CANCELLED'}:
            starts.append(type(self).__name__)
        return result

    def menu_entry(self, context):
        self.layout.operator_context = 'INVOKE_DEFAULT'
        self.layout.operator(_target, text='Launch tool')

    bpy.types.NODE_MT_add.append(menu_entry)
    shape_tools.DESIGNBLENDER_MT_shape.append(menu_entry)
    config = bpy.context.window_manager.keyconfigs.addon
    keymap = config.keymaps.get('Node Editor') or config.keymaps.new(name='Node Editor', space_type='NODE_EDITOR')
    shortcut = None
    try:
        ui.area.spaces.active.show_region_ui = True
        yield
        sidebar = next(r for r in ui.area.regions if r.type == 'UI')
        sidebar.active_panel_category = 'Launch Tests'
        yield
        yield
        with patch.object(PatternTool, '_start', start):
            for cls in _operators():
                _target = cls.bl_idname
                for route in ('sidebar', 'sidebar_window', 'header', 'context', 'search', 'shortcut'):
                    starts.clear()
                    _launch_context = 'INVOKE_REGION_WIN' if route == 'sidebar_window' else 'INVOKE_DEFAULT'
                    state.selection.clear()
                    state.selection.add(piece_id)
                    ui.area.tag_redraw()
                    yield
                    if route.startswith('sidebar'):
                        yield from _click(ui, sidebar.x + sidebar.width / 2, sidebar.y + sidebar.height - 40)
                    elif route == 'header':
                        header = next(r for r in ui.area.regions if r.type == 'HEADER')
                        yield from _click(ui, header.x + 156, header.y + header.height // 2)
                        yield from ui.key('END')
                        yield from ui.key('RET')
                    elif route == 'context':
                        ui.move((-0.199, 0))
                        yield
                        yield from ui.key('RIGHTMOUSE')
                        yield from ui.key('END')
                        yield from ui.key('RET')
                    elif route == 'search':
                        ui.move((-0.199, 0))
                        yield
                        yield from ui.key('F3')
                        yield from ui.type('Launch tool')
                        yield from ui.key('RET')
                    else:
                        shortcut = keymap.keymap_items.new(cls.bl_idname, 'F6', 'PRESS')
                        ui.move((-0.199, 0))
                        yield
                        yield from ui.key('F6')
                    # Pointer-dependent tools wait for the canvas after a panel/menu launch.
                    ui.move((-0.199, 0))
                    yield
                    yield
                    assert cls.__name__ in starts, f'{cls.bl_idname} failed to start from {route}: {starts}'
                    yield from ui.key('ESC')
                    assert state.root(bpy.context)[store.PROPERTY] == original_text, f'{cls.bl_idname} changed the garment on cancel from {route}'
                    if shortcut:
                        keymap.keymap_items.remove(shortcut)
                        shortcut = None
                    print('PATTERN LAUNCH', cls.bl_idname, route)
        ui.screenshot('graphics_tool_launch_sidebar')
    finally:
        if shortcut:
            keymap.keymap_items.remove(shortcut)
        bpy.types.NODE_MT_add.remove(menu_entry)
        shape_tools.DESIGNBLENDER_MT_shape.remove(menu_entry)
        for cls in (DESIGNBLENDER_PT_launch_test,):
            bpy.utils.unregister_class(cls)
        ui.area.spaces.active.show_region_ui = False
