# SPDX-License-Identifier: Apache-2.0
"""Find real sidebar fields through Blender's Copy Data Path action."""
import bpy


def _matches(path, field):
    if callable(field):
        return field(path)
    if field.endswith('()'):
        return field[:-2] + '(' in path
    if path.endswith(('[0]', '[1]', '[2]', '[3]')):
        path = path.rsplit('[', 1)[0]
    return path == field or path.endswith('.' + field)


def path_at(ui, sidebar, x, y):
    ui.at = round(x), round(y)
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    # The active button is refreshed on the following redraw.
    yield
    clipboard = bpy.context.window_manager.clipboard
    try:
        with bpy.context.temp_override(window=ui.window, area=ui.area, region=sidebar):
            if bpy.ops.ui.copy_data_path_button.poll():
                bpy.ops.ui.copy_data_path_button()
                return bpy.context.window_manager.clipboard
            if bpy.ops.ui.copy_python_command_button.poll():
                bpy.ops.ui.copy_python_command_button()
                return bpy.context.window_manager.clipboard
    finally:
        bpy.context.window_manager.clipboard = clipboard
    return ''


def find_property(ui, sidebar, field, x_fraction=.60):
    x = sidebar.x + int(sidebar.width * x_fraction)
    for y in range(sidebar.y + sidebar.height - 35, sidebar.y + 15, -8):
        path = yield from path_at(ui, sidebar, x, y)
        if _matches(path, field):
            return x, y
    raise AssertionError(f'Could not find visible sidebar property {field}')


def click_property(ui, sidebar, field, x_fraction=.60):
    ui.at = yield from find_property(ui, sidebar, field, x_fraction)
    yield from ui.key('LEFTMOUSE')


def property_bounds(ui, sidebar, field):
    x, y = yield from find_property(ui, sidebar, field)
    ends = []
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        low, high = 0, sidebar.width if dx else 40
        while high - low > 1:
            step = (low + high) // 2
            path = yield from path_at(ui, sidebar, x + dx * step, y + dy * step)
            if _matches(path, field):
                low = step
            else:
                high = step
        ends.append((x + dx * low, y + dy * low))
    return ends[0][0], ends[1][0], ends[2][1], ends[3][1]


def sidebar_width(ui, sidebar, width):
    ui.at = sidebar.x, sidebar.y + sidebar.height - 100
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    ui.send('LEFTMOUSE', 'PRESS')
    yield
    ui.at = sidebar.x + sidebar.width - width, ui.at[1]
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    ui.send('LEFTMOUSE', 'RELEASE')
    yield
    yield
