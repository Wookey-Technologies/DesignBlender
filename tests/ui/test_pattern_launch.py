# SPDX-License-Identifier: Apache-2.0
"""Launch every PatternTool through Blender's UI entry points."""
from unittest.mock import patch
from types import SimpleNamespace

import bpy

from designblender.blender import (
    draw_tools, edit_tools, graphic_tools, line_tools, pattern_editor, sew_tools, shape_tools, state, store,
)
from designblender.blender.pattern_tool import PatternTool

_target = 'designblender.draw_piece'
_launch_context = 'INVOKE_DEFAULT'


def test_uistart_review_shader_cut_survives_unrelated_editor_change(ui):
    pattern = ui.area
    before = set(ui.window.screen.areas)
    with ui.context():
        bpy.ops.screen.area_split(direction='VERTICAL', factor=.5)
    shader = next(a for a in ui.window.screen.areas if a not in before)
    shader.ui_type = 'ShaderNodeTree'
    shader.spaces.active.show_region_ui = False
    other = next(a for a in ui.window.screen.areas if a not in (pattern, shader))
    previous_type = other.ui_type
    workspace = ui.window.workspace
    mesh = bpy.data.meshes.new('Tool test')
    obj = bpy.data.objects.new('Tool test', mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    material = bpy.data.materials.new('Tool test')
    mesh.materials.append(material)
    tree = material.node_tree
    first = tree.nodes.get('Principled BSDF')
    last = tree.nodes.get('Material Output')
    first.location, first.width = (-250, 50), 140
    last.location, last.width = (150, 50), 140
    try:
        yield
        yield
        ui.area = shader
        with ui.context():
            bpy.ops.wm.tool_set_by_id(name='builtin.links_cut')
            bpy.ops.node.view_all()
        yield
        yield
        for changed in (False, True):
            if changed:
                tree.links.new(first.outputs[0], last.inputs[0])
                # An unrelated change in another workspace must not reset this one.
                ui.window.workspace = next(w for w in bpy.data.workspaces if w != workspace)
                yield
                elsewhere = max(ui.window.screen.areas, key=lambda a: a.width * a.height)
                elsewhere_type = elsewhere.ui_type
                elsewhere.ui_type = 'IMAGE_EDITOR'
                yield
                elsewhere.ui_type = elsewhere_type
                yield
                ui.window.workspace = workspace
                yield
                other.ui_type = 'IMAGE_EDITOR'
                yield
                yield
            assert ui.window.workspace.tools.from_space_node().idname == 'builtin.links_cut'
            region = ui.region
            x = region.x + region.view2d.view_to_region(40, 0, clip=False)[0]
            y0, y1 = region.y + 15, region.y + region.height - 15
            for kind, value, y in (('MOUSEMOVE', 'NOTHING', y0), ('LEFTMOUSE', 'PRESS', y0),
                                   ('MOUSEMOVE', 'NOTHING', (y0 + y1) // 2),
                                   ('MOUSEMOVE', 'NOTHING', y1), ('LEFTMOUSE', 'RELEASE', y1)):
                ui.at = x, y
                ui.send(kind, value)
                yield
                yield
            assert len(tree.links) == 0, (changed, len(tree.links))
        ui.screenshot('uistart_review_shader_cut')
    finally:
        ui.window.workspace = workspace
        other.ui_type = previous_type
        with ui.context():
            bpy.ops.screen.area_close()
        yield
        ui.area = pattern
        ui.tool('edit_piece')
        yield
        bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.meshes.remove(mesh)
        bpy.data.materials.remove(material)


def _review_workspace_bounds(ui, perspective='PERSP', size=1):
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    from mathutils import Vector
    from designblender.blender import shape_object

    ui.area.ui_type = 'VIEW_3D'
    yield
    for obj in bpy.context.scene.objects:
        if obj.name in {'Cube', 'Camera', 'Light'}:
            obj.hide_set(True)
    # This test creates its own body after the shirt, regardless of earlier scenes.
    bpy.context.scene.designblender.body = None
    with ui.context():
        assert bpy.ops.designblender.add_starter(kind='tshirt') == {'FINISHED'}
        bpy.ops.mesh.primitive_cube_add()
    body = bpy.context.object
    body.name = 'Workspace test body'
    body.scale = (.3 * size, .2 * size, .9 * size)
    root = state.root(bpy.context)
    cloth = shape_object.find(root)
    root.scale = (size,) * 3
    body.location = root.location = (25 * size, -15 * size, 4 * size)
    bpy.context.scene.designblender.body = body
    bpy.context.view_layer.update()
    ui.area.spaces.active.clip_start = .01
    ui.area.spaces.active.clip_end = 1000
    ui.area.spaces.active.region_3d.view_perspective = perspective
    yield
    rotation = ui.area.spaces.active.region_3d.view_rotation.copy()
    original = ui.window.workspace
    source_area = ui.area
    workspace = None
    try:
        with ui.context():
            bpy.ops.designblender.open_garment_workspace()
        for _ in range(20):
            yield
        workspace = ui.window.workspace
        ui.area = next(a for a in ui.window.screen.areas if a.type == 'VIEW_3D')
        space = ui.area.spaces.active
        rv3d = space.region_3d
        assert rv3d.view_perspective == ('PERSP' if perspective == 'CAMERA' else perspective)
        assert rotation.rotation_difference(rv3d.view_rotation).angle < 1e-5, (rotation[:], rv3d.view_rotation[:])
        clear = pattern_editor._clear_rect(ui.area, ui.region, 0)
        for obj in (body, cloth):
            assert obj.visible_get(viewport=space)
            for corner in obj.bound_box:
                world = obj.matrix_world @ Vector(corner)
                point = location_3d_to_region_2d(ui.region, rv3d, world)
                assert point is not None, (perspective, size, world[:])
                assert clear[0] <= point.x <= clear[2] and clear[1] <= point.y <= clear[3], (point[:], clear)
                depth = -(rv3d.view_matrix @ world).z
                if perspective == 'ORTHO':
                    assert abs(depth) < space.clip_end, (depth, space.clip_end)
                else:
                    assert space.clip_start < depth < space.clip_end, (depth, space.clip_start, space.clip_end)
        ui.screenshot(f'uistart_review_workspace_{perspective.lower()}_{size:g}')
        ui.window.workspace = original
        yield
        assert source_area.spaces.active.region_3d.view_perspective == perspective
        assert abs(source_area.spaces.active.clip_start - .01) < 1e-8
        assert source_area.spaces.active.clip_end == 1000
    finally:
        if workspace is not None:
            with bpy.context.temp_override(workspace=workspace):
                bpy.ops.workspace.delete()
            yield
        ui.window.workspace = original
        yield
        ui.area = source_area
        bpy.context.scene.designblender.body = None
        bpy.data.objects.remove(body, do_unlink=True)


def test_uistart_review_workspace_frames_body_in_perspective(ui):
    yield from _review_workspace_bounds(ui)


def test_uistart_review_workspace_leaves_camera_view(ui):
    yield from _review_workspace_bounds(ui, perspective='CAMERA')


def test_uistart_review_workspace_frames_tiny_garment(ui):
    yield from _review_workspace_bounds(ui, size=.0001)


def test_uistart_review_workspace_frames_large_garment(ui):
    yield from _review_workspace_bounds(ui, size=10000)


def test_uistart_review_workspace_preserves_orthographic_view(ui):
    yield from _review_workspace_bounds(ui, perspective='ORTHO')


def test_uistart_default_piece_tool_and_return(ui):
    # Mimic a fresh workspace's default node tool, then enter the editor.
    ui.area.ui_type = 'ShaderNodeTree'
    with ui.context():
        bpy.ops.wm.tool_set_by_id(name='builtin.select_box')
    ui.area.ui_type = pattern_editor.TREE_TYPE
    yield
    yield
    a, b = ui.create(((-.2, -.1), (-.05, .1)), ((.05, -.1), (.2, .1))).pieces
    state.selection.update((a.id, b.id))
    ui.screenshot('uistart_default_tool')
    yield from ui.click((-.12, .05))
    assert state.selection == {a.id}, state.selection
    ui.screenshot('uistart_piece_selected')
    with ui.context():
        assert bpy.context.workspace.tools.from_space_node().idname == 'designblender.edit_piece_tool'
    ui.tool('edit_shape')
    ui.area.ui_type = 'VIEW_3D'
    yield
    ui.area.ui_type = pattern_editor.TREE_TYPE
    yield
    yield
    with ui.context():
        assert bpy.context.workspace.tools.from_space_node().idname == 'designblender.edit_shape_tool'


def test_uistart_open_garment_workspace(ui):
    ui.area.ui_type = 'VIEW_3D'
    yield
    bpy.context.scene.designblender.body = None
    for obj in bpy.context.scene.objects:
        if obj.name in {'Cube', 'Camera', 'Light'}:
            obj.hide_set(True)
    with ui.context():
        bpy.ops.designblender.add_starter(kind='tshirt')
    garment = ui.garment()
    original = ui.window.workspace
    workspace = None
    layout = [(a.as_pointer(), a.ui_type, a.x, a.y, a.width, a.height) for a in ui.window.screen.areas]
    ui.screenshot('uistart_workspace_entry')
    try:
        with ui.context():
            assert bpy.ops.designblender.open_garment_workspace() == {'FINISHED'}
        for _ in range(20):
            yield
        workspace = ui.window.workspace
        assert workspace != original
        patterns = [a for a in ui.window.screen.areas if a.ui_type == pattern_editor.TREE_TYPE]
        views = [a for a in ui.window.screen.areas if a.type == 'VIEW_3D']
        assert len(patterns) == len(views) == 1
        pattern, view = patterns[0], views[0]
        assert pattern.x < view.x and abs(pattern.y - view.y) < 2
        assert pattern.spaces.active.show_region_toolbar and pattern.spaces.active.show_region_ui
        assert view.spaces.active.show_region_toolbar and view.spaces.active.show_region_ui
        ui.area = pattern
        ui.screenshot('uistart_workspace_open')
        from designblender.core import picking
        bounds = picking.garment_bounds(garment)
        clear = pattern_editor._clear_rect(pattern, ui.region, 0)
        low, high = (pattern_editor.to_region(ui.region, p) for p in bounds)
        assert low[0] >= clear[0] - 2 and high[0] <= clear[2] + 2, (low, high, clear)
        assert low[1] >= clear[1] - 2 and high[1] <= clear[3] + 2, (low, high, clear)
        from bpy_extras.view3d_utils import location_3d_to_region_2d
        from mathutils import Vector
        from designblender.blender import shape_object
        region = next(r for r in view.regions if r.type == 'WINDOW')
        clear = pattern_editor._clear_rect(view, region, 0)
        cloth = shape_object.find(state.root(bpy.context))
        for corner in cloth.bound_box:
            point = location_3d_to_region_2d(region, view.spaces.active.region_3d, cloth.matrix_world @ Vector(corner))
            assert point is not None
            assert clear[0] <= point.x <= clear[2] and clear[1] <= point.y <= clear[3], (point[:], clear)
        ui.tool('edit_shape')
        ui.window.workspace = original
        yield
        assert layout == [(a.as_pointer(), a.ui_type, a.x, a.y, a.width, a.height) for a in ui.window.screen.areas]
        ui.area = max(ui.window.screen.areas, key=lambda a: a.width * a.height)
        with ui.context():
            bpy.ops.designblender.open_garment_workspace()
        yield
        assert ui.window.workspace == workspace
        ui.area = pattern
        with ui.context():
            assert bpy.context.workspace.tools.from_space_node().idname == 'designblender.edit_shape_tool'
    finally:
        if workspace is not None:
            with bpy.context.temp_override(workspace=workspace):
                bpy.ops.workspace.delete()
            yield
        ui.window.workspace = original
        yield
        ui.area = max(ui.window.screen.areas, key=lambda a: a.width * a.height)


def test_uistart_workspace_without_a_garment(ui):
    ui.area.ui_type = 'VIEW_3D'
    original = ui.window.workspace
    count = len(bpy.data.workspaces)
    yield
    with ui.context():
        bpy.ops.designblender.open_garment_workspace()
        bpy.ops.designblender.open_garment_workspace()
    for _ in range(20):
        yield
    workspace = ui.window.workspace
    try:
        assert workspace != original and state.root(bpy.context) is None
        assert len(bpy.data.workspaces) == count + 1
        assert sorted(a.ui_type for a in ui.window.screen.areas) == [pattern_editor.TREE_TYPE, 'VIEW_3D']
    finally:
        with bpy.context.temp_override(workspace=workspace):
            bpy.ops.workspace.delete()
        yield
        ui.window.workspace = original
        yield
        ui.area = max(ui.window.screen.areas, key=lambda a: a.width * a.height)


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
    pattern_editor.DESIGNBLENDER_MT_pattern_tools.append(menu_entry)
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
                        yield from _click(ui, header.x + 425, header.y + header.height // 2)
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
        pattern_editor.DESIGNBLENDER_MT_pattern_tools.remove(menu_entry)
        shape_tools.DESIGNBLENDER_MT_shape.remove(menu_entry)
        for cls in (DESIGNBLENDER_PT_launch_test,):
            bpy.utils.unregister_class(cls)
        ui.area.spaces.active.show_region_ui = False


def test_pattern_issue211_toolbar_shortcuts_and_header(ui):
    from bl_ui.space_toolsystem_toolbar import NODE_PT_tools_active
    garment = ui.create(((-0.2, -0.1), (-0.05, 0.1)), ((0.05, -0.1), (0.2, 0.1)))
    with ui.context():
        bpy.ops.wm.tool_set_by_id(name='builtin.select_box')
        assert pattern_editor.active_tool(bpy.context).idname == 'designblender.edit_piece_tool'
        groups = list(NODE_PT_tools_active.tools_from_context(bpy.context))
    assert len(groups) == 5
    assert all(isinstance(group, tuple) for group in groups)
    ids = [tool.idname for group in groups for tool in group]
    registered = [tool.idname for tool in NODE_PT_tools_active._tools[pattern_editor.TREE_TYPE] if tool]
    assert sorted(ids) == sorted(registered), 'Every registered garment tool must remain reachable'
    assert all(tool.startswith('designblender.') for tool in ids)
    ui.move((0, 0))
    yield
    for key, name in pattern_editor.TOOL_KEYS:
        yield from ui.key(key)
        with ui.context():
            assert pattern_editor.active_tool(bpy.context).idname == f'designblender.{name}_tool'
    yield from ui.key('ONE')
    yield from ui.click((-0.12, 0.05))
    assert state.selection == {garment.pieces[0].id}
    ui.screenshot('14-15-grouped-toolbar-garment-header')

    # The production header exposes the garment, never a second node-tree document.
    calls = []
    class Layout:
        def __getattr__(self, method):
            def call(*args, **kwargs):
                calls.append((method, args, kwargs))
                return self
            return call
    with ui.context():
        pattern_editor._pattern_header(SimpleNamespace(layout=Layout()), bpy.context)
    assert any(method == 'prop' and args[1] == 'garment' for method, args, _ in calls)
    assert not any(method == 'template_ID' for method, _, _ in calls)
    assert {'designblender.new_garment', 'designblender.frame_pattern'} <= {
        args[0] for method, args, _ in calls if method == 'operator'}

    # A real shader editor retains Blender's native tools and numeric-key behavior.
    ui.area.ui_type = 'ShaderNodeTree'
    yield
    with ui.context():
        assert not bpy.ops.designblender.choose_pattern_tool.poll()
        bpy.ops.wm.tool_set_by_id(name='builtin.select_box')
        assert bpy.context.workspace.tools.from_space_node().idname == 'builtin.select_box'
        native = list(NODE_PT_tools_active.tools_from_context(bpy.context))
        assert any(tool.idname.startswith('builtin.') for group in native if isinstance(group, tuple) for tool in group)
    ui.screenshot('15-shader-editor-unchanged')
    ui.area.ui_type = pattern_editor.TREE_TYPE
    yield
