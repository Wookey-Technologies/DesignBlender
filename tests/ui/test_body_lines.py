# SPDX-License-Identifier: Apache-2.0
"""Real mouse drawing, snapping, editing, cloth selection and undo on a transformed body."""
import bpy
import numpy as np
from types import SimpleNamespace
from pathlib import Path
from bpy_extras import view3d_utils
from mathutils import Quaternion, Vector

from designblender.blender import body_line_view, body_lines, state, store
from designblender.core import body_lines as lines, document, sizes
from panel_helpers import find_property


def move(ui, obj, position, **modifiers):
    point = obj.matrix_world @ Vector(position)
    xy = view3d_utils.location_3d_to_region_2d(ui.region, ui.region.data, point)
    assert xy is not None
    ui.at = round(ui.region.x + xy.x), round(ui.region.y + xy.y)
    ui.send('MOUSEMOVE', 'NOTHING', **modifiers)


def click(ui, obj, position, **modifiers):
    move(ui, obj, position, **modifiers)
    yield
    ui.send('LEFTMOUSE', 'PRESS', **modifiers)
    yield
    ui.send('LEFTMOUSE', 'RELEASE', **modifiers)
    yield


def test_body_lines_draw_edit_choose_make_undo_sizes_and_transforms(ui):
    garment = ui.create(((0, 0), (.1, .1)))
    root = state.root(bpy.context)
    for name in ('Small', 'Large'):
        sizes.add(garment, name)
    store.save(root, garment)
    root.location, root.rotation_euler, root.scale = (3, 2, 1), (.2, .3, .4), (1.2, 1.2, 1.2)
    saved = root[store.PROPERTY]
    root_name = root.name
    for obj in list(bpy.context.scene.objects):
        if obj != root and obj.parent != root:
            bpy.data.objects.remove(obj, do_unlink=True)
    bpy.ops.mesh.primitive_plane_add(size=2)
    body = bpy.context.object
    body.name = 'Drawing body'
    body.location, body.rotation_euler, body.scale = (.2, -.1, .3), (0, 0, .25), (.8, .65, 1)
    name = body.name
    ui.area.ui_type = 'VIEW_3D'
    ui.area.spaces.active.show_region_ui = True
    yield
    sidebar = next(r for r in ui.area.regions if r.type == 'UI')
    sidebar.active_panel_category = 'DesignBlender'
    yield
    ui.region.data.view_rotation = Quaternion((1, 0, 0, 0))
    ui.region.data.view_perspective = 'ORTHO'
    ui.region.data.view_location = body.location
    ui.region.data.view_distance = 3.5
    yield
    with ui.context():
        bpy.ops.ed.undo_push(message='Body ready')
        assert bpy.ops.designblender.draw_on_body() == {'FINISHED'}
    drawing_name = body_lines.current(bpy.context).name
    drawing = bpy.data.objects[drawing_name]
    drawing[body_lines.MIRROR] = False
    with ui.context():
        bpy.ops.ed.undo_push(message='Ready to draw')
    # Cancel a line; nothing is saved and the garment is untouched.
    yield from click(ui, body, (-.6, -.6, 0))
    yield from click(ui, body, (.6, -.6, 0))
    yield from ui.key('Z', oskey=True)
    assert len(next(iter(body_line_view.preview[1].lines.values())).points) == 1
    yield from ui.key('ESC')
    assert not body_lines.load(drawing).lines
    assert root[store.PROPERTY] == saved
    # Close a smooth region at its first point and finish a dividing line at a curve.
    for point in ((-.6, -.6, 0), (.6, -.6, 0), (.6, .6, 0), (-.6, .6, 0), (-.6, -.6, 0)):
        yield from click(ui, body, point, shift=True)
    assert len(body_lines.load(drawing).lines) == 1
    ui.screenshot('body_lines_closed')
    # The control point must have a visible dark rim, wider than the curve.
    path = Path(__file__).resolve().parents[2] / 'build' / 'bodydraw' / 'marker-test.png'
    path.parent.mkdir(parents=True, exist_ok=True)
    with ui.context():
        bpy.ops.screen.screenshot(filepath=str(path))
    picture = bpy.data.images.load(str(path), check_existing=False)
    try:
        x, y = ui.at
        pixels = np.array(picture.pixels[:]).reshape(picture.size[1], picture.size[0], 4)
        rim = [pixels[y + dy, x + dx, :3].max() for dx, dy in ((-4, 0), (4, 0), (0, -4), (0, 4))]
        assert min(rim) < .15, 'Body line control points need a readable dark rim'
    finally:
        bpy.data.images.remove(picture)
    yield from ui.key('Z', oskey=True)
    yield
    assert not body_lines.load(bpy.data.objects[drawing_name]).lines
    yield from ui.key('Z', oskey=True, shift=True)
    yield
    body, root, drawing = bpy.data.objects[name], bpy.data.objects[root_name], bpy.data.objects[drawing_name]
    assert len(body_lines.load(drawing).lines) == 1
    yield from click(ui, body, (0, -.6, 0))
    yield from click(ui, body, (0, .6, 0))
    yield from ui.key('RET')
    data = body_lines.load(drawing)
    assert len(data.lines) == 2
    assert len(set(next(reversed(data.lines.values())).points) & set(next(iter(data.lines.values())).points)) == 2
    assert root[store.PROPERTY] == saved
    ui.tool('edit_body')
    yield
    # Insert on a curve, then cancel a move and delete the inserted point.
    yield from click(ui, body, (.3, -.6, 0))
    count = len(body_lines.load(drawing).points)
    yield from click(ui, body, (.3, -.6, 0), shift=True)
    assert any(p.corner for p in body_lines.load(drawing).points.values())
    before = drawing[body_lines.PROPERTY]
    for cancel in ('ESC', 'Z'):
        move(ui, body, (.3, -.6, 0))
        yield
        ui.send('LEFTMOUSE', 'PRESS')
        yield
        move(ui, body, (.3, -.4, 0))
        yield
        yield from ui.key(cancel, oskey=cancel == 'Z')
        ui.send('LEFTMOUSE', 'RELEASE')
        yield
        assert drawing[body_lines.PROPERTY] == before
    yield from click(ui, body, (.3, -.6, 0), alt=True)
    assert len(body_lines.load(drawing).points) == count - 1
    # Move a shared endpoint on the surface in every garment size; the garment stays untouched.
    for index, size in enumerate(('Base', 'Small', 'Large')):
        g = store.load(root)
        if size != 'Base':
            sizes.switch(g, size)
            store.save(root, g)
        unchanged = root[store.PROPERTY]
        move(ui, body, (index * .02, -.6, 0))
        yield
        ui.send('LEFTMOUSE', 'PRESS')
        yield
        move(ui, body, ((index + 1) * .02, -.6, 0))
        yield
        ui.send('LEFTMOUSE', 'RELEASE')
        yield
        assert root[store.PROPERTY] == unchanged
    ui.tool('choose_body')
    yield
    yield from click(ui, body, (-.3, 0, 0))
    yield from click(ui, body, (.3, 0, 0))
    assert len(body_lines.load(drawing).picks) == 2
    ui.screenshot('body_lines_chosen')
    ui.at = sidebar.x + 80, sidebar.y + 80
    for _ in range(45):
        ui.send('WHEELDOWNMOUSE', 'PRESS')
        yield
    # Draw on Body is the closed section just above Hardware at the bottom.
    ui.at = sidebar.x + 60, sidebar.y + 42
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    yield
    yield from ui.key('LEFTMOUSE')
    ui.at = sidebar.x + 80, sidebar.y + 80
    for _ in range(20):
        ui.send('WHEELDOWNMOUSE', 'PRESS')
        yield
    ui.at = yield from find_property(ui, sidebar, 'body_make_pattern()')
    yield from ui.key('LEFTMOUSE')
    ui.screenshot('body_lines_make_click')
    yield
    move(ui, body, (0, 0, 0))
    yield
    made = state.root(bpy.context)
    assert len(store.load(made).pieces) == 2
    assert store.load(made).seams
    assert drawing[body_lines.PROPERTY]
    ui.screenshot('body_lines_pattern')
    # Restore the collapsed sidebar before other tests use the panels above it.
    _, draw_y = yield from find_property(ui, sidebar, 'draw_on_body()')
    ui.at = sidebar.x + 25, draw_y + 25
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    yield from ui.key('LEFTMOUSE')
    move(ui, body, (0, 0, 0))
    yield
    yield from ui.key('Z', oskey=True)
    yield
    assert len(store.roots(bpy.context.scene)) == 1
    assert bpy.data.objects[drawing_name][body_lines.PROPERTY]
    yield from ui.key('Z', oskey=True, shift=True)
    yield
    assert len(store.roots(bpy.context.scene)) == 2
    # Plane is visible and uses Blender's ordinary transforms.
    drawing = bpy.data.objects[drawing_name]
    drawing[body_lines.MIRROR] = True
    with ui.context():
        bpy.ops.designblender.body_mirror_plane()
    yield
    assert bpy.context.view_layer.objects.active == drawing
    before = drawing.matrix_world.copy()
    yield from ui.key('G')
    yield from ui.key('X')
    yield from ui.type('0.1')
    yield from ui.key('RET')
    yield
    assert drawing.matrix_world != before
    ui.screenshot('body_lines_mirror_plane')


def test_body_lines_snaps_only_to_visible_points_on_a_thin_body(ui):
    for obj in list(bpy.context.scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.ops.mesh.primitive_cube_add(size=1)
    body = bpy.context.object
    body.scale.z = .04
    bpy.context.view_layer.update()
    ui.area.ui_type = 'VIEW_3D'
    yield
    ui.region.data.view_rotation = Quaternion((1, 0, 0, 0))
    ui.region.data.view_perspective = 'ORTHO'
    ui.region.data.view_location = Vector((0, 0, 0))
    ui.region.data.view_distance = 2
    yield
    drawn = body_lines.create(bpy.context, body)
    drawn[body_lines.MIRROR] = False
    surface = body_lines.surface(bpy.context, body)
    drawing = lines.Drawing()
    back, front = [lines.add_point(drawing, surface, surface.nearest((.1, .1, z))) for z in (-.02, .02)]
    body_lines.save(drawn, drawing)
    move(ui, body, (.1, .1, .5))
    yield
    with ui.context():
        event = SimpleNamespace(mouse_region_x=ui.at[0] - ui.region.x,
                                mouse_region_y=ui.at[1] - ui.region.y, ctrl=False)
        _, snapped = body_line_view.target(bpy.context, drawn, drawing, event)
    assert snapped == front, 'A point hidden behind the body must not catch a visible click'
    assert snapped != back


def test_body_lines_undo_curve_snap_and_ctrl_plane(ui):
    for obj in list(bpy.context.scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.ops.mesh.primitive_plane_add(size=2)
    body = bpy.context.object
    body.location, body.rotation_euler, body.scale = (.2, -.1, .3), (0, 0, .25), (.8, .65, 1)
    bpy.context.view_layer.update()
    ui.area.ui_type = 'VIEW_3D'
    yield
    ui.region.data.view_rotation = Quaternion((1, 0, 0, 0))
    ui.region.data.view_perspective = 'ORTHO'
    ui.region.data.view_location = body.location
    ui.region.data.view_distance = 3
    drawn = body_lines.create(bpy.context, body)
    drawn[body_lines.MIRROR] = False
    surface = body_lines.surface(bpy.context, body)
    drawing = lines.Drawing()
    ids = [lines.add_point(drawing, surface, surface.nearest(body.matrix_world @ Vector(p)))
           for p in ((-.7, -.3, 0), (0, .4, 0), (.7, -.3, 0))]
    drawing.lines['curve'] = lines.Line(ids.copy())
    body_lines.save(drawn, drawing)
    before = lines.traces(drawing, surface)['curve'][0].trace.points.copy()
    at = body.matrix_world.inverted() @ Vector(before[3])
    ui.tool('draw_body')
    yield
    for key in ('BACK_SPACE', 'Z'):
        yield from click(ui, body, (-.6, -.7, 0))
        yield from click(ui, body, at)
        assert len(body_line_view.preview[1].lines['curve'].points) == 4
        yield from ui.key(key, oskey=key == 'Z')
        assert body_line_view.preview[1].lines['curve'].points == ids
        yield from click(ui, body, (.6, -.7, 0))
        yield from ui.key('RET')
        saved = body_lines.load(drawn)
        assert saved.lines['curve'].points == ids
        np.testing.assert_allclose(lines.traces(saved, surface)['curve'][0].trace.points, before)
    drawn[body_lines.MIRROR] = True
    unchanged = drawn[body_lines.PROPERTY]
    yield from click(ui, body, (.008, -.4, 0), ctrl=True)
    preview = body_line_view.preview[1]
    point = next(reversed(preview.points.values()))
    assert not point.middle
    assert abs(body_lines.plane(drawn).height(lines.spot(surface, point.place)[1])) > .001
    ui.screenshot('body_lines_ctrl_plane')
    yield from ui.key('ESC')
    assert drawn[body_lines.PROPERTY] == unchanged
