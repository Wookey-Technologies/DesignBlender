# SPDX-License-Identifier: Apache-2.0
import math
from pathlib import Path
import tempfile
from unittest.mock import patch

import bpy
import gpu
import numpy as np
from mathutils import Matrix, Quaternion, Vector

from designblender.blender import fabric_look, fabric_panels, graphic_look, graphic_tools, pattern_editor, shape_object, state, store
from designblender.core import editing, fabrics, graphics
from graphic_samples import arrow_image, fixture
from test_fabric_panels import _drag_slider, _find_slider, _open_sidebar
from panel_helpers import find_property, property_bounds


def _current(graphic_id):
    return graphics.find(store.load(state.root(bpy.context)), graphic_id)


def test_graphics_issue211_add_select_resize_units_and_preview(ui):
    from designblender.blender import workspace_tools
    from designblender.core import document
    ui.create(((-0.2, -0.15), (0.2, 0.15)))
    piece = ui.garment().pieces[0]
    state.selection.add(piece.id)
    image = arrow_image()
    bpy.context.scene.designblender_graphic.existing_image = str(image.session_uid)
    ui.tool('edit_piece')
    with ui.context():
        assert bpy.ops.designblender.add_graphic('EXEC_DEFAULT', True, existing=True) == {'FINISHED'}
        assert pattern_editor.active_tool(bpy.context).idname == 'designblender.graphics_tool'
    yield
    gid = next(iter(state.selection))
    piece, graphic = _current(gid)
    layout = piece.layout.position, piece.layout.rotation
    width = graphic.width
    corner = editing.to_table(piece, graphics.corners(graphic))[2]
    yield from ui.drag(corner, corner + (0.02, 0.02))
    piece, graphic = _current(gid)
    assert graphic.width > width
    assert (piece.layout.position, piece.layout.rotation) == layout
    ui.tool('edit_piece')
    with ui.context():
        bpy.ops.designblender.graphic_command(action='SELECT', graphic_id=gid)
        assert pattern_editor.active_tool(bpy.context).idname == 'designblender.graphics_tool'
    yield
    settings = bpy.context.scene.designblender_graphic
    for unit, size in (('MM', .001), ('CM', .01), ('IN', .0254)):
        bpy.context.scene.designblender.unit = unit
        assert abs(settings.width - graphic.width / size) < 1e-5
        settings.x = 2.0
        assert abs(_current(gid)[1].position[0] - 2 * size) < 1e-7
    bpy.context.scene.designblender.unit = 'CM'
    assert graphic_tools.DESIGNBLENDER_PT_graphics.bl_label == 'Graphics / Logos'
    assert fabric_panels.FabricSettings.bl_rna.properties['fabric_texture'].name == 'Fabric Print'
    ui.screenshot('07-21-22-graphics-active')

    # A second area supplies a real paired viewport. Adding artwork left it Solid.
    view = next(area for area in ui.window.screen.areas if area != ui.area and area.type == 'PROPERTIES')
    previous_type = view.ui_type
    view.ui_type = 'VIEW_3D'
    yield
    for item in bpy.context.scene.objects:
        if item.name in {'Cube', 'Camera', 'Light'}:
            item.hide_set(True)
    view.spaces.active.region_3d.view_rotation = Quaternion((1, 0, 0, 0))
    view.spaces.active.region_3d.view_perspective = 'ORTHO'
    view.spaces.active.shading.type = 'SOLID'
    work = store.load(state.root(bpy.context))
    work.pieces[0].placement = document.Placement()
    store.save(state.root(bpy.context), work)
    obj = shape_object.sync(state.root(bpy.context), work)
    selected = list(bpy.context.selected_objects)
    active = bpy.context.view_layer.objects.active
    pattern_selection = set(state.selection)
    try:
        with ui.context():
            bpy.ops.designblender.graphic_command(action='SELECT', graphic_id=gid)
            assert view.spaces.active.shading.type == 'SOLID'
            bpy.ops.designblender.frame_garment()
        yield
        yield
        assert list(bpy.context.selected_objects) == selected
        assert bpy.context.view_layer.objects.active == active
        assert state.selection == pattern_selection
        center = obj.matrix_world @ (sum((Vector(corner) for corner in obj.bound_box), Vector()) / 8)
        assert (view.spaces.active.region_3d.view_location - center).length < .01
        ui.screenshot('23-solid-before-preview')
        with ui.context():
            assert bpy.ops.designblender.preview_materials() == {'FINISHED'}
        assert view.spaces.active.shading.type == 'MATERIAL'
        for _ in range(15):
            yield
        ui.screenshot('23-material-preview-opt-in')
        # A displayed finished mesh must frame even when its working cloth is hidden.
        from designblender.blender import finished_mesh
        shown = bpy.data.objects.new('Displayed finish', obj.data.copy())
        bpy.context.collection.objects.link(shown)
        shown.parent = state.root(bpy.context)
        shown.location.x = .6
        shown[finished_mesh.MARK] = True
        obj.hide_viewport = True
        bpy.context.view_layer.update()
        with ui.context():
            assert workspace_tools._frame_object(bpy.context, view.spaces.active) == shown
            assert bpy.ops.designblender.frame_garment() == {'FINISHED'}
        yield
        yield
        center = shown.matrix_world @ (sum((Vector(corner) for corner in shown.bound_box), Vector()) / 8)
        assert (view.spaces.active.region_3d.view_location - center).length < .01
    finally:
        view.ui_type = previous_type


def test_graphics_drag_handles_cancel_duplicate_handoff_and_undo(ui):
    ui.create(((-0.3, -0.15), (-0.04, 0.15)), ((0.04, -0.15), (0.3, 0.15)))
    root, g = state.root(bpy.context), ui.garment()
    work = store.load(root)
    a = graphics.add_graphic(work, work.pieces[0].id)
    a.width, a.height = 0.12, 0.08
    graphic_id = a.id
    store.save(root, work)
    with ui.context():
        bpy.ops.ed.undo_push(message='Artwork ready')
    ui.tool('graphics')
    yield
    center = editing.to_table(work.pieces[0], a.position)
    yield from ui.click(center)
    assert graphic_id in state.selection
    text = root[store.PROPERTY]
    yield from ui.drag(center, center + (0.02, 0.015))
    np.testing.assert_allclose(_current(graphic_id)[1].position, (0.02, 0.015), atol=0.002)
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert state.root(bpy.context)[store.PROPERTY] == text
    with ui.context():
        bpy.ops.ed.redo()
    yield
    # Corner resize holds its opposite corner and proportions.
    p, a = _current(graphic_id)
    corners = editing.to_table(p, graphics.corners(a))
    fixed = corners[0].copy()
    yield from ui.drag(corners[2], corners[2] + (0.025, 0.02))
    p, resized = _current(graphic_id)
    np.testing.assert_allclose(editing.to_table(p, graphics.corners(resized))[0], fixed, atol=0.002)
    assert abs(resized.width / resized.height - 1.5) < 1e-6
    # Ctrl resizes about center; Shift allows independent side lengths.
    center = editing.to_table(p, resized.position)
    corner = editing.to_table(p, graphics.corners(resized))[2]
    yield from ui.drag(corner, corner + (0.018, 0.003), ctrl=True, shift=True)
    p, resized = _current(graphic_id)
    np.testing.assert_allclose(editing.to_table(p, resized.position), center, atol=0.002)
    assert abs(resized.width / resized.height - 1.5) > 0.05
    # Rotate with the elevated handle and Ctrl's 15 degree steps.
    corners = editing.to_table(p, graphics.corners(resized))
    top = (corners[2] + corners[3]) / 2
    arm = top - center
    handle = top + arm / np.linalg.norm(arm) * 0.025
    end = center + editing._rotation(math.radians(32)) @ (handle - center)
    yield from ui.drag(handle, end, ctrl=True)
    assert abs(_current(graphic_id)[1].rotation - math.radians(30)) < 1e-6
    text = state.root(bpy.context)[store.PROPERTY]
    p, a = _current(graphic_id)
    center = editing.to_table(p, a.position)
    ui.move(center)
    yield
    ui.send('LEFTMOUSE', 'PRESS')
    yield
    ui.move(center + (0.03, 0.025))
    yield
    assert state.root(bpy.context)[store.PROPERTY] == text
    yield from ui.key('ESC')
    ui.send('LEFTMOUSE', 'RELEASE')
    yield
    assert state.root(bpy.context)[store.PROPERTY] == text
    # Shift D moves an unsaved copy, and Esc leaves no copy or consumed ID.
    yield from ui.key('D', shift=True)
    ui.move(center + (0.02, 0))
    yield
    assert state.root(bpy.context)[store.PROPERTY] == text
    yield from ui.key('ESC')
    assert state.root(bpy.context)[store.PROPERTY] == text
    assert graphic_id in state.selection
    yield from ui.key('D', shift=True)
    yield from ui.click(center + (0.02, 0))
    copied = next(iter(state.selection))
    assert copied != graphic_id
    assert len(store.load(state.root(bpy.context)).pieces[0].graphics) == 2
    yield from ui.key('DEL')
    assert len(store.load(state.root(bpy.context)).pieces[0].graphics) == 1
    state.selection.add(graphic_id)
    p, a = _current(graphic_id)
    center = editing.to_table(p, a.position)
    yield from ui.drag(center, (0.17, 0))
    p, a = _current(graphic_id)
    assert p.id == ui.garment().pieces[1].id
    np.testing.assert_allclose(editing.to_table(p, a.position), (0.17, 0), atol=0.002)
    ui.screenshot('graphics_selected_handles')
    # Misses cancel during invoke; they must leave no stale modal handler.
    for _ in range(8):
        yield from ui.click((0, 0.13))
    assert not state.selection


def test_graphics_panel_fields_images_order_undo_esc(ui):
    ui.tool('graphics')
    yield
    ui.create(((-0.2, -0.15), (0.2, 0.15)))
    p = ui.garment().pieces[0]
    image = arrow_image()
    state.selection.add(p.id)
    bpy.context.scene.designblender_graphic.existing_image = str(image.session_uid)
    # Starting from the open piece library must still compact it on selection.
    yield from _open_sidebar(ui, 'Details')
    with ui.context():
        assert bpy.ops.designblender.add_graphic('EXEC_DEFAULT', True, existing=True) == {'FINISHED'}
    yield
    graphic_id = next(iter(state.selection))
    assert _current(graphic_id)[1].image
    root = state.root(bpy.context)
    work = store.load(root)
    for _ in range(4):
        fabrics.add_fabric(work)
    store.save(root, work, undo_message='Ready graphic fields')
    sidebar = yield from _open_sidebar(ui, 'Details')
    open_x = yield from find_property(ui, sidebar, 'x')
    ui.screenshot('graphics_panel')
    items = []
    def inspect(self, context):
        def fields(nodes):
            for node in nodes:
                yield node.get('rna', '')
                yield from fields(node.get('items', []))
        items[:] = fields(self.layout.introspect())
    graphic_tools.DESIGNBLENDER_PT_graphics.append(inspect)
    try:
        ui.screenshot('graphics_active_inspector')
        assert not any('existing_image' in field for field in items), 'Artwork library stayed open over the inspector'
    finally:
        graphic_tools.DESIGNBLENDER_PT_graphics.remove(inspect)
    assert state.selection == {graphic_id}, 'Sidebar click changed graphic selection'
    assert open_x is not None, 'Could not open Graphics panel'
    settings = bpy.context.scene.designblender_graphic
    for field in ('x', 'y', 'width', 'height', 'rotation'):
        read = lambda: getattr(bpy.context.scene.designblender_graphic, field)
        original = read()
        text = state.root(bpy.context)[store.PROPERTY]
        _, _, bottom, top = yield from property_bounds(ui, sidebar, field)
        y = (bottom + top) // 2
        pos = yield from _find_slider(ui, sidebar, read, y, y - 1, dx=40, x_fraction=.30)
        assert pos is not None, f'Could not locate graphic {field}'
        assert state.root(bpy.context)[store.PROPERTY] == text
        yield from _drag_slider(ui, *pos, dx=40)
        assert read() != original
        with ui.context():
            bpy.ops.ed.undo()
        yield
        assert state.root(bpy.context)[store.PROPERTY] == text, f'{field} undo took more than one step'
        yield from _drag_slider(ui, *pos, dx=40, cancel=True)
        assert state.root(bpy.context)[store.PROPERTY] == text
    with ui.context():
        bpy.ops.designblender.graphic_command(action='DUPLICATE', graphic_id=graphic_id)
    yield
    copy_id = next(iter(state.selection))
    assert _current(copy_id)[1].image == _current(graphic_id)[1].image
    with ui.context():
        bpy.ops.designblender.graphic_command(action='DOWN', graphic_id=copy_id)
    assert _current(copy_id)[0].graphics[0].id == copy_id
    image2 = arrow_image('Replacement')
    bpy.context.scene.designblender_graphic.image = str(image2.session_uid)
    assert graphic_look.image_for_graphic(state.root(bpy.context), _current(copy_id)[1]) == image2
    settings = bpy.context.scene.designblender_graphic
    settings.name = 'Chest print'
    assert _current(copy_id)[1].name == 'Chest print'
    settings.keep_proportions = False
    height = _current(copy_id)[1].height
    settings.width = settings.width + 10
    assert _current(copy_id)[1].height == height
    settings.keep_proportions = True
    fabric_panels._forget_field_edit()
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder, 'replacement.png').resolve())
        image2.save_render(path)
        size = _current(copy_id)[1].width, _current(copy_id)[1].height
        with ui.context():
            assert bpy.ops.designblender.add_graphic('EXEC_DEFAULT', True, filepath=path, replace=True) == {'FINISHED'}
        yield
        replaced = _current(copy_id)[1]
        assert (replaced.width, replaced.height) == size
        linked = graphic_look.image_for_graphic(state.root(bpy.context), replaced)
        assert linked.source == 'FILE' and not linked.packed_file
    ui.screenshot('graphics_panel')
    state.selection.clear()
    yield
    ui.at = sidebar.x + 80, sidebar.y + 80
    for _ in range(35):
        ui.send('WHEELDOWNMOUSE', 'PRESS')
        yield
    ui.at = sidebar.x + 80, sidebar.y + 80
    for _ in range(35):
        ui.send('WHEELUPMOUSE', 'PRESS')
        yield


def _display(rgb):
    rgb = np.asarray(rgb)
    return np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * np.maximum(rgb, 0) ** (1 / 2.4) - 0.055)


def _pattern_colors(ui, garment, root):
    """Colors on opaque cloth, which is how the material shows it. The editor's cloth is translucent."""
    with patch.object(pattern_editor, '_CLOTH_ALPHA', 1.0):
        return _draw_pattern(ui, garment, root)


def _draw_pattern(ui, garment, root):
    images = {g.id: graphic_look.image_for_graphic(root, g) for p in garment.pieces for g in p.graphics}
    drawing = pattern_editor.build(garment, set(), None, images=images)
    # Use the production batches and shader; annotations are checked in screenshots.
    drawing.lines.clear()
    drawing.points.clear()
    offscreen = gpu.types.GPUOffScreen(512, 256, format='RGBA32F')
    try:
        with offscreen.bind():
            gpu.state.active_framebuffer_get().clear(color=(0, 0, 0, 0))
            with gpu.matrix.push_pop():
                gpu.matrix.load_matrix(Matrix.Identity(4))
                projection = Matrix.Diagonal((2 / pattern_editor.UNITS, 4 / pattern_editor.UNITS, 1, 1))
                gpu.matrix.load_projection_matrix(projection)
                with ui.context():
                    pattern_editor._draw_batches(bpy.context, pattern_editor._batches(drawing))
            pixels = np.array(gpu.state.active_framebuffer_get().read_color(0, 0, 512, 256, 4, 0, 'FLOAT')).reshape(256, 512, 4)
    finally:
        offscreen.free()
    return pixels


def test_graphics_pattern_pixels_material_front_back_reload_and_limits(ui):
    root, g, image = fixture(bpy.context, cut=True)
    obj = shape_object.sync(root, g)
    state.selection.add(g.pieces[1].graphics[0].id)
    with ui.context():
        bpy.ops.ed.undo_push(message='Graphic drape')
        bpy.ops.designblender.frame_pattern(everything=True)
        bpy.ops.view2d.zoom_out()
    yield
    yield
    pixels = _pattern_colors(ui, g, root)
    def sample(point):
        x, y = point
        return pixels[int((y + 0.25) * 512), int((x + 0.5) * 512), :3]
    fill = np.array(g.fabrics[0].color)
    mirrored = g.pieces[1]
    graphic = mirrored.graphics[0]
    for uv, color, alpha in [((0.22, 0.22), (1, 0, 0), 1.0), ((0.22, 0.78), (0, 0, 1), 1.0),
                             ((0.78, 0.22), (0, 1, 0), 0.5), ((0.82, 0.78), (1, 1, 0), 0)]:
        local = ((np.array(uv) - 0.5) * (graphic.width, graphic.height)) @ editing._rotation(graphic.rotation).T + graphic.position
        if graphics.on_cloth(mirrored, local):
            np.testing.assert_allclose(sample(editing.to_table(mirrored, local)), _display(np.array(color) * alpha + fill * (1 - alpha)), atol=0.025)
    for x in (-0.015, 0.015):
        np.testing.assert_allclose(sample(editing.to_table(g.pieces[0], (x, -0.09))), _display(np.array((1, 0, 0))), atol=0.025)
    for local in ((-0.035, -0.04), (0.225, 0)):
        np.testing.assert_allclose(sample(editing.to_table(mirrored, local)), (0, 0, 0), atol=0.001)
    np.testing.assert_allclose(sample(editing.to_table(mirrored, (-0.13, 0.105))), _display(fill), atol=0.025)
    # Check the same alpha order with the Pattern Editor's actual GPU batches.
    top = bpy.data.images.new('Pattern top', width=4, height=4, alpha=True)
    top.colorspace_settings.name = 'Non-Color'
    top.pixels.foreach_set(np.tile((1, 0, 1, 0.5), 16).astype(np.float32))
    key = graphic_look.link_image(root, g, top)
    over = graphics.add_graphic(g, mirrored.id, key)
    over.position, over.width, over.height = (0.04, -0.065), 0.04, 0.04
    store.save(root, g)
    pixels = _pattern_colors(ui, g, root)
    under = np.array((1, 0, 0))
    np.testing.assert_allclose(sample(editing.to_table(mirrored, over.position)),
                               _display(np.array((1, 0, 1)) * 0.5 + under * 0.5), atol=0.025)
    graphics.delete_graphic(g, over.id)
    store.save(root, g)
    ui.screenshot('graphics_pattern')
    positions = shape_object.read(obj).positions.copy()
    with tempfile.TemporaryDirectory() as folder:
        filepath = str(Path(folder, 'graphics.blend').resolve())
        with ui.context():
            bpy.ops.wm.save_as_mainfile(filepath=filepath)
            bpy.ops.wm.open_mainfile(filepath=filepath)
        yield
        ui.window = bpy.context.window_manager.windows[0]
        ui.area = max(ui.window.screen.areas, key=lambda a: a.width * a.height)
        root = state.root(bpy.context)
        g = store.load(root)
        obj = shape_object.find(root)
        assert graphic_look.image_for_graphic(root, g.pieces[1].graphics[0]).packed_file
        np.testing.assert_array_equal(shape_object.read(obj).positions, positions)
        ui.area.ui_type = 'VIEW_3D'
        yield
        space = ui.area.spaces.active
        space.show_region_toolbar = space.show_region_ui = False
        space.overlay.show_overlays = False
        for other in bpy.context.scene.objects:
            if other != obj and other != root:
                other.hide_set(True)
        ui.region.data.view_rotation = Quaternion((1, 0, 0, 0))
        ui.region.data.view_perspective = 'ORTHO'
        ui.region.data.view_location = Vector((0, 0, 0))
        ui.region.data.view_distance = 1.05
        space.shading.type = 'MATERIAL'
        for _ in range(80):
            yield
        ui.screenshot('graphics_material_front')
        ui.region.data.view_rotation = Quaternion((0, 1, 0, 0))
        for _ in range(50):
            yield
        ui.screenshot('graphics_material_back')
        # Forty distinct images test sampler pressure in this machine's Material Preview.
        for piece in g.pieces:
            piece.graphics.clear()
        piece = g.pieces[1]
        for i in range(40):
            image = bpy.data.images.new(f'Limit {i}', width=8, height=8, alpha=True)
            image.pixels.foreach_set(np.tile((i / 40, 0.3, 1 - i / 40, 1), 64).astype(np.float32))
            key = graphic_look.link_image(root, g, image)
            a = graphics.add_graphic(g, piece.id, key, f'Limit {i}')
            a.width = a.height = 0.04
            a.position = (-0.16 + i % 8 * 0.044, -0.1 + i // 8 * 0.044)
        store.save(root, g)
        ui.region.data.view_rotation = Quaternion((1, 0, 0, 0))
        for _ in range(100):
            yield
        ui.screenshot('graphics_material_40_images')
        print('GRAPHICS LIMIT: 40 distinct images in one fabric; backend:', gpu.platform.backend_type_get())
        print('GRAPHICS GPU:', gpu.platform.renderer_get())
        for name in dir(gpu.capabilities):
            if name.startswith('max_') and ('textures' in name or 'samplers' in name):
                print('GRAPHICS GPU LIMIT:', name, getattr(gpu.capabilities, name)())
        # Cross Metal's reported 64-texture ceiling as well as the requested 40.
        limit = gpu.capabilities.max_textures_frag_get()
        if limit <= 64:
            for i in range(40, limit + 1):
                image = bpy.data.images.new(f'Beyond limit {i}', width=8, height=8, alpha=True)
                image.pixels.foreach_set(np.tile((1, 0.4, 0, 1), 64).astype(np.float32))
                key = graphic_look.link_image(root, g, image)
                a = graphics.add_graphic(g, piece.id, key)
                a.width = a.height = 0.04
                a.position = (-0.16 + i % 8 * 0.044, -0.1 + i // 8 * 0.044)
            store.save(root, g)
            for _ in range(100):
                yield
            ui.screenshot('graphics_material_beyond_limit')
            print('GRAPHICS BEYOND LIMIT:', limit + 1, 'distinct images, fragment texture limit', limit)
        # Leave a small shader for subsequent UI tests.
        for piece in g.pieces:
            piece.graphics.clear()
        store.save(root, g)
        space.shading.type = 'SOLID'
        space.overlay.show_overlays = True


def test_graphics_keep_sewing_until_a_physical_document_change(ui):
    from designblender.blender import simulate
    from test_simulate import set_up, until
    set_up()
    root = state.root(bpy.context)
    obj = shape_object.find(root)
    settings = bpy.context.scene.designblender_simulation
    settle = settings.stop_when_settled
    settings.stop_when_settled = False
    try:
        with ui.context():
            assert bpy.ops.designblender.simulate('INVOKE_DEFAULT') == {'RUNNING_MODAL'}
        yield from until(lambda: simulate._runner and simulate._runner.steps > 3, 'graphics simulation')
        mesh = obj.data
        runner = simulate._runner
        work = store.load(root)
        image = arrow_image()
        bpy.context.scene.designblender_graphic.existing_image = str(image.session_uid)
        state.selection.add(work.pieces[0].id)
        with ui.context():
            assert bpy.ops.designblender.add_graphic('EXEC_DEFAULT', True, existing=True) == {'FINISHED'}
        yield
        graphic = simulate._operator.garment.pieces[0].graphics[0]
        assert graphic_look.image_for_graphic(root, graphic) == image
        mat = fabric_look.material(root, work.default_fabric)
        assert graphic_look.GROUP in mat.node_tree.nodes
        work = store.load(root)
        graphics.set_graphic(work, graphic.id, width=.12, rotation=.2)
        work.fabrics[0].color = (.25, .35, .45)
        store.save(root, work)
        assert obj.data == mesh
        step = runner.steps
        yield from until(lambda: runner.steps > step or not simulate.running(), 'sewing after decorating')
        assert simulate._runner is runner and simulate._operator._changed(bpy.context) is None
        assert simulate._operator.garment.pieces[0].graphics[0].width == .12
        ui.screenshot('graphics_while_sewing')
        # A physical edit in the same document must still stop this run.
        work.fabrics[0].density *= 1.1
        store.save(root, work)
        yield from until(lambda: not simulate.running(), 'stop after fabric density edit')
        assert 'garment changed' in simulate._message
        assert obj.data == mesh
    finally:
        settings.stop_when_settled = settle
        if simulate.running():
            with ui.context():
                bpy.ops.designblender.stop_simulation()
            yield from until(lambda: not simulate.running(), 'stop graphics simulation')


def test_graphics_soft_alpha_png_exr_matches_both_material_engines(ui):
    from graphic_samples import camera, emission, render, soft_image
    from designblender.core import document
    ui.create(((-0.2, -0.2), (0.2, 0.2)))
    root = state.root(bpy.context)
    g = store.load(root)
    g.fabrics[0].color = (0.2, 0.3, 0.4)
    piece = g.pieces[0]
    piece.placement = document.Placement()
    a = graphics.add_graphic(g, piece.id)
    a.width = a.height = 0.32
    with tempfile.TemporaryDirectory() as folder:
        first = True
        for format, colorspace in (('PNG', 'Non-Color'), ('PNG', 'sRGB'), ('OPEN_EXR', 'Non-Color'), ('OPEN_EXR', 'Linear Rec.709')):
            for mode in ('STRAIGHT', 'PREMUL'):
                image = soft_image(folder, format, mode, colorspace)
                a.image = graphic_look.link_image(root, g, image)
                store.save(root, g)
                obj = shape_object.sync(root, g)
                if first:
                    mat = fabric_look.material(root, g.default_fabric)
                    emission(mat)
                    camera(bpy.context.scene, 1.0)
                    first = False
                for other in bpy.context.scene.objects:
                    if other.type == 'MESH' and other != obj:
                        other.hide_render = True
                pixels = _pattern_colors(ui, g, root)
                for engine in ('CYCLES', 'BLENDER_EEVEE'):
                    material = render(bpy.context.scene, folder, engine, 512, 256, samples=16)
                    expected = _display(material[:, :, :3])
                    # Include every partly transparent pixel and both edges of the soft disc.
                    region = np.s_[40:216, 170:342, :3]
                    difference = np.max(np.abs(pixels[region] - expected[region]))
                    print('ALPHA PIXEL DIFFERENCE', format, colorspace, mode, engine, float(difference))
                    np.testing.assert_allclose(pixels[region], expected[region], atol=0.025)
                yield
        ui.tool('graphics')
        state.selection.clear()
        state.selection.add(a.id)
        with ui.context():
            bpy.ops.designblender.frame_pattern(everything=True)
        yield
        ui.screenshot('graphics_soft_alpha_pattern')


def test_graphics_finished_mesh_front_inside_and_zero(ui):
    from designblender.blender import finished_mesh
    root, g, image = fixture(bpy.context, cut=True)
    shape_object.sync(root, g)
    root.designblender_finish.density = 1
    obj, _ = finished_mesh.create(root, g)
    ui.area.ui_type = 'VIEW_3D'
    yield
    space = ui.area.spaces.active
    space.show_region_toolbar = space.show_region_ui = False
    space.overlay.show_overlays = False
    for other in bpy.context.scene.objects:
        if other not in {obj, root}:
            other.hide_set(True)
    ui.region.data.view_perspective = 'ORTHO'
    ui.region.data.view_location = Vector((0, 0, 0))
    ui.region.data.view_distance = 1.05
    space.shading.type = 'MATERIAL'
    solid = next(m for m in obj.modifiers if m.type == 'SOLIDIFY')
    for thickness in (0.003, 0.0):
        solid.thickness = thickness
        for name, rotation in (('front', (1, 0, 0, 0)), ('inside', (0, 1, 0, 0))):
            ui.region.data.view_rotation = Quaternion(rotation)
            for _ in range(45):
                yield
            ui.screenshot('graphics_finished_' + name + ('_zero' if thickness == 0 else ''))
    assert shape_object.find(root) != obj
    space.shading.type = 'SOLID'
    space.overlay.show_overlays = True
