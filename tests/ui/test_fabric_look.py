# SPDX-License-Identifier: Apache-2.0
import math
from pathlib import Path
import tempfile

import bpy
import numpy as np
from mathutils import Quaternion, Vector

from designblender.blender import drape_record, fabric_look as look, fabric_panels, pattern_editor, shape_object, state, store
from designblender.core import fabrics, mirroring
from designblender.core.document import Placement
from panel_helpers import find_property
from test_fabric_panels import _drag_slider, _find_slider, _open_sidebar


def _image(path):
    """An asymmetric repeat: UP, an arrow, and unequal colored corners."""
    pixels = np.ones((128, 256, 4), np.float32)
    pixels[:8, :, :3] = (0.05, 0.2, 0.8)
    pixels[-8:, :, :3] = (0.9, 0.03, 0.02)
    pixels[8:24, 8:56, :3] = (0.1, 0.6, 0.1)
    glyphs = {"U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
              "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"]}
    for letter, offset in (("U", 18), ("P", 60)):
        for row, bits in enumerate(glyphs[letter]):
            for col, bit in enumerate(bits):
                if bit == "1":
                    x, y = offset + col * 6, 46 + (6 - row) * 6
                    pixels[y:y + 6, x:x + 6, :3] = 0.01
    pixels[59:69, 120:210, :3] = 0.01
    for x in range(195, 229):
        reach = 229 - x
        pixels[64 - reach:64 + reach, x, :3] = 0.01
    image = bpy.data.images.new("UP arrow 120 x 60 mm", width=256, height=128)
    image.pixels.foreach_set(pixels.ravel())
    image.filepath_raw, image.file_format = str(path), "PNG"
    image.save()
    bpy.data.images.remove(image)


def _mat():
    root = state.root(bpy.context)
    return look.material(root, store.load(root).default_fabric)


def test_fabric_look_fields_before_shape_undo_redo_esc(ui):
    ui.create(((-0.15, -0.15), (0.15, 0.15)))
    with tempfile.TemporaryDirectory(dir=".") as folder:
        path = Path(folder, "arrow.png").resolve()
        _image(path)
        with ui.context():
            assert bpy.ops.designblender.open_fabric_texture("EXEC_DEFAULT", True, filepath=str(path)) == {"FINISHED"}
        yield
        color = ui.garment().fabrics[0].color
        assert tuple(look.node(_mat(), look.TINT).inputs[1].default_value[:3]) == tuple(np.float32(color))
        assert shape_object.find(state.root(bpy.context)) is None
        sidebar = yield from _open_sidebar(ui, "Fabric")
        for prop in ("fabric_roughness", "fabric_texture_width"):
            def read():
                return getattr(bpy.context.scene.designblender_fabric, prop)
            original = read()
            text = state.root(bpy.context)[store.PROPERTY]
            _, y = yield from find_property(ui, sidebar, prop)
            pos = yield from _find_slider(ui, sidebar, read, y, y - 1, dx=100)
            assert pos is not None, f"Could not locate {prop}"
            assert read() == original
            yield from _drag_slider(ui, *pos, dx=100)
            changed = read()
            assert changed != original
            with ui.context():
                bpy.ops.ed.undo()
            yield
            assert read() == original, f"{prop} did not undo in one step"
            with ui.context():
                bpy.ops.ed.redo()
            yield
            assert read() == changed
            with ui.context():
                bpy.ops.ed.undo()
            yield
            yield from _drag_slider(ui, *pos, dx=100, cancel=True)
            assert read() == original, f"Esc did not restore {prop}"
            assert state.root(bpy.context)[store.PROPERTY] == text
        with ui.context():
            assert bpy.ops.designblender.clear_fabric_texture("EXEC_DEFAULT", True) == {"FINISHED"}
        yield
        assert look.node(_mat(), look.TEXTURE).image is None
        with ui.context():
            bpy.ops.ed.undo()
        yield
        assert look.node(_mat(), look.TEXTURE).image is not None
        with ui.context():
            bpy.ops.ed.redo()
        yield
        assert look.node(_mat(), look.TEXTURE).image is None


def test_fabric_look_two_fabrics_mirror_uv_drape_reload_and_screenshots(ui):
    ui.create(((-0.16, -0.12), (0.16, 0.12)), ((-0.12, -0.12), (0.12, 0.12)))
    root = state.root(bpy.context)
    g = store.load(root)
    first, plain = g.pieces
    first.name, plain.name = "Left print", "Blue fabric"
    # A sloping edge makes the outline asymmetric as well as the image.
    point = list(first.points)[2]
    x, y = first.points[point]
    first.points[point] = (x - 0.04, y)
    first.grain = math.radians(15)
    mirrored = mirroring.mirror_copy(g, [first.id])[0]
    mirrored.name = "Mirrored print"
    first.layout.position, mirrored.layout.position, plain.layout.position = (-0.35, 0), (0, 0), (0.34, 0)
    blue = fabrics.add_fabric(g, "Denim")
    blue.color = (0.035, 0.16, 0.5)
    plain.fabric = blue.id
    g.fabrics[0].color = (0.9, 0.7, 0.5)
    g.particle_distance = 0.025
    for p in g.pieces:
        p.placement = Placement(location=(*p.layout.position, 0))
    store.save(root, g)
    with tempfile.TemporaryDirectory(dir=".") as folder:
        path = Path(folder, "arrow.png").resolve()
        _image(path)
        with ui.context():
            assert bpy.ops.designblender.open_fabric_texture("EXEC_DEFAULT", True, filepath=str(path)) == {"FINISHED"}
            bpy.context.scene.designblender_fabric.fabric_texture_width = 120
        fabric_panels._forget_field_edit()
        image = look.node(_mat(), look.TEXTURE).image
        image.pack()
        obj = shape_object.sync(root, store.load(root))
        # Some depth variation, like a draped panel; the print uses rest positions.
        positions = shape_object.read(obj).positions
        positions[:, 2] = 0.015 * np.sin(positions[:, 0] * 20)
        shape_object.move(obj, positions)
        drape_record.restore(obj.data, {"look-test": 1})
        data = obj.data
        expected = shape_object.read(obj).positions.copy()
        record = drape_record.read(data)
        state.selection.add(first.id)
        with ui.context():
            bpy.ops.ed.undo_push(message="Textured drape")
        bpy.context.scene.designblender_fabric.piece_grain = math.radians(30)
        with ui.context():
            bpy.ops.ed.undo_push(message="Turn grain")
        yield
        assert obj.data == data
        np.testing.assert_array_equal(shape_object.read(obj).positions, expected)
        assert drape_record.read(data) == record
        assert math.isclose(ui.garment().piece(mirrored.id).grain, -math.radians(30), abs_tol=1e-6)
        with ui.context():
            bpy.ops.ed.undo()
        yield
        assert math.isclose(ui.garment().piece(first.id).grain, math.radians(15), abs_tol=1e-6)
        with ui.context():
            bpy.ops.ed.redo()
        yield
        obj = shape_object.find(state.root(bpy.context))
        shape = shape_object.read(obj)
        for face in obj.data.polygons:
            for loop in face.loop_indices:
                v = obj.data.loops[loop].vertex_index
                p = ui.garment().piece(shape.pieces[shape.vertex_piece[v]])
                warp = (-math.sin(p.grain), math.cos(p.grain))
                weft = (math.cos(p.grain), math.sin(p.grain))
                uv = obj.data.uv_layers["Pattern"].uv[loop].vector
                np.testing.assert_allclose(uv, (np.dot(shape.rest[v], weft), np.dot(shape.rest[v], warp)), atol=1e-7)
        # Texture batches are reused when only selection changes.
        state.selection.clear()
        state.redraw(bpy.context)
        with ui.context():
            bpy.ops.designblender.frame_pattern(everything=True)
            bpy.ops.view2d.zoom_out()
        yield
        yield
        ui.screenshot("look_pattern")
        saved = dict(pattern_editor._texture_batches)
        state.selection.add(plain.id)
        state.redraw(bpy.context)
        yield
        yield
        assert all(pattern_editor._texture_batches[pid][1] == batch[1] for pid, batch in saved.items())
        state.selection.clear()
        # Edits to the image itself show without an undo or reload.
        image = look.node(_mat(), look.TEXTURE).image
        pixels = np.empty(len(image.pixels), np.float32)
        image.pixels.foreach_get(pixels)
        image.pixels.foreach_set(pixels * np.tile((0.1, 1, 0.1, 1), len(pixels) // 4).astype(np.float32))
        image.update()
        state.redraw(bpy.context)
        yield
        yield
        ui.screenshot("look_pattern_edited_image")
        image.pixels.foreach_set(pixels)
        image.update()
        # Saving/reopening keeps ID pointers, image pixels, scale, grain and drape.
        filepath = str(Path(folder, "look.blend").resolve())
        with ui.context():
            bpy.ops.wm.save_as_mainfile(filepath=filepath)
            bpy.ops.wm.open_mainfile(filepath=filepath)
        yield
        ui.window = bpy.context.window_manager.windows[0]
        ui.area = max(ui.window.screen.areas, key=lambda a: a.width * a.height)
        root = state.root(bpy.context)
        obj = shape_object.find(root)
        assert look.node(_mat(), look.TEXTURE).image.packed_file
        assert math.isclose(look.width(_mat()), 0.12, abs_tol=1e-7)
        np.testing.assert_array_equal(shape_object.read(obj).positions, expected)
        assert drape_record.read(obj.data) == record
        state.redraw(bpy.context)
        yield
        yield
        ui.screenshot("look_pattern_reload")
        ui.area.ui_type = "VIEW_3D"
        yield
        space = ui.area.spaces.active
        space.show_region_toolbar = False
        space.show_region_ui = False
        space.overlay.show_overlays = False
        for other in bpy.context.scene.objects:
            if other != obj and other != root:
                other.hide_set(True)
        ui.region.data.view_rotation = Quaternion((1, 0, 0, 0))
        ui.region.data.view_perspective = "ORTHO"
        ui.region.data.view_location = Vector((0, 0, 0))
        ui.region.data.view_distance = 0.95
        space.shading.type = "MATERIAL"
        for _ in range(60):
            yield
        ui.screenshot("look_material_preview")
        space.shading.type = "SOLID"
        space.shading.color_type = "MATERIAL"
        yield
        yield
        ui.screenshot("look_solid")
        space.overlay.show_overlays = True


def test_fabric_look_changes_during_simulation_keep_running(ui):
    from designblender.blender import simulate
    from test_simulate import set_up, until

    set_up()
    root = state.root(bpy.context)
    obj = shape_object.find(root)
    mesh, text = obj.data, root[store.PROPERTY]
    image = bpy.data.images.new("Live texture", width=64, height=32)
    with ui.context():
        assert bpy.ops.designblender.simulate("INVOKE_DEFAULT") == {"RUNNING_MODAL"}
    try:
        yield from until(lambda: simulate._runner and simulate._runner.steps > 3, "simulation steps")
        obj = shape_object.find(root)
        mesh = obj.data
        settings = bpy.context.scene.designblender_fabric
        settings.fabric_roughness = 0.35
        settings.fabric_texture = str(image.session_uid)
        settings.fabric_texture_width = 80
        fabric_panels._forget_field_edit()
        look.refresh(root, store.load(root))
        assert root[store.PROPERTY] == text
        assert obj.data == mesh
        with ui.context():
            assert simulate._operator._changed(bpy.context) is None
        steps = simulate._runner.steps
        yield from until(lambda: simulate._runner and simulate._runner.steps > steps + 3,
                         "simulation after appearance edits")
        assert root[store.PROPERTY] == text
        assert obj.data == mesh
    finally:
        if simulate.running():
            with ui.context():
                bpy.ops.designblender.stop_simulation()
            yield from until(lambda: not simulate.running(), "stopping simulation")
        bpy.context.scene.designblender_simulation.floor = True
