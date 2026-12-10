# SPDX-License-Identifier: Apache-2.0
import math

import bpy
import numpy as np

from designblender.blender import fabric_panels, shape_object, state, store
from designblender.core.document import Placement

LEFT = ((-0.25, -0.15), (-0.05, 0.15))
RIGHT = ((0.05, -0.15), (0.25, 0.15))


def _open_sidebar(ui):
    ui.area.spaces.active.show_region_ui = True
    yield
    sidebar = next(r for r in ui.area.regions if r.type == "UI")
    sidebar.active_panel_category = "Pattern"
    yield
    yield
    return sidebar


def _find_slider(ui, sidebar, read_value, y_top, y_bottom, dx=70):
    """Probe down the sidebar for a slider that changes `read_value()`, cancelling each probe with Esc."""
    x_start = sidebar.x + int(sidebar.width * 0.30)
    before = read_value()
    for y in range(y_top, y_bottom, -14):
        ui.at = (x_start, y)
        ui.send("MOUSEMOVE", "NOTHING")
        yield
        ui.send("LEFTMOUSE", "PRESS")
        yield
        ui.at = (x_start + dx // 2, y)
        ui.send("MOUSEMOVE", "NOTHING")
        yield
        ui.at = (x_start + dx, y)
        ui.send("MOUSEMOVE", "NOTHING")
        yield
        changed = read_value() != before
        yield from ui.key("ESC")
        ui.send("LEFTMOUSE", "RELEASE")
        yield
        if changed:
            return x_start, y
    return None


def _drag_slider(ui, x_start, y, dx=60, cancel=False):
    ui.at = (x_start, y)
    ui.send("MOUSEMOVE", "NOTHING")
    yield
    ui.send("LEFTMOUSE", "PRESS")
    yield
    ui.at = (x_start + dx // 2, y)
    ui.send("MOUSEMOVE", "NOTHING")
    yield
    ui.at = (x_start + dx, y)
    ui.send("MOUSEMOVE", "NOTHING")
    yield
    if cancel:
        yield from ui.key("ESC")
    ui.send("LEFTMOUSE", "RELEASE")
    yield


def test_piece_and_fabric_panels_ui_and_screenshots(ui):
    garment = ui.create(LEFT, RIGHT)
    p1_id, p2_id = garment.pieces[0].id, garment.pieces[1].id
    sidebar = yield from _open_sidebar(ui)
    assert sidebar.width > 100

    # With no piece selected, Piece panel poll is False; Fabric panel poll is True.
    with ui.context():
        assert not fabric_panels.DESIGNBLENDER_PT_piece.poll(bpy.context)
        assert fabric_panels.DESIGNBLENDER_PT_fabric.poll(bpy.context)

    # Select Piece 1, add Denim and Silk Satin, assign Denim to Piece 1 so mixed warning appears.
    state.selection.add(p1_id)
    with ui.context():
        assert fabric_panels.DESIGNBLENDER_PT_piece.poll(bpy.context)
        assert bpy.ops.designblender.add_fabric(preset="Denim") == {"FINISHED"}
        denim_id = fabric_panels.active_fabric(bpy.context, ui.garment()).id
        assert bpy.ops.designblender.add_fabric(preset="Silk Satin") == {"FINISHED"}
    bpy.context.scene.designblender_fabric.piece_fabric = denim_id
    with ui.context():
        bpy.ops.ed.undo_push(message="Setup mixed fabrics")
    yield
    yield
    ui.screenshot("fabric_panels_single")

    # Select both pieces and set custom particle distance so multi-select UI is visible.
    state.selection.add(p2_id)
    bpy.context.scene.designblender_fabric.piece_particle_distance = 0.008
    bpy.context.scene.designblender.unit = "MM"
    with ui.context():
        bpy.ops.ed.undo_push(message="Multi select")
    yield
    yield
    ui.screenshot("fabric_panels_multi")
    bpy.context.scene.designblender.unit = "CM"

    # Deselect pieces so the full Fabric panel (down to Friction & Thickness) is visible.
    state.selection.clear()
    yield
    yield
    ui.screenshot("fabric_panel_full")


def _doc_text():
    return state.root(bpy.context)[store.PROPERTY]


def test_fabric_panel_slider_drag_undo_and_esc_restore(ui):
    garment = ui.create(LEFT, RIGHT)
    p1_id, p2_id = garment.pieces[0].id, garment.pieces[1].id
    root = state.root(bpy.context)
    g = store.load(root)
    g.piece(p2_id).grain = 0.4
    store.save(root, g)
    state.selection.update({p1_id, p2_id})
    with ui.context():
        bpy.ops.ed.undo_push(message="Ready")
    sidebar = yield from _open_sidebar(ui)

    def check_slider(name, read_value, y_top, y_bottom, dx=60):
        orig_text = _doc_text()
        orig_val = read_value()
        pos = yield from _find_slider(ui, sidebar, read_value, y_top, y_bottom, dx=dx)
        assert pos is not None, f"Could not locate {name} slider"
        assert _doc_text() == orig_text, f"Esc during {name} probe did not restore document exactly"
        x_start, y = pos

        # Drag and commit -> one undo step restores original document exactly.
        yield from _drag_slider(ui, x_start, y, dx=dx, cancel=False)
        assert read_value() != orig_val, f"Dragging {name} did not change value"
        with ui.context():
            bpy.ops.ed.undo()
        yield
        assert _doc_text() == orig_text, f"Dragging {name} took more than one undo step"
        assert read_value() == orig_val

        # Drag and press Esc mid-drag -> exact original JSON restored.
        ui.at = (x_start, y)
        ui.send("MOUSEMOVE", "NOTHING")
        yield
        ui.send("LEFTMOUSE", "PRESS")
        yield
        ui.at = (x_start + dx // 2, y)
        ui.send("MOUSEMOVE", "NOTHING")
        yield
        ui.at = (x_start + dx, y)
        ui.send("MOUSEMOVE", "NOTHING")
        yield
        assert _doc_text() != orig_text
        yield from ui.key("ESC")
        ui.send("LEFTMOUSE", "RELEASE")
        yield
        assert _doc_text() == orig_text, f"Esc during {name} drag did not restore document exactly"
        assert read_value() == orig_val
        return y

    top = sidebar.y + sidebar.height
    # 1. Garment default particle distance
    y_gpd = yield from check_slider(
        "Garment Particle Distance",
        lambda: ui.garment().particle_distance,
        top - 100, top - 220,
    )
    # 2. Piece Grain (with two pieces having distinct angles)
    y_grain = yield from check_slider(
        "Piece Grain",
        lambda: ui.garment().piece(p1_id).grain,
        y_gpd - 40, max(top - 420, sidebar.y + 40),
        dx=70,
    )
    # 3. Piece Particle Distance (currently None / default -> Esc and undo return to None)
    yield from check_slider(
        "Piece Particle Distance",
        lambda: ui.garment().piece(p1_id).particle_distance,
        y_grain - 10, max(y_grain - 80, sidebar.y + 40),
    )
    # 4. Fabric Density and Warp Bend (deselect pieces so Fabric panel sits near top)
    state.selection.clear()
    yield
    yield
    y_den = yield from check_slider(
        "Fabric Density",
        lambda: ui.garment().fabrics[0].density,
        top - 220, sidebar.y + 40,
    )
    yield from check_slider(
        "Fabric Warp Bend",
        lambda: ui.garment().fabrics[0].bend_warp,
        y_den - 40, sidebar.y + 40,
    )


def test_fabric_operators_undo_and_keep_simulated_shape(ui):
    garment = ui.create(LEFT, RIGHT)
    p1_id = garment.pieces[0].id
    root = state.root(bpy.context)
    g = store.load(root)
    for p in g.pieces:
        p.placement = Placement()
    store.save(root, g)
    obj = shape_object.sync(root, store.load(root))
    deformed = shape_object.read(obj).positions + (0.0, 0.0, 0.35)
    shape_object.move(obj, deformed)
    expected = shape_object.read(obj).positions.copy()
    with ui.context():
        bpy.ops.ed.undo_push(message="Placed")

    # Add fabric, assign to Piece 1, change color/name, delete fabric -> each is one undo step
    # and never disturbs the simulated 3D positions.
    with ui.context():
        assert bpy.ops.designblender.add_fabric("EXEC_DEFAULT", True, preset="Wool Suiting") == {"FINISHED"}
    yield
    wool_id = fabric_panels.active_fabric(bpy.context, ui.garment()).id
    assert len(ui.garment().fabrics) == 2

    state.selection.add(p1_id)
    bpy.context.scene.designblender_fabric.piece_fabric = wool_id
    bpy.context.scene.designblender_fabric.piece_name = "Front Panel"
    bpy.context.scene.designblender_fabric.fabric_color = (0.2, 0.25, 0.3)
    with ui.context():
        bpy.ops.ed.undo_push(message="Assigned wool")
    yield
    np.testing.assert_array_equal(shape_object.read(obj).positions, expected)

    with ui.context():
        assert bpy.ops.designblender.delete_fabric("EXEC_DEFAULT", True) == {"FINISHED"}
    yield
    assert len(ui.garment().fabrics) == 1
    assert ui.garment().piece(p1_id).fabric is None
    np.testing.assert_array_equal(shape_object.read(obj).positions, expected)

    # Undo restores both the deleted fabric and Piece 1's assignment to it.
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert len(ui.garment().fabrics) == 2
    assert ui.garment().piece(p1_id).fabric == wool_id
    np.testing.assert_array_equal(shape_object.read(obj).positions, expected)
