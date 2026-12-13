# SPDX-License-Identifier: Apache-2.0
import math

import bpy
import numpy as np

from designblender.blender import fabric_panels, pattern_editor, shape_object, state, store
from designblender.core import fabrics
from designblender.core.document import Edge, InternalLine, Notch, Placement, Seam, Span
from panel_helpers import find_property, property_bounds, sidebar_width

LEFT = ((-0.25, -0.15), (-0.05, 0.15))
RIGHT = ((0.05, -0.15), (0.25, 0.15))


def _scroll_sidebar_top(ui, sidebar):
    ui.at = (sidebar.x + 80, sidebar.y + 80)
    for _ in range(25):
        ui.send('WHEELUPMOUSE', 'PRESS')
        yield


def _open_sidebar(ui, category="Pattern"):
    ui.area.spaces.active.show_region_ui = True
    yield
    sidebar = next(r for r in ui.area.regions if r.type == "UI")
    sidebar.active_panel_category = category
    for _ in range(12):
        yield
    yield from _scroll_sidebar_top(ui, sidebar)
    return sidebar


def _find_slider(ui, sidebar, read_value, y_top, y_bottom, dx=70, x_fraction=.30):
    """Probe down the sidebar for a slider that changes `read_value()`, cancelling each probe with Esc."""
    x_start = sidebar.x + int(sidebar.width * x_fraction)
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


def _find_field(ui, sidebar, name):
    """Find a hovered RNA field without clicking headers or changing values."""
    x = sidebar.x + int(sidebar.width * .30)
    for y in range(sidebar.y + sidebar.height - 40, sidebar.y + 20, -8):
        ui.at = (x, y)
        ui.send('MOUSEMOVE', 'NOTHING')
        yield
        with bpy.context.temp_override(window=ui.window, area=ui.area, region=sidebar):
            if not bpy.ops.ui.copy_data_path_button.poll():
                continue
            clipboard = bpy.context.window_manager.clipboard
            try:
                bpy.ops.ui.copy_data_path_button()
                path = bpy.context.window_manager.clipboard
            finally:
                bpy.context.window_manager.clipboard = clipboard
        if path.endswith('designblender_fabric.' + name):
            return x, y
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

    # Select Piece 1, add Denim and Silk Satin, assign Denim to Piece 1.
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
    bpy.context.scene.designblender_fabric.piece_particle_distance = 8.0
    bpy.context.scene.designblender.unit = "MM"
    with ui.context():
        bpy.ops.ed.undo_push(message="Multi select")
    yield
    yield
    ui.screenshot("fabric_panels_multi")
    bpy.context.scene.designblender.unit = "CM"

    # Fabric has its own tab; physical coefficients start closed.
    state.selection.clear()
    sidebar.active_panel_category = "Fabric"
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
        field = {"Garment Particle Distance": "garment_particle_distance", "Piece Grain": "piece_grain",
                 "Piece Particle Distance": "piece_particle_distance", "Fabric Density": "fabric_density",
                 "Fabric Warp Bend": "fabric_bend_warp", "Buckling": "fabric_buckling"}[name]
        _, y = yield from find_property(ui, sidebar, field)
        pos = yield from _find_slider(ui, sidebar, read_value, y, y - 1, dx=dx)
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
    # 4. Physical fields under the closed behavior section.
    state.selection.clear()
    sidebar.active_panel_category = "Fabric"
    yield
    yield
    x, y = yield from find_property(ui, sidebar, 'fabric_texture_width')
    ui.at = sidebar.x + 28, y - 36
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    yield from ui.key('LEFTMOUSE')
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
    yield from check_slider(
        "Buckling",
        lambda: ui.garment().fabrics[0].buckling,
        y_den - 40, sidebar.y + 40,
    )
    _, y = yield from find_property(ui, sidebar, 'fabric_texture_width')
    ui.at = sidebar.x + 28, y - 36
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    yield from ui.key('LEFTMOUSE')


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
    obj = shape_object.find(state.root(bpy.context))
    np.testing.assert_array_equal(shape_object.read(obj).positions, expected)
    assert len(obj.material_slots) == 2
    for face in obj.data.polygons:
        assert face.material_index == int(shape_object.piece_at_face(obj, face.index) == p1_id)


def test_fabric_colors_white_black_and_live_redraw(ui):
    """Verify the node editor's framebuffer space and a live fabric color edit."""
    import gpu
    from gpu_extras.batch import batch_for_shader

    ui.create(LEFT, RIGHT)
    root = state.root(bpy.context)
    g = store.load(root)
    white = fabrics.add_fabric(g, "Cotton Poplin")
    white.name, white.color = "Near white", (0.95, 0.97, 0.99)
    g.fabrics[0].name, g.fabrics[0].color = "Near black", (0.001, 0.002, 0.003)
    a, b = g.pieces
    a.name, a.fabric, a.grain = "Near white", white.id, 0.35
    b.name, b.grain = "Near black (default)", -0.35
    for piece in g.pieces:
        ids = [g.new_id("point") for _ in range(2)]
        piece.points.update(zip(ids, [(-0.08, 0.09), (0.08, 0.09)]))
        piece.lines.append(InternalLine(g.new_id("line"), [Edge(g.new_id("edge"), *ids)]))
    g.seams.append(Seam(g.new_id("seam"), [Span(a.outline[1].id)], [Span(b.outline[3].id)]))
    store.save(root, g)
    state.selection.add(a.id)
    state.hover = None
    state.redraw(bpy.context)
    yield from _open_sidebar(ui)
    # Keep both complete pieces visible; the panel screenshots above cover units.
    ui.area.spaces.active.show_region_ui = False
    yield
    with ui.context():
        bpy.ops.designblender.frame_pattern(everything=True)
        bpy.ops.view2d.zoom_out()
        bpy.ops.view2d.zoom_out()
    yield
    yield
    ui.screenshot("fabric_white_black")

    # An opaque UNIFORM_COLOR swatch at 0.25 reads back as 0.25 in this
    # editor, not linear->sRGB(0.25). This establishes the shader input space.
    samples = []
    def sample():
        if bpy.context.area != ui.area:
            return
        shader = gpu.shader.from_builtin("UNIFORM_COLOR")
        batch = batch_for_shader(shader, "TRIS", {"pos": [(8, 8), (24, 8), (8, 24)]})
        shader.bind()
        shader.uniform_float("color", (0.25, 0.25, 0.25, 1))
        batch.draw(shader)
        fb = gpu.state.active_framebuffer_get()
        swatch = tuple(fb.read_color(10, 10, 1, 1, 4, 0, "FLOAT")[0][0])
        x, y = pattern_editor.to_region(ui.region, (0.15, 0.08))
        cloth = tuple(fb.read_color(round(x), round(y), 1, 1, 4, 0, "FLOAT")[0][0])
        samples.append((swatch, cloth))
    handler = bpy.types.SpaceNodeEditor.draw_handler_add(sample, (), "WINDOW", "POST_PIXEL")
    try:
        state.redraw(bpy.context)
        yield
        yield
        assert samples, "No framebuffer sample"
        np.testing.assert_allclose(samples[-1][0][:3], (0.25,) * 3, atol=0.01)
        before = samples[-1][1]
        with ui.context():
            bpy.ops.designblender.select_fabric(fabric_id=g.default_fabric)
            bpy.context.scene.designblender_fabric.fabric_color = (0.4, 0.01, 0.02)
        yield
        yield
        after = samples[-1][1]
        assert after[0] > before[0] + 0.1, (before, after)
    finally:
        bpy.types.SpaceNodeEditor.draw_handler_remove(handler, "WINDOW")


def test_fabric_choices_and_field_edits_in_two_windows(ui):
    ui.create(LEFT, RIGHT)
    with ui.context():
        bpy.ops.designblender.add_fabric(preset="Denim")
        denim = fabric_panels.active_fabric(bpy.context, ui.garment()).id
        bpy.ops.wm.window_new()
    other = next(w for w in bpy.context.window_manager.windows if w != ui.window)
    try:
        with bpy.context.temp_override(window=other):
            assert fabric_panels.active_fabric(bpy.context, state.garment(bpy.context)).name == "Default"
            bpy.ops.designblender.add_fabric(preset="Silk Satin")
            silk = fabric_panels.active_fabric(bpy.context, state.garment(bpy.context)).id
        with ui.context():
            assert fabric_panels.active_fabric(bpy.context, ui.garment()).id == denim
            bpy.context.scene.designblender_fabric.fabric_density = 0.5
        with bpy.context.temp_override(window=other):
            assert fabric_panels.active_fabric(bpy.context, state.garment(bpy.context)).id == silk
            bpy.context.scene.designblender_fabric.fabric_density = 0.15
        g = ui.garment()
        assert math.isclose(fabrics.find_fabric(g, denim).density, 0.5, abs_tol=1e-6)
        assert math.isclose(fabrics.find_fabric(g, silk).density, 0.15, abs_tol=1e-6)
        with ui.context():
            bpy.ops.designblender.delete_fabric()
        with bpy.context.temp_override(window=other):
            assert fabric_panels.active_fabric(bpy.context, state.garment(bpy.context)).id == silk
    finally:
        with bpy.context.temp_override(window=other):
            bpy.ops.wm.window_close()
    yield


def test_fabric_committed_drag_does_not_cancel_a_later_edit(ui):
    g = ui.create(LEFT, RIGHT)
    pid = g.pieces[0].id
    state.selection.add(pid)
    sidebar = yield from _open_sidebar(ui)
    top = sidebar.y + sidebar.height
    _, y = yield from find_property(ui, sidebar, 'piece_particle_distance')
    pos = yield from _find_slider(ui, sidebar, lambda: ui.garment().piece(pid).particle_distance, y, y - 1)
    assert pos is not None, "Could not locate piece particle distance"
    yield from _drag_slider(ui, *pos)
    assert ui.garment().piece(pid).particle_distance is not None
    # This is a new edit after mouse release, not Esc on the preceding drag.
    # Choosing the old numeric value must leave an explicit override.
    bpy.context.scene.designblender_fabric.piece_particle_distance = 10.0
    assert ui.garment().piece(pid).particle_distance is not None
    assert math.isclose(ui.garment().piece(pid).particle_distance, 0.01, abs_tol=1e-8)


def test_exact_drafting_point_and_edge_sidebar_undo_redo_and_esc(ui):
    garment = ui.create(LEFT, RIGHT)
    piece = garment.pieces[0]
    pid = piece.outline[0].start
    eid = piece.outline[0].id
    sidebar = yield from _open_sidebar(ui)
    with ui.context():
        bpy.ops.designblender.frame_pattern(everything=True)
    yield

    # Select one point with Edit Shape; Point panel shows X and Y.
    ui.tool("edit_shape")
    yield
    yield from ui.click((-0.25, -0.15))
    assert state.selection == {pid}
    with ui.context():
        assert fabric_panels.DESIGNBLENDER_PT_point.poll(bpy.context)
        assert not fabric_panels.DESIGNBLENDER_PT_edge.poll(bpy.context)
    yield
    yield
    # After the inspector shrinks, wheel events below its last panel can
    # zoom the canvas. Reframe so the next edge click stays on screen.
    def show_inspector():
        yield from _scroll_sidebar_top(ui, sidebar)
        with ui.context():
            assert bpy.ops.designblender.frame_pattern(everything=True) == {"FINISHED"}
        yield

    yield from show_inspector()
    ui.screenshot("exact_drafting_point")

    read_x = lambda: ui.garment().pieces[0].points[pid][0]
    before = _doc_text()
    original_x = read_x()
    pos_x = yield from _find_field(ui, sidebar, 'point_x')
    assert pos_x is not None, "Could not locate Point X slider"
    assert _doc_text() == before
    yield from _drag_slider(ui, *pos_x, dx=40)
    after = _doc_text()
    assert after != before
    assert read_x() != original_x
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert _doc_text() == before, "Dragging Point X took more than one undo step"
    with ui.context():
        bpy.ops.ed.redo()
    yield
    assert _doc_text() == after
    yield from _drag_slider(ui, *pos_x, dx=40, cancel=True)
    assert _doc_text() == after, "Esc on Point X failed to restore exact JSON"

    # Select one edge with Edit Shape; Edge panel shows Length.
    yield from ui.click((-0.15, -0.15))
    assert state.selection == {eid}
    with ui.context():
        assert fabric_panels.DESIGNBLENDER_PT_edge.poll(bpy.context)
        assert not fabric_panels.DESIGNBLENDER_PT_point.poll(bpy.context)
    yield
    yield
    yield from show_inspector()
    ui.screenshot("exact_drafting_edge")

    from designblender.core import curves, editing
    read_len = lambda: curves.length(editing.edge_curve(ui.garment().pieces[0], ui.garment().pieces[0].outline[0]))
    before = _doc_text()
    original_length = read_len()
    pos_len = yield from _find_field(ui, sidebar, 'edge_length')
    assert pos_len is not None, "Could not locate Edge Length slider"
    assert _doc_text() == before
    yield from _drag_slider(ui, *pos_len, dx=40)
    after = _doc_text()
    assert after != before
    assert read_len() != original_length
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert _doc_text() == before, "Dragging Edge Length took more than one undo step"
    with ui.context():
        bpy.ops.ed.redo()
    yield
    assert _doc_text() == after
    yield from _drag_slider(ui, *pos_len, dx=40, cancel=True)
    assert _doc_text() == after, "Esc on Edge Length failed to restore exact JSON"
    ui.area.spaces.active.show_region_ui = False
    yield


def test_selected_item_stable_slot_and_narrow_fabric_tabs(ui):
    from designblender.core import graphics, lines
    g = ui.create(LEFT, RIGHT)
    root = state.root(bpy.context)
    work = store.load(root)
    a, b = work.pieces
    graphic = graphics.add_graphic(work, a.id)
    line = lines.add_line(work, a.id, [(-.15, -.05), (-.15, .05)])
    notch = Notch(work.new_id('notch'), a.outline[0].id, .5)
    a.notches.append(notch)
    work.seams.append(Seam(work.new_id('seam'), [Span(a.outline[1].id)], [Span(b.outline[3].id)]))
    store.save(root, work)
    text = root[store.PROPERTY]
    sidebar = yield from _open_sidebar(ui)
    first_row = None
    for item, kind, field in ((a.id, 'Piece:', 'piece_name'),
                              (a.outline[0].start, 'Point', 'point_x'),
                              (a.outline[0].id, 'Edge', 'edge_length'),
                              (graphic.id, 'Graphic:', 'name')):
        state.selection.clear()
        state.selection.add(item)
        state.redraw(bpy.context)
        yield
        yield
        with ui.context():
            assert fabric_panels.DESIGNBLENDER_PT_selected_item.poll(bpy.context)
        assert fabric_panels.selection_names(ui.garment())[0].startswith(kind)
        bounds = yield from property_bounds(ui, sidebar, field)
        first_row = bounds[3] if first_row is None else first_row
        assert bounds[3] == first_row, (kind, first_row, bounds)
        ui.screenshot('selected_item_' + kind.rstrip(':'))
    state.selection.clear()
    state.selection.add(work.seams[0].id)
    state.redraw(bpy.context)
    for _ in range(12):
        yield
    assert fabric_panels.selection_names(ui.garment()) == ['Seam: Piece 1 / Piece 2']
    ui.screenshot('selected_item_seam')
    for item, kind in ((line, 'Internal line'), (notch.id, 'Notch')):
        state.selection.clear()
        state.selection.add(item)
        state.redraw(bpy.context)
        yield
        yield
        assert fabric_panels.selection_names(ui.garment())[0].startswith(kind)
        ui.screenshot('selected_item_' + kind.replace(' ', '_'))
    state.selection.clear()
    state.redraw(bpy.context)
    yield
    yield
    ui.screenshot('selected_item_empty')
    assert root[store.PROPERTY] == text, 'Selection and panel drawing changed the garment'
    sidebar.active_panel_category = 'Fabric'
    yield
    yield
    yield from sidebar_width(ui, sidebar, 190)
    assert 160 <= sidebar.width < 240, sidebar.width
    ui.screenshot('fabric_narrow_appearance')
    _, y = yield from find_property(ui, sidebar, 'fabric_texture_width')
    ui.at = sidebar.x + 28, y - 36
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    yield from ui.key('LEFTMOUSE')
    ui.at = sidebar.x + 80, sidebar.y + 80
    for _ in range(25):
        ui.send('WHEELDOWNMOUSE', 'PRESS')
        yield
    ui.screenshot('fabric_narrow_behavior')
    assert root[store.PROPERTY] == text, 'Opening Fabric behavior changed physical defaults'
    yield from sidebar_width(ui, sidebar, 275)


def test_3d_selection_fabric_behavior_fields(ui):
    from test_placement_tools import _setup_3d_view
    g = ui.create(LEFT, RIGHT)
    root = state.root(bpy.context)
    state.selection.add(g.pieces[0].id)
    yield from _setup_3d_view(ui)
    sidebar = next(r for r in ui.area.regions if r.type == 'UI')
    sidebar.active_panel_category = 'Selection'
    yield
    yield
    ui.at = sidebar.x + 80, sidebar.y + 80
    for _ in range(45):
        ui.send('WHEELDOWNMOUSE', 'PRESS')
        yield
    _, y = yield from find_property(ui, sidebar, 'fabric_texture_width')
    ui.at = sidebar.x + 60, y - 36
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    yield
    yield from ui.key('LEFTMOUSE')
    ui.at = sidebar.x + 80, sidebar.y + 80
    for _ in range(20):
        ui.send('WHEELDOWNMOUSE', 'PRESS')
        yield
    ui.screenshot('selection_3d_fabric_behavior')
    for field, *_ in fabric_panels._FABRIC_FLOATS:
        yield from find_property(ui, sidebar, 'fabric_' + field)
    text = root[store.PROPERTY]
    x, y = yield from find_property(ui, sidebar, 'fabric_density')
    yield from _drag_slider(ui, x, y, dx=40)
    assert state.root(bpy.context)[store.PROPERTY] != text
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert state.root(bpy.context)[store.PROPERTY] == text
