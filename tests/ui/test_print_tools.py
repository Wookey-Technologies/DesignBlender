# SPDX-License-Identifier: Apache-2.0
import os
import tempfile

import bpy

from designblender.blender import print_tools, state, store
from designblender.core import pdf, seam_allowance, starters


def test_print_and_fabric_layout_ui(ui):
    g = starters.draft("skirt")
    seam_allowance.set_pieces(g, [p.id for p in g.pieces], 0.010)
    root = store.create(bpy.context, g)
    bpy.context.scene.designblender.garment = root
    before_json = root[store.PROPERTY]
    state.selection.clear()
    state.redraw(bpy.context)
    yield

    s = bpy.context.scene.designblender_print
    s.page_size = "A4"
    s.seam_letters = True
    s.fabric_width_m = 1.40
    s.show_layout_preview = True
    ui.area.spaces.active.show_region_ui = True
    with ui.context():
        bpy.ops.designblender.frame_pattern(everything=True)
    yield
    next(r for r in ui.area.regions if r.type == "UI").active_panel_category = "Paper Patterns"
    yield
    print_tools.cached_print_plan(bpy.context)
    print_tools.cached_fabric_layouts(bpy.context)
    while print_tools.summary_is_stale(bpy.context, 0) or print_tools.summary_is_stale(bpy.context, 1):
        yield
    with ui.context():
        bpy.ops.designblender.frame_pattern(everything=True)
    yield
    ui.screenshot("print_layout_preview")

    plan, plan_err = print_tools.cached_print_plan(bpy.context)
    assert plan_err is None and plan is not None and plan.page_count > 1
    lays, lay_err = print_tools.cached_fabric_layouts(bpy.context)
    assert lay_err is None and lays and lays[0].buy_length > 0.0

    with tempfile.TemporaryDirectory(dir=os.getcwd()) as folder:
        pdf_path = os.path.join(folder, "skirt_pattern.pdf")
        lay_pdf = os.path.join(folder, "skirt_layout.pdf")
        lay_svg = os.path.join(folder, "skirt_layout.svg")
        with ui.context():
            assert bpy.ops.designblender.export_pdf_pattern(filepath=pdf_path) == {"FINISHED"}
            assert bpy.ops.designblender.export_fabric_layout_pdf(filepath=lay_pdf, mode="SCALED") == {"FINISHED"}
            assert bpy.ops.designblender.export_fabric_layout_svg(filepath=lay_svg) == {"FINISHED"}
        with open(pdf_path, "rb") as stream:
            info_p = pdf.validate_pdf(stream.read())
        assert info_p["page_count"] == plan.page_count
        with open(lay_pdf, "rb") as stream:
            info_l = pdf.validate_pdf(stream.read())
        assert info_l["page_count"] == 1
        assert os.path.getsize(lay_svg) > 200

    # Turn preview off and verify the garment document was never modified.
    s.show_layout_preview = False
    yield
    assert state.root(bpy.context)[store.PROPERTY] == before_json


def test_print_sizes_choice_with_real_clicks(ui):
    from designblender.core import sizes
    g = starters.draft('tshirt')
    sizes.rename(g, g.base_size, 'M')
    sizes.from_percent(g, {'S': 95, 'L': 105})
    root = store.create(bpy.context, g)
    bpy.context.scene.designblender.garment = root
    before = root[store.PROPERTY]
    s = bpy.context.scene.designblender_print
    s.print_sizes = 'CURRENT'
    s.layout_sizes = 'CURRENT'
    ui.area.spaces.active.show_region_ui = True
    state.redraw(bpy.context)
    yield
    sidebar = next(r for r in ui.area.regions if r.type == 'UI')
    sidebar.active_panel_category = 'Paper Patterns'
    for _ in range(8):
        yield
    ui.screenshot('print_sizes_before_click')
    # Click the Sizes field, then the second entry in its popup.
    ui.at = (sidebar.x + int(sidebar.width*.68), sidebar.y + sidebar.height - 81)
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    ui.send('LEFTMOUSE', 'PRESS')
    yield
    ui.send('LEFTMOUSE', 'RELEASE')
    yield
    ui.screenshot('print_sizes_popup')
    ui.at = (ui.at[0], ui.at[1] - 42)
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    ui.send('LEFTMOUSE', 'PRESS')
    yield
    ui.send('LEFTMOUSE', 'RELEASE')
    for _ in range(5):
        yield
    assert s.print_sizes == 'ALL', 'The Sizes dropdown did not choose All Sizes Nested'
    print_tools.cached_print_plan(bpy.context)
    while print_tools.summary_is_stale(bpy.context, 0):
        yield
    plan, error = print_tools.cached_print_plan(bpy.context)
    assert error is None and plan.size_names == ['M', 'S', 'L']
    with ui.context():
        bpy.ops.designblender.frame_pattern(everything=True)
    yield
    ui.screenshot('print_sizes_after_click')
    assert root[store.PROPERTY] == before
    assert state.garment(bpy.context).current_size == 'M'
