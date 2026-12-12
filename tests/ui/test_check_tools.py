# SPDX-License-Identifier: Apache-2.0
import math

import bpy
import numpy as np
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Euler, Vector

from designblender.blender import check_tools, shape_object, simulate, state, store
from designblender.blender.delaunay import cdt
from designblender.core import document, meshing
from designblender.core.document import Placement, Seam, Span
from blender.test_placement_tools import make_standing_body
from samples import add_rectangle


def _setup_3d_view(ui, target=(0.0, 0.0, 1.12), distance=1.6):
    ui.area.ui_type = "VIEW_3D"
    ui.area.spaces.active.show_region_toolbar = True
    ui.area.spaces.active.show_region_ui = True
    yield
    sidebar = next(r for r in ui.area.regions if r.type == "UI")
    sidebar.active_panel_category = "DesignBlender"
    for obj in bpy.context.scene.objects:
        if obj.name in {"Cube", "Light", "Camera"}:
            obj.hide_set(True)
    rv3d = ui.region.data
    rv3d.view_perspective = "PERSP"
    rv3d.view_location = Vector(target)
    rv3d.view_rotation = Euler((math.pi / 2.0, 0.0, math.pi), "XYZ").to_quaternion()
    rv3d.view_distance = distance
    yield
    yield


def _screen_of(ui, point3d):
    pt = location_3d_to_region_2d(ui.region, ui.region.data, Vector(point3d))
    assert pt is not None, f"Point {point3d} did not project into the 3D region"
    return round(ui.region.x + pt.x), round(ui.region.y + pt.y)


def _clear_scene():
    check_tools.clear_state()
    bpy.context.scene.designblender_fit_map.mode = 'OFF'
    bpy.context.scene.designblender_checks.measure_mode = "GIRTH"
    bpy.context.scene.designblender_placement.show_guides = False
    for obj in list(bpy.context.scene.objects):
        if obj.name not in {"Cube", "Light", "Camera"}:
            bpy.data.objects.remove(obj, do_unlink=True)


def _make_body_and_shirt(radius=0.20, front_h=0.46, back_h=0.46, push_in=0.0, open_gap=0.0, flip_seam=False):
    _clear_scene()
    body_obj = make_standing_body("Mannequin", facing_y=1)
    bpy.context.scene.designblender.body = body_obj

    g = document.new_garment("Shirt")
    g.particle_distance = 0.025
    width = math.pi * radius
    front = add_rectangle(g, "Front", width, front_h)
    back = add_rectangle(g, "Back", width, back_h)
    if flip_seam:
        g.seams.append(Seam(g.new_id("seam"), [Span(front.outline[1].id)], [Span(back.outline[1].id)]))
        g.seams.append(Seam(g.new_id("seam"), [Span(front.outline[3].id)], [Span(back.outline[3].id)]))
    else:
        g.seams.append(Seam(g.new_id("seam"), [Span(front.outline[1].id)], [Span(back.outline[3].id, 1.0, 0.0)]))
        g.seams.append(Seam(g.new_id("seam"), [Span(front.outline[3].id)], [Span(back.outline[1].id, 1.0, 0.0)]))
    for p in g.pieces:
        p.placement = Placement()
    root = store.create(bpy.context, g)
    bpy.context.scene.designblender.garment = root
    mesh = meshing.build(g, cdt)
    pos = np.empty((len(mesh.rest), 3), dtype=float)
    for pi in (0, 1):
        own = mesh.vertex_piece == pi
        u, v = mesh.rest[own, 0] / width, mesh.rest[own, 1]
        ang = (u * math.pi) if pi == 0 else (-math.pi + u * math.pi)
        r = radius - (push_in if pi == 0 else 0.0)
        y_off = open_gap if pi == 0 else 0.0
        pos[own] = np.column_stack([-r * np.cos(ang), r * np.sin(ang) + y_off, 0.90 + v])
    obj = shape_object.show(root, mesh, pos)
    return body_obj, root, obj, mesh


def test_check_measure_tool_girth_tilt_length_and_esc(ui):
    _make_body_and_shirt(radius=0.20)
    yield from _setup_3d_view(ui, target=(0.0, 0.0, 1.15), distance=1.45)
    objects_before = set(bpy.data.objects.keys())

    with ui.context():
        bpy.ops.wm.tool_set_by_id(name="designblender.measure_tool")
    yield

    # 1. Click torso for a horizontal girth + garment ease.
    click_px = _screen_of(ui, (0.0, 0.17, 1.14))
    ui.at = click_px
    ui.send("MOUSEMOVE", "NOTHING")
    yield
    ui.send("LEFTMOUSE", "PRESS")
    yield
    ui.send("LEFTMOUSE", "RELEASE")
    yield

    m = check_tools._measurement
    assert m is not None and m["kind"] == "girth", m
    assert "Body:" in m["label"] and "Garment:" in m["label"] and "Ease:" in m["label"], m["label"]
    horiz_tape = m["result"].body.tape_length
    assert 0.9 < horiz_tape < 1.3, horiz_tape
    assert set(bpy.data.objects.keys()) == objects_before
    ui.screenshot("girth")

    # 2. Drag diagonally on the torso to tilt the cutting plane.
    ui.at = click_px
    ui.send("MOUSEMOVE", "NOTHING")
    yield
    ui.send("LEFTMOUSE", "PRESS")
    yield
    for dx, dy in ((40, 30), (90, 70)):
        ui.at = (click_px[0] + dx, click_px[1] + dy)
        ui.send("MOUSEMOVE", "NOTHING")
        yield
    ui.send("LEFTMOUSE", "RELEASE")
    yield
    tilted_loop = check_tools._measurement["tape"]
    assert float(np.ptp(tilted_loop[:, 2])) > 0.05, "Dragging did not tilt the girth plane"

    # 3. Switch to Length mode and click two points on the torso.
    bpy.context.scene.designblender_checks.measure_mode = "LENGTH"
    yield
    p1_px = _screen_of(ui, (-0.08, 0.16, 1.00))
    p2_px = _screen_of(ui, (0.08, 0.17, 1.30))
    for px in (p1_px, p2_px):
        ui.at = px
        ui.send("MOUSEMOVE", "NOTHING")
        yield
        ui.send("LEFTMOUSE", "PRESS")
        yield
        ui.send("LEFTMOUSE", "RELEASE")
        yield
    ml = check_tools._measurement
    assert ml is not None and ml["kind"] == "length" and ml["result"] is not None
    assert ml["result"].surface >= ml["result"].straight > 0.25

    # 4. Esc clears the measurement and leaves the scene clean.
    yield from ui.key("ESC")
    assert check_tools._measurement is None
    assert set(bpy.data.objects.keys()) == objects_before


def test_check_panel_findings_select_and_undo(ui):
    _, _, obj, _ = _make_body_and_shirt(radius=0.20, front_h=0.46, back_h=0.54, push_in=0.06, open_gap=0.015)
    yield from _setup_3d_view(ui, target=(0.0, 0.0, 1.15), distance=1.55)
    with ui.context():
        bpy.ops.ed.undo_push(message="Setup checks")
        assert bpy.ops.designblender.check_garment() == {"FINISHED"}
    yield
    by_kind = {f.kind: f for f in check_tools._findings}
    assert by_kind["body_penetration"].count > 0
    assert by_kind["open_seam"].count > 0
    assert by_kind["seam_length"].count > 0
    assert by_kind["flipped_seam"].count == 0
    # Scroll the sidebar down so all 5 check rows are visible.
    sidebar = next(r for r in ui.area.regions if r.type == "UI")
    ui.at = (sidebar.x + sidebar.width // 2, sidebar.y + sidebar.height // 2)
    ui.send("MOUSEMOVE", "NOTHING")
    yield
    for _ in range(12):
        ui.send("WHEELDOWNMOUSE", "PRESS")
        yield
    ui.screenshot("checks_panel")

    # Select affected vertices, verify Edit Mode selection, then undo.
    with ui.context():
        assert bpy.ops.designblender.select_check_finding(kind="body_penetration") == {"FINISHED"}
    yield
    assert bpy.context.mode == "EDIT_MESH"
    obj.update_from_editmode()
    assert sum(v.select for v in obj.data.vertices) == by_kind["body_penetration"].count
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert bpy.context.mode == "OBJECT"


def test_check_fit_map_live_simulation_and_clean_off(ui):
    _clear_scene()
    # Two panels draped around an egg body (tight enough to show visible blue-green-yellow stretch).
    g = document.new_garment("StretchDress")
    g.particle_distance = 0.025
    front = add_rectangle(g, "Front", 0.45, 0.55)
    back = add_rectangle(g, "Back", 0.45, 0.55)
    g.seams.append(Seam(g.new_id("seam"), [Span(front.outline[1].id)], [Span(back.outline[3].id, 1.0, 0.0)]))
    g.seams.append(Seam(g.new_id("seam"), [Span(front.outline[3].id)], [Span(back.outline[1].id, 1.0, 0.0)]))
    root = store.create(bpy.context, g)
    bpy.context.scene.designblender.garment = root
    bpy.ops.mesh.primitive_uv_sphere_add(radius=1, location=(0, 0, 0.75), scale=(0.17, 0.14, 0.55))
    bpy.context.scene.designblender.body = bpy.context.object
    mesh = meshing.build(g, cdt)
    opening = 0.02 / 0.19
    u = mesh.rest[:, 0] / 0.45
    ang = np.where(mesh.vertex_piece == 0,
                   -(opening + u * (math.pi - 2 * opening)),
                   opening + (1.0 - u) * (math.pi - 2 * opening))
    pos = np.column_stack([-0.19 * np.cos(ang), 0.16 * np.sin(ang), 0.78 + mesh.rest[:, 1]])
    obj = shape_object.show(root, mesh, pos)
    yield from _setup_3d_view(ui, target=(0.0, 0.0, 1.02), distance=1.35)

    objects_before = set(bpy.data.objects.keys())
    mats_before = list(obj.data.materials)
    attrs_before = set(obj.data.attributes.keys())

    # Turn on Fit Map BEFORE starting Simulate so it updates live while simulating.
    settings = bpy.context.scene.designblender_fit_map
    settings.stretch = 10.0
    settings.mode = 'STRETCH'
    yield
    with ui.context():
        assert bpy.ops.designblender.simulate("INVOKE_DEFAULT") == {"RUNNING_MODAL"}
    for _ in range(250):
        if simulate._runner and simulate._runner.steps > 25:
            break
        yield
    assert simulate._runner is None or simulate._runner.steps > 25
    # Let it run a bit more so seams close and stretch develops nicely.
    for _ in range(20):
        yield
    if simulate.running():
        yield from ui.key("ESC")
        for _ in range(100):
            if not simulate.running():
                break
            yield
    yield
    ui.screenshot("stretch_map")

    # Turn off Fit Map and confirm the scene and mesh are completely untouched.
    settings.mode = 'OFF'
    yield
    assert set(bpy.data.objects.keys()) == objects_before
    assert list(obj.data.materials) == mats_before
    assert set(obj.data.attributes.keys()) == attrs_before


def test_simulate_refusal_names_pieces_and_marks_the_crossing(ui):
    from blender.test_start_checks import crossing_garment
    from test_simulate import until

    _clear_scene()
    gravity = bpy.context.scene.designblender_simulation.gravity
    root, _, _, _ = crossing_garment()
    yield from _setup_3d_view(ui, target=(0,0,0), distance=.65)
    ui.region.data.view_rotation = Euler((1.1, 0, .6), 'XYZ').to_quaternion()
    with ui.context():
        assert bpy.ops.designblender.simulate('INVOKE_DEFAULT') == {'RUNNING_MODAL'}
    yield from until(lambda: not simulate.running(), 'the crossing refusal')
    bpy.context.scene.designblender_simulation.gravity = gravity
    assert 'Leg crosses Waistband' in simulate._message, simulate._message
    assert 'faces ' not in simulate._message, simulate._message
    assert check_tools._marks is not None and len(check_tools._marks[0])
    assert check_tools._findings_stamp == check_tools._stamp(bpy.context, root)
    for _ in range(5):
        yield
    ui.screenshot('simulate_crossing_message_and_mark')
    with ui.context():
        assert bpy.ops.designblender.select_check_finding(kind='cloth_crossing') == {'FINISHED'}
    yield
    assert bpy.context.mode == 'EDIT_MESH'
    ui.screenshot('simulate_crossing_jump')
    with ui.context():
        bpy.ops.object.mode_set(mode='OBJECT')
    yield from ui.key('ESC')
    check_tools.clear_state()


def test_check_finished_mesh_shows_crossing_on_the_shell(ui):
    from blender.test_check_tools import _make_cylinder_object, _make_draped_tube
    from designblender.blender import finished_mesh
    from status_helpers import panel_content, panel_picture

    _clear_scene()
    root, _, _ = _make_draped_tube()
    bpy.context.scene.designblender.body = _make_cylinder_object('Dress form')
    obj, _ = finished_mesh.create(root, store.load(root))
    obj.name = 'Linen skirt'
    obj.location.x += .042
    yield from _setup_3d_view(ui, target=(0., 0., .5), distance=1.05)
    ui.region.data.view_rotation = Euler((1.25, 0, -1.1), 'XYZ').to_quaternion()
    with ui.context():
        assert bpy.ops.designblender.check_garment() == {'FINISHED'}
    yield
    assert check_tools.current(bpy.context, root)
    assert len(check_tools._marks[0])
    content = panel_content(check_tools.DESIGNBLENDER_PT_checks, ui)
    text = ' '.join(label for label, _, _ in content.labels)
    assert 'Linen skirt crosses Dress form' in text, text
    yield from panel_picture(ui, check_tools.DESIGNBLENDER_PT_checks, 'finished-crossing')
    batches = check_tools._mark_batches.copy()
    assert set(batches) == {'TRIS', 'LINES'}
    ui.area.tag_redraw()
    yield
    assert batches == check_tools._mark_batches
    with ui.context():
        assert bpy.ops.designblender.check_garment() == {'FINISHED'}
    yield
    assert all(check_tools._mark_batches[k] is not batch for k, batch in batches.items())


def test_check_select_simulated_finding_from_finished_and_undo(ui):
    from blender.test_check_tools import _make_cylinder_object, _make_draped_tube
    from designblender.blender import finished_mesh

    _clear_scene()
    root, cloth, _ = _make_draped_tube()
    target = _make_cylinder_object()
    bpy.context.scene.designblender.body = target
    finished_mesh.create(root, store.load(root))
    target.location.x = .06
    yield from _setup_3d_view(ui, target=(0., 0., .5), distance=1.05)
    with ui.context():
        bpy.ops.ed.undo_push(message='Show finished garment')
        assert bpy.ops.designblender.check_garment() == {'FINISHED'}
    yield
    assert cloth.hide_viewport
    inside = next(f for f in check_tools._findings if f.kind == 'body_penetration')
    assert inside.count and any(f.kind == 'finished_crossing' for f in check_tools._findings)
    with ui.context():
        assert bpy.ops.designblender.select_check_finding('EXEC_DEFAULT', True, kind=inside.kind) == {'FINISHED'}
    yield
    assert bpy.context.edit_object == cloth and not cloth.hide_viewport
    assert root.designblender_finish.show == 'SIMULATED'
    cloth.update_from_editmode()
    assert {v.index for v in cloth.data.vertices if v.select} == set(inside.vertices)
    ui.screenshot('checks-selected-simulation')
    with ui.context():
        bpy.ops.ed.undo()
    yield
    assert bpy.context.mode == 'OBJECT'
    assert state.root(bpy.context).designblender_finish.show == 'FINISHED'


def test_check_stale_results_hide_old_ok_and_warn_at_finish(ui):
    from unittest.mock import patch
    from designblender.blender import finished_mesh
    from status_helpers import panel_content, panel_picture

    _, root, obj, _ = _make_body_and_shirt()
    yield from _setup_3d_view(ui)
    with ui.context():
        assert bpy.ops.designblender.check_garment() == {'FINISHED'}
    old_stamp = check_tools._findings_stamp
    assert check_tools.current(bpy.context, root)
    p = shape_object.read(obj).positions
    p[shape_object.read(obj).vertex_piece == 0, 1] += .02
    shape_object.move(obj, p)
    yield
    assert not check_tools.current(bpy.context, root)
    assert check_tools._findings_stamp == old_stamp
    assert not bpy.ops.designblender.select_check_finding.poll()
    # Neither the Checks panel nor the finish warning may read geometry in draw.
    with patch.object(shape_object, 'read', side_effect=AssertionError('geometry read in draw')), \
         patch.object(check_tools.checks, 'run_all', side_effect=AssertionError('checks in draw')):
        for panel in (check_tools.DESIGNBLENDER_PT_checks, finished_mesh.DESIGNBLENDER_PT_finished_mesh):
            content = panel_content(panel, ui)
            assert any(text == 'Checks out of date' for text, _, _ in content.labels)
            assert not any(icon == 'CHECKMARK' for _, icon, _ in content.labels)
            assert any(op == 'designblender.check_garment' for op, _, _ in content.operators)
    yield from panel_picture(ui, check_tools.DESIGNBLENDER_PT_checks, '12-after-stale-checks')
    yield from panel_picture(ui, finished_mesh.DESIGNBLENDER_PT_finished_mesh, '12-after-stale-at-finish')
    bpy.context.scene.designblender_checks.show_previous = True
    content = panel_content(check_tools.DESIGNBLENDER_PT_checks, ui)
    previous = [(text, active) for text, icon, active in content.labels if icon == 'CHECKMARK']
    assert previous and all(not active for _, active in previous), previous
    assert not any(op == 'designblender.select_check_finding' for op, _, _ in content.operators)
    yield from panel_picture(ui, check_tools.DESIGNBLENDER_PT_checks, '12-after-previous-check')
    with ui.context():
        assert bpy.ops.designblender.check_garment() == {'FINISHED'}
    assert check_tools.current(bpy.context, root)
    assert not bpy.context.scene.designblender_checks.show_previous
    assert next(f for f in check_tools._findings if f.kind == 'open_seam').count > 0
    content = panel_content(check_tools.DESIGNBLENDER_PT_checks, ui)
    assert not any(text == 'Checks out of date' for text, _, _ in content.labels)
    yield from panel_picture(ui, check_tools.DESIGNBLENDER_PT_checks, '12-after-rechecked')


def test_check_body_and_other_garment_choices_warn_before_rechecking(ui):
    from unittest.mock import patch
    from designblender.blender import finished_mesh, outfit
    from status_helpers import panel_content, panel_picture

    body_obj, root, obj, mesh = _make_body_and_shirt()
    garment = store.load(root)
    garment.name = 'Other Shirt'
    other = store.create(bpy.context, garment)
    shape_object.show(other, mesh, shape_object.read(obj).positions + (.01, 0, 0))
    bpy.context.scene.designblender.garment = root
    outfit.choose(root, other, 'IGNORE')
    yield from _setup_3d_view(ui)
    with ui.context():
        assert bpy.ops.designblender.check_garment() == {'FINISHED'}
    for change in ('body', 'other garment'):
        with ui.context():
            if change == 'body':
                bpy.context.scene.designblender.body = None
            else:
                assert bpy.ops.designblender.other_garment(
                    garment=other.name, action='MODE', mode='STILL') == {'FINISHED'}
        assert not check_tools.current(bpy.context, root), change
        assert not bpy.ops.designblender.select_check_finding.poll(), change
        with patch.object(shape_object, 'read', side_effect=AssertionError('geometry read in draw')):
            for panel in (check_tools.DESIGNBLENDER_PT_checks, finished_mesh.DESIGNBLENDER_PT_finished_mesh):
                content = panel_content(panel, ui)
                assert any(text == 'Checks out of date' for text, _, _ in content.labels), change
                assert not any(icon == 'CHECKMARK' for _, icon, _ in content.labels), change
        yield
        if change == 'other garment':
            yield from panel_picture(ui, finished_mesh.DESIGNBLENDER_PT_finished_mesh, 'review-settings-stale')
        with ui.context():
            assert bpy.ops.designblender.check_garment() == {'FINISHED'}
        assert check_tools.current(bpy.context, root)
    assert next(f.count for f in check_tools._findings if f.kind == 'garment_crossing') > 0
    bpy.context.scene.designblender.body = body_obj
