# SPDX-License-Identifier: Apache-2.0
"""Clicking pieces, edges, lines and seams on the 3D garment."""
import bpy
import numpy as np
import time
from unittest import mock
from mathutils import Matrix, Vector

from designblender.blender import (
    animation_cache, cloth_view, finished_mesh, hidden_pieces, pattern_editor, select_tools, shape_object, simulate, state, store, surface_parts,
)
from designblender.blender.delaunay import cdt
from designblender.core import document, editing, lines, meshing, sizes
from designblender.core.document import Span
from pockets import coupon
from samples import two_panels
from test_cloth_drag import move, stop
from test_simulate import start, until


def view(ui, center=(0, 0, 0), distance=1.2, rotation=None, perspective="ORTHO"):
    ui.area.ui_type = "VIEW_3D"
    ui.area.spaces.active.show_region_ui = False
    with ui.context():
        bpy.ops.view3d.view_axis(type="TOP")
        region = bpy.context.region_data
        region.view_location, region.view_distance, region.view_perspective = center, distance, perspective
        if rotation is not None:
            region.view_rotation = rotation
    ui.tool("select")


def show(garment, mesh, positions):
    for obj in bpy.context.scene.objects:
        obj.hide_set(True)
    return add(garment, mesh, positions)


def add(garment, mesh, positions):
    root = store.create(bpy.context, garment)
    bpy.context.scene.designblender.garment = root
    shape_object.show(root, mesh, positions)
    return root


def panels(garment=None, gap=.002):
    """Two panels side by side, sewn along the edges between them."""
    g = garment or two_panels()
    g.seams[:] = g.seams[:1]
    g.seams[0].b[0] = Span(g.pieces[1].outline[3].id, 1, 0)
    mesh = meshing.build(g, cdt)
    positions = np.column_stack((mesh.rest, np.zeros(len(mesh.rest))))
    positions[mesh.vertex_piece == 1, 0] += .5 + gap
    return g, mesh, positions - (.5, .3, 0)


def ready(ui):
    """Let the new view draw, and make undo return to it."""
    yield
    with ui.context():
        bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=1)
        bpy.ops.ed.undo_push(message="Ready")
    yield


def hover(ui, point, **modifiers):
    move(ui, point, **modifiers)
    yield
    yield


def click(ui, point, **modifiers):
    yield from hover(ui, point, **modifiers)
    shown = select_tools._hover
    ui.send("LEFTMOUSE", "PRESS", **modifiers)
    yield
    ui.send("LEFTMOUSE", "RELEASE", **modifiers)
    yield
    if not modifiers.get("shift"):
        wanted = set() if shown is None else {shown.target.id}
        assert state.selection == wanted, f"the click took {state.selection}, the highlight promised {wanted}"


def test_select_cloth_priorities_shift_and_both_editors(ui):
    g, mesh, positions = panels()
    front, back = g.pieces
    root = show(g, mesh, positions)
    view(ui)
    yield from ready(ui)
    saved = root[store.PROPERTY]
    yield from click(ui, (-.25, 0, 0))
    assert state.selection == {front.id}
    assert state.garment(bpy.context) is not None
    yield from click(ui, (.25, 0, 0), shift=True)
    assert state.selection == {front.id, back.id}
    yield from click(ui, (-.25, 0, 0), shift=True)
    assert state.selection == {back.id}, "Shift did not remove a selected piece"
    yield from click(ui, (0, 0, 0))
    assert state.selection == {g.seams[0].id}
    ui.screenshot("select_seam")
    yield from click(ui, (-.25, -.3, 0))
    assert state.selection == {front.outline[0].id}
    ui.screenshot("select_edge")
    yield from hover(ui, (-.25, -.31, 0))
    assert select_tools._hover.target.id == front.outline[0].id, "an edge cannot be reached from just outside the cloth"
    # At a seam Ctrl goes on to the edge on the pointer's side, then its piece.
    seam = g.seams[0].id
    place = (-.004, 0, 0)
    yield from click(ui, place)
    assert state.selection == {seam}
    yield from click(ui, place, ctrl=True)
    assert state.selection == {front.outline[1].id}, state.selection
    yield from click(ui, place, ctrl=True)
    assert state.selection == {back.outline[3].id}
    yield from click(ui, place, ctrl=True)
    assert state.selection == {front.id}
    yield from click(ui, place, ctrl=True)
    assert state.selection == {seam}, "Ctrl did not return to the first"
    yield from click(ui, (-.25, .1, 0))
    yield from hover(ui, (.25, .1, 0))
    ui.screenshot("select_piece_and_hover")
    yield from click(ui, (-.25, .36, 0))
    assert state.selection == set(), "clicking beside the garment kept the selection"
    assert root[store.PROPERTY] == saved
    # What is chosen in the Pattern Editor shows on the cloth, and the reverse.
    ui.area.ui_type = pattern_editor.TREE_TYPE
    yield
    ui.tool("edit_piece")
    yield from ui.click((.25, .1))
    assert len(state.selection) == 1
    view(ui)
    yield
    with ui.context():
        bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=1)
    chosen, = state.selection
    assert any(key[2:] == (chosen, "outline") for key in select_tools._batches), "not highlighted on the cloth"
    yield from ui.key("Z", ctrl=True)


def test_select_cloth_on_moved_turned_scaled_and_mirrored_objects(ui):
    g, mesh, positions = panels()
    front, back = g.pieces
    root = show(g, mesh, positions)
    for perspective in ("ORTHO", "PERSP"):
        for matrix in (Matrix.LocRotScale((3, -2, 1), Matrix.Rotation(.7, 3, (1, 1, 0)), Vector((1.6, 1.6, 1.6))),
                       Matrix.LocRotScale((0, 1, 0), Matrix.Rotation(-.4, 3, "X"), Vector((-.03, .03, .03)))):
            root.matrix_world = matrix
            bpy.context.view_layer.update()
            size = abs(matrix.to_scale().x)
            turn = matrix.to_quaternion() @ Matrix.Rotation(.3, 3, "X").to_quaternion()
            view(ui, matrix.translation, 1.4 * size, turn, perspective)
            yield from ready(ui)
            for local, wanted in (((-.25, 0, 0), front.id), ((.25, 0, 0), back.id), ((0, .1, 0), g.seams[0].id),
                                  ((.25, .3, 0), back.outline[2].id)):
                yield from click(ui, matrix @ Vector(local))
                assert state.selection == {wanted}, (perspective, size, local, state.selection)
            ui.screenshot(f"select_turned_{perspective.lower()}_{size:.2f}")


def test_select_cloth_reaches_the_layer_underneath(ui):
    g, mesh, positions = coupon()
    base, pocket = g.pieces
    root = show(g, mesh, positions)
    bpy.ops.mesh.primitive_plane_add(size=.5, location=(.2, .2, .8))
    blocker = bpy.context.object
    bpy.ops.object.select_all(action="DESELECT")
    blocker.hide_set(True)
    view(ui, (.2, .2, 1), .7)
    yield from ready(ui)
    over = (.2, .17, 1.006)
    yield from click(ui, over)
    assert state.selection == {pocket.id}
    yield from click(ui, over, ctrl=True)
    assert state.selection == {base.id}, "Ctrl did not reach the cloth under the pocket"
    ui.screenshot("select_under_pocket")
    yield from click(ui, (.05, .17, 1))
    assert state.selection == {base.id}
    # Sewn to an internal line: the seam first, and the line it covers later.
    yield from click(ui, (.15, .17, 1.006))
    assert state.selection == {g.seams[0].id}
    # From behind, the front covers the pocket and a solid object covers both.
    back = Matrix.Rotation(np.pi, 3, "Y").to_quaternion()
    view(ui, (.2, .2, 1), .7, back)
    yield from ready(ui)
    yield from click(ui, over)
    assert state.selection == {base.id}
    yield from click(ui, over, ctrl=True)
    assert state.selection == {pocket.id}
    blocker.hide_set(False)
    yield from ready(ui)
    yield from click(ui, over)
    assert state.selection == set(), "selected cloth through another object"
    yield from click(ui, over, ctrl=True)
    assert state.selection == {base.id}, "Ctrl did not reach cloth behind another object"
    blocker.display_type = "WIRE"
    yield from click(ui, over)
    assert state.selection == {base.id}, "a wire object was in the way"
    bpy.data.objects.remove(blocker)


def test_select_cloth_in_another_garment_and_undo(ui):
    g, mesh, positions = panels()
    first = show(g, mesh, positions)
    first.name = "Shirt"
    other, other_mesh, other_positions = panels()
    second = add(other, other_mesh, other_positions + (0, 0, .05))
    second.name = "Jacket"
    view(ui)
    yield from ready(ui)
    yield from click(ui, (-.25, 0, .05))
    assert state.root(bpy.context) == second and state.selection == {other.pieces[0].id}
    yield from hover(ui, (-.25, 0, .05), ctrl=True)
    assert select_tools._hover.target.root == "Shirt" and select_tools._hover.label.startswith("Shirt")
    ui.screenshot("select_other_garment")
    yield from click(ui, (-.25, 0, .05), ctrl=True)
    assert state.root(bpy.context) == first and state.selection == {g.pieces[0].id}
    yield from ui.key("Z", ctrl=True)
    assert state.root(bpy.context).name == "Jacket"
    assert state.selection == set(), "undo kept the other garment's selection"


def test_select_cloth_hide_isolate_show_all(ui):
    g, mesh, positions = panels()
    front, back = g.pieces
    show(g, mesh, positions)
    view(ui)
    yield from ready(ui)
    text = state.root(bpy.context)[store.PROPERTY]
    yield from click(ui, (-.25, 0, 0))
    yield from ui.key("H")
    root = state.root(bpy.context)
    assert hidden_pieces.hidden(root) == {front.id} and state.selection == set()
    yield from click(ui, (-.25, 0, 0))
    assert state.selection == set(), "a hidden piece was selected"
    yield from click(ui, (-.25, 0, 0), ctrl=True)
    assert state.selection == set()
    assert select_tools.hidden_text(bpy.context) == "Hidden: Front"
    ui.screenshot("select_hidden")
    yield from click(ui, (0, 0, 0))
    assert state.selection == {g.seams[0].id}, "the open side of a seam cannot be selected"
    # A change to the pattern and its undo leave the piece hidden.
    edited = store.load(root)
    edited.pieces[1].layer = 2
    with ui.context():
        store.save(root, edited, "Layer")
    yield from ui.key("Z", ctrl=True)
    root = state.root(bpy.context)
    assert root[store.PROPERTY] == text
    assert hidden_pieces.hidden(root) == {front.id}
    yield from click(ui, (-.25, 0, 0))
    assert state.selection == set(), "undo brought the hidden piece back"
    # It still drapes, and stays hidden in the result.
    settings = bpy.context.scene.designblender_simulation
    settings.gravity, settings.floor, settings.stop_when_settled = True, False, False
    bpy.context.scene.designblender_simulation.gravity = False
    start(ui)
    runner = simulate._runner
    yield from until(lambda: runner.steps > 60, "draping a hidden piece")
    assert len(simulate._operator.data.positions) == len(mesh.rest)
    assert select_tools.hidden_text(bpy.context) == "Hidden: Front"
    yield from stop(ui)
    obj = shape_object.find(state.root(bpy.context))
    after = shape_object.read(obj).positions
    sides = [after[mesh.edge_vertices[s.edge]] for s in (g.seams[0].a[0], g.seams[0].b[0])]
    assert np.abs(np.sort(sides[0][:, 1]) - np.sort(sides[1][:, 1])).max() < .005
    assert abs(sides[0][:, 0].mean() - sides[1][:, 0].mean()) < .0015, "the hidden piece was not sewn"
    yield from ui.key("H", alt=True)
    assert not hidden_pieces.hidden(state.root(bpy.context)) and select_tools.hidden_text(bpy.context) == ""
    yield from click(ui, (-.25, 0, 0))
    assert state.selection == {front.id}
    yield from ui.key("H", shift=True)
    assert hidden_pieces.hidden(state.root(bpy.context)) == {back.id} and state.selection == {front.id}
    # The finished mesh is whole.
    root = state.root(bpy.context)
    finished_mesh.create(root, store.load(root))
    finished_mesh.show(root, True)
    yield from ready(ui)
    assert select_tools.hidden_text(bpy.context) == ""
    yield from click(ui, (.25, 0, 0))
    assert state.selection == {back.id}, "the finished mesh cannot be selected"
    with ui.context():
        assert bpy.ops.designblender.hide_pieces(action="HIDE") == {"CANCELLED"}
    finished_mesh.show(root, False)
    with ui.context():
        bpy.ops.designblender.hide_pieces(action="SHOW")


def test_select_cloth_follows_animation_frames(ui):
    g, mesh, positions = panels()
    root = show(g, mesh, positions)
    obj = shape_object.find(root)
    cache = animation_cache.writer(len(positions))
    for frame in range(4):
        cache.append(positions + (0, .2 * frame, 0))
    animation_cache.attach(root, obj, cache, 1, [])
    cache.close()
    view(ui, (0, .3, 0), 2)
    for frame in (1, 4, 2):
        bpy.context.scene.frame_set(frame)
        yield from ready(ui)
        up = .2 * (frame - 1)
        yield from click(ui, (-.25, up + .2, 0))
        assert state.selection == {g.pieces[0].id}, frame
        yield from click(ui, (0, up + .1, 0))
        assert state.selection == {g.seams[0].id}, frame
        yield from click(ui, (-.25, up + .36, 0))
        assert state.selection == set(), "the place on an earlier frame was selected"
    bpy.context.scene.frame_set(1)


def test_select_cloth_panels_work_from_the_3d_view(ui):
    g, mesh, positions = panels()
    show(g, mesh, positions)
    view(ui)
    space = ui.area.spaces.active
    space.show_region_ui = True
    yield from ready(ui)
    side = next(r for r in ui.area.regions if r.type == "UI")
    side.active_panel_category = "Selection"
    yield from click(ui, (-.25, .1, 0))
    settings = bpy.context.scene.designblender_treatments
    with ui.context():
        settings.layer = 3
        bpy.context.scene.designblender_fabric.piece_state = "frozen"
    assert ui.garment().pieces[0].layer == 3 and ui.garment().pieces[0].state == "frozen"
    ui.screenshot("select_panels_piece")
    yield from click(ui, (0, .1, 0))
    with ui.context():
        assert bpy.ops.designblender.toggle_seam() == {"FINISHED"}
    assert not ui.garment().seams[0].enabled
    with ui.context():
        assert bpy.ops.designblender.add_stitch() == {"FINISHED"}
    assert len(ui.garment().stitches) == 2
    yield from click(ui, (-.25, .3, 0))
    edge = g.pieces[0].outline[2].id
    assert state.selection == {edge}
    with ui.context():
        settings.elastic = True
    ui.screenshot("select_panels_edge")
    with ui.context():
        assert bpy.ops.designblender.add_trim(kind="binding") == {"FINISHED"}
    assert [s.edge for s in ui.garment().elastics[0].spans] == [edge]
    assert len(ui.garment().trims) == 1
    assert select_tools.describe(ui.garment(), next(iter(state.selection)))
    yield
    yield from click(ui, (-.25, .1, 0))
    assert state.selection == {g.pieces[0].id}
    space.show_region_ui = False


def test_select_cloth_placed_sizes_internal_line_and_escape(ui):
    g = document.new_garment("Placed in three sizes")
    p = editing.add_rectangle(g, "Panel", (-.2, -.3), (.2, .3))
    line = lines.add_line(g, p.id, [(-.1, 0), (.1, 0)])
    p.placement = document.Placement(location=(0, 0, 1))
    sizes.from_percent(g, {"Small": 90, "Large": 110})
    for obj in bpy.context.scene.objects:
        obj.hide_set(True)
    root = store.create(bpy.context, g)
    bpy.context.scene.designblender.garment = root
    for name in ("Base", "Small", "Large"):
        sizes.switch(g, name)
        store.save(root, g)
        shape_object.sync(root, g)
        view(ui, (0, 0, 1), 1.2)
        yield from ready(ui)
        yield from click(ui, (0, 0, 1))
        assert state.selection == {line}, name
        saved = root[store.PROPERTY]
        yield from ui.key("ESC")
        assert root[store.PROPERTY] == saved and state.selection == {line}
        yield from click(ui, (0, .15, 1))
        assert state.selection == {p.id}, name
    ui.screenshot("select_placed_large")


def test_select_cloth_dense_hover_reuses_lookups(ui):
    g = two_panels()
    g.particle_distance = .007
    g, mesh, positions = panels(g)
    assert len(mesh.triangles) >= 20000
    positions[:, 2] = .025 * np.sin(positions[:, 0] * 20) * np.cos(positions[:, 1] * 15)
    root = show(g, mesh, positions)
    view(ui)
    yield from ready(ui)
    with ui.context():
        context = bpy.context
        region, view3d = context.region, context.region_data
        from bpy_extras.view3d_utils import location_3d_to_region_2d
        points = [location_3d_to_region_2d(region, view3d, Vector(p)) for p in
                  [(-.25, 0, 0), (0, 0, 0), (-.25, -.3, 0), (.25, .1, 0)]]
        cloth_view.pick(context, region, view3d, region.x + points[0].x, region.y + points[0].y)
        shown = cloth_view.view(context, root)
        version, plan = shown.version, shown.lines
        seconds = []
        with mock.patch.object(surface_parts, "_surface", side_effect=AssertionError("hover rebuilt the surface")):
            for i in range(80):
                point = points[i % len(points)]
                began = time.perf_counter()
                assert cloth_view.pick(context, region, view3d, region.x + point.x, region.y + point.y)
                seconds.append(time.perf_counter() - began)
        assert shown.version == version and shown.lines is plan
        median, p95 = np.percentile(seconds, [50, 95]) * 1000
        print(f"Cloth hover: {len(mesh.triangles)} triangles, median {median:.2f} ms, p95 {p95:.2f} ms")
        assert median < 20, f"hover took {median:.2f} ms"
